"""Tests for the extraction strategy dispatch (reduce / incremental).

Tests verify:
- ``_combine_extractions`` skips merge for single-batch sources.
- ``_combine_extractions`` uses ``_merge_extractions`` (naive) for incremental.
- ``_combine_extractions`` uses ``_reduce_extractions`` (LLM) for reduce.
- ``_batch_texts`` correctly groups texts into budget-sized batches.
- ``_extract_incremental`` threads message_history between batches.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError
from pydantic_ai.exceptions import ModelQuotaExceededError, OutputTokenLimitExceeded
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart

from kompend.agents.context import estimate_history_tokens
from kompend.agents.failure import EmptyAnswerError
from kompend.compilation.flows.extraction import (
    _compact_history_inplace,
    _synthetic_history_response,
)
from kompend.compilation.flows.extraction import flow as ext_module
from kompend.compilation.flows.extraction import units as units_module
from kompend.compilation.flows.generation import flow as gen_module
from kompend.compilation.schema import Concept, Entity, ExtractionOutput
from kompend.compilation.two_phase import (
    Extraction,
    ExtractionSet,
    TwoPhaseCompiler,
    TwoPhaseRuntime,
    chars_to_tokens,
    context_safety_tokens,
    tokens_to_chars,
)
from kompend.core.cache.store import CacheStore, make_cache_key
from kompend.core.config._configs import (
    EmbeddingConfig,
    ExtractionStrategy,
    LLMConfig,
)
from kompend.core.models.enums import CacheDeps
from kompend.core.pipeline.config import PipelineConfig
from kompend.core.utils.exceptions import LLMContextOverflowError, LLMOutputError, LLMTransientError, OutputBudgetExceeded
from kompend.llm.context_window import ContextSource, ContextWindow
from kompend.llm.request_budget import RequestBudget, calibrated_density_for
from tests.conftest import make_tmp_vault

# ── _batch_texts ─────────────────────────────────────────────────────────


class TestBatchTexts:
    def test_single_text(self) -> None:
        batches = TwoPhaseCompiler._batch_texts(["hello"], 1000)
        assert batches == ["hello"]

    def test_multiple_texts_fit_one_batch(self) -> None:
        batches = TwoPhaseCompiler._batch_texts(["a", "b", "c"], 1000)
        assert batches == ["a\n\nb\n\nc"]

    def test_split_on_budget(self) -> None:
        # Each text is 5 chars; budget=12 → first batch fits 2 texts (10 chars),
        # second batch has 1 text.
        batches = TwoPhaseCompiler._batch_texts(["aaaaa", "bbbbb", "ccccc"], 12)
        assert len(batches) == 2
        assert batches[0] == "aaaaa\n\nbbbbb"
        assert batches[1] == "ccccc"

    def test_empty_texts(self) -> None:
        batches = TwoPhaseCompiler._batch_texts([], 1000)
        assert batches == []


# ── _combine_extractions ─────────────────────────────────────────────────


class TestCombineExtractions:
    def test_single_batch_returns_as_is(self) -> None:
        compiler = _make_compiler()
        ext = Extraction(source="doc.md", summary="Single.")
        result = compiler._combine_extractions("doc.md", [ext])
        assert result is ext

    def test_empty_parts_returns_empty(self) -> None:
        compiler = _make_compiler()
        result = compiler._combine_extractions("doc.md", [])
        assert result.source == "doc.md"
        assert result.summary == ""

    def test_incremental_uses_naive_merge(self) -> None:
        compiler = _make_compiler(ExtractionStrategy.INCREMENTAL)
        parts = [
            Extraction(source="doc.md", summary="Part 1."),
            Extraction(source="doc.md", summary="Part 2."),
        ]
        result = compiler._combine_extractions("doc.md", parts)
        # Naive merge concatenates summaries
        assert "Part 1." in result.summary
        assert "Part 2." in result.summary

    def test_reduce_calls_llm(self) -> None:
        compiler = _make_compiler(ExtractionStrategy.REDUCE)
        parts = [
            Extraction(source="doc.md", summary="Part 1."),
            Extraction(source="doc.md", summary="Part 2."),
        ]
        # Mock _reduce_extractions to avoid LLM call
        with patch.object(compiler, "_reduce_extractions") as mock_reduce:
            expected = Extraction(source="doc.md", summary="Merged.")
            mock_reduce.return_value = expected
            result = compiler._combine_extractions("doc.md", parts)
            mock_reduce.assert_called_once_with("doc.md", parts)
            assert result is expected


# ── _reduce_extractions ──────────────────────────────────────────────────


class TestReduceExtractions:
    def test_reduce_returns_merged_extraction(self) -> None:
        compiler = _make_compiler(ExtractionStrategy.REDUCE)
        parts = [
            Extraction(source="doc.md", summary="First half."),
            Extraction(source="doc.md", summary="Second half."),
        ]
        # Mock the agent to avoid LLM call
        mock_output = ExtractionOutput(
            summary="Full document summary.",
            entities=[Entity(name="kompend", type="System")],
            concepts=[Concept(name="chunking", definition="splitting text")],
            tags=["ai", "docs"],
        )
        with patch("kompend.compilation.flows.extraction.units.ExtractionReduceAgent") as mock_agent_cls:
            mock_agent = MagicMock()
            mock_agent.run.return_value = mock_output
            mock_agent_cls.return_value = mock_agent

            result = compiler._reduce_extractions("doc.md", parts)

            assert result.source == "doc.md"
            assert result.summary == "Full document summary."
            assert len(result.entities) == 1
            assert result.entities[0].name == "kompend"
            assert len(result.concepts) == 1
            assert result.tags == ["ai", "docs"]

    def test_reduce_falls_back_on_error(self) -> None:
        compiler = _make_compiler(ExtractionStrategy.REDUCE)
        parts = [
            Extraction(source="doc.md", summary="A."),
            Extraction(source="doc.md", summary="B."),
        ]

        with patch("kompend.compilation.flows.extraction.units.ExtractionReduceAgent") as mock_agent_cls:
            mock_agent = MagicMock()
            mock_agent.run.side_effect = LLMOutputError("boom")
            mock_agent_cls.return_value = mock_agent

            result = compiler._reduce_extractions("doc.md", parts)
            # Falls back to naive merge
            assert "A." in result.summary
            assert "B." in result.summary


# ── History compaction helpers (extract_incremental regression guard) ────


class TestHistoryCompaction:
    """Regression tests for the message-history compaction added to fix
    the empty-response bug in long-document incremental extraction.

    These tests exercise the helpers directly — no LLM call, no agent.
    """

    def test_estimate_history_tokens_sums_part_contents(self) -> None:

        history = [
            ModelRequest(parts=[UserPromptPart(content="hello world!")]),  # 12 chars → 3 tokens
            ModelResponse(parts=[TextPart(content="reply here")]),  # 10 chars → 2 tokens
        ]
        # 22 chars counted at the density floor (2.5): 8 tokens, never 5.
        # A request must not be sized by a ratio the guard would not accept.
        assert estimate_history_tokens(history, chars_per_token=4.0) == 8

    def test_compact_drops_oldest_pair_until_under_budget(self) -> None:

        # Two pairs of (request, response). Budget set so the oldest pair
        # must be dropped but the most-recent pair survives.
        history = [
            ModelRequest(parts=[UserPromptPart(content="x" * 400)]),  # 100 tokens
            ModelResponse(parts=[TextPart(content="y" * 400)]),  # 100 tokens
            ModelRequest(parts=[UserPromptPart(content="a" * 40)]),  # 10 tokens
            ModelResponse(parts=[TextPart(content="b" * 40)]),  # 10 tokens
        ]
        # Total = 220 tokens. Budget = 50 → must drop the first pair.
        _compact_history_inplace(history, max_tokens=50, chars_per_token=4.0)
        assert len(history) == 2
        # The most-recent pair is retained.
        first_content = getattr(history[0].parts[0], "content", "")
        assert isinstance(first_content, str)
        assert first_content.startswith("a")

    def test_compact_keeps_at_least_last_pair_when_still_over_budget(self) -> None:

        # One pair that alone exceeds the budget. Compaction must not
        # delete everything — the agent needs at least one pair to continue.
        history = [
            ModelRequest(parts=[UserPromptPart(content="x" * 1000)]),
            ModelResponse(parts=[TextPart(content="y" * 1000)]),
        ]
        _compact_history_inplace(history, max_tokens=10, chars_per_token=4.0)
        assert len(history) == 2  # nothing dropped

    def test_compact_empty_history_is_noop(self) -> None:

        history: list[ModelMessage] = []
        _compact_history_inplace(history, max_tokens=10, chars_per_token=4.0)
        assert history == []

    def test_synthetic_history_response_summarises_extraction(self) -> None:

        ext = Extraction(
            source="doc.md",
            summary="Doc is about X.",
            entities=[Entity(name="Entity1"), Entity(name="Entity2")],
            concepts=[Concept(name="ConceptA"), Concept(name="ConceptB")],
            tags=["x"],
        )
        msg = _synthetic_history_response(ext)
        assert isinstance(msg, ModelResponse)
        text = getattr(msg.parts[0], "content", "")
        assert isinstance(text, str)
        assert "Doc is about X." in text
        assert "ConceptA" in text
        assert "Entity1" in text


class TestExtractIncrementalHistoryCompaction:
    """End-to-end check: extract_incremental invokes the compaction helper
    between batches and on cache hits. Mocks the agent so no real LLM call.
    """

    def test_cache_hit_appends_synthetic_response(self) -> None:
        """When a batch is served from cache, history gains a synthetic summary."""
        compiler = _make_compiler()
        compiler._config.no_cache = False

        cached_ext = Extraction(
            source="doc.md",
            summary="Cached summary.",
            entities=[],
            concepts=[Concept(name="CachedConcept")],
            tags=[],
        )
        # Patch the cache store to always hit on the first batch.
        compiler._cache_store.get = MagicMock(return_value=cached_ext.to_dict())

        # Patch _synthetic_history_response so we can assert it was called.
        with patch.object(units_module, "_synthetic_history_response") as synth_mock, patch.object(units_module, "_compact_history_inplace") as compact_mock:
            results, stopped = units_module.extract_incremental(
                compiler,
                source="doc.md",
                batches_list=["batch 1 text"],
                extraction_system="sys",
            )

        assert stopped is False
        assert len(results) == 1
        # Cache serves a JSON round-trip (dict -> from_dict), so compare by value.
        assert results[0] == cached_ext
        synth_mock.assert_called_once_with(results[0])
        compact_mock.assert_called_once()

    def test_a_cache_miss_threads_the_digest_not_the_raw_prompt(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The 45k source text of batch 1 must not ride into batch 2.

        The stub deliberately returns a huge raw new_messages pair, as the
        real agent does. Old code threaded it verbatim; the digest path keeps
        only the extraction summary.
        """
        compiler = _make_compiler()
        compiler._config.no_cache = True
        seen: list[list[ModelMessage] | None] = []
        raw_prompt = "UNIQUE_BATCH_ONE_PAYLOAD" + "r" * 20_000

        class _StubAgent:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def run_with_messages(
                self,
                deps: object,
                message_history: list[ModelMessage] | None = None,
            ) -> tuple[ExtractionOutput, list[ModelMessage]]:
                seen.append(message_history)
                text = str(getattr(deps, "text", ""))
                output = ExtractionOutput(summary=f"summary of {text[:12]}", entities=[], concepts=[], tags=[])
                # The raw turn is what caused the run-away thread.
                raw = [
                    ModelRequest(parts=[UserPromptPart(content=text)]),
                    ModelResponse(parts=[TextPart(content="raw answer" + "a" * 20_000)]),
                ]
                return output, raw

        monkeypatch.setattr(units_module, "ExtractionAgent", _StubAgent)
        results, stopped = units_module.extract_incremental(
            compiler,
            source="doc.md",
            batches_list=[raw_prompt, "batch two unique text"],
            extraction_system="sys",
        )

        assert stopped is False
        # Batch 1 is larger than the payload budget, so it is windowed before
        # it is sent; every window is extracted and nothing rides along raw.
        assert len(results) == len(seen) >= 2
        assert all(result is not None for result in results)
        assert seen[0] is None
        assert seen[1] is not None
        threaded = "\n".join(str(getattr(part, "content", "")) for msg in seen[1] for part in msg.parts)
        assert raw_prompt not in threaded
        assert "summary of UNIQUE_BAT" in threaded
        assert all(isinstance(msg, ModelResponse) for msg in seen[1])

    def test_cache_hit_and_cache_miss_build_the_same_thread(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A cached batch leaves the same thread shape as an answered one."""
        cached = Extraction(source="doc.md", summary="a shared summary", entities=[], concepts=[], tags=[])
        seen_hit: list[list[str]] = []
        seen_miss: list[list[str]] = []

        def _shape(messages: list[ModelMessage]) -> list[str]:
            return [type(msg).__name__ + ":" + str(getattr(part, "content", "")) for msg in messages for part in msg.parts]

        def _capture(target: list[list[str]]) -> Callable[..., None]:
            def record(history: list[ModelMessage], *_args: object, **_kwargs: object) -> None:
                target.append(_shape(history))

            return record

        hit = _make_compiler()
        hit._config.no_cache = False
        hit._cache_store.get_dict = MagicMock(return_value=cached.to_dict())
        with patch.object(units_module, "_compact_history_inplace", side_effect=_capture(seen_hit)):
            units_module.extract_incremental(hit, "doc.md", ["one", "two"], "sys")

        miss = _make_compiler()
        miss._config.no_cache = False
        miss._cache_store.get_dict = MagicMock(return_value=None)

        class _StubAgent:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def run_with_messages(
                self,
                deps: object,
                message_history: list[ModelMessage] | None = None,
            ) -> tuple[ExtractionOutput, list[ModelMessage]]:
                return ExtractionOutput(summary="a shared summary", entities=[], concepts=[], tags=[]), []

        monkeypatch.setattr(units_module, "ExtractionAgent", _StubAgent)
        with patch.object(units_module, "_compact_history_inplace", side_effect=_capture(seen_miss)):
            units_module.extract_incremental(miss, "doc.md", ["one", "two"], "sys")

        assert len(seen_hit) == len(seen_miss) == 2
        assert seen_hit[1] == seen_miss[1]

    def test_ten_batches_keep_the_digest_under_budget(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """No compaction on batches 2..10: the digest never grows to a prompt."""
        compiler = _make_compiler()
        compiler._config.no_cache = True
        sizes: list[tuple[int, int]] = []
        real_compact = units_module._compact_history_inplace

        def _watching_compact(history: list[ModelMessage], max_tokens: int, *, chars_per_token: float) -> None:
            before = len(history)
            real_compact(history, max_tokens, chars_per_token=chars_per_token)
            sizes.append((before, len(history)))

        class _StubAgent:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def run_with_messages(
                self,
                deps: object,
                message_history: list[ModelMessage] | None = None,
            ) -> tuple[ExtractionOutput, list[ModelMessage]]:
                return ExtractionOutput(summary="brief summary", entities=[], concepts=[], tags=[]), [
                    ModelRequest(parts=[UserPromptPart(content=str(getattr(deps, "text", "")))]),
                    ModelResponse(parts=[TextPart(content="raw answer")]),
                ]

        monkeypatch.setattr(units_module, "ExtractionAgent", _StubAgent)
        monkeypatch.setattr(units_module, "_compact_history_inplace", _watching_compact)
        results, stopped = units_module.extract_incremental(
            compiler,
            "doc.md",
            [f"batch {index} unique text" for index in range(10)],
            "sys",
        )

        assert stopped is False
        assert len(results) == 10
        assert len(sizes) == 10
        assert all(before == after for before, after in sizes)

    def test_an_over_large_digest_is_dropped_whole_not_cropped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """One echoed 30k summary must not leave the next question no room."""
        compiler = _make_compiler()
        compiler._config.no_cache = True
        huge = "ECHO" + "e" * 30_000
        seen: list[list[ModelMessage] | None] = []

        class _StubAgent:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def run_with_messages(
                self,
                deps: object,
                message_history: list[ModelMessage] | None = None,
            ) -> tuple[ExtractionOutput, list[ModelMessage]]:
                seen.append(message_history)
                return ExtractionOutput(summary=huge, entities=[], concepts=[], tags=[]), []

        monkeypatch.setattr(units_module, "ExtractionAgent", _StubAgent)
        results, stopped = units_module.extract_incremental(compiler, "doc.md", ["one", "two"], "sys")

        assert stopped is False
        assert len(results) == 2
        assert seen == [None, None]  # no thread starved the second question
        assert results[1] is not None
        assert results[1].summary == huge

    def test_the_payload_budget_is_stable_regardless_of_digest_thread(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The digest thread lives in planner slack; it never repacks batches."""
        compiler = _make_compiler()
        compiler._config.no_cache = True

        class _StubAgent:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def run_with_messages(
                self,
                deps: object,
                message_history: list[ModelMessage] | None = None,
            ) -> tuple[ExtractionOutput, list[ModelMessage]]:
                return ExtractionOutput(summary="x" * 2_000, entities=[], concepts=[], tags=[]), []

        monkeypatch.setattr(units_module, "ExtractionAgent", _StubAgent)
        units_module.extract_incremental(compiler, "doc.md", ["one", "two"], "sys")
        full = units_module._extract_char_budget(compiler)
        assert units_module._extract_payload_budget(compiler) == full

    def test_progress_is_reported_for_every_batch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A long document must move the bar inside, not jump at the end."""
        compiler = _make_compiler()
        reports: list[tuple[int, int, str]] = []

        class _StubAgent:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def run_with_messages(self, deps: object, message_history: object = None) -> tuple[ExtractionOutput, list[object]]:
                text = str(getattr(deps, "text", ""))
                return ExtractionOutput(summary=text, entities=[], concepts=[], tags=[]), []

        # The agent is the seam extract_incremental uses; patching
        # extract_one would not intercept it and the test would reach a
        # real model.
        monkeypatch.setattr(units_module, "ExtractionAgent", _StubAgent)

        results, stopped = units_module.extract_incremental(
            compiler,
            source="doc.md",
            batches_list=["batch 1", "batch 2", "batch 3"],
            extraction_system="sys",
            progress=lambda done, total, activity: reports.append((done, total, activity)),
        )

        assert stopped is False
        assert len(results) == 3
        assert [(done, total) for done, total, _ in reports] == [(1, 3), (2, 3), (3, 3)]

    def test_a_breaker_refusal_ends_the_source(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A refusal is run-wide; the remaining batches must not be asked."""
        compiler = _make_compiler()
        compiler._config.no_cache = True
        calls: list[str] = []

        class _RefusingAgent:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def run_with_messages(
                self,
                deps: object,
                message_history: list[ModelMessage] | None = None,
            ) -> tuple[ExtractionOutput, list[ModelMessage]]:
                calls.append(str(getattr(deps, "text", "")))
                raise ModelQuotaExceededError("model", "Model 'm' is circuit-broken")

        monkeypatch.setattr(units_module, "ExtractionAgent", _RefusingAgent)

        with pytest.raises(ModelQuotaExceededError):
            units_module.extract_incremental(
                compiler,
                source="doc.md",
                batches_list=["batch 1", "batch 2", "batch 3"],
                extraction_system="sys",
            )

        assert len(calls) == 1


class TestExtractionProgressDetail:
    """The extraction line names the document and how far inside it we are."""

    def test_names_the_document_and_the_unit_count(self) -> None:
        detail = ext_module.extraction_detail(3, 100, "PolqaOemLibManualV3.18.pdf", 12, 234, "sections")
        assert detail == "extracting [3/100] PolqaOemLibManualV3.18.pdf (12/234 sections)"

    def test_names_the_running_call(self) -> None:
        detail = ext_module.extraction_detail(3, 100, "doc.pdf", 12, 234, "sections", "consolidating context")
        assert detail == "extracting [3/100] doc.pdf (12/234 sections), consolidating context"

    def test_names_the_run_wide_counter_in_the_same_unit(self) -> None:
        """The document counter alone says nothing about the run."""
        detail = ext_module.extraction_detail(
            3,
            100,
            "doc.pdf",
            12,
            234,
            "sections",
            units_before=2438,
            units_total_all=9800,
        )
        assert detail == "extracting [3/100] doc.pdf (12/234 · 2450/9800 sections)"

    def test_the_bar_pays_the_document_share_out_in_units(self) -> None:
        """The bar counts characters: a document's share is paid out as its
        units complete, so the bar moves inside a long document.
        """
        compiler = _make_compiler()
        reports: list[tuple[int, int, str]] = []
        compiler.on_progress = lambda current, total, description: reports.append((current, total, description))

        progress = ext_module._source_progress(
            compiler,
            source_idx=1,
            num_sources=2,
            source_name="doc.pdf",
            chars_before=100,
            source_chars=200,
            total_chars_all=600,
            weights=[100, 100],
            unit="sections",
            units_before=2,
            units_total_all=[6],
        )

        progress(1, 2, "")
        # Half of the document's share is paid out.
        assert reports[-1][0] == 200
        assert reports[-1][2].startswith("extracting [1/2] doc.pdf (1/2 · 3/6 sections)")
        progress(2, 2, "")
        # The document's whole share is paid out.
        assert reports[-1][0] == 300
        assert reports[-1][2].startswith("extracting [1/2] doc.pdf (2/2 · 4/6 sections)")

    def test_a_source_without_units_is_paid_out_at_once(self) -> None:
        compiler = _make_compiler()
        reports: list[tuple[int, int, str]] = []
        compiler.on_progress = lambda current, total, description: reports.append((current, total, description))

        progress = ext_module._source_progress(
            compiler,
            source_idx=1,
            num_sources=1,
            source_name="empty.pdf",
            chars_before=0,
            source_chars=100,
            total_chars_all=100,
            weights=[],
            unit="sections",
            units_before=0,
            units_total_all=[1],
        )

        progress(0, 0, "")
        assert reports[-1][0] == 100
        assert reports[-1][2].startswith("extracting [1/1] empty.pdf (0/0 · 0/1 sections)")

    def test_the_bar_and_the_run_counter_follow_a_re_plan(self) -> None:
        """A re-plan changes how many units the source works in.

        The per-unit weights describe the old units, so the document's share
        is paid evenly across the new ones; the corpus-wide counter absorbs
        the difference instead of reporting a total the bar cannot reach.
        """
        compiler = _make_compiler()
        reports: list[tuple[int, int, str]] = []
        compiler.on_progress = lambda current, total, description: reports.append((current, total, description))

        progress = ext_module._source_progress(
            compiler,
            source_idx=1,
            num_sources=2,
            source_name="doc.pdf",
            chars_before=0,
            source_chars=600,
            total_chars_all=1200,
            weights=[300, 300],
            unit="batches",
            units_before=0,
            units_total_all=[4],
        )

        progress(1, 2, "")
        progress(2, 6, "")  # the source was re-planned into 6 units

        assert reports[-1][0] == 200  # 2 of 6 units, evenly paid
        assert reports[-1][2].startswith("extracting [1/2] doc.pdf (2/6 · 2/8 batches)")
        progress(6, 6, "")
        assert reports[-1][0] == 600
        assert reports[-1][2].startswith("extracting [1/2] doc.pdf (6/6 · 6/8 batches)")


class TestGenerationProgressDetail:
    """The generation line carries counters, not labels.

    A counter without its denominator ("segment 2") and a second unit
    next to the main one ("4/12 concepts covered") are noise — the
    numbers must carry the meaning on their own.
    """

    def test_the_line_carries_two_counters(self) -> None:
        detail = gen_module.generation_detail(57, 338, 4, 12)
        assert detail == "generating [57/338] (4/12)"

    def test_the_line_carries_no_labels(self) -> None:
        detail = gen_module.generation_detail(57, 338, 4, 12)
        assert "segment" not in detail
        assert "concept" not in detail

    def test_a_segment_is_not_announced(self) -> None:
        """No number may sit outside the two counters.

        A bare "segment 2" has no denominator, so it can only confuse.
        """
        detail = gen_module.generation_detail(57, 338, 4, 12)
        residue = detail.replace("[57/338]", "").replace("(4/12)", "")
        assert not any(character.isdigit() for character in residue)

    def test_the_throughput_suffix_stays_last(self) -> None:
        detail = gen_module.generation_detail(57, 338, 4, 12, rate=" · 12.3 tok/s")
        assert detail == "generating [57/338] (4/12) · 12.3 tok/s"

    def test_a_note_names_a_state_not_a_count(self) -> None:
        detail = gen_module.generation_detail(57, 338, note="(recovered)")
        assert detail == "generating [57/338] (recovered)"

    def test_without_a_segment_there_is_one_counter(self) -> None:
        detail = gen_module.generation_detail(57, 338)
        assert detail == "generating [57/338]"


# ── extraction batch sizing ────────────────────────────────────────────


class TestContextSafetyTokens:
    """Shared safety margin used by extraction batching and generation segments."""

    def test_fraction_of_window(self) -> None:
        assert context_safety_tokens(65536) == round(0.08 * 65536)

    def test_floor_wins_on_narrow_windows(self) -> None:
        # 8% of 2048 is 164 — the floor keeps the margin meaningful.
        assert context_safety_tokens(2048) == 512


class TestExtractCharBudget:
    """The batch budget must leave headroom for the safety margin.

    Regression: an exact-fit batch on a formula-dense standard overflowed a
    65536-token local model (65762 tokens), because the chars-per-token
    heuristic undercounts token-dense text. The budget is additionally
    capped at a fraction of usable, so a nominally exact-fit batch keeps
    room for tokenizer and framing drift (63961/64000 tokens, zero room
    left, refused at the window edge).
    """

    def test_reserves_safety_margin(self) -> None:
        compiler = _make_big_window_compiler()
        cpt = compiler._config.llm.default_chars_per_token
        cw = compiler._context_window.max_input

        budget = units_module._extract_char_budget(compiler)
        content_tokens = chars_to_tokens(budget, chars_per_token=cpt)
        safety = context_safety_tokens(cw)

        # Everything that lands in the request, plus the margin, must fit.
        assert content_tokens + compiler._extract_system_tokens + compiler._context_window.answer_reserve + safety <= cw

    def test_budget_is_smaller_than_without_margin(self) -> None:
        compiler = _make_big_window_compiler()
        cpt = compiler._config.llm.default_chars_per_token
        cw = compiler._context_window.max_input

        with_margin = units_module._extract_char_budget(compiler)
        without = tokens_to_chars(
            cw - compiler._extract_system_tokens - compiler._context_window.answer_reserve,
            chars_per_token=cpt,
        )

        assert with_margin < without
        # The gap is the safety margin plus the utilization headroom: content
        # is capped at a fraction of usable, so a nominally exact-fit batch
        # arrives with room for tokenizer and framing drift (±2 for int
        # truncation).
        utilization = compiler._config.llm.request_utilization
        usable = cw - compiler._extract_system_tokens - compiler._context_window.answer_reserve - context_safety_tokens(cw)
        expected = tokens_to_chars(int(usable * utilization), chars_per_token=cpt)
        assert abs(with_margin - expected) <= 2


# ── extract cache key ───────────────────────────────────────────────────


class TestExtractCacheDeps:
    """The ``extract`` cache key must identify the model.

    Extraction output is model-specific, so an entry written by a previous
    model must never be replayed after switching models (regression: the
    key held only the source text and chunk sizes).
    """

    def test_key_records_model_and_text(self) -> None:
        deps = units_module._extract_cache_deps(_make_compiler(), "hello")
        assert deps[CacheDeps.MODEL] == "ollama/test"
        assert deps[CacheDeps.SOURCE_TEXT] == hashlib.sha256(b"hello").hexdigest()
        assert deps[CacheDeps.CHUNK_SIZE_MIN] == "2048"
        assert deps[CacheDeps.CHUNK_SIZE_MAX] == "131072"

    def test_switching_model_changes_the_key(self) -> None:
        text = "same text"
        first = _make_compiler()
        second = _make_compiler()
        second._model = "ollama/other"

        deps_a = units_module._extract_cache_deps(first, text)
        deps_b = units_module._extract_cache_deps(second, text)

        assert deps_a[CacheDeps.SOURCE_TEXT] == deps_b[CacheDeps.SOURCE_TEXT]
        assert make_cache_key(deps_a) != make_cache_key(deps_b)

    def test_the_concept_granularity_is_part_of_the_key(self) -> None:
        """Switching aspect <-> topic must re-extract, never replay the other shape.

        A cached extraction from the aspect era carries no aspects, so a topic
        run that replayed it would silently produce aspect-level pages.
        """
        text = "same text"
        aspect = _make_compiler()
        topic = _make_compiler()
        topic._config.llm.extraction_granularity = "topic"

        deps_aspect = units_module._extract_cache_deps(aspect, text)
        deps_topic = units_module._extract_cache_deps(topic, text)

        assert deps_aspect[CacheDeps.CONCEPT_GRANULARITY] == "aspect"
        assert deps_topic[CacheDeps.CONCEPT_GRANULARITY] == "topic"
        assert make_cache_key(deps_aspect) != make_cache_key(deps_topic)

    def test_extract_one_looks_up_with_model_dep(self) -> None:
        """A cache read that omits the model cannot invalidate on model change."""
        compiler = _make_compiler()
        compiler._cache_store = MagicMock()
        compiler._cache_store.get_dict.return_value = {
            "source": "s",
            "summary": "",
            "entities": [],
            "concepts": [],
            "tags": [],
        }

        units_module.extract_one(compiler, "s", "text", "system")

        deps = compiler._cache_store.get_dict.call_args.args[1]
        assert deps[CacheDeps.MODEL] == "ollama/test"

    def test_ignoring_model_drops_it_from_the_key(self) -> None:
        """knox-wflz: ``compile.cache_ignore_model`` keeps extractions across a model switch."""
        compiler = _make_compiler()
        compiler._config.cache_ignore_model = True

        deps = units_module._extract_cache_deps(compiler, "hello")

        assert CacheDeps.MODEL not in deps
        assert deps[CacheDeps.SOURCE_TEXT] == hashlib.sha256(b"hello").hexdigest()


class TestGenCacheDeps:
    """The ``generate`` cache key must identify the model — unless the vault
    opted out via ``compile.cache_ignore_model`` (mixed-model continuation,
    knox-wflz).
    """

    def test_key_records_model(self) -> None:
        deps = gen_module.gen_cache_deps(_make_compiler(), ExtractionSet())
        assert deps[CacheDeps.MODEL] == "ollama/test"

    def test_ignoring_model_drops_it_from_the_key(self) -> None:
        compiler = _make_compiler()
        compiler._config.cache_ignore_model = True

        deps = gen_module.gen_cache_deps(compiler, ExtractionSet())

        assert CacheDeps.MODEL not in deps
        assert deps[CacheDeps.PINNED_FACTS] == hashlib.sha256(b"").hexdigest()

    def test_switching_model_changes_the_key(self) -> None:
        first = _make_compiler()
        second = _make_compiler()
        second._model = "ollama/other"

        deps_a = gen_module.gen_cache_deps(first, ExtractionSet())
        deps_b = gen_module.gen_cache_deps(second, ExtractionSet())

        assert make_cache_key(deps_a) != make_cache_key(deps_b)


class TestReplanAfterOverflow:
    """A provider overflow must re-plan, not drop or duplicate content.

    The provider names the limit it enforces; kompend lowers its window to
    that limit and re-plans only the texts it has not extracted yet.
    Completed batches are kept, the failing batch is split, and no text is
    sent twice. A limit the window cannot move to (none named, or already the
    planned one) halves the payload instead - repeating the same request is
    the one outcome that cannot help - and only the chunk floor raises.
    """

    def test_the_window_is_lowered_to_the_providers_limit(self) -> None:
        compiler = _make_big_window_compiler()
        exc = LLMContextOverflowError("too big", stated_limit=32768)

        texts = units_module._replan_after_overflow(compiler, "s.md", ["a" * 100], exc)

        assert compiler._context_window.max_input == 32768
        assert texts == ["a" * 100]  # the content is re-planned, not dropped

    def test_an_oversized_text_is_split_into_windows_that_fit(self) -> None:
        """A text bigger than the new budget becomes several windows."""
        compiler = _make_big_window_compiler()
        text = "x" * 40_000
        exc = LLMContextOverflowError("too big", stated_limit=8192)

        windows = units_module._replan_after_overflow(compiler, "s.md", [text], exc)

        assert len(windows) > 1
        # Every character survives, and each window fits the lowered budget.
        assert "".join(windows) == text
        budget = units_module._extract_char_budget(compiler)
        assert all(len(window) <= budget for window in windows)

    def test_an_overflow_without_a_limit_halves_the_batch(self) -> None:
        """Without a number the window cannot move - the payload must."""
        compiler = _make_big_window_compiler()
        before = units_module._extract_char_budget(compiler)
        exc = LLMContextOverflowError("too big", stated_limit=None)

        texts = units_module._replan_after_overflow(compiler, "s.md", ["a" * 100], exc)

        assert texts == ["a" * 100]
        assert units_module._extract_char_budget(compiler) < before

    def test_a_repeated_overflow_at_the_same_limit_halves_the_batch(self) -> None:
        """Re-planning against an unchanged budget would repeat the request."""
        compiler = _make_big_window_compiler()
        exc = LLMContextOverflowError("too big", stated_limit=32768)
        compiler._clamp_window(32768, reason="provider enforces 32768 tokens")
        before = units_module._extract_char_budget(compiler)

        texts = units_module._replan_after_overflow(compiler, "s.md", ["a"], exc)

        assert texts == ["a"]
        assert units_module._extract_char_budget(compiler) < before

    def test_the_re_plan_uses_the_smaller_budget(self) -> None:
        compiler = _make_big_window_compiler()
        big = units_module._extract_char_budget(compiler)
        exc = LLMContextOverflowError("too big", stated_limit=16384)

        units_module._replan_after_overflow(compiler, "s.md", ["a" * big], exc)

        assert units_module._extract_char_budget(compiler) < big

    def test_a_midway_overflow_keeps_completed_batches(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A batch that already succeeded is not sent again after a re-plan."""
        compiler = _make_big_window_compiler()
        compiler._context_window = ContextWindow(max_input=16384, max_output=8192, source=ContextSource.OLLAMA)
        texts = [f"text-{i}" + "x" * 30_000 for i in range(4)]
        attempts = {"n": 0}
        extracted: list[str] = []

        def fake_extract_one(_compiler: TwoPhaseRuntime, source: str, combined: str, _system: str) -> Extraction:
            attempts["n"] += 1
            if attempts["n"] == 2:
                raise LLMContextOverflowError("too big", stated_limit=8192)
            extracted.append(combined)
            return Extraction(source=source, summary=combined)

        monkeypatch.setattr(ext_module, "extract_one", fake_extract_one)
        batches = units_module.batch_texts(texts, units_module._extract_char_budget(compiler))

        results = ext_module._extract_batches(compiler, "s.md", batches, "sys", lambda *a: None, texts=texts)

        assert len(results) == len(extracted)
        # Every text was extracted exactly once, even though the source was
        # re-planned mid-run.
        for i in range(4):
            assert sum(result.summary.count(f"text-{i}") for result in results if result is not None) == 1
        assert compiler._context_window.max_input == 8192

    def test_an_oversized_text_is_processed_in_full(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A single text larger than the server's window is split, not lost."""
        compiler = _make_big_window_compiler()
        text = "y" * 40_000
        attempts = {"n": 0}
        extracted: list[str] = []

        def fake_extract_one(compiler_: TwoPhaseRuntime, source: str, combined: str, _system: str) -> Extraction:
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise LLMContextOverflowError("too big", stated_limit=8192)
            assert len(combined) <= units_module._extract_char_budget(compiler_)
            extracted.append(combined)
            return Extraction(source=source, summary=combined)

        monkeypatch.setattr(ext_module, "extract_one", fake_extract_one)

        results = ext_module._extract_batches(compiler, "s.md", [text], "sys", lambda *a: None, texts=[text])

        assert len(extracted) > 1  # split, not retried whole
        assert "".join(extracted) == text  # every character survives
        assert len(results) == len(extracted)

    def test_the_incremental_path_keeps_results_across_a_re_plan(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Completed batches and their history survive an incremental re-plan."""
        compiler = _make_big_window_compiler()
        compiler._context_window = ContextWindow(max_input=16384, max_output=8192, source=ContextSource.OLLAMA)
        texts = [f"text-{i}" + "x" * 30_000 for i in range(4)]
        attempts = {"n": 0}

        class _StubAgent:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def run_with_messages(self, deps: object, message_history: object = None) -> tuple[ExtractionOutput, list[object]]:
                attempts["n"] += 1
                if attempts["n"] == 2:
                    raise LLMContextOverflowError("too big", stated_limit=8192)
                text = str(getattr(deps, "text", ""))
                return ExtractionOutput(summary=text, entities=[], concepts=[], tags=[]), []

        monkeypatch.setattr(units_module, "ExtractionAgent", _StubAgent)
        batches = units_module.batch_texts(texts, units_module._extract_char_budget(compiler))

        results, stopped = units_module.extract_incremental(compiler, "doc.md", batches, "sys", texts=texts)

        assert stopped is False
        for i in range(4):
            assert sum(result.summary.count(f"text-{i}") for result in results if result is not None) == 1
        assert compiler._context_window.max_input == 8192


class TestAdaptiveBatchSize:
    """A request the model cannot answer inside the timeout is a size signal.

    A 15-hour run sent ~49 k-token batches to a 3.7B model with a
    120 s timeout: every batch timed out, the size never changed, and 18 of 35
    batches were recorded as failures before extraction aborted. The remedy is
    the same as an overflow - send less - so the cap halves and the texts are
    re-split, never dropped.
    """

    def test_a_timed_out_batch_halves_the_cap_and_retries(self, monkeypatch: pytest.MonkeyPatch) -> None:
        compiler = _make_big_window_compiler()
        compiler._timeout = 120.0
        texts: list[str] = ["a" * 40_000, "b" * 40_000]
        batches = units_module.batch_texts(texts, units_module._extract_char_budget(compiler))
        before = units_module._extract_char_budget(compiler)
        sizes: list[int] = []

        class _StubAgent:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def run_with_messages(self, deps: object, message_history: object = None) -> tuple[ExtractionOutput, list[object]]:
                text = str(getattr(deps, "text", ""))
                sizes.append(len(text))
                if len(text) > 50_000:
                    raise LLMTransientError("Request timed out.")
                return ExtractionOutput(summary=text, entities=[], concepts=[], tags=[]), []

        monkeypatch.setattr(units_module, "ExtractionAgent", _StubAgent)

        results, stopped = units_module.extract_incremental(compiler, "doc.md", batches, "sys", texts=texts)

        assert stopped is False
        assert compiler._extract_char_cap is not None
        assert compiler._extract_char_cap < before
        # The retry succeeded, so nothing may be counted against the
        # batch-failure ratio: a size correction is not a broken batch.
        assert compiler._batch_tracker.failed == 0
        # Nothing was dropped by the re-split: every character is extracted.
        assert sum(len(result.summary) for result in results if result is not None) == 80_000
        assert sizes[0] >= 80_000  # the attempt that taught the size
        assert all(size <= compiler._extract_char_cap for size in sizes[1:])

    def test_a_schema_mismatch_is_retried_once_at_the_same_size(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Run e43badac dropped batch 1 of 42 after two validation retries.

        The model could not shape 31 500 tokens once; the same batch is asked
        again unchanged before the texts are recorded as lost, because a bad
        sample is not evidence that this size is too big (run ced917d3 halved
        to the floor over such failures and still failed one batch in six).
        """
        compiler = _make_big_window_compiler()
        compiler._timeout = 3600.0
        texts: list[str] = ["a" * 40_000, "b" * 40_000]
        batches = units_module.batch_texts(texts, units_module._extract_char_budget(compiler))
        before = units_module._extract_char_budget(compiler)
        attempts: list[int] = []

        class _StubAgent:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def run_with_messages(self, deps: object, message_history: object = None) -> tuple[ExtractionOutput, list[object]]:
                text = str(getattr(deps, "text", ""))
                attempts.append(len(text))
                if len(attempts) == 1:
                    raise _schema_failure()
                return ExtractionOutput(summary=text, entities=[], concepts=[], tags=[]), []

        monkeypatch.setattr(units_module, "ExtractionAgent", _StubAgent)

        with caplog.at_level("INFO", logger="kompend.compilation.flows.extraction.units"):
            results, stopped = units_module.extract_incremental(compiler, "doc.md", batches, "sys", texts=texts)

        assert stopped is False
        # The cap did not move: one bad sample may not shrink the whole run.
        assert units_module._extract_char_budget(compiler) == before
        assert compiler._batch_tracker.failed == 0
        assert attempts[0] == attempts[1]
        expected = len("\n\n".join(texts))
        assert sum(len(result.summary) for result in results if result is not None) == expected
        assert "retrying 'doc.md' batch 0 at the same size" in caplog.text

    def test_an_answer_limit_that_repeats_halves_instead_of_dropping(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Run 0c881fc1: a batch overran twice and its text vanished.

        One identical retry stays the rule for a bad sample - run ced917d3
        halved on the first overrun and still failed one batch in six. The
        second identical overrun is evidence about the size, so the cap halves
        and the texts are extracted at the smaller size instead of being
        recorded lost.
        """
        compiler = _make_big_window_compiler()
        texts: list[str] = ["a" * 40_000, "b" * 40_000]
        batches = units_module.batch_texts(texts, units_module._extract_char_budget(compiler))
        before = units_module._extract_char_budget(compiler)
        attempts: list[int] = []

        class _StubAgent:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def run_with_messages(self, deps: object, message_history: object = None) -> tuple[ExtractionOutput, list[object]]:
                text = str(getattr(deps, "text", ""))
                attempts.append(len(text))
                if len(text) > before // 2:
                    raise OutputBudgetExceeded("response exceeded the 22091 token(s) the context window had left")
                return ExtractionOutput(summary=text, entities=[], concepts=[], tags=[]), []

        monkeypatch.setattr(units_module, "ExtractionAgent", _StubAgent)

        with caplog.at_level("INFO", logger="kompend.compilation.flows.extraction.units"):
            results, stopped = units_module.extract_incremental(compiler, "doc.md", batches, "sys", texts=texts)

        assert stopped is False
        assert attempts[0] == attempts[1], "the first overrun is retried at the same size"
        halved = units_module._extract_char_budget(compiler)
        assert halved <= before // 2
        # Halving the cap is only a smaller request when it ends below the
        # batch that failed.
        assert halved < attempts[0]
        assert sum(len(result.summary) for result in results if result is not None) == sum(len(text) for text in texts)
        assert compiler._batch_tracker.failed == 0
        assert "overran twice at the same size - halving" in caplog.text


class TestThreadPricedPayload:
    """The digest thread lives in planner slack, never in the batch budget.

    A learned cap is a size the model could not answer - halving it already
    means "send less". The digest thread must not shrink that cap, and it must
    not shrink the window budget either: batch packing is a function of source
    and config, so the ``extract`` cache key stays stable across runs.
    """

    def test_the_thread_does_not_shrink_the_learned_cap(self) -> None:
        compiler = _make_big_window_compiler()
        compiler._extract_char_cap = 8_000

        budget = units_module._extract_payload_budget(compiler)

        assert budget == 8_000

    def test_the_window_budget_is_stable_across_thread_growth(self) -> None:
        compiler = _make_big_window_compiler()
        before = units_module._extract_payload_budget(compiler)
        history = _history_of("x" * 10_000)
        units_module._compact_history_inplace(
            history,
            units_module._digest_thread_tokens(compiler),
            chars_per_token=calibrated_density_for(compiler._config.llm, compiler._usage_tracker, compiler._model or ""),
        )
        after = units_module._extract_payload_budget(compiler)
        assert after == before


class TestStableExtractionPacking:
    """Extraction batch packing is stable within a source.

    The ``extract`` cache is keyed by the batch text, so a budget that moves
    between the batches of one source repacks it mid-run. The digest thread
    lives in the request planner's slack and never touches the payload
    budget; the measured density is held for the whole source, and per-text
    coverage carries results across packings between runs.
    """

    def test_payload_budget_ignores_digest_thread_growth(self) -> None:
        compiler = _make_big_window_compiler()
        before = units_module._extract_payload_budget(compiler)
        for size in (1_000, 10_000, 100_000, 1_000_000):
            history = _make_history(size)
            units_module._compact_history_inplace(
                history,
                units_module._digest_thread_tokens(compiler),
                chars_per_token=calibrated_density_for(compiler._config.llm, compiler._usage_tracker, compiler._model or ""),
            )
            assert units_module._extract_payload_budget(compiler) == before

    def test_batch_packing_is_independent_of_digest_thread(self, monkeypatch: pytest.MonkeyPatch) -> None:
        compiler = _make_compiler()
        compiler._config.no_cache = True
        seen_batches: list[list[str]] = []

        class _StubAgent:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def run_with_messages(
                self,
                deps: object,
                message_history: list[ModelMessage] | None = None,
            ) -> tuple[ExtractionOutput, list[ModelMessage]]:
                seen_batches.append([str(getattr(deps, "text", ""))])
                return ExtractionOutput(summary="s" * 3_000, entities=[], concepts=[], tags=[]), []

        monkeypatch.setattr(units_module, "ExtractionAgent", _StubAgent)
        texts = [f"block-{i} " + ("x" * 200) for i in range(12)]
        units_module.extract_incremental(compiler, "doc.md", ["\n".join(texts)], "sys", texts=texts)
        assert seen_batches
        compiler2 = _make_compiler()
        compiler2._config.no_cache = True
        seen2: list[list[str]] = []

        class _StubAgent2:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def run_with_messages(
                self,
                deps: object,
                message_history: list[ModelMessage] | None = None,
            ) -> tuple[ExtractionOutput, list[ModelMessage]]:
                seen2.append([str(getattr(deps, "text", ""))])
                return ExtractionOutput(summary="s" * 3_000, entities=[], concepts=[], tags=[]), []

        monkeypatch.setattr(units_module, "ExtractionAgent", _StubAgent2)
        units_module.extract_incremental(compiler2, "doc.md", ["\n".join(texts)], "sys", texts=texts)
        assert seen2 == seen_batches

    def test_covered_texts_survive_repacking(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """A text extracted in one packing is reused when the next run repacks.

        Batch boundaries move with calibration and learned caps, so the batch
        cache key misses on a repack. The per-text coverage ledger
        (`_EXTRACT_TEXT_LAYER`) points every extracted text at the `extract` row
        that holds its result, so a later run loads the result instead of
        re-sending the text.
        """
        cache = CacheStore(tmp_path / "cache")
        compiler = _make_compiler()
        compiler._cache_store = cache
        compiler._config.no_cache = False
        calls: list[str] = []

        class _StubAgent:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def run_with_messages(
                self,
                deps: object,
                message_history: list[ModelMessage] | None = None,
            ) -> tuple[ExtractionOutput, list[ModelMessage]]:
                calls.append(str(getattr(deps, "text", "")))
                return ExtractionOutput(summary="s" * 3_000, entities=[], concepts=[], tags=[]), []

        monkeypatch.setattr(units_module, "ExtractionAgent", _StubAgent)
        texts = [f"block-{i} " + ("x" * 120) for i in range(6)]
        units_module.extract_incremental(compiler, "doc.md", ["\n".join(texts)], "sys", texts=texts)
        assert calls

        compiler2 = _make_compiler()
        compiler2._cache_store = cache
        compiler2._config.no_cache = False
        compiler2._extract_char_cap = max(200, (len(texts[0]) + 1) * 2)
        calls2: list[str] = []

        class _StubAgent2:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def run_with_messages(
                self,
                deps: object,
                message_history: list[ModelMessage] | None = None,
            ) -> tuple[ExtractionOutput, list[ModelMessage]]:
                calls2.append(str(getattr(deps, "text", "")))
                return ExtractionOutput(summary="s" * 3_000, entities=[], concepts=[], tags=[]), []

        monkeypatch.setattr(units_module, "ExtractionAgent", _StubAgent2)
        units_module.extract_incremental(compiler2, "doc.md", ["\n".join(texts)], "sys", texts=texts)
        assert calls2 == []


class TestExtractionFailurePolicy:
    """The batch-retry loop stops when repeating the request cannot help."""

    def test_an_empty_answer_is_requested_once_and_not_repeated(self, monkeypatch: pytest.MonkeyPatch) -> None:
        compiler = self._compiler(batch_retries=3)
        calls: list[str] = []
        self._stub_agent(monkeypatch, EmptyAnswerError("the model returned nothing"), calls)

        result = units_module.extract_one(compiler, "doc.md", "body text", "sys")

        assert result is None
        assert calls == ["doc.md"]
        assert compiler._batch_tracker.failed == 1

    def test_a_transient_failure_keeps_its_batch_retry_budget(self, monkeypatch: pytest.MonkeyPatch) -> None:
        compiler = self._compiler(batch_retries=2)
        calls: list[str] = []
        self._stub_agent(monkeypatch, LLMTransientError("connection reset"), calls)

        result = units_module.extract_one(compiler, "doc.md", "body text", "sys")

        assert result is None
        assert len(calls) == 3  # 1 attempt + batch_retry_attempts

    def test_a_schema_mismatch_keeps_its_batch_retry_budget(self, monkeypatch: pytest.MonkeyPatch) -> None:
        compiler = self._compiler(batch_retries=1)
        calls: list[str] = []
        self._stub_agent(monkeypatch, LLMOutputError("Exceeded maximum output retries (4)"), calls)

        result = units_module.extract_one(compiler, "doc.md", "body text", "sys")

        assert result is None
        assert len(calls) == 2

    def test_a_breaker_refusal_ends_the_batch_immediately(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The model is tripped for the run: a batch retry cannot succeed."""
        compiler = self._compiler(batch_retries=2)
        calls: list[str] = []
        self._stub_agent(monkeypatch, ModelQuotaExceededError("model", "Model 'm' is circuit-broken"), calls)

        with pytest.raises(ModelQuotaExceededError):
            units_module.extract_one(compiler, "doc.md", "body text", "sys")

        assert len(calls) == 1

    def test_the_skip_warning_names_the_classified_cause(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        compiler = self._compiler(batch_retries=0)
        self._stub_agent(monkeypatch, EmptyAnswerError("the model returned nothing"), [])

        with caplog.at_level("WARNING"):
            units_module.extract_one(compiler, "doc.md", "body text", "sys")

        assert "doc.md: empty_answer" in caplog.text
        assert "returned no result after" not in caplog.text

    def _compiler(self, *, batch_retries: int) -> TwoPhaseCompiler:
        config = _make_config()
        config.no_cache = True
        config.llm.batch_retry_attempts = batch_retries
        return TwoPhaseCompiler(config=config, context_window=_make_cw())

    def _stub_agent(self, monkeypatch: pytest.MonkeyPatch, exc: BaseException, calls: list[str]) -> None:
        """Replace the extraction agent with one that always raises *exc*.

        The real ``try_pydanticai_extraction`` stays in place: it is what
        classifies the failure, so patching it would test nothing.
        """

        class _FailingAgent:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def run(self, deps: object) -> object:
                calls.append(str(getattr(deps, "source_id", "")))
                raise exc

        monkeypatch.setattr(units_module, "ExtractionAgent", _FailingAgent)


class TestHalvingTargetsTheFailingBatch:
    """Halving the cap is only a smaller request if it ends below the batch.

    A cap that stays above the failing batch re-sends the identical text.
    The cap also halves what actually failed, and a genuinely smaller
    re-split is a new request that gets its own same-size retry instead of
    being halved again on its first failure.
    """

    def test_the_cap_ends_below_the_batch_that_failed(self) -> None:
        compiler = _make_big_window_compiler()
        failing = units_module._extract_char_budget(compiler) // 4

        new_cap = units_module._shrink_extract_budget(compiler, failing_chars=failing)

        assert new_cap is not None
        assert new_cap <= max(1, failing // 2)
        assert units_module._extract_char_budget(compiler) == new_cap

    def test_a_halved_batch_gets_its_own_same_size_retry(self) -> None:
        text = "b" * 1_000
        compiler = _make_big_window_compiler()
        retried: set[tuple[str, int]] = set()

        def overrun() -> list[str] | None:
            return units_module._answer_retry_plan(
                compiler,
                source="s.md",
                batch_idx=45,
                exc=OutputTokenLimitExceeded("the answer was cut at the provider limit"),
                batch_hash="h",
                retried=retried,
                texts=None,
                pending=[text],
                extracted=0,
                combined=text,
                groups=[[text]],
            )

        assert overrun() is not None  # first overrun: same size
        cap_before = units_module._extract_char_budget(compiler)
        assert overrun() is not None  # second overrun: the cap halves
        assert units_module._extract_char_budget(compiler) < cap_before
        assert overrun() is not None  # the smaller request starts its own count
        assert len(retried) == 2


class TestMeasuredDensitySizing:
    """Batch sizing follows the density the run measured, not a fixed ratio."""

    def test_a_denser_model_gets_a_smaller_batch(self) -> None:
        compiler = _make_big_window_compiler()
        floor_chars = units_module._extract_window_chars(compiler)

        self._record_density(compiler, 1.68)

        assert units_module._extract_window_chars(compiler) < floor_chars

    def test_a_measured_batch_prices_within_the_content_budget(self) -> None:
        compiler = _make_big_window_compiler()
        self._record_density(compiler, 1.68)

        cap = units_module._extract_window_chars(compiler)
        budget = RequestBudget(
            window=compiler._context_window,
            reserved={"system": compiler._extract_system_tokens},
            utilization=compiler._config.llm.request_utilization,
        )

        assert chars_to_tokens(cap, chars_per_token=1.68) <= budget.content_tokens

    def test_the_source_cap_is_seeded_from_the_measurement(self, monkeypatch: pytest.MonkeyPatch) -> None:
        compiler = _make_big_window_compiler()
        compiler._config.no_cache = True
        self._record_density(compiler, 1.68)
        expected = units_module._extract_window_chars(compiler)

        class _StubAgent:
            def __init__(self, **_kwargs: object) -> None:
                pass

            def run_with_messages(
                self,
                deps: object,
                message_history: list[ModelMessage] | None = None,
            ) -> tuple[ExtractionOutput, list[ModelMessage]]:
                return ExtractionOutput(summary="s", entities=[], concepts=[], tags=[]), []

        monkeypatch.setattr(units_module, "ExtractionAgent", _StubAgent)
        units_module.extract_incremental(compiler, "doc.md", ["text"], "sys", texts=["text"])

        assert compiler._extract_char_cap == expected

    @staticmethod
    def _record_density(compiler: TwoPhaseCompiler, chars_per_token: float) -> None:
        samples = compiler._config.llm.density_min_samples
        for _ in range(samples):
            compiler._usage_tracker.record(
                prompt_tokens=1_000,
                completion_tokens=1,
                model=compiler._model,
                elapsed_s=1.0,
                prompt_chars=int(1_000 * chars_per_token),
            )


def _schema_failure() -> BaseException:
    """The failure pydantic-ai raises once the model's JSON keeps missing."""
    try:
        ExtractionOutput.model_validate_json("not json at all")
    except ValidationError as exc:
        return exc
    raise AssertionError("the malformed payload validated")


def _history_of(text: str) -> list[ModelMessage]:
    """One threaded digest of *text* characters, the shape the thread carries."""
    return [ModelResponse(parts=[TextPart(content=text)])]


def _make_big_window_compiler() -> TwoPhaseCompiler:
    """Compiler with a realistic cloud-scale window.

    Batch sizing is only meaningful when the window comfortably exceeds the
    reserved output — the 8192-token fixture window is smaller than
    the answer reserve and collapses every budget to the 1-token floor.
    A 65536-token window mirrors the local model this was observed on.
    """
    compiler = _make_compiler()
    compiler._context_window = ContextWindow(max_input=65536, max_output=32768, source=ContextSource.OLLAMA)
    compiler._extract_system_tokens = 1000
    return compiler


def _make_compiler(strategy: ExtractionStrategy = ExtractionStrategy.INCREMENTAL) -> TwoPhaseCompiler:
    config = _make_config(strategy)
    return TwoPhaseCompiler(config=config, context_window=_make_cw())


def _make_config(strategy: ExtractionStrategy = ExtractionStrategy.INCREMENTAL) -> PipelineConfig:
    # Absolute vault root: a CWD-relative source_dir/output_dir would resolve the
    # vault store against the process CWD and write .kompend/ into the repo root.
    vault = make_tmp_vault()
    return PipelineConfig(
        source_dir=vault / "sources",
        output_dir=vault / "wiki",
        llm=LLMConfig(default_model="ollama/test", vlm_model="vlm", extraction_strategy=strategy),
        embedding=EmbeddingConfig(model="model"),
    )


def _make_cw() -> ContextWindow:
    return ContextWindow(max_input=8192, max_output=4096, source=ContextSource.FALLBACK)


def _make_history(chars_per_message: int) -> list[ModelMessage]:
    """A threaded (request, response) pair carrying ``chars_per_message`` chars each."""
    return [
        ModelRequest(parts=[UserPromptPart(content="q" * chars_per_message)]),
        ModelResponse(parts=[TextPart(content="a" * chars_per_message)]),
    ]

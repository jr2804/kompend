"""Compile accounting - the phase lines read the shared UsageTracker.

knox-zu3w: the compiler kept a private list for the call and token totals,
but nothing ever appended to it, so every phase line and the compile summary
printed zeros while the run had made thousands of calls. The numbers live in
the shared :class:`~kompend.llm.usage.UsageTracker` that every agent of the
run records into; these tests stub the two phases with known call counts and
assert the lines carry them.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from kompend.compilation.flows.extraction import units as units_module
from kompend.compilation.flows.generation import flow as gen_flow
from kompend.compilation.schema import Concept, ExtractionOutput, GenerationOutput, GenerationPage
from kompend.compilation.two_phase import Extraction, ExtractionSet, TwoPhaseCompiler
from kompend.core.config import EmbeddingConfig, LLMConfig
from kompend.core.models import Chunk, CompiledWiki, ElementType, ExtractionStats, ResolvedChunk, WikiField, WikiNode
from kompend.core.models.enums import NodeType
from kompend.core.models.metadata import meta_dict
from kompend.core.pipeline.config import PipelineConfig
from kompend.llm.context_window import ContextSource, ContextWindow
from tests.conftest import make_tmp_vault

_EXTRACT_CALLS = 2
_GENERATE_CALLS = 3
_EXTRACT_PROMPT = 150
_EXTRACT_COMPLETION = 60
_GENERATE_PROMPT = 200
_GENERATE_COMPLETION = 100


class TestReferenceExtractionGate:
    """knox-m83i.6: the reference pre-pass is opt-in; a default compile makes zero reference calls."""

    def test_default_compile_makes_no_reference_extraction_call(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[tuple[Any, ...]] = []
        monkeypatch.setattr(
            "kompend.compilation.two_phase.compiler.run_reference_extraction",
            lambda *args, **kwargs: calls.append((args, kwargs)),
        )
        vault = make_tmp_vault()
        compiler = _compiler(vault)

        _run_compile(compiler, vault)

        assert calls == [], "the default compile must not run the reference-extraction pre-pass"

    def test_enabled_gate_runs_the_pre_pass_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[tuple[Any, ...]] = []
        monkeypatch.setattr(
            "kompend.compilation.two_phase.compiler.run_reference_extraction",
            lambda *args, **kwargs: calls.append((args, kwargs)),
        )
        vault = make_tmp_vault()
        config = PipelineConfig(
            source_dir=vault / "sources",
            output_dir=vault / "wiki",
            llm=LLMConfig(default_model="ollama/test", vlm_model="vlm"),
            embedding=EmbeddingConfig(model="model"),
            reference_extraction=True,
        )
        config.no_cache = True
        compiler = TwoPhaseCompiler(config=config, context_window=_make_cw())

        _run_compile(compiler, vault)

        assert len(calls) == 1, "the enabled gate must run the pre-pass exactly once"


def test_phase_lines_carry_the_calls_the_run_made(caplog: pytest.LogCaptureFixture) -> None:
    """Every phase line reports the calls its own phase made."""
    vault = make_tmp_vault()
    compiler = _compiler(vault)

    with caplog.at_level(logging.INFO):
        _run_compile(compiler, vault)

    records = caplog.records
    extract_line = _log_line(records, "TwoPhase: extract phase done")
    assert f"{_EXTRACT_CALLS} LLM call(s)" in extract_line
    assert f"{_EXTRACT_CALLS * _EXTRACT_PROMPT} prompt + {_EXTRACT_CALLS * _EXTRACT_COMPLETION} completion tokens" in extract_line

    generate_line = _log_line(records, "TwoPhase: generate phase done")
    assert f"{_GENERATE_CALLS} LLM call(s)" in generate_line
    assert f"{_GENERATE_CALLS * _GENERATE_PROMPT} prompt + {_GENERATE_CALLS * _GENERATE_COMPLETION} completion tokens" in generate_line

    done_line = _log_line(records, "TwoPhase: compile done")
    assert f"{_EXTRACT_CALLS + _GENERATE_CALLS} LLM call(s)" in done_line
    assert (
        f"{_EXTRACT_CALLS * _EXTRACT_PROMPT + _GENERATE_CALLS * _GENERATE_PROMPT} prompt + "
        f"{_EXTRACT_CALLS * _EXTRACT_COMPLETION + _GENERATE_CALLS * _GENERATE_COMPLETION} completion tokens" in done_line
    )


def _log_line(caplog_records: list[logging.LogRecord], prefix: str) -> str:
    for record in caplog_records:
        message = record.getMessage()
        if message.startswith(prefix):
            return message
    raise AssertionError(f"no log line starting with {prefix!r}")


def test_compile_summary_agrees_with_the_usage_snapshot() -> None:
    """The summary and the usage snapshot read the same tracker - one account."""
    vault = make_tmp_vault()
    compiler = _compiler(vault)

    wiki = _run_compile(compiler, vault)

    assert wiki.metadata["llm_calls"] == _EXTRACT_CALLS + _GENERATE_CALLS
    assert wiki.metadata["llm_prompt_tokens"] == _EXTRACT_CALLS * _EXTRACT_PROMPT + _GENERATE_CALLS * _GENERATE_PROMPT
    assert wiki.metadata["llm_completion_tokens"] == _EXTRACT_CALLS * _EXTRACT_COMPLETION + _GENERATE_CALLS * _GENERATE_COMPLETION
    snapshot = meta_dict(wiki.metadata.get(str(WikiField.LLM_USAGE)))
    assert snapshot["call_count"] == wiki.metadata["llm_calls"]
    assert snapshot["prompt_tokens"] == wiki.metadata["llm_prompt_tokens"]
    assert snapshot["completion_tokens"] == wiki.metadata["llm_completion_tokens"]


def _compiler(vault: Path) -> TwoPhaseCompiler:
    config = PipelineConfig(
        source_dir=vault / "sources",
        output_dir=vault / "wiki",
        llm=LLMConfig(default_model="ollama/test", vlm_model="vlm"),
        embedding=EmbeddingConfig(model="model"),
    )
    config.no_cache = True
    return TwoPhaseCompiler(config=config, context_window=_make_cw())


def _run_compile(compiler: TwoPhaseCompiler, vault: Path) -> CompiledWiki:
    with (
        patch.object(compiler, "extract", side_effect=_stub_extract(compiler)),
        patch.object(compiler, "generate", side_effect=_stub_generate(compiler)),
    ):
        return compiler.compile(_make_chunks(vault))


def _make_chunks(vault: Path) -> list[ResolvedChunk]:
    return [
        ResolvedChunk(
            chunk=Chunk(
                id="chunk_001",
                text="Some content about kompend.",
                element_types=[ElementType.TEXT],
                source_elements=[0],
                heading_context="Section 1",
                source_file=vault / "sources" / "doc.md",
            ),
        ),
    ]


def _stub_extract(compiler: TwoPhaseCompiler) -> Callable[..., ExtractionSet]:
    """Extraction that records its calls the way the agents do.

    One concept is enough: the stub exercises the accounting, not the
    empty-extraction guard (which fails the run before generation).
    """

    def _extract(chunks: list[ResolvedChunk], *, trees: object = None) -> ExtractionSet:
        for _ in range(_EXTRACT_CALLS):
            compiler._usage_tracker.record(
                prompt_tokens=_EXTRACT_PROMPT,
                completion_tokens=_EXTRACT_COMPLETION,
                model="test-model",
            )
        compiler._extraction_stats.append(ExtractionStats(source="doc.md", duration_s=1.0))
        return ExtractionSet(extractions=[Extraction(source="doc.md", concepts=[Concept(name="Kompend", definition="A documentation compiler.")])])

    return _extract


def _stub_generate(compiler: TwoPhaseCompiler) -> Callable[..., CompiledWiki]:
    """Generation that records its calls the way the agents do."""

    def _generate(
        extractions: ExtractionSet,
        chunks: list[ResolvedChunk],
        *,
        trees: object = None,
        pinned_facts: list[str] | None = None,
    ) -> CompiledWiki:
        for _ in range(_GENERATE_CALLS):
            compiler._usage_tracker.record(
                prompt_tokens=_GENERATE_PROMPT,
                completion_tokens=_GENERATE_COMPLETION,
                model="test-model",
            )
        return CompiledWiki(nodes=[WikiNode(id="concept-1", title="Concept", content="Body.", node_type=NodeType.CONCEPT)], edges=[], toc=[])

    return _generate


def test_incremental_compile_reuses_cache_and_replays_units(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unchanged/added/modified sources reuse extraction and unit transcripts."""
    sources = tmp_path / "sources"
    sources.mkdir()
    a = sources / "a.md"
    a.write_text("Listening effort and hearing aids. " * 20, encoding="utf-8")
    b = sources / "b.md"
    b.write_text("Binaural speech intelligibility in noise. " * 20, encoding="utf-8")

    config = PipelineConfig(
        source_dir=sources,
        output_dir=tmp_path / "wiki",
        llm=LLMConfig(default_model="ollama/test", vlm_model="vlm"),
        embedding=EmbeddingConfig(model="hash"),
    )
    config.no_cache = False
    cw = _make_cw()
    calls: dict[str, list[str]] = {"extract": [], "generate": []}

    class _StubExtraction:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def run(self, deps: object, **_kwargs: object) -> ExtractionOutput:
            calls["extract"].append(str(getattr(deps, "source_id", "")))
            return self._result(deps)

        def run_with_messages(self, deps: object, message_history: object = None) -> tuple[ExtractionOutput, list[object]]:
            calls["extract"].append(str(getattr(deps, "source_id", "")))
            return self._result(deps), []

        def _result(self, deps: object) -> ExtractionOutput:
            source = Path(str(getattr(deps, "source_id", "doc")).split(":")[0])
            concept_name = "Alpha Listening Effort" if source.name == "a.md" else "Beta Binaural Speech"
            return ExtractionOutput(
                summary="Summary of " + concept_name,
                concepts=[Concept(name=concept_name, definition="Definition of " + concept_name)],
            )

    def _gen_factory(**_kwargs: object) -> MagicMock:
        agent = MagicMock()

        def _run(deps: Any, **_run_kwargs: object) -> GenerationOutput:
            broker = getattr(deps, "concept_broker", None)
            batch = broker.fetch(deps.source_id, limit=100) if broker is not None else []
            calls["generate"].append(deps.source_id)
            pages = [
                GenerationPage(
                    title=c["name"],
                    content="Body text about " + c["name"] + " [sources/x.md].",
                    provenance=["sources/x.md"],
                )
                for c in batch
            ]
            return GenerationOutput(pages=pages)

        agent.run_with_messages.side_effect = _paired(_run)
        agent.request_budget_for.return_value = None
        return agent

    def _chunks(names: list[Path]) -> list[ResolvedChunk]:
        return [
            ResolvedChunk(
                chunk=Chunk(
                    id=f"chunk_{i}",
                    text=p.read_text(encoding="utf-8"),
                    element_types=[ElementType.TEXT],
                    source_elements=[0],
                    heading_context="Section 1",
                    source_file=p,
                )
            )
            for i, p in enumerate(names)
        ]

    monkeypatch.setattr(units_module, "ExtractionAgent", _StubExtraction)
    monkeypatch.setattr(gen_flow, "make_agentic_generation_agent", _gen_factory)

    first = TwoPhaseCompiler(config=config, context_window=cw).compile(_chunks([a]))
    assert first.nodes
    assert calls["extract"]
    assert calls["generate"]

    calls["extract"].clear()
    calls["generate"].clear()
    second = TwoPhaseCompiler(config=config, context_window=cw).compile(_chunks([a]))
    assert len(second.nodes) == len(first.nodes)
    assert calls["extract"] == []
    assert calls["generate"] == []

    calls["extract"].clear()
    calls["generate"].clear()
    third = TwoPhaseCompiler(config=config, context_window=cw).compile(_chunks([a, b]))
    assert len(third.nodes) == 2
    assert len(calls["extract"]) == 1
    assert len(calls["generate"]) == 1


def _paired(fn: Callable[..., Any]) -> Callable[..., tuple[Any, list[Any]]]:
    """Adapt a pass side effect to the ``(output, messages)`` pair the flow unpacks."""

    def wrapped(*args: Any, **kwargs: Any) -> tuple[Any, list[Any]]:
        return fn(*args, **kwargs), []

    return wrapped


def test_parallel_extraction_runs_sources_through_the_limiter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Independent sources extract concurrently when max_concurrency > 1."""
    sources = tmp_path / "sources"
    sources.mkdir()
    files = []
    for name in ("a.md", "b.md"):
        p = sources / name
        p.write_text(f"Text for {name} about listening effort. " * 10, encoding="utf-8")
        files.append(p)
    config = PipelineConfig(
        source_dir=sources,
        output_dir=tmp_path / "wiki",
        llm=LLMConfig(default_model="ollama/test", vlm_model="vlm", max_concurrency=2),
        embedding=EmbeddingConfig(model="hash"),
    )
    config.no_cache = True
    compiler = TwoPhaseCompiler(config=config, context_window=_make_cw())
    state = {"active": 0, "peak": 0}
    lock = threading.Lock()

    class _StubExtraction:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def run(self, deps: object, **_kwargs: object) -> ExtractionOutput:
            with lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            time.sleep(0.05)
            with lock:
                state["active"] -= 1
            return self._result(deps)

        def run_with_messages(self, deps: object, message_history: object = None) -> tuple[ExtractionOutput, list[object]]:
            return self.run(deps), []

        def _result(self, deps: object) -> ExtractionOutput:
            source = Path(str(getattr(deps, "source_id", "doc")).split(":")[0])
            name = source.stem
            return ExtractionOutput(summary="s " + name, concepts=[Concept(name="Alpha " + name, definition="d")])

    monkeypatch.setattr(units_module, "ExtractionAgent", _StubExtraction)
    chunks = [
        ResolvedChunk(
            chunk=Chunk(
                id=f"c{i}",
                text=p.read_text(encoding="utf-8"),
                element_types=[ElementType.TEXT],
                source_elements=[0],
                heading_context="Section 1",
                source_file=p,
            )
        )
        for i, p in enumerate(files)
    ]
    extracted = compiler.extract(chunks)
    assert len(extracted.concept_pages()) == 2
    assert state["peak"] >= 2


def test_parallel_extraction_stops_scheduling_after_failure_threshold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A tripped batch-failure tracker prevents queued sources from starting."""
    sources = tmp_path / "sources"
    sources.mkdir()
    files = []
    for name in ("a.md", "b.md", "c.md"):
        p = sources / name
        p.write_text(f"Text for {name} about listening effort. " * 10, encoding="utf-8")
        files.append(p)
    config = PipelineConfig(
        source_dir=sources,
        output_dir=tmp_path / "wiki",
        llm=LLMConfig(
            default_model="ollama/test",
            vlm_model="vlm",
            max_concurrency=2,
            batch_failure_threshold_min=1,
            batch_failure_threshold_ratio=0.0,
        ),
        embedding=EmbeddingConfig(model="hash"),
    )
    config.no_cache = True
    compiler = TwoPhaseCompiler(config=config, context_window=_make_cw())
    started: set[str] = set()
    lock = threading.Lock()

    class _FailingExtraction:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def run(self, deps: object, **_kwargs: object) -> ExtractionOutput:
            with lock:
                started.add(str(getattr(deps, "source_id", "")).split(":")[0])
            time.sleep(0.05)
            raise RuntimeError("model cannot extract")

        def run_with_messages(self, deps: object, message_history: object = None) -> tuple[ExtractionOutput, list[object]]:
            return self.run(deps), []

    monkeypatch.setattr(units_module, "ExtractionAgent", _FailingExtraction)
    chunks = [
        ResolvedChunk(
            chunk=Chunk(
                id=f"c{i}",
                text=p.read_text(encoding="utf-8"),
                element_types=[ElementType.TEXT],
                source_elements=[0],
                heading_context="Section 1",
                source_file=p,
            )
        )
        for i, p in enumerate(files)
    ]
    compiler.extract(chunks)
    assert len(started) == 2
    assert not any("c.md" in item for item in started)  # noqa: PLR2004 - test threshold


def _make_cw() -> ContextWindow:
    return ContextWindow(max_input=8192, max_output=4096, source=ContextSource.FALLBACK)

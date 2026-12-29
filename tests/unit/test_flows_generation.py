"""Failure-path behaviour of the agentic generation pass loop.

One pass = one agent run. An empty answer, a context overflow, or a
session that spent its own request budget ends that pass, not the
segment: the next pass asks again with the material it has, so a model
that returned nothing once does not cost the whole segment. Every other
failure keeps the old behaviour - the segment stops and the compile
fails loudly, so nothing downstream reports a partial wiki as a complete
one.

A decision-model skip is the one deliberate exception: it spends a pass
and the segment asks again, and a segment the model skipped outright
costs its page, not the compile - the run says so in the log and in the
verdict it prints.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, RunRecord, SqliteStepStore

from kompend.agents.context import ContextCause, ContextOverflow, ContextSizes, estimate_history_tokens
from kompend.agents.failure import EmptyAnswerError
from kompend.agents.types import ResearchBudget, ToolGenerationDeps
from kompend.compilation.flows.generation import flow as gen_flow
from kompend.compilation.flows.generation import prepare_concepts
from kompend.compilation.flows.generation.flow import generate_all_pages_agentic
from kompend.compilation.flows.generation.segments import _failure_action
from kompend.compilation.schema import (
    Concept,
    Entity,
    GenerationOutput,
    GenerationPage,
)
from kompend.compilation.step_recovery import generation_conversation, pass_run_id, unit_run_prefix
from kompend.compilation.two_phase import Extraction, ExtractionSet, TwoPhaseCompiler
from kompend.core.config import BudgetConfig, EmbeddingConfig, LLMConfig
from kompend.core.models import Chunk, ElementType, ResolvedChunk, WikiNode
from kompend.core.models.enums import CacheDeps
from kompend.core.pipeline.config import PipelineConfig
from kompend.core.utils.exceptions import LLMOutputError
from kompend.llm.context_window import ContextSource, ContextWindow
from kompend.llm.decision import DecisionState, ErrorAction, ErrorActionOutcome, ErrorDecision, UnitAdaptationOutcome
from kompend.llm.request_budget import RequestBudget, chars_to_tokens
from tests.conftest import make_tmp_vault


class TestAgenticPassLoop:
    """The pass loop decides whether a failed pass ends the segment."""

    def test_empty_answer_does_not_end_the_segment(self) -> None:
        """An empty answer is a failed pass, not a failed segment."""
        compiler = _compiler()
        agent = MagicMock()
        agent.run_with_messages.side_effect = [
            EmptyAnswerError("the model returned nothing"),
            (_page_output(), []),
        ]

        with (
            patch.object(compiler, "extract", return_value=_extraction_set()),
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=agent),
        ):
            wiki = compiler.compile(_chunks())

        assert agent.run_with_messages.call_count == 2
        assert any(node.title == "Listening Effort" for node in wiki.nodes)
        # One batch outcome per unit, not one per pass.
        assert compiler._batch_tracker.total == 1

    def test_the_pass_line_reports_attribution(self, caplog: pytest.LogCaptureFixture) -> None:
        """One INFO per pass: usage deltas, pages, turns and the research share."""

        class _StageAwareAgent(MagicMock):
            @property
            def stage(self) -> str:
                return str(self.stage_override)

        compiler = _compiler()
        agent = _StageAwareAgent()
        agent.request_budget_for.return_value = 63

        def _run(*args: object, **kwargs: object) -> tuple[GenerationOutput, list[ModelMessage]]:
            del args, kwargs
            for prompt, completion, cache in ((100, 10, 40), (50, 5, 10)):
                compiler._usage_tracker.record(
                    prompt_tokens=prompt,
                    completion_tokens=completion,
                    model="test/model",
                    stage=agent.stage,
                    cache_read_tokens=cache,
                )
            return _page_output(), [ModelResponse(parts=[TextPart(content="working")])]

        agent.run_with_messages.side_effect = _run
        with (
            patch.object(compiler, "extract", return_value=_extraction_set()),
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=agent),
            caplog.at_level(logging.INFO, logger="kompend.compilation.flows.generation.flow"),
        ):
            compiler.compile(_chunks())

        text = caplog.text
        assert "TwoPhase: agentic pass" in text
        assert "calls=2 prompt=150 completion=15 cache_read=50" in text
        assert "pages_added=1 pages_per_call=0.50" in text
        assert "turns=1" in text
        assert "research=0/44" in text
        assert agent.stage_override.startswith("agenticgeneration:"), "usage records under the segment-scoped key"

    def test_the_pass_line_counts_a_saved_page_once(self, caplog: pytest.LogCaptureFixture) -> None:
        """A page both saved via save_page and returned in the final result is counted once."""
        compiler = _compiler()
        agent = MagicMock()
        agent.request_budget_for.return_value = 63
        page = GenerationPage(title="Listening Effort", content="The effort to understand speech.", provenance=["sources/src.pdf"])

        def _run(deps: Any, **kwargs: object) -> tuple[GenerationOutput, list[ModelMessage]]:
            del kwargs
            deps.saved_pages.append(page)
            return GenerationOutput(pages=[page]), []

        agent.run_with_messages.side_effect = _run
        with (
            patch.object(compiler, "extract", return_value=_extraction_set()),
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=agent),
            caplog.at_level(logging.INFO, logger="kompend.compilation.flows.generation.flow"),
        ):
            compiler.compile(_chunks())

        assert "pages_added=1 " in caplog.text

    def test_a_failed_pass_line_marks_turns_unknown(self, caplog: pytest.LogCaptureFixture) -> None:
        """A pass that raised has no conversation to count: the line says so."""
        compiler = _compiler()
        agent = MagicMock()
        agent.run_with_messages.side_effect = [
            EmptyAnswerError("the model returned nothing"),
            (_page_output(), []),
        ]
        with (
            patch.object(compiler, "extract", return_value=_extraction_set()),
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=agent),
            caplog.at_level(logging.INFO, logger="kompend.compilation.flows.generation.flow"),
        ):
            compiler.compile(_chunks())
        assert "turns=n/a" in caplog.text
        assert "turns=0" in caplog.text

    def test_save_page_pages_survive_empty_final_result(self) -> None:
        """Pages submitted via save_page() need no multi-page final payload."""
        compiler = _compiler()
        agent = MagicMock()

        def _run(deps: Any, **kwargs: object) -> GenerationOutput:
            del kwargs
            deps.saved_pages.append(
                GenerationPage(
                    title="Listening Effort",
                    content="The effort to understand speech [sources/src.pdf].",
                    provenance=["sources/src.pdf"],
                )
            )
            return GenerationOutput(pages=[])

        agent.run_with_messages.side_effect = _paired(_run)

        with (
            patch.object(compiler, "extract", return_value=_extraction_set()),
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=agent),
        ):
            wiki = compiler.compile(_chunks())

        assert any(node.title == "Listening Effort" for node in wiki.nodes)
        assert compiler._batch_tracker.total == 1

    def test_a_spent_session_budget_does_not_abort_the_segment(self) -> None:
        """A fresh pass gets a fresh request budget; the concepts still wait."""
        compiler = _compiler()
        agent = MagicMock()
        calls = 0

        def _run(*args: object, **kwargs: object) -> GenerationOutput:
            nonlocal calls
            calls += 1
            if calls == 1:
                try:
                    raise UsageLimitExceeded("The next request would exceed the request_limit of 50.")
                except UsageLimitExceeded as exc:
                    raise LLMOutputError("Agent failed for model 'test': request limit") from exc
            return _page_output()

        agent.run_with_messages.side_effect = _paired(_run)

        with (
            patch.object(compiler, "extract", return_value=_extraction_set()),
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=agent),
        ):
            wiki = compiler.compile(_chunks())

        assert agent.run_with_messages.call_count == 2
        assert any(node.title == "Listening Effort" for node in wiki.nodes)

    def test_a_spent_budget_halves_the_batch_instead_of_burning_passes(self) -> None:
        """Three concepts, every pass spends its budget: 12 -> 6 -> 3, not 13 passes.

        Run ddbe3efc burned a 13-pass segment cap on the same research loop,
        roughly an hour per pass, before the breaker ended the compile.
        """
        compiler = _compiler()
        agent = MagicMock()
        agent.run_with_messages.side_effect = _spent_budget

        with (
            patch.object(compiler, "extract", return_value=_three_concepts()),
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=agent),
            pytest.raises(LLMOutputError, match=r"Generation failed: 0 of 3"),
        ):
            compiler.compile(_chunks())

        # Parent 1 pass -> (1, 2). The lone concept gets one retry, then a
        # hole; the two-concept batch halves again and each half does the same.
        assert agent.run_with_messages.call_count == 8, "a spent budget splits the batch; it never repeats it at full size"

    def test_a_batch_that_cannot_shrink_is_a_recorded_hole(self, caplog: pytest.LogCaptureFixture) -> None:
        """One unit pages, its sibling cannot halve and spends: a hole, not a failed run."""
        compiler = _compiler(budget=BudgetConfig(concepts_per_segment=1))
        agent = MagicMock()
        calls = 0

        def _run(*args: object, **kwargs: object) -> GenerationOutput:
            nonlocal calls
            calls += 1
            # The first unit answers on both of its passes; the second has a
            # lone concept left, spends one budget and then its retry.
            if calls <= 2:
                return _page_output()
            raise _SpentBudget()

        agent.run_with_messages.side_effect = _paired(_run)

        with (
            patch.object(compiler, "extract", return_value=_two_concept_extraction_set()),
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=agent),
            patch(
                "kompend.compilation.flows.generation.flow.prepare_source_segments",
                return_value=[[("first.pdf", "first")], [("second.pdf", "second")]],
            ),
            caplog.at_level(logging.WARNING),
        ):
            wiki = compiler.compile(_chunks())

        assert [node.title for node in wiki.nodes] == ["Listening Effort"]
        assert "spent its session request budget without a page" in caplog.text
        assert wiki.metadata["budget_exhausted_segments"] == ["segment 2/2"]

    def test_each_pass_gets_a_fresh_research_budget(self) -> None:
        """One pass is one agent run: its research share starts whole every time.

        Run bc53b419: a pass that researched past three quarters of its
        request budget never wrote a page, so the flow arms the share from the
        agent's own plan - 70 % of a 63-request budget here.
        """
        compiler = _compiler()
        agent = MagicMock()
        agent.request_budget_for.return_value = 63
        armed: list[ResearchBudget | None] = []

        def _run(deps: ToolGenerationDeps, **kwargs: object) -> GenerationOutput:
            armed.append(deps.research_budget)
            return _page_output()

        agent.run_with_messages.side_effect = _paired(_run)

        with (
            patch.object(compiler, "extract", return_value=_extraction_set()),
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=agent),
        ):
            compiler.compile(_chunks())

        assert len(armed) == 2, "the one-concept segment runs its two passes"
        assert all(isinstance(budget, ResearchBudget) and budget.limit == 44 for budget in armed)
        assert all(budget is not None and budget.calls_per_turn == 1 for budget in armed), "one turn, one window"
        assert all(budget is not None and budget.spent == 0 for budget in armed), "a new pass does not inherit the last pass's research"
        assert armed[0] is not armed[1]

    def test_empty_answer_is_recorded_with_its_kind(self, caplog: pytest.LogCaptureFixture) -> None:
        """The failure log names the unit and the classified kind."""
        compiler = _compiler()
        agent = MagicMock()
        agent.run_with_messages.side_effect = [
            EmptyAnswerError("the model returned nothing"),
            (_page_output(), []),
        ]

        with (
            patch.object(compiler, "extract", return_value=_extraction_set()),
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=agent),
            caplog.at_level(logging.WARNING),
        ):
            compiler.compile(_chunks())

        assert "agentic-generation" in caplog.text
        assert "empty_answer" in caplog.text

    def test_other_failure_stops_the_segment(self) -> None:
        """An unexplained failure keeps the old behaviour: one pass, then stop."""
        compiler = _compiler()
        agent = MagicMock()
        agent.run_with_messages.side_effect = RuntimeError("boom")

        with (
            patch.object(compiler, "extract", return_value=_extraction_set()),
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=agent),
            pytest.raises(LLMOutputError, match=r"produced no page\(s\)"),
        ):
            compiler.compile(_chunks())

        assert agent.run_with_messages.call_count == 1

    def test_empty_answers_on_every_pass_still_fail_loudly(self) -> None:
        """The segment runs out of passes - then the compile fails, as before."""
        compiler = _compiler()
        agent = MagicMock()
        agent.run_with_messages.side_effect = EmptyAnswerError("the model returned nothing")

        with (
            patch.object(compiler, "extract", return_value=_extraction_set()),
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=agent),
            pytest.raises(LLMOutputError, match=r"produced no page\(s\)"),
        ):
            compiler.compile(_chunks())

        assert agent.run_with_messages.call_count == 2


class TestResearchAllowance:
    """The research bound is a share of the pass's plan, never a number of its own."""

    def test_the_allowance_is_a_share_of_the_pass_plan(self) -> None:
        compiler = MagicMock()
        compiler._config.budget.generation_research_share = 0.7
        compiler._config.budget.generation_research_calls_per_turn = 1
        agent = MagicMock()
        agent.request_budget_for.return_value = 63

        budget = gen_flow._research_budget(compiler, agent, MagicMock())

        assert budget is not None
        assert budget.limit == 44
        assert budget.calls_per_turn == 1

    def test_a_small_batch_keeps_at_least_one_research_turn(self) -> None:
        compiler = MagicMock()
        compiler._config.budget.generation_research_share = 0.1
        agent = MagicMock()
        agent.request_budget_for.return_value = 4

        budget = gen_flow._research_budget(compiler, agent, MagicMock())

        assert budget is not None
        assert budget.limit == 1

    def test_no_share_or_no_plan_leaves_research_unbounded(self) -> None:
        compiler = MagicMock()
        compiler._config.budget.generation_research_share = 0.7
        planned = MagicMock()
        planned.request_budget_for.return_value = 63
        unplanned = MagicMock()
        unplanned.request_budget_for.return_value = None

        compiler._config.budget.generation_research_share = 0
        assert gen_flow._research_budget(compiler, planned, MagicMock()) is None
        compiler._config.budget.generation_research_share = 0.7
        assert gen_flow._research_budget(compiler, unplanned, MagicMock()) is None
        assert gen_flow._research_budget(compiler, MagicMock(name="no plan method"), MagicMock()) is None


class TestConceptAssignment:
    """Concepts are owned by the segment that contains them, not by index."""

    def test_each_concept_lands_with_the_segment_that_mentions_it(self) -> None:
        segments = [
            [("a.pdf", "Quantum chromodynamics describes the strong interaction of quarks and gluons.")],
            [("b.pdf", "Packet loss concealment rebuilds missing frames from the previous signal.")],
        ]
        concepts = [
            {"name": "Packet Loss Concealment", "sources": ["sources/b.pdf"]},
            {"name": "Quantum Chromodynamics", "sources": ["sources/a.pdf"]},
        ]

        plan, pools = gen_flow._plan_units(concepts, segments, per_segment=12)

        assert len(plan) == 2
        by_label = {plan[i][0][0]: [str(c["name"]) for c in pools[i]] for i in range(len(plan))}
        assert by_label["a.pdf"] == ["Quantum Chromodynamics"]
        assert by_label["b.pdf"] == ["Packet Loss Concealment"]

    def test_per_segment_still_caps_one_unit(self) -> None:
        segments = [[("a.pdf", "packet loss concealment packet loss concealment packet loss concealment")]]
        concepts = [{"name": f"Packet Loss Concealment {i}", "sources": ["sources/a.pdf"]} for i in range(5)]

        plan, pools = gen_flow._plan_units(concepts, segments, per_segment=2)

        assert [len(pool) for pool in pools] == [2, 2, 1]
        assert all(unit == segments[0] for unit in plan)
        assert sum(len(pool) for pool in pools) == len(concepts)

    def test_a_concept_nothing_matches_is_assigned_exactly_once(self) -> None:
        segments = [[("a.pdf", "alpha alpha alpha")], [("b.pdf", "beta beta beta")]]
        concepts = [{"name": "Zzyzx", "sources": []}, {"name": "Alpha Method", "sources": ["sources/a.pdf"]}]

        _plan, pools = gen_flow._plan_units(concepts, segments, per_segment=12)

        assigned = [str(c["name"]) for pool in pools for c in pool]
        assert sorted(assigned) == ["Alpha Method", "Zzyzx"]

    def test_no_cap_keeps_one_pool_per_source_segment(self) -> None:
        segments = [[("a.pdf", "alpha")], [("b.pdf", "beta")]]
        concepts = [{"name": "Alpha", "sources": ["sources/a.pdf"]}, {"name": "Beta", "sources": ["sources/b.pdf"]}]

        plan, pools = gen_flow._plan_units(concepts, segments, per_segment=0)

        assert plan == segments
        assert sum(len(pool) for pool in pools) == len(concepts)


class TestPageGenerationCache:
    """Finished pages survive a unit's concept-pool changes."""

    def test_a_fully_cached_unit_skips_the_model(self, monkeypatch: pytest.MonkeyPatch) -> None:
        compiler = _compiler()
        compiler._config.no_cache = False
        concepts = self._concepts(["Listening Effort"])
        calls, fetched = self._run_with_pages(monkeypatch, cached_concepts=["Listening Effort"])

        first = generate_all_pages_agentic(compiler, concepts, self._segments(), [], pinned_facts=[])
        assert [node.title for node in first[0]] == ["Listening Effort"]
        assert len(calls) == 1

        calls.clear()
        fetched.clear()
        second = generate_all_pages_agentic(compiler, concepts, self._segments(), [], pinned_facts=[])
        assert [node.title for node in second[0]] == ["Listening Effort"]
        assert calls == [], "a cached page needs no model call"
        assert fetched == []

    def test_adding_a_concept_reuses_the_existing_page_and_runs_only_the_new_one(self, monkeypatch: pytest.MonkeyPatch) -> None:
        compiler = _compiler()
        compiler._config.no_cache = False
        first_concepts = self._concepts(["Listening Effort"])
        calls, _fetched = self._run_with_pages(monkeypatch, cached_concepts=["Listening Effort"])
        generate_all_pages_agentic(compiler, first_concepts, self._segments(), [], pinned_facts=[])

        calls.clear()
        new_concepts = self._concepts(["Listening Effort", "Hearing Aids"])
        fetched_new: list[list[str]] = []

        def _factory(**_kwargs: object) -> MagicMock:
            agent = MagicMock()

            def _run(deps: ToolGenerationDeps, **_run_kwargs: object) -> GenerationOutput:
                broker = deps.concept_broker
                batch = broker.fetch(deps.source_id, limit=100) if broker is not None else []
                fetched_new.append([str(c["name"]) for c in batch])
                calls.append(GenerationOutput(pages=[]))
                return GenerationOutput(
                    pages=[
                        GenerationPage(
                            title="Hearing Aids",
                            content="Body about Hearing Aids [sources/a.pdf].",
                            provenance=["sources/a.pdf"],
                        )
                    ]
                )

            agent.run_with_messages.side_effect = _paired(_run)
            return agent

        monkeypatch.setattr(gen_flow, "make_agentic_generation_agent", _factory)
        second = generate_all_pages_agentic(compiler, new_concepts, self._segments(), [], pinned_facts=[])
        assert sorted(node.title for node in second[0]) == ["Hearing Aids", "Listening Effort"]
        assert len(calls) == 1
        assert fetched_new == [["Hearing Aids"]], "the cached concept must not be handed to the model again"

    def test_adding_or_regrouping_other_sources_reuses_the_page(self, monkeypatch: pytest.MonkeyPatch) -> None:
        compiler = _compiler()
        compiler._config.no_cache = False
        concepts = self._concepts(["Listening Effort"])
        calls, _fetched = self._run_with_pages(monkeypatch, cached_concepts=["Listening Effort"])
        generate_all_pages_agentic(compiler, concepts, self._segments(), [], pinned_facts=[])
        assert len(calls) == 1

        calls.clear()
        regrouped = [[("a.pdf", "Listening effort and hearing aids."), ("b.pdf", "A new source about something else.")]]
        generate_all_pages_agentic(compiler, concepts, regrouped, [], pinned_facts=[])
        assert calls == [], "a new source in the same segment must not invalidate an unchanged concept"

        calls.clear()
        split = [
            [("a.pdf", "Listening effort and hearing aids.")],
            [("b.pdf", "A new source about something else.")],
        ]
        generate_all_pages_agentic(compiler, concepts, split, [], pinned_facts=[])
        assert calls == [], "segment regrouping must not invalidate an unchanged concept"

    def test_cached_concepts_are_removed_before_unit_planning(self, monkeypatch: pytest.MonkeyPatch) -> None:
        compiler = _compiler(budget=BudgetConfig(concepts_per_segment=2))
        compiler._config.no_cache = False
        names = ["Alpha One", "Beta Two", "Gamma Three", "Delta Four"]
        concepts = [{"name": n, "kind": "concept", "definition": f"Definition of {n}.", "sources": ["sources/a.pdf"]} for n in names]
        segments = [[("a.pdf", "Alpha One beta two gamma three delta four listening effort.")]]
        calls, _fetched = self._run_with_pages(monkeypatch, cached_concepts=["Alpha One", "Gamma Three"])
        generate_all_pages_agentic(compiler, [concepts[0], concepts[2]], segments, [], pinned_facts=[])
        calls.clear()

        fetched: list[list[str]] = []

        def _factory(**_kwargs: object) -> MagicMock:
            agent = MagicMock()

            def _run(deps: ToolGenerationDeps, **_run_kwargs: object) -> GenerationOutput:
                broker = deps.concept_broker
                batch = broker.fetch(deps.source_id, limit=10) if broker is not None else []
                fetched.append([str(c["name"]) for c in batch])
                calls.append(GenerationOutput(pages=[]))
                names_to_page = [str(c["name"]) for c in batch]
                return GenerationOutput(
                    pages=[GenerationPage(title=n, content=f"Body about {n}.", provenance=["sources/a.pdf"]) for n in names_to_page],
                )

            agent.run_with_messages.side_effect = _paired(_run)
            return agent

        monkeypatch.setattr(gen_flow, "make_agentic_generation_agent", _factory)
        generate_all_pages_agentic(compiler, concepts, segments, [], pinned_facts=[])
        assert len(calls) == 1, "two units with one uncached concept each collapse into one session"
        assert fetched == [["Beta Two", "Delta Four"]]

    def test_remaining_concepts_across_sources_share_one_session(self, monkeypatch: pytest.MonkeyPatch) -> None:
        compiler = _compiler(budget=BudgetConfig(concepts_per_segment=2))
        compiler._config.no_cache = False
        concepts = [
            {"name": "Alpha One", "kind": "concept", "definition": "Definition Alpha One.", "sources": ["sources/a.pdf"]},
            {"name": "Alpha Two", "kind": "concept", "definition": "Definition Alpha Two.", "sources": ["sources/a.pdf"]},
            {"name": "Beta One", "kind": "concept", "definition": "Definition Beta One.", "sources": ["sources/b.pdf"]},
            {"name": "Beta Two", "kind": "concept", "definition": "Definition Beta Two.", "sources": ["sources/b.pdf"]},
        ]
        segments = [
            [("a.pdf", "Alpha one alpha two visual speech material.")],
            [("b.pdf", "Beta one beta two auditory effort material.")],
        ]
        calls, _fetched = self._run_with_pages(monkeypatch, cached_concepts=["Alpha One", "Beta One"])
        generate_all_pages_agentic(compiler, [concepts[0], concepts[2]], segments, [], pinned_facts=[])
        calls.clear()

        seen: list[ToolGenerationDeps] = []

        def _factory(**_kwargs: object) -> MagicMock:
            agent = MagicMock()

            def _run(deps: ToolGenerationDeps, **_run_kwargs: object) -> GenerationOutput:
                seen.append(deps)
                broker = deps.concept_broker
                batch = broker.fetch(deps.source_id, limit=10) if broker is not None else []
                return GenerationOutput(
                    pages=[GenerationPage(title=str(c["name"]), content=f"Body about {c['name']}.", provenance=["sources/a.pdf"]) for c in batch],
                )

            agent.run_with_messages.side_effect = _paired(_run)
            return agent

        monkeypatch.setattr(gen_flow, "make_agentic_generation_agent", _factory)
        generate_all_pages_agentic(compiler, concepts, segments, [], pinned_facts=[])
        assert len(seen) == 1, "remaining concepts from two source segments share one session"
        assert "### a.pdf" in seen[0].source_content
        assert "### b.pdf" in seen[0].source_content

    def test_reordered_concept_lists_reuse_the_page(self, monkeypatch: pytest.MonkeyPatch) -> None:
        compiler = _compiler()
        compiler._config.no_cache = False
        first = [
            {
                "name": "Listening Effort",
                "kind": "concept",
                "definition": "Def.",
                "sources": ["sources/a.pdf"],
                "definitions": ["one", "two"],
                "aspects": ["x", "y"],
            }
        ]
        reordered = [
            {
                "name": "Listening Effort",
                "kind": "concept",
                "definition": "Def.",
                "sources": ["sources/a.pdf"],
                "definitions": ["two", "one"],
                "aspects": ["y", "x"],
            }
        ]
        calls, _fetched = self._run_with_pages(monkeypatch, cached_concepts=["Listening Effort"])
        generate_all_pages_agentic(compiler, first, self._segments(), [], pinned_facts=[])
        assert len(calls) == 1
        calls.clear()
        generate_all_pages_agentic(compiler, reordered, self._segments(), [], pinned_facts=[])
        assert calls == [], "reordered list fields share one stable concept identity"

    def test_mixed_chunk_over_budget_uses_evidence_windows(self) -> None:
        concept_a: dict[str, Any] = {"name": "Alpha One", "sources": ["sources/a.pdf"], "definition": "Definition Alpha One."}
        concept_b: dict[str, Any] = {"name": "Beta Two", "sources": ["sources/b.pdf"], "definition": "Definition Beta Two."}
        segment_a: list[tuple[str, str]] = [("a.pdf", "Alpha One " * 2000)]
        segment_b: list[tuple[str, str]] = [("b.pdf", "Beta Two " * 2000)]
        coalesced = gen_flow._coalesced_segment(
            [(segment_a, concept_a), (segment_b, concept_b)],
            window_chars=500,
            content_budget_chars=1000,
        )
        assert {label for label, _text in coalesced} == {"a.pdf", "b.pdf"}
        assert all(len(text) <= 500 for _label, text in coalesced)

    def test_mixed_chunk_within_budget_keeps_full_material(self) -> None:
        concept_a: dict[str, Any] = {"name": "Alpha One", "sources": ["sources/a.pdf"], "definition": "Definition Alpha One."}
        concept_b: dict[str, Any] = {"name": "Beta Two", "sources": ["sources/b.pdf"], "definition": "Definition Beta Two."}
        segment_a: list[tuple[str, str]] = [("a.pdf", "Alpha One details.")]
        segment_b: list[tuple[str, str]] = [("b.pdf", "Beta Two details.")]
        coalesced = gen_flow._coalesced_segment(
            [(segment_a, concept_a), (segment_b, concept_b)],
            window_chars=500,
            content_budget_chars=1000,
        )
        assert coalesced == [("a.pdf", "Alpha One details."), ("b.pdf", "Beta Two details.")]

    def test_a_legacy_segment_key_is_migrated_to_the_local_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        compiler = _compiler()
        compiler._config.no_cache = False
        concepts = self._concepts(["Listening Effort"])
        legacy_base = gen_flow._legacy_page_cache_deps(concepts[0], gen_flow._page_cache_base_deps(compiler, []))
        legacy_deps = {**legacy_base, CacheDeps.SOURCE_TEXT: "old-segment-hash"}
        page = GenerationPage(
            title="Listening Effort",
            content="Body about Listening Effort [sources/a.pdf].",
            provenance=["sources/a.pdf"],
        )
        compiler._cache_store.set(gen_flow._PAGE_CACHE_LAYER, legacy_deps, {"page": page.model_dump(mode="json")})

        calls, _fetched = self._run_with_pages(monkeypatch, cached_concepts=["Listening Effort"])
        first = generate_all_pages_agentic(compiler, concepts, self._segments(), [], pinned_facts=[])
        assert [node.title for node in first[0]] == ["Listening Effort"]
        assert calls == [], "a legacy entry must migrate even when the segment key changed"

        regrouped = [[("a.pdf", "Listening effort and hearing aids."), ("b.pdf", "A new source.")]]
        second = generate_all_pages_agentic(compiler, concepts, regrouped, [], pinned_facts=[])
        assert [node.title for node in second[0]] == ["Listening Effort"]
        assert calls == [], "the migrated entry must survive segment regrouping"

    def test_changed_segment_or_pinned_facts_invalidates_the_page(self, monkeypatch: pytest.MonkeyPatch) -> None:
        compiler = _compiler()
        compiler._config.no_cache = False
        concepts = self._concepts(["Listening Effort"])
        calls, _fetched = self._run_with_pages(monkeypatch, cached_concepts=["Listening Effort"])
        generate_all_pages_agentic(compiler, concepts, self._segments(), [], pinned_facts=[])
        assert len(calls) == 1

        calls.clear()
        generate_all_pages_agentic(compiler, concepts, [[("a.pdf", "Different source text about hearing.")]], [], pinned_facts=[])
        assert len(calls) == 1, "a changed segment must not reuse the page"

        calls.clear()
        generate_all_pages_agentic(compiler, concepts, self._segments(), [], pinned_facts=["Preserve the measured value."])
        assert len(calls) == 1, "changed pinned facts must not reuse the page"

    def test_skills_model_and_no_cache_invalidate_the_page(self, monkeypatch: pytest.MonkeyPatch) -> None:
        compiler = _compiler()
        compiler._config.no_cache = False
        concepts = self._concepts(["Listening Effort"])
        calls, _fetched = self._run_with_pages(monkeypatch, cached_concepts=["Listening Effort"])
        generate_all_pages_agentic(compiler, concepts, self._segments(), [], pinned_facts=[])
        assert len(calls) == 1

        calls.clear()
        compiler._config.skills["house-style"] = "Prefer short sentences."
        generate_all_pages_agentic(compiler, concepts, self._segments(), [], pinned_facts=[])
        assert len(calls) == 1, "changed skills must not reuse the page"

        calls.clear()
        compiler._model = "ollama/other-model"
        generate_all_pages_agentic(compiler, concepts, self._segments(), [], pinned_facts=[])
        assert len(calls) == 1, "a model switch must not reuse the page"

        calls.clear()
        compiler._config.no_cache = True
        generate_all_pages_agentic(compiler, concepts, self._segments(), [], pinned_facts=[])
        assert len(calls) == 1, "no_cache must bypass the page cache"

    def _segments(self) -> list[list[tuple[str, str]]]:
        return [[("a.pdf", "Listening effort and hearing aids.")]]

    def _concepts(self, names: list[str]) -> list[dict[str, Any]]:
        return [{"name": name, "kind": "concept", "definition": f"Definition of {name}.", "sources": ["sources/a.pdf"]} for name in names]

    def _run_with_pages(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        cached_concepts: list[str],
    ) -> tuple[list[GenerationOutput], list[list[str]]]:
        calls: list[GenerationOutput] = []
        fetched: list[list[str]] = []
        pages = [
            GenerationPage(
                title=name,
                content=f"Body about {name} [sources/a.pdf].",
                provenance=["sources/a.pdf"],
            )
            for name in cached_concepts
        ]

        def _factory(**_kwargs: object) -> MagicMock:
            agent = MagicMock()

            def _run(deps: ToolGenerationDeps, **_run_kwargs: object) -> GenerationOutput:
                broker = deps.concept_broker
                batch = broker.fetch(deps.source_id, limit=100) if broker is not None else []
                fetched.append([str(c["name"]) for c in batch])
                calls.append(GenerationOutput(pages=pages))
                return GenerationOutput(pages=pages)

            agent.run_with_messages.side_effect = _paired(_run)
            return agent

        monkeypatch.setattr(gen_flow, "make_agentic_generation_agent", _factory)
        return calls, fetched


class TestUnitResumeAcrossCorpusGrowth:
    """A finished unit replays when another source arrives; only it was keyed."""

    def test_an_untouched_unit_replays_while_a_new_one_runs(self, tmp_path: Path) -> None:
        compiler = _compiler()
        compiler._config.no_cache = False
        compiler._active_gen_deps = {"MODEL": "test/model", "EXTRACTIONS": "seed"}
        segments = [[("a.pdf", "Source body about attention.")], [("b.pdf", "Other source about memory.")]]
        concepts = [
            {"name": "Attention", "kind": "concept", "definition": "d"},
            {"name": "Memory", "kind": "concept", "definition": "d"},
        ]
        conversation = gen_flow.generation_conversation({"MODEL": "test/model"})
        store = SqliteStepStore(database=tmp_path / "steps.db")
        run_id = gen_flow.pass_run_id(gen_flow.unit_run_prefix(conversation, segments[0], ["Attention"]), 1, 1)
        payload = GenerationOutput(pages=[GenerationPage(title="Attention", content="Attention body text.", provenance=["sources/a.pdf"])]).model_dump_json()

        async def _seed() -> None:
            await store.register_run(RunRecord(run_id=run_id, conversation_id=conversation))
            await store.save_snapshot(
                ContinuableSnapshot(
                    run_id=run_id,
                    step_index=1,
                    state="complete",
                    messages=[
                        ModelResponse(parts=[ToolCallPart(tool_name="final_result", args=payload, tool_call_id="seed")]),
                        ModelRequest(parts=[ToolReturnPart(tool_name="final_result", content="ok", tool_call_id="seed")]),
                    ],
                )
            )

        asyncio.run(_seed())

        calls: list[ToolGenerationDeps] = []

        def _factory(**_kwargs: object) -> object:
            agent = MagicMock()
            agent.result_type = GenerationOutput

            def _run(fresh_deps: ToolGenerationDeps, **_run_kwargs: object) -> GenerationOutput:
                calls.append(fresh_deps)
                broker = fresh_deps.concept_broker
                if broker is not None:
                    broker.fetch(fresh_deps.source_id, limit=10)
                return GenerationOutput(pages=[GenerationPage(title="Memory", content="Memory body text.", provenance=["sources/b.pdf"])])

            agent.run_with_messages = _paired(_run)
            return agent

        with patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", side_effect=_factory):
            nodes, _slug, _progress, _decision = gen_flow.generate_all_pages_agentic(
                compiler, concepts, segments, [], pinned_facts=[], known_titles=[], step_store=store
            )

        assert [node.title for node in nodes] == ["Attention", "Memory"]
        assert len(calls) == 1, "only the unit whose material changed ran"
        assert calls[0].source_id == "seg_1"

    def test_saved_page_transcript_replays_without_llm(self, tmp_path: Path) -> None:
        """A page saved via save_page() replays from the step store, not final_result."""
        compiler = _compiler()
        compiler._config.no_cache = False
        compiler._active_gen_deps = {"MODEL": "test/model", "EXTRACTIONS": "seed"}
        segments = [[("a.pdf", "Source body about attention.")]]
        concepts = [{"name": "Attention", "kind": "concept", "definition": "d"}]
        conversation = gen_flow.generation_conversation({"MODEL": "test/model"})
        store = SqliteStepStore(database=tmp_path / "steps.db")
        run_id = gen_flow.pass_run_id(gen_flow.unit_run_prefix(conversation, segments[0], ["Attention"]), 1, 1)
        args = {
            "title": "Attention",
            "content": "Attention body text [sources/a.pdf].",
            "provenance": ["sources/a.pdf"],
            "related": [],
            "kind": "concept",
            "slug": "attention",
        }

        async def _seed() -> None:
            await store.register_run(RunRecord(run_id=run_id, conversation_id=conversation))
            await store.save_snapshot(
                ContinuableSnapshot(
                    run_id=run_id,
                    step_index=2,
                    state="complete",
                    messages=[
                        ModelResponse(parts=[ToolCallPart(tool_name="save_page", args=args, tool_call_id="s1")]),
                        ModelRequest(parts=[ToolReturnPart(tool_name="save_page", content="Saved page 'Attention'.", tool_call_id="s1")]),
                        ModelResponse(parts=[ToolCallPart(tool_name="final_result", args='{"pages": []}', tool_call_id="f1")]),
                        ModelRequest(parts=[ToolReturnPart(tool_name="final_result", content="ok", tool_call_id="f1")]),
                    ],
                )
            )

        asyncio.run(_seed())
        called: list[object] = []

        def _factory(**_kwargs: object) -> object:
            agent = MagicMock()
            agent.run_with_messages.side_effect = lambda *a, **k: called.append(a)
            return agent

        with patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", side_effect=_factory):
            nodes, _slug, _progress, _decision = gen_flow.generate_all_pages_agentic(
                compiler, concepts, segments, [], pinned_facts=[], known_titles=[], step_store=store
            )

        assert [node.title for node in nodes] == ["Attention"]
        assert called == []


class TestHistoryResetTail:
    """A reset pass must not leave the segment tail without its debug hint."""

    def test_a_history_overflow_reset_does_not_crash_the_tail(self) -> None:
        compiler = _compiler()
        agent = MagicMock()
        overflow = ContextOverflow(
            "history overflow",
            cause=ContextCause.HISTORY,
            sizes=ContextSizes(
                window=64_000,
                total=70_000,
                pinned=1_000,
                history=64_000,
                payload=5_000,
                largest=5_000,
                message_count=4,
            ),
            agent_name="AgenticGenerationAgent",
        )
        agent.run_with_messages.side_effect = [
            overflow,
            (
                GenerationOutput(
                    pages=[
                        GenerationPage(title="Listening Effort", content="The effort to understand speech.", provenance=["a.pdf"]),
                        GenerationPage(title="attention", content="The selection of relevant input.", provenance=["a.pdf"]),
                    ],
                ),
                [],
            ),
        ]

        with (
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=agent),
        ):
            nodes, _slug_to_idx, _progress, _decision_report = generate_all_pages_agentic(
                compiler,
                [
                    {"name": "Listening Effort", "kind": "concept", "importance": "high", "definition": "def"},
                    {"name": "attention", "kind": "concept", "importance": "high", "definition": "def"},
                ],
                [[("a.pdf", "Source body text about attention. " * 20)]],
                [],
                pinned_facts=[],
                known_titles=[],
            )

        assert agent.run_with_messages.call_count >= 2
        assert [node.title for node in nodes] == ["Listening Effort", "attention"]


class TestModelSkipVerdict:
    """A decision-model skip ends the attempt, not the segment.

    The decision model can say "stop spending passes here" for a failure
    the deterministic path found ambiguous. That verdict belongs to the
    attempt: the next pass carries new material, so the segment asks
    again within its budget. Only the tail decides the run outcome - a
    segment the model skipped is recorded, not fatal.
    """

    def test_a_model_skip_consumes_a_pass_and_the_segment_asks_again(self) -> None:
        """The skip spends one pass; the segment still has budget left."""
        compiler = _compiler()
        agent = MagicMock()
        agent.run_with_messages.side_effect = [
            EmptyAnswerError("the model returned nothing"),
            (_page_output(), []),
        ]

        with (
            patch.object(compiler, "extract", return_value=_extraction_set()),
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=agent),
            patch(
                "kompend.compilation.flows.generation.segments.decide_error_action",
                return_value=ErrorActionOutcome(state=DecisionState.ANSWERED, action=ErrorAction.RETRY),
            ),
            patch(
                "kompend.compilation.flows.generation.segments.decide_unit_adaptation",
                return_value=UnitAdaptationOutcome(
                    state=DecisionState.ANSWERED,
                    decision=ErrorDecision(action=ErrorAction.SKIP, shrink=False),
                ),
            ),
        ):
            wiki = compiler.compile(_chunks())

        assert agent.run_with_messages.call_count == 2
        assert any(node.title == "Listening Effort" for node in wiki.nodes)

    def test_a_skipped_segment_does_not_fail_the_run(self, caplog: pytest.LogCaptureFixture) -> None:
        """A segment the model skipped costs its page, not the compile."""
        compiler = _compiler(budget=BudgetConfig(concepts_per_segment=1))
        agent = MagicMock()
        agent.run_with_messages.side_effect = [
            EmptyAnswerError("the model returned nothing"),
            EmptyAnswerError("the model returned nothing"),
            (_page_output(title="Rainfall Accumulation"), []),
        ]

        with (
            patch.object(compiler, "extract", return_value=_two_concept_extraction_set()),
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=agent),
            patch(
                "kompend.compilation.flows.generation.flow.prepare_source_segments",
                return_value=[[("first.pdf", "first")], [("second.pdf", "second")]],
            ),
            patch(
                "kompend.compilation.flows.generation.segments.decide_error_action",
                return_value=ErrorActionOutcome(state=DecisionState.ANSWERED, action=ErrorAction.RETRY),
            ),
            patch(
                "kompend.compilation.flows.generation.segments.decide_unit_adaptation",
                return_value=UnitAdaptationOutcome(
                    state=DecisionState.ANSWERED,
                    decision=ErrorDecision(action=ErrorAction.SKIP, shrink=False),
                ),
            ),
            caplog.at_level(logging.WARNING),
        ):
            wiki = compiler.compile(_chunks())

        assert [node.title for node in wiki.nodes] == ["Rainfall Accumulation"]
        assert "the decision model skipped it" in caplog.text
        assert "verdict=skip" in caplog.text
        assert "passes=2, cap=2" in caplog.text

    def test_a_run_where_every_segment_is_skipped_still_fails(self) -> None:
        """A wiki with no page at all is a failure, not a quiet success."""
        compiler = _compiler()
        agent = MagicMock()
        agent.run_with_messages.side_effect = EmptyAnswerError("the model returned nothing")

        with (
            patch.object(compiler, "extract", return_value=_extraction_set()),
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=agent),
            patch(
                "kompend.compilation.flows.generation.segments.decide_error_action",
                return_value=ErrorActionOutcome(state=DecisionState.ANSWERED, action=ErrorAction.RETRY),
            ),
            patch(
                "kompend.compilation.flows.generation.segments.decide_unit_adaptation",
                return_value=UnitAdaptationOutcome(
                    state=DecisionState.ANSWERED,
                    decision=ErrorDecision(action=ErrorAction.SKIP, shrink=False),
                ),
            ),
            pytest.raises(LLMOutputError, match=r"Generation failed: 0 of"),
        ):
            compiler.compile(_chunks())

    def test_the_failure_message_names_the_verdict_and_the_pass_count(self) -> None:
        """A reader greps the message to learn why a segment gave up."""
        compiler = _compiler()
        agent = MagicMock()
        agent.run_with_messages.side_effect = RuntimeError("boom")

        with (
            patch.object(compiler, "extract", return_value=_extraction_set()),
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=agent),
            pytest.raises(LLMOutputError, match=r"verdict=gave-up"),
        ):
            compiler.compile(_chunks())

    def test_the_deterministic_fallback_still_fails_loudly(self) -> None:
        """Without a decision model, an empty answer still ends the run."""
        compiler = _compiler()
        agent = MagicMock()
        agent.run_with_messages.side_effect = EmptyAnswerError("the model returned nothing")

        with (
            patch.object(compiler, "extract", return_value=_extraction_set()),
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=agent),
            pytest.raises(LLMOutputError, match=r"produced no page\(s\)"),
        ):
            compiler.compile(_chunks())

        assert agent.run_with_messages.call_count == 2


class TestSourceIndexLifecycle:
    """The run's search index owns judge threads, so the flow releases it."""

    def test_the_flow_releases_the_index_after_a_successful_run(self) -> None:
        compiler = _compiler()
        index, closed = _fake_index()

        with patch("kompend.compilation.flows.generation.flow.SourceIndex") as factory:
            factory.from_segments.return_value = index
            with (
                patch.object(compiler, "extract", return_value=_extraction_set()),
                patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=_answering_agent()),
            ):
                compiler.compile(_chunks())

        assert closed == [index], "the index was never released"

    def test_the_flow_releases_the_index_when_generation_fails(self) -> None:
        """An exception must not leave a compile's judge threads behind."""
        compiler = _compiler()
        index, closed = _fake_index()
        agent = MagicMock()
        agent.run_with_messages.side_effect = RuntimeError("boom")

        with patch("kompend.compilation.flows.generation.flow.SourceIndex") as factory:
            factory.from_segments.return_value = index
            with (
                patch.object(compiler, "extract", return_value=_extraction_set()),
                patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=agent),
                pytest.raises(LLMOutputError, match=r"produced no page\(s\)"),
            ):
                compiler.compile(_chunks())

        assert closed == [index]


class TestEntityPageSourceGate:
    """A single mention does not earn an entity its own page."""

    @pytest.mark.parametrize(
        "entity_type",
        ["Function", "Struct", "Path", "Organization", "Standard", "Product", "Term"],
    )
    def test_single_source_entity_is_folded(self, entity_type: str) -> None:
        """One source stays in the source summary; no standalone page."""
        concepts = prepare_concepts(_compiler(), _entity_extraction_set(entity_type, sources=1))
        assert concepts == []

    @pytest.mark.parametrize(
        "entity_type",
        ["Function", "Struct", "Path", "Organization", "Standard", "Product", "Term"],
    )
    def test_multi_source_entity_gets_a_page(self, entity_type: str) -> None:
        """Two sources clear the default gate and keep the entity page."""
        concepts = prepare_concepts(_compiler(), _entity_extraction_set(entity_type, sources=2))
        assert [(c["name"], c["kind"]) for c in concepts] == [(f"FUN_{entity_type.upper()}", "entity")]

    def test_threshold_boundary_uses_the_configured_minimum(self) -> None:
        """The gate is inclusive: exactly ``entity_min_sources`` is enough."""
        compiler = _compiler(budget=BudgetConfig(entity_min_sources=3))
        assert prepare_concepts(compiler, _entity_extraction_set("Function", sources=2)) == []

        concepts = prepare_concepts(compiler, _entity_extraction_set("Function", sources=3))
        assert [c["name"] for c in concepts] == ["FUN_FUNCTION"]

    def test_per_type_override_beats_the_default(self) -> None:
        """Organization may be promoted without promoting every entity type."""
        compiler = _compiler(budget=BudgetConfig(entity_min_sources_by_type={"Organization": 1}))

        organization = prepare_concepts(compiler, _entity_extraction_set("Organization", sources=1))
        function = prepare_concepts(compiler, _entity_extraction_set("Function", sources=1))

        assert [c["name"] for c in organization] == ["FUN_ORGANIZATION"]
        assert function == []


class TestResumedHistoryPricing:
    """The segment fit guard prices a resumed transcript (knox-egxf).

    A recovered segment re-threads its old transcript on every pass, but the
    guard sized only the new content — the thread grew past the window while
    each segment "fit". The priced request is content plus the resumed thread
    in the same density, so an over-budget segment splits before the first
    pass instead of stalling mid-stream.
    """

    def test_no_resumed_thread_prices_nothing(self) -> None:
        total, history_tokens = gen_flow._priced_request_tokens("x" * 1000, None, chars_per_token=2.5)
        assert history_tokens == 0
        assert total == chars_to_tokens(1000, chars_per_token=2.5)

    def test_a_resumed_transcript_is_priced_with_the_sizing_density(self) -> None:
        history = [
            ModelRequest(parts=[UserPromptPart(content="q" * 20_000)]),
            ModelResponse(parts=[TextPart(content="a" * 20_000)]),
        ]
        total, history_tokens = gen_flow._priced_request_tokens("x" * 1000, history, chars_per_token=2.5)
        assert history_tokens == estimate_history_tokens(history, chars_per_token=2.5) > 0
        assert total == chars_to_tokens(1000, chars_per_token=2.5) + history_tokens

    def test_over_thread_segment_splits_before_the_first_pass(self, tmp_path: Path) -> None:
        """An over-thread segment splits before the first pass (knox-egxf).

        A resumed transcript that no longer fits beside the segment content
        splits the segment instead of aborting the run: the halves page
        under fresh transcript prefixes and the compile finishes.
        """
        nodes, agent = _run_over_thread_segment(
            tmp_path,
            [[("a.pdf", "Source body text about attention. " * 20), ("b.pdf", "More source text. " * 20)]],
        )
        assert [node.title for node in nodes] == ["Listening Effort"]
        assert agent.run_with_messages.call_count >= 2

    def test_over_thread_halves_start_without_the_oversized_transcript(self, tmp_path: Path) -> None:
        """The split halves run fresh: the oversized thread dies with the parent.

        Every pass after the pre-pass split carries no resumed history, so
        the guard never trips twice on the same thread.
        """
        _nodes, agent = _run_over_thread_segment(
            tmp_path,
            [[("a.pdf", "Source body text about attention. " * 20), ("b.pdf", "More source text. " * 20)]],
        )
        assert agent.run_with_messages.call_count >= 2
        for call in agent.run_with_messages.call_args_list:
            assert call.kwargs["message_history"] is None

    def test_an_unsplittable_over_thread_segment_keeps_the_loud_failure(self, tmp_path: Path) -> None:
        """A segment that cannot shrink keeps the guard's loud failure.

        A single-character source cannot halve, so the pre-pass split is
        declined and the run aborts instead of silently dropping the thread.
        """
        compiler, store, budget = _over_thread_setup(tmp_path)
        agent = _answering_agent()
        with (
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=agent),
            pytest.raises(LLMOutputError, match="Agentic generation for"),
        ):
            generate_all_pages_agentic(
                compiler,
                [{"name": "attention", "kind": "concept", "importance": "high", "definition": "def"}],
                [[("a.pdf", "x")]],
                [],
                pinned_facts=[],
                known_titles=[],
                budget=budget,
                step_store=store,
            )
        assert agent.run_with_messages.call_count == 0


class TestFailureActionDecisionState:
    """The verdict carries whether the decision model spoke.

    The flow tail needs the difference between "the model said retry" and
    "nobody answered, so the fallback retries": only the second degrades
    the run.
    """

    def test_no_sidecar_marks_the_verdict_not_configured(self) -> None:
        verdict = _failure_action(self._compiler(), ValueError("bad"), stage="s", attempt=1, max_attempts=3, transient=False)
        assert verdict.action is ErrorAction.SKIP
        assert verdict.from_model is False
        assert verdict.decision_state is DecisionState.NOT_CONFIGURED

    def test_unavailable_sidecar_rides_on_the_verdict(self) -> None:
        outcome = ErrorActionOutcome(state=DecisionState.UNAVAILABLE)
        with patch("kompend.compilation.flows.generation.segments.decide_error_action", return_value=outcome):
            verdict = _failure_action(self._compiler(), ValueError("bad"), stage="s", attempt=1, max_attempts=3, transient=True)
        assert verdict.action is ErrorAction.RETRY
        assert verdict.from_model is False
        assert verdict.decision_state is DecisionState.UNAVAILABLE

    def test_answered_verdict_marks_the_model(self) -> None:
        outcome = ErrorActionOutcome(state=DecisionState.ANSWERED, action=ErrorAction.RETRY)
        with patch("kompend.compilation.flows.generation.segments.decide_error_action", return_value=outcome):
            verdict = _failure_action(self._compiler(), ValueError("bad"), stage="s", attempt=1, max_attempts=3, transient=True)
        assert verdict.action is ErrorAction.RETRY
        assert verdict.from_model is True
        assert verdict.decision_state is DecisionState.ANSWERED

    def _compiler(self) -> MagicMock:
        compiler = MagicMock()
        compiler._config.decision = None
        compiler._config.llm.fallback_chain = []
        compiler._model = "test/model"
        return compiler


class TestUnjudgedDecisionTier:
    """A dead decision tier degrades the run instead of failing it.

    When every pass ends without a judgment (the tier never answered) and
    the budget is spent, the segment becomes a recorded hole: the run does
    not raise, and the segment is named. A request that dies on its own
    (no unjudged verdict anywhere) still fails loudly.
    """

    def test_unjudged_budget_becomes_a_hole_not_an_error(self, caplog: pytest.LogCaptureFixture) -> None:
        compiler = _compiler()
        agent = MagicMock()
        agent.run_with_messages.side_effect = TimeoutError("boom")
        with (
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=agent),
            patch(
                "kompend.compilation.flows.generation.segments.decide_error_action",
                return_value=ErrorActionOutcome(state=DecisionState.UNAVAILABLE),
            ),
            caplog.at_level(logging.INFO),
        ):
            nodes, _slugs, _progress, report = generate_all_pages_agentic(
                compiler,
                [{"name": "Listening Effort", "kind": "concept", "definition": "d"}],
                [[("a", "x" * 500)]],
                [],
                pinned_facts=[],
                known_titles=[],
            )
        assert nodes == []
        assert report.engaged is True
        assert report.unjudged == ("segment 1/1",)
        assert "without a decision-model judgment" in caplog.text
        assert "segment 1/1" in caplog.text

    def test_answered_give_up_still_fails_loudly(self) -> None:
        """The model spoke and the budget is spent: no hole, an error."""
        compiler = _compiler()
        agent = MagicMock()
        agent.run_with_messages.side_effect = TimeoutError("boom")
        outcome = ErrorActionOutcome(state=DecisionState.ANSWERED, action=ErrorAction.SKIP)
        with (
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=agent),
            patch("kompend.compilation.flows.generation.segments.decide_error_action", return_value=outcome),
            pytest.raises(LLMOutputError, match=r"produced no page\(s\)"),
        ):
            generate_all_pages_agentic(
                compiler,
                [{"name": "Listening Effort", "kind": "concept", "definition": "d"}],
                [[("a", "x" * 500)]],
                [],
                pinned_facts=[],
                known_titles=[],
            )

    def test_a_model_retry_on_a_wasted_session_earns_a_pass(self) -> None:
        """A tool-retry exhaustion is not a dead request, so RETRY means retry.

        Run ca5ed259: the tier answered "try again" and the flow ignored it,
        because only a transport failure honoured a model RETRY - the compile
        failed after fourteen hours on a segment that had answered every
        request.
        """
        compiler = _compiler()
        agent = MagicMock()
        agent.run_with_messages.side_effect = [RuntimeError("tool 'search_conversation_history' exceeded max retries"), (_page_output(), [])]
        outcome = ErrorActionOutcome(state=DecisionState.ANSWERED, action=ErrorAction.RETRY)
        with (
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=agent),
            patch("kompend.compilation.flows.generation.segments.decide_error_action", return_value=outcome),
        ):
            nodes, _slug_to_idx, _progress, _report = generate_all_pages_agentic(
                compiler,
                [{"name": "Listening Effort", "kind": "concept", "definition": "d"}],
                [[("a", "x" * 500)]],
                [],
                pinned_facts=[],
                known_titles=[],
            )

        assert agent.run_with_messages.call_count == 2
        assert [node.title for node in nodes] == ["Listening Effort"]

    def test_a_model_skip_on_a_wasted_session_is_a_hole(self, caplog: pytest.LogCaptureFixture) -> None:
        """The tier's deliberate stop costs the segment its page, not the run."""
        compiler = _compiler()
        agent = MagicMock()
        agent.run_with_messages.side_effect = RuntimeError("tool 'search_conversation_history' exceeded max retries")
        outcome = ErrorActionOutcome(state=DecisionState.ANSWERED, action=ErrorAction.SKIP)
        with (
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=agent),
            patch("kompend.compilation.flows.generation.segments.decide_error_action", return_value=outcome),
            caplog.at_level(logging.WARNING),
        ):
            nodes, _slug_to_idx, _progress, _report = generate_all_pages_agentic(
                compiler,
                [{"name": "Listening Effort", "kind": "concept", "definition": "d"}],
                [[("a", "x" * 500)]],
                [],
                pinned_facts=[],
                known_titles=[],
            )

        assert nodes == []
        assert "the decision model skipped it" in caplog.text
        assert "the run continues" in caplog.text


class _SpentBudget(LLMOutputError):
    """The session's request budget: the boundary's wrap of ``UsageLimitExceeded``."""

    def __init__(self) -> None:
        super().__init__("Agent failed for model 'test': request limit")
        self.__cause__ = UsageLimitExceeded("The next request would exceed the request_limit of 63.")


def _run_over_thread_segment(
    tmp_path: Path,
    segments: list[list[tuple[str, str]]],
) -> tuple[list[WikiNode], MagicMock]:
    """Run splittable segments against the over-thread setup; return nodes + agent."""
    compiler, store, budget = _over_thread_setup(tmp_path)
    agent = _answering_agent()
    with patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=agent):
        nodes, _slug_to_idx, _progress, _decision_report = generate_all_pages_agentic(
            compiler,
            [{"name": "attention", "kind": "concept", "importance": "high", "definition": "def"}],
            segments,
            [],
            pinned_facts=[],
            known_titles=[],
            budget=budget,
            step_store=store,
        )
    return nodes, agent


def _over_thread_setup(tmp_path: Path) -> tuple[TwoPhaseCompiler, SqliteStepStore, RequestBudget]:
    """A compiler, a seeded store, and a tight budget for the over-thread split.

    The store holds an interrupted segment-0 transcript whose thread dwarfs
    the window; the budget fits the segment content but not content plus
    the thread. Returns the compiler (resume enabled), the store, and the
    budget, so each test drives its own segment list through them.
    """
    compiler = _compiler()
    compiler._config.no_cache = False
    compiler._active_gen_deps = {"MODEL": "test/model", "EXTRACTIONS": "seed"}
    conversation = generation_conversation({"MODEL": "test/model"})
    store = SqliteStepStore(database=tmp_path / "steps.db")
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content="q" * 60_000)]),
        ModelResponse(parts=[TextPart(content="a" * 60_000)]),
    ]
    run_id = pass_run_id(unit_run_prefix(conversation, [("a.pdf", "x")], ["attention"]), 1, 1)

    async def _seed() -> None:
        await store.register_run(RunRecord(run_id=run_id, conversation_id=conversation))
        await store.save_snapshot(ContinuableSnapshot(run_id=run_id, step_index=1, messages=history, state="interrupted"))

    asyncio.run(_seed())
    window = ContextWindow(max_input=8192, max_output=4096, source=ContextSource.FALLBACK)
    budget = RequestBudget(window=window, reserved={"system": 1000}, utilization=LLMConfig().request_utilization)
    return compiler, store, budget


def _extraction_set() -> ExtractionSet:
    ext_set = ExtractionSet()
    ext_set.add(
        Extraction(
            source="src.pdf",
            concepts=[Concept(name="Listening Effort", definition="The effort to understand speech.")],
        )
    )
    return ext_set


def _spent_budget(*args: object, **kwargs: object) -> GenerationOutput:
    raise _SpentBudget()


def _paired(
    fn: Callable[..., GenerationOutput],
) -> Callable[..., tuple[GenerationOutput, list[ModelMessage]]]:
    """Adapt a pass side effect to the ``(output, messages)`` pair the flow unpacks."""

    def wrapped(*args: object, **kwargs: object) -> tuple[GenerationOutput, list[ModelMessage]]:
        return fn(*args, **kwargs), []

    return wrapped


def _three_concepts() -> ExtractionSet:
    """Three unrelated concepts, all owned by one unit."""
    ext_set = ExtractionSet()
    ext_set.add(
        Extraction(
            source="src.pdf",
            concepts=[
                Concept(name="Listening Effort", definition="The effort to understand speech."),
                Concept(name="Codec Gain", definition="A scaling factor applied before quantisation."),
                Concept(name="Packet Loss", definition="A frame that never arrives."),
            ],
        )
    )
    return ext_set


def _chunks(count: int = 3) -> list[ResolvedChunk]:
    return [
        ResolvedChunk(
            chunk=Chunk(
                id=f"chunk_{i:03d}",
                text=f"Content for chunk {i}.",
                element_types=[ElementType.TEXT],
                source_elements=[0],
                heading_context="Section 1",
            ),
        )
        for i in range(count)
    ]


def _compiler(*, budget: BudgetConfig | None = None) -> TwoPhaseCompiler:
    vault = make_tmp_vault()
    config = PipelineConfig(
        source_dir=vault / "sources",
        output_dir=vault / "wiki",
        llm=LLMConfig(default_model="ollama/test", vlm_model="vlm"),
        embedding=EmbeddingConfig(model="hash"),
        budget=budget or BudgetConfig(),
    )
    config.no_cache = True
    return TwoPhaseCompiler(config=config)


def _fake_index() -> tuple[MagicMock, list[MagicMock]]:
    """A stand-in source index that records whether its run released it."""
    index = MagicMock()
    closed: list[MagicMock] = []
    index.close.side_effect = lambda: closed.append(index)
    return index, closed


def _answering_agent() -> MagicMock:
    agent = MagicMock()
    agent.run_with_messages.return_value = (_page_output(), [])
    return agent


def _page_output(title: str = "Listening Effort") -> GenerationOutput:
    return GenerationOutput(
        pages=[GenerationPage(title=title, content="The effort to understand speech.", provenance=["sources/src.pdf"])],
    )


def _two_concept_extraction_set() -> ExtractionSet:
    """Two concepts in two sources, so each segment owns one of them."""
    ext_set = ExtractionSet()
    ext_set.add(
        Extraction(
            source="first.pdf",
            concepts=[Concept(name="Listening Effort", definition="The effort to understand speech.")],
        )
    )
    ext_set.add(
        Extraction(
            source="second.pdf",
            concepts=[Concept(name="Rainfall Accumulation", definition="The depth of rain over time.")],
        )
    )
    return ext_set


def _entity_extraction_set(entity_type: str, *, sources: int) -> ExtractionSet:
    ext_set = ExtractionSet()
    for index in range(sources):
        ext_set.add(
            Extraction(
                source=f"src{index}.pdf",
                entities=[Entity(name=f"FUN_{entity_type.upper()}", type=entity_type, context="mention")],
            )
        )
    return ext_set

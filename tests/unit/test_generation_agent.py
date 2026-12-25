"""Tests for the generation agents and their prompt/kind plumbing.

Covers the agentic generation agent's tool registration plus the
generation deps and page-kind helpers. No LLM is contacted.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

import pytest
from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.messages import ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.compaction import ClearToolResults, TieredCompaction

from kompend.agents.base.context import resolve_context_capability
from kompend.agents.context_manager import GrowthGatedCompaction
from kompend.agents.generation import AgenticGenerationAgent, make_agentic_generation_agent
from kompend.agents.types import ToolGenerationDeps
from kompend.compilation.concept_broker import ConceptBroker
from kompend.compilation.flows.generation import _allowed_kind, _categories_block, _resolve_page_kind
from kompend.compilation.flows.generation.evidence import build_evidence_pack
from kompend.compilation.gen_tools import fetch_concepts, read_segment, save_page
from kompend.compilation.schema import GenerationPage
from kompend.compilation.step_recovery import extract_saved_pages
from kompend.core.config._configs import ContextManagerPreset


class TestGenerationAgentConstruction:
    def test_agentic_agent_registers_gen_tools(self) -> None:
        """The agentic generation agent must expose the segment, search and title tools.

        Regression: the ``tools`` field was never passed to the pydantic-ai
        ``Agent`` constructor, so the model had no tools and generated pages
        from memory instead of fetching the concept list (leaving every
        assigned concept uncovered).
        """
        agent = make_agentic_generation_agent(model_string="ollama/gpt-oss:20b")
        built = agent._build_agent()
        assert sorted(built._function_toolset.tools.keys()) == [
            "fetch_concepts",
            "list_known_titles",
            "read_segment",
            "read_source_window",
            "save_page",
            "search_sources",
        ]


class TestOneCompactionStack:
    def test_the_harness_adds_no_second_stack_or_clamp(self) -> None:
        agent = make_agentic_generation_agent(model_string="ollama/gpt-oss:20b", context_window=8192)
        names = {type(capability).__name__ for capability in agent.extra_capabilities}

        assert "SlidingWindowCompaction" not in names
        assert "ClampOversizedMessages" not in names


class TestGenerationProtectsItsWorkingSet:
    def test_the_concept_batch_and_segment_windows_survive_clearing(self) -> None:
        """The fetch result is served once; a cleared batch cannot come back.

        Regression (f5ac3c38): clearing the batch and the source windows made
        the model re-read the segment and spend a pass's request budget on
        recovery, writing no page at all.
        """
        agent = make_agentic_generation_agent(
            model_string="ollama/gpt-oss:20b",
            context_window=8192,
            context_manager=ContextManagerPreset.DEFAULT,
        )
        capability = resolve_context_capability(agent, TestModel())

        assert isinstance(capability, GrowthGatedCompaction)
        tiered = capability.strategy
        assert isinstance(tiered, TieredCompaction)
        clear = tiered.tiers[0]
        assert isinstance(clear, ClearToolResults)
        assert clear.exclude_tools == frozenset({"fetch_concepts", "read_segment"})


class TestGenerationResearchPlan:
    def test_the_research_share_is_taken_from_the_pass_plan(self) -> None:
        """One figure prices a pass: the request budget the agent planned itself."""
        agent = make_agentic_generation_agent(model_string="ollama/gpt-oss:20b")
        broker = MagicMock()
        broker.remaining.return_value = 13
        deps = ToolGenerationDeps(source_id="seg", concept_broker=broker)

        limits = agent._usage_limits_for(deps)  # noqa: SLF001
        assert limits is not None
        assert agent.request_budget_for(deps) == limits.request_limit

    def test_an_unbounded_pass_has_no_figure_to_share(self) -> None:
        agent = make_agentic_generation_agent(model_string="ollama/gpt-oss:20b")

        assert agent.request_budget_for(ToolGenerationDeps(source_id="seg")) is None


class TestGenerationUsageLimits:
    def test_the_concept_turn_cost_is_not_granularity_dependent(self) -> None:
        """A longer topic page costs output tokens, not turns.

        Measured over 14 finished units at ``topic`` granularity: write-and-read
        work is 1.0-1.4 requests per page; the spread up to ~5 per page is
        corpus research, which ``generation_research_share`` bounds separately.
        Raising this figure for topic pages would hand the extra turns to
        research instead of the page, so the policy is pinned here on purpose:
        change it only with a new measurement.
        """
        assert AgenticGenerationAgent.requests_per_concept == 4

    def test_request_limit_scales_with_segment_concepts(self) -> None:
        """A 12-concept pass must not die on pydantic-ai's implicit 50 requests."""
        agent = make_agentic_generation_agent(model_string="ollama/gpt-oss:20b")
        broker = MagicMock()
        broker.remaining.return_value = 12
        deps = ToolGenerationDeps(source_id="seg", concept_broker=broker)

        limits = agent._usage_limits_for(deps)  # noqa: SLF001

        assert limits is not None
        assert limits.request_limit is not None
        assert limits.request_limit > 50
        assert limits.request_limit >= 12 * agent.requests_per_concept


class TestReadSegmentWindow:
    async def test_windows_page_through_the_whole_segment(self) -> None:
        text = "0123456789" * 9
        deps = ToolGenerationDeps(source_content=text, source_id="seg", source_window_chars=30)
        ctx = cast("RunContext[ToolGenerationDeps]", SimpleNamespace(deps=deps))

        first = await read_segment(ctx)
        assert first.startswith(text[:30])
        assert "offset=30" in first

        second = await read_segment(ctx, offset=30)
        assert "offset=60" in second

        third = await read_segment(ctx, offset=60)
        assert "offset=" not in third
        assert third == text[60:90]

    async def test_zero_window_serves_the_whole_segment(self) -> None:
        deps = ToolGenerationDeps(source_content="small", source_id="seg", source_window_chars=0)

        ctx = cast("RunContext[ToolGenerationDeps]", SimpleNamespace(deps=deps))
        assert await read_segment(ctx) == "small"


class TestPageKinds:
    """Category taxonomy: mandatory kinds, configured extras, coercion."""

    def test_generation_page_defaults_to_concept(self) -> None:
        page = GenerationPage(title="T", content="c")
        assert page.kind == "concept"

    def test_generation_page_accepts_any_kind(self) -> None:
        # The schema is permissive; strict validation happens at node creation.
        assert GenerationPage(title="T", content="c", kind="entity").kind == "entity"

    def test_allowed_kind_accepts_mandatory_and_extras(self) -> None:
        assert _allowed_kind("concept", {}) == "concept"
        assert _allowed_kind("entity", {}) == "entity"
        assert _allowed_kind("summary", {}) == "summary"
        assert _allowed_kind("comparison", {}) == "comparison"
        assert _allowed_kind("procedure", {"procedure": "how-to"}) == "procedure"

    def test_allowed_kind_falls_back_to_concept(self) -> None:
        assert _allowed_kind("garbage", {}) == "concept"
        assert _allowed_kind("procedure", {}) == "concept"  # extra not configured

    def test_categories_block_renders_instructions(self) -> None:
        block = _categories_block({"procedure": "how-to pages.", "case-study": "worked example."})
        assert '- "procedure" — how-to pages' in block
        assert '- "case-study" — worked example' in block

    def test_categories_block_empty_for_no_extras(self) -> None:
        assert _categories_block({}) == ""


class TestResolvePageKind:
    """Pre-assigned kinds are enforced; model latitude kept everywhere else."""

    def test_preassigned_entity_wins_over_model_label(self) -> None:
        preassigned = {"itu t": "entity"}
        # Whatever the model emitted, a pre-assigned page keeps kind=entity.
        assert _resolve_page_kind("concept", "ITU-T", preassigned, {}) == "entity"
        assert _resolve_page_kind("procedure", "itu t", preassigned, {"procedure": "x"}) == "entity"

    def test_preassigned_matches_by_normalized_key(self) -> None:
        # Title formatting does not matter; normalize_concept_key folds it.
        assert _resolve_page_kind("summary", "ITU T", {"itu t": "entity"}, {}) == "entity"

    def test_non_preassigned_honours_model_kind(self) -> None:
        assert _resolve_page_kind("summary", "Overview", {}, {}) == "summary"
        assert _resolve_page_kind("procedure", "How-to", {}, {"procedure": "x"}) == "procedure"

    def test_non_preassigned_invalid_kind_falls_back(self) -> None:
        assert _resolve_page_kind("garbage", "Random", {}, {}) == "concept"


class TestPageLevelSaveTool:
    """save_page validates and keeps one page per call; siblings survive."""

    async def test_saves_valid_page_without_final_batch(self) -> None:
        deps = ToolGenerationDeps(source_id="seg")
        ctx = cast("RunContext[ToolGenerationDeps]", SimpleNamespace(deps=deps))
        result = await save_page(
            ctx,
            title="Listening Effort",
            content="The effort needed to understand speech [sources/a.pdf].",
            provenance=["sources/a.pdf"],
        )
        assert result.startswith("Saved page")
        assert [p.title for p in deps.saved_pages] == ["Listening Effort"]

    async def test_rejected_placeholder_leaves_valid_sibling_saved(self) -> None:
        deps = ToolGenerationDeps(source_id="seg")
        ctx = cast("RunContext[ToolGenerationDeps]", SimpleNamespace(deps=deps))
        await save_page(
            ctx,
            title="Good Page",
            content="Content [sources/a.pdf].",
            provenance=["sources/a.pdf"],
        )
        with pytest.raises(ModelRetry):
            await save_page(ctx, title="Bad Page", content="No citation", provenance=[])
        assert [p.title for p in deps.saved_pages] == ["Good Page"]

    async def test_fetch_concepts_attaches_compact_context(self) -> None:

        broker = ConceptBroker([{"name": "Listening Effort", "definition": "d"}], num_callers=1)
        deps = ToolGenerationDeps(
            source_id="seg_0",
            concept_broker=broker,
            evidence_by_concept={"listening effort": "Concept: Listening Effort\n- [sources/a.pdf @ chars 0-10] hearing aid effort"},
        )
        ctx = cast("RunContext[ToolGenerationDeps]", SimpleNamespace(deps=deps))
        payload = await fetch_concepts(ctx, limit=5)
        assert "listening effort" in payload.lower()
        assert "sources/a.pdf" in payload


class TestEvidencePack:
    def test_picks_relevant_passage_with_source_and_offset(self) -> None:
        pack = build_evidence_pack(
            [{"name": "Listening Effort", "definition": "effort to understand speech", "sources": ["a.pdf"]}],
            [
                ("sources/a.pdf", "Unrelated preface about calendars and weather. " * 4),
                ("sources/b.pdf", "Listening effort in hearing aids is measured with subjective scales. " * 4),
            ],
            window_chars=200,
        )
        assert "Listening Effort" in pack["listening effort"]
        assert "sources/b.pdf" in pack["listening effort"]
        assert "@ chars" in pack["listening effort"]

    def test_evidence_pack_includes_related_concept_briefs(self) -> None:
        pack = build_evidence_pack(
            [
                {"name": "Listening Effort", "definition": "effort to understand speech"},
                {"name": "Listening Effort Prediction Model", "definition": "model predicting listening effort"},
            ],
            [("sources/a.pdf", "Listening effort is the mental effort needed to understand speech.")],
        )
        assert "Related concept briefs" in pack["listening effort"]
        assert "Listening Effort Prediction Model" in pack["listening effort"]

    def test_transcript_saved_pages_replay_only_successful_calls(self) -> None:
        ok_args = {
            "title": "Listening Effort",
            "content": "Text [sources/a.pdf].",
            "provenance": ["sources/a.pdf"],
            "related": [],
            "kind": "concept",
            "slug": "listening-effort",
        }
        messages = [
            ModelResponse(parts=[ToolCallPart(tool_name="save_page", args=ok_args, tool_call_id="ok1")]),
            ModelRequest(parts=[ToolReturnPart(tool_name="save_page", content="Saved page 'Listening Effort'.", tool_call_id="ok1")]),
            ModelResponse(parts=[ToolCallPart(tool_name="save_page", args={"title": "Bad"}, tool_call_id="bad1")]),
            ModelRequest(parts=[ToolReturnPart(tool_name="save_page", content="Rejected", tool_call_id="bad1")]),
        ]
        pages = extract_saved_pages(messages)
        assert [p.title for p in pages] == ["Listening Effort"]

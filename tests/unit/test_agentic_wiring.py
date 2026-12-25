"""Tests for restored agentic agent wiring (0iv2.5 / .6 / .10).

Regression guard for commit ``d443c583``, which dropped the
``make_agentic_*`` factory shims for the query agent. Each
agent survived with class + tools + prompt, but with no
factory and no construction site — the same double bug distill had. The
system prompts still instruct the model to call tools, so each factory must
register exactly the tools its prompt declares.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import cast

import pytest
from pydantic_ai import RunContext

from kompend.agents.distill import make_distill_agent
from kompend.agents.generation import make_agentic_generation_agent
from kompend.agents.query import make_query_agent
from kompend.agents.remediate import make_remediation_agent
from kompend.agents.types import (
    DistillAgentDeps,
    DistillGroup,
    QueryAgentDeps,
    RemediationDeps,
    ToolGenerationDeps,
    VerificationClaim,
    VerificationDeps,
)
from kompend.agents.verification import make_verification_agent
from kompend.compilation.concept_broker import ConceptBroker
from kompend.compilation.query_tools import read_page, search_wiki
from kompend.compilation.two_phase import TwoPhaseCompiler
from kompend.core.pipeline.config import EmbeddingConfig, LLMConfig, PipelineConfig
from kompend.core.pipeline.orchestrator import build_pipeline
from kompend.lint.gap_broker import GapBroker
from kompend.llm.context_window import ContextSource, ContextWindow
from tests.conftest import make_tmp_vault

# NOTE: system-prompt-tools == registered-tools is guarded centrally for every
# agent in tests/unit/test_agent_templates.py; only the per-agent tool lists
# remain here.


@dataclass
class _Hit:
    article_id: str
    title: str
    content: str
    figures: list = field(default_factory=list)


@dataclass
class _FakeRetriever:
    """Minimal QuerySearchProtocol stand-in — raw hits only, no LLM."""

    pages: dict[str, str]

    def search(
        self,
        query: str,
        top_k: int,
        *,
        tags_all: object = None,
        tags_dnf: object = None,
        attributes_all: object = None,
        attribute_keys: object = None,
    ) -> list[_Hit]:  # noqa: ARG002
        return [_Hit(article_id=slug, title=slug.title(), content=body) for slug, body in list(self.pages.items())[:top_k]]

    def read_page(self, slug: str) -> str | None:
        return self.pages.get(slug)


@dataclass
class _Ctx:
    deps: QueryAgentDeps


class TestCompilerBackendSelection:
    """knox-m83i.4: there is no compiler selection - the two-phase compiler is the only backend."""

    def test_build_pipeline_builds_the_two_phase_compiler(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "kompend.core.pipeline.stages.factory.discover_context_window",
            lambda *a, **k: ContextWindow(max_input=8192, max_output=2048, source=ContextSource.FALLBACK),
        )
        pipeline = build_pipeline(self._config())
        assert isinstance(pipeline.compiler, TwoPhaseCompiler)

    def _config(self) -> PipelineConfig:
        return PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="ollama/gpt-oss:20b", vlm_model="vlm"),
            embedding=EmbeddingConfig(model="hash"),
        )


class TestDistillAgentUsageLimits:
    """Regression: pydantic-ai's implicit default caps a run at 50 requests.

    A multi-group distill session spends ~3 requests per group
    (get_group + save_page + slack) plus a fixed closing cost, so runs with
    >16 groups died with "request_limit of 50" instead of distilling
    (32 tag groups in one run). A one-group session was then budgeted at exactly
    its own cost — and once the retry budgets were configured (four output
    retries) the closing turn plus the first retry fell off the end again
    ("request_limit of 6", a distill session with one group). Retry capacity is
    therefore added to the plan, never hidden in the headroom fraction.
    """

    _DEFAULT_RETRY_ALLOWANCE = 4

    def test_request_limit_scales_with_group_count(self) -> None:
        agent = make_distill_agent(model_string="ollama/gpt-oss:20b")
        groups = [DistillGroup(tag=f"t{i}", notes=[]) for i in range(32)]
        deps = DistillAgentDeps(groups=groups, source_id="distill-all")
        limits = agent._usage_limits_for(deps)  # noqa: SLF001
        assert limits is not None
        assert limits.request_limit == math.ceil((32 * 3 + 2 + self._DEFAULT_RETRY_ALLOWANCE) * 1.1)  # 112

    def test_headroom_params_are_overridable(self) -> None:
        agent = make_distill_agent(model_string="ollama/gpt-oss:20b")
        groups = [DistillGroup(tag=f"t{i}", notes=[]) for i in range(10)]
        deps = DistillAgentDeps(groups=groups, source_id="distill-all")
        limits = agent._usage_limits_for(deps, requests_per_group=2, headroom_frac=1.0)  # noqa: SLF001
        assert limits is not None
        assert limits.request_limit == 10 * 2 + 2 + self._DEFAULT_RETRY_ALLOWANCE  # 26

    def test_single_group_session_covers_its_own_closing_turn(self) -> None:
        agent = make_distill_agent(model_string="ollama/gpt-oss:20b")
        deps = DistillAgentDeps(groups=[DistillGroup(tag="dll", notes=[])], source_id="distill-all")
        limits = agent._usage_limits_for(deps)  # noqa: SLF001
        assert limits is not None
        assert limits.request_limit == math.ceil((1 * 3 + 2 + self._DEFAULT_RETRY_ALLOWANCE) * 1.1)  # 10

    def test_session_overhead_is_overridable(self) -> None:
        agent = make_distill_agent(model_string="ollama/gpt-oss:20b")
        deps = DistillAgentDeps(groups=[DistillGroup(tag="dll", notes=[])], source_id="distill-all")
        limits = agent._usage_limits_for(deps, headroom_frac=1.0, session_overhead=0)  # noqa: SLF001
        assert limits is not None
        assert limits.request_limit == 3 + self._DEFAULT_RETRY_ALLOWANCE  # 7

    def test_retry_budgets_are_added_to_the_plan(self) -> None:
        """A session with retries configured must be able to spend them.

        one run: one tag group, ``agentic_output_retries = 4`` — the session
        aborted with "request_limit of 6" after its first rejected output.
        """
        llm = LLMConfig(default_model="ollama/gpt-oss:20b", vlm_model="vlm", tool_retries=3, agentic_output_retries=4)
        agent = make_distill_agent(model_string="ollama/gpt-oss:20b", llm=llm)
        deps = DistillAgentDeps(groups=[DistillGroup(tag="dll", notes=[])], source_id="distill-all")
        limits = agent._usage_limits_for(deps)  # noqa: SLF001
        assert limits is not None
        assert limits.request_limit == math.ceil((1 * 3 + 2 + 3 + 4) * 1.1)  # 14

    def test_configured_requests_per_group_raises_the_budget(self) -> None:
        """``budget.distill_requests_per_group`` reaches the derived limit."""
        agent = make_distill_agent(model_string="ollama/gpt-oss:20b", requests_per_group=5)
        deps = DistillAgentDeps(groups=[DistillGroup(tag="dll", notes=[])], source_id="distill-all")
        limits = agent._usage_limits_for(deps)  # noqa: SLF001
        assert limits is not None
        assert limits.request_limit == math.ceil((1 * 5 + 2 + self._DEFAULT_RETRY_ALLOWANCE) * 1.1)  # 13


class TestQueryAgentWiring:
    def test_factory_registers_session_tools_with_a_surface(self) -> None:
        agent = make_query_agent(model_string="ollama/gpt-oss:20b", retriever=_FakeRetriever(pages={}))
        built = agent._build_agent()
        assert sorted(built._function_toolset.tools.keys()) == ["add_finding", "get_figures", "get_tables", "read_page", "search_wiki"]

    def test_factory_registers_no_tools_without_a_surface(self) -> None:
        agent = make_query_agent(model_string="ollama/gpt-oss:20b")
        assert agent.tools == []

    def test_factory_injects_harness_capabilities(self) -> None:
        agent = make_query_agent(model_string="ollama/gpt-oss:20b", context_window=8192)
        assert agent.extra_capabilities


class TestQueryToolsReturnRealContent:
    async def test_search_wiki_returns_retrieved_hits(self) -> None:
        deps = QueryAgentDeps(question="q", sub_questions=[], retriever=_FakeRetriever({"target": "Target body text"}))
        out = await search_wiki(_ctx(deps), "Target", top_k=5)
        assert "Target body text" in out
        assert "target" in out

    async def test_search_wiki_empty_result_is_explicit(self) -> None:
        deps = QueryAgentDeps(question="q", sub_questions=[], retriever=_FakeRetriever({}))
        out = await search_wiki(_ctx(deps), "nothing", top_k=5)
        assert "No wiki pages matched" in out

    async def test_read_page_returns_body_or_not_found(self) -> None:
        deps = QueryAgentDeps(question="q", sub_questions=[], retriever=_FakeRetriever({"a": "A body"}))
        assert await read_page(_ctx(deps), "a") == "A body"
        assert "Page not found" in await read_page(_ctx(deps), "missing")


class TestOtherAgenticSessionLimits:
    """Regression: every multi-turn session must budget its own work.

    Only the distiller derived a request budget; the other session agents
    inherited pydantic-ai's implicit 50-request cap, which aborts a generation
    segment with ~16+ concepts, a verification run with ~16+ claims, or a
    large document's context pass mid-work. They now all use the shared
    ``KompendAgentBase._session_limits`` formula.
    """

    #: ``_DEFAULT_RETRIES`` with no ``llm`` - a bare int sets both categories.
    _RETRIES = 4

    def test_verification_budget_scales_with_claims(self) -> None:
        agent = make_verification_agent(model_string="ollama/gpt-oss:20b")
        claims = [VerificationClaim(id=i, text=f"claim {i}") for i in range(20)]
        limits = agent._usage_limits_for(VerificationDeps(claims=claims))  # noqa: SLF001
        assert limits is not None
        assert limits.request_limit == math.ceil((20 * 3 + 2 + self._RETRIES) * 1.1)  # 73

    def test_remediation_budget_follows_the_remaining_queue(self) -> None:
        agent = make_remediation_agent(model_string="ollama/gpt-oss:20b")
        broker = GapBroker([{"name": f"gap-{i}"} for i in range(4)])
        deps = RemediationDeps(gaps=broker)
        limits = agent._usage_limits_for(deps)  # noqa: SLF001
        assert limits is not None
        assert limits.request_limit == math.ceil((4 * 3 + 2 + self._RETRIES) * 1.1)  # 20

        broker.fetch("remediation", limit=2)
        later = agent._usage_limits_for(deps)  # noqa: SLF001
        assert later is not None
        assert later.request_limit == math.ceil((2 * 3 + 2 + self._RETRIES) * 1.1)  # 14

    def test_generation_budget_follows_the_segment_slice(self) -> None:
        agent = make_agentic_generation_agent(model_string="ollama/gpt-oss:20b")
        broker = ConceptBroker([{"name": f"concept-{i}"} for i in range(9)], num_callers=3)
        deps = ToolGenerationDeps(source_id="seg_0", concept_broker=broker)
        limits = agent._usage_limits_for(deps)  # noqa: SLF001
        assert limits is not None
        assert limits.request_limit == math.ceil((3 * 4 + 2 + self._RETRIES) * 1.1)  # 20

    def test_generation_without_a_broker_keeps_the_default(self) -> None:
        agent = make_agentic_generation_agent(model_string="ollama/gpt-oss:20b")
        assert agent._usage_limits_for(ToolGenerationDeps(source_id="seg_0")) is None  # noqa: SLF001


def _ctx(deps: QueryAgentDeps) -> RunContext[QueryAgentDeps]:
    return cast("RunContext[QueryAgentDeps]", _Ctx(deps))

"""Tests for restored agentic agent wiring (0iv2.5 / .6 / .10).

Regression guard for commit ``d443c583``, which dropped the
``make_agentic_*`` factory shims for the summarizer, context-chunk, and
query agents. Each agent survived with class + tools + prompt, but with no
factory and no construction site — the same double bug distill had. The
system prompts still instruct the model to call tools, so each factory must
register exactly the tools its prompt declares.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, cast

import pytest
from pydantic_ai import RunContext
from pydantic_ai_harness.memory import MemoryStore

from kompend.agents.base.context import default_trigger_fraction
from kompend.agents.context import ContextContract, ContextShape, session_history_chars
from kompend.agents.context_chunk import ContextChunkAgent, make_context_chunk_agent
from kompend.agents.distill import make_distill_agent
from kompend.agents.generation import make_agentic_generation_agent
from kompend.agents.query import make_query_agent
from kompend.agents.remediate import make_remediation_agent
from kompend.agents.summarizer import DirectSummarizerAgent, SummarizerAgent, make_summarizer_agent
from kompend.agents.types import (
    ContextChunk,
    ContextChunkDeps,
    DistillAgentDeps,
    DistillGroup,
    QueryAgentDeps,
    RemediationDeps,
    SummarizerDeps,
    SummaryNode,
    ToolGenerationDeps,
    VerificationClaim,
    VerificationDeps,
)
from kompend.agents.vault_memory import DirectoryMemoryStore
from kompend.agents.verification import make_verification_agent
from kompend.chunking.contextual import ContextualEnricher
from kompend.compilation.concept_broker import ConceptBroker
from kompend.compilation.context_chunk_tools import next_chunk
from kompend.compilation.query_tools import read_page, search_wiki
from kompend.compilation.two_phase import TwoPhaseCompiler
from kompend.compilation.wicer import WiCERCompiler
from kompend.core.config._configs import BudgetConfig, LlmMemoryStore, SearchConfig, SearchContextualConfig
from kompend.core.models import Chunk, ChunkNode, ChunkTree, DocumentElement, ElementType, ParsedDocument
from kompend.core.pipeline.config import Compiler, EmbeddingConfig, LLMConfig, PipelineConfig
from kompend.core.pipeline.orchestrator import build_pipeline
from kompend.lint.gap_broker import GapBroker
from kompend.llm.context_window import ContextSource, ContextWindow
from kompend.llm.request_budget import RequestBudget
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


@dataclass
class _ChunkCtx:
    deps: ContextChunkDeps


class _MemoryCapability(Protocol):
    """Test-visible surface of the harness Memory capability (untyped upstream)."""

    store: MemoryStore
    agent_name: str


class TestCompilerBackendSelection:
    """knox-yedl.1: whole-corpus WiCER is experimental, not a selectable backend.

    The normal compile path builds the two-phase compiler; ``compiler =
    "wicer"`` is refused without the explicit experimental consent flag,
    because a new pin set changes the generation conversation id and
    invalidates every finished transcript.
    """

    def test_graph_backend_is_the_two_phase_compiler(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "kompend.core.pipeline.stages.factory.discover_context_window",
            lambda *a, **k: ContextWindow(max_input=8192, max_output=2048, source=ContextSource.FALLBACK),
        )
        pipeline = build_pipeline(self._config(compiler=Compiler.GRAPH))
        assert isinstance(pipeline.compiler, TwoPhaseCompiler)

    def test_wicer_backend_without_the_flag_is_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "kompend.core.pipeline.stages.factory.discover_context_window",
            lambda *a, **k: ContextWindow(max_input=8192, max_output=2048, source=ContextSource.FALLBACK),
        )
        with pytest.raises(ValueError, match="kompend refine"):
            build_pipeline(self._config(compiler=Compiler.WICER))

    def test_wicer_backend_with_the_flag_builds_the_loop(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "kompend.core.pipeline.stages.factory.discover_context_window",
            lambda *a, **k: ContextWindow(max_input=8192, max_output=2048, source=ContextSource.FALLBACK),
        )
        pipeline = build_pipeline(self._config(compiler=Compiler.WICER, experimental_wicer_whole_corpus=True))
        assert isinstance(pipeline.compiler, WiCERCompiler)

    def _config(self, compiler: Compiler, *, experimental_wicer_whole_corpus: bool = False) -> PipelineConfig:
        return PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="ollama/gpt-oss:20b", vlm_model="vlm"),
            embedding=EmbeddingConfig(model="hash"),
            compiler=compiler,
            experimental_wicer_whole_corpus=experimental_wicer_whole_corpus,
        )


class TestSummarizerAgentWiring:
    def test_factory_registers_prompt_declared_tools(self) -> None:
        agent = make_summarizer_agent(model_string="ollama/gpt-oss:20b")
        built = agent._build_agent()
        assert sorted(built._function_toolset.tools.keys()) == ["next_node", "summarize_node"]

    def test_factory_injects_harness_capabilities(self) -> None:
        agent = make_summarizer_agent(model_string="ollama/gpt-oss:20b", context_window=8192)
        assert agent.extra_capabilities

    def test_build_pipeline_wires_the_summarizer_session(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Regression: NodeSummarizer was built without `agent=`, so every
        summary silently fell back to the extractive path (0iv2.6).
        """
        monkeypatch.setattr(
            "kompend.core.pipeline.stages.factory.discover_context_window",
            lambda *a, **k: ContextWindow(max_input=8192, max_output=2048, source=ContextSource.FALLBACK),
        )
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="ollama/gpt-oss:20b", vlm_model="vlm"),
            embedding=EmbeddingConfig(model="hash"),
            compiler=Compiler.GRAPH,
        )
        pipeline = build_pipeline(config)
        assert pipeline.summarizer is not None
        assert isinstance(pipeline.summarizer._agent, SummarizerAgent)  # noqa: SLF001

    def test_build_pipeline_wires_the_fallback_chain(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The chain of fallback models reaches the summarizer.

        A payload the primary model refuses is raised after the response, so
        the agent's own failover never sees it (run 9df83a8a: 11 nodes
        dropped at 25-35 minutes each). The chain is asked explicitly, so
        the pipeline has to hand it over.
        """
        monkeypatch.setattr(
            "kompend.core.pipeline.stages.factory.discover_context_window",
            lambda *a, **k: ContextWindow(max_input=8192, max_output=2048, source=ContextSource.FALLBACK),
        )
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(
                default_model="ollama/gpt-oss:20b",
                vlm_model="vlm",
                fallback_chain=["ollama/second", "ollama/third"],
            ),
            embedding=EmbeddingConfig(model="hash"),
            compiler=Compiler.GRAPH,
        )
        pipeline = build_pipeline(config)
        assert pipeline.summarizer is not None
        assert [agent.model_string for agent in pipeline.summarizer._fallback_agents] == [  # noqa: SLF001
            "ollama/second",
            "ollama/third",
        ]

    def test_build_pipeline_passes_summary_requests_per_node(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "kompend.core.pipeline.stages.factory.discover_context_window",
            lambda *a, **k: ContextWindow(max_input=8192, max_output=2048, source=ContextSource.FALLBACK),
        )
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="ollama/gpt-oss:20b", vlm_model="vlm"),
            embedding=EmbeddingConfig(model="hash"),
            compiler=Compiler.GRAPH,
            budget=BudgetConfig(summary_requests_per_node=5),
        )
        pipeline = build_pipeline(config)
        assert pipeline.summarizer is not None
        assert isinstance(pipeline.summarizer._agent, SummarizerAgent)  # noqa: SLF001
        assert pipeline.summarizer._agent.requests_per_node == 5  # noqa: SLF001

    def test_the_summary_payload_uses_the_configured_utilization(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The payload budget starts from the utilization-scaled content budget.

        90k tokens at utilization 0.9 is 167,867 chars, not the 186,520 chars
        of the full content budget; the history bound below the compaction
        trigger then caps it further.
        """
        window = ContextWindow(max_input=90_000, max_output=90_000, source=ContextSource.SERVER)
        monkeypatch.setattr(
            "kompend.core.pipeline.stages.factory.discover_context_window",
            lambda *a, **k: window,
        )
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="ollama/gpt-oss:20b", vlm_model="vlm", request_utilization=0.9),
            embedding=EmbeddingConfig(model="hash"),
            compiler=Compiler.GRAPH,
        )
        pipeline = build_pipeline(config)
        assert pipeline.summarizer is not None

        utilization_chars = RequestBudget(window=window, utilization=0.9).content_chars(config.llm.default_chars_per_token)
        assert utilization_chars == 167_867
        assert utilization_chars < 186_520
        expected = min(
            utilization_chars,
            session_history_chars(
                ContextContract(stage="test:session", shape=ContextShape.SESSION, window=window),
                chars_per_token=config.llm.default_chars_per_token,
                trigger_fraction=default_trigger_fraction(),
            ),
        )
        policy = pipeline.summarizer._session_policy  # noqa: SLF001
        assert policy is not None
        assert policy.payload_chars == expected

    def test_the_pipeline_summarizer_has_no_notebook(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The pipeline builds the tool-less summarizer, so there is no notebook
        capability to point at a store: one request per window needs none.
        """
        monkeypatch.setattr(
            "kompend.core.pipeline.stages.factory.discover_context_window",
            lambda *a, **k: ContextWindow(max_input=8192, max_output=2048, source=ContextSource.FALLBACK),
        )
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="ollama/gpt-oss:20b", vlm_model="vlm", agent_memory=True, memory_store=LlmMemoryStore.VAULT),
            embedding=EmbeddingConfig(model="hash"),
            compiler=Compiler.GRAPH,
        )
        pipeline = build_pipeline(config)
        assert pipeline.summarizer is not None
        agent = pipeline.summarizer._agent  # noqa: SLF001
        assert isinstance(agent, DirectSummarizerAgent)
        assert not any(cap.__class__.__name__ == "Memory" for cap in agent.extra_capabilities)

    def test_vault_store_gates_the_notebook(self, tmp_path_factory: pytest.TempPathFactory) -> None:
        """``memory_store = "vault"`` backs the tool session with the vault's
        agent-memory store (the session store keeps it in process).
        """
        memory_dir = tmp_path_factory.mktemp("memory")

        session_agent = make_summarizer_agent(
            "ollama/gpt-oss:20b",
            llm=LLMConfig(default_model="ollama/gpt-oss:20b", vlm_model="vlm", memory_store=LlmMemoryStore.SESSION),
            memory_dir=memory_dir,
        )
        session_memory = cast(_MemoryCapability, next(cap for cap in session_agent.extra_capabilities if cap.__class__.__name__ == "Memory"))
        assert not isinstance(session_memory.store, DirectoryMemoryStore)

        vault_agent = make_summarizer_agent(
            "ollama/gpt-oss:20b",
            llm=LLMConfig(default_model="ollama/gpt-oss:20b", vlm_model="vlm", agent_memory=True, memory_store=LlmMemoryStore.VAULT),
            memory_dir=memory_dir,
        )
        memory = cast(_MemoryCapability, next(cap for cap in vault_agent.extra_capabilities if cap.__class__.__name__ == "Memory"))
        assert isinstance(memory.store, DirectoryMemoryStore)
        assert memory.store.directory == memory_dir
        assert memory.agent_name == "summarizer"


class TestSummarizerAgentUsageLimits:
    """Regression: pydantic-ai's implicit default caps a run at 50 requests.
    A tree session spends ~2 requests per eligible node (next_node +
    summarize_node) plus a fixed closing cost, so trees with >24 nodes died
    with "request_limit of 50" instead of summarizing , and
    a one-node payload was budgeted at exactly 3 — the closing turn fell off
    the end ("request_limit of 3"). The configured
    retry budgets are added on top: a session that may retry four times but
    only budgets its planned turns still dies on the first retry.
    """

    #: ``_DEFAULT_RETRIES`` with no ``llm`` — a bare int sets both categories.
    _DEFAULT_RETRY_ALLOWANCE = 4

    def test_request_limit_scales_with_node_count(self) -> None:
        agent = make_summarizer_agent(model_string="ollama/gpt-oss:20b")
        nodes = [SummaryNode(id=str(i), heading_chain="", content="x") for i in range(40)]
        deps = SummarizerDeps(nodes=nodes, source_id="root")
        limits = agent._usage_limits_for(deps)  # noqa: SLF001
        assert limits is not None
        assert limits.request_limit == math.ceil((40 * 2 + 2 + self._DEFAULT_RETRY_ALLOWANCE) * 1.1)  # 95

    def test_headroom_params_are_overridable(self) -> None:
        agent = make_summarizer_agent(model_string="ollama/gpt-oss:20b")
        nodes = [SummaryNode(id=str(i), heading_chain="", content="x") for i in range(40)]
        deps = SummarizerDeps(nodes=nodes, source_id="root")
        limits = agent._usage_limits_for(deps, requests_per_node=1, headroom_frac=1.0)  # noqa: SLF001
        assert limits is not None
        assert limits.request_limit == 40 + 2 + self._DEFAULT_RETRY_ALLOWANCE  # 46

    def test_configured_requests_per_node_raises_the_budget(self) -> None:
        """``budget.summary_requests_per_node`` reaches the derived limit.

        Small local models burn prose turns and id retries before every tool
        call; the 2-request/node default starves them mid-batch (one
        request_limit of 47 hit four times in a row on one 20-node window).
        """
        agent = make_summarizer_agent(model_string="ollama/gpt-oss:20b", requests_per_node=4)
        nodes = [SummaryNode(id=str(i), heading_chain="", content="x") for i in range(10)]
        deps = SummarizerDeps(nodes=nodes, source_id="root")
        limits = agent._usage_limits_for(deps)  # noqa: SLF001
        assert limits is not None
        assert limits.request_limit == math.ceil((10 * 4 + 2 + self._DEFAULT_RETRY_ALLOWANCE) * 1.1)  # 51

    def test_single_node_session_covers_its_own_closing_turn(self) -> None:
        """A one-node payload needs next_node + summarize_node + the closing turn."""
        agent = make_summarizer_agent(model_string="ollama/gpt-oss:20b")
        deps = SummarizerDeps(nodes=[SummaryNode(id="a", heading_chain="", content="x")], source_id="root")
        limits = agent._usage_limits_for(deps)  # noqa: SLF001
        assert limits is not None
        assert limits.request_limit == math.ceil((1 * 2 + 2 + self._DEFAULT_RETRY_ALLOWANCE) * 1.1)  # 9

    def test_session_overhead_is_overridable(self) -> None:
        agent = make_summarizer_agent(model_string="ollama/gpt-oss:20b")
        deps = SummarizerDeps(nodes=[SummaryNode(id="a", heading_chain="", content="x")], source_id="root")
        limits = agent._usage_limits_for(deps, headroom_frac=1.0, session_overhead=0)  # noqa: SLF001
        assert limits is not None
        assert limits.request_limit == 2 + self._DEFAULT_RETRY_ALLOWANCE  # 6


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


class TestContextChunkAgentWiring:
    def test_factory_registers_prompt_declared_tools(self) -> None:
        agent = make_context_chunk_agent(model_string="ollama/gpt-oss:20b")
        built = agent._build_agent()
        assert sorted(built._function_toolset.tools.keys()) == ["next_chunk", "situate_chunk"]

    def test_factory_injects_harness_capabilities(self) -> None:
        agent = make_context_chunk_agent(model_string="ollama/gpt-oss:20b", context_window=8192)
        assert agent.extra_capabilities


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


class TestContextualEnricherAgenticPath:
    def test_agentic_agent_drives_enrich_tree(self, monkeypatch: pytest.MonkeyPatch) -> None:
        agent = make_context_chunk_agent(model_string="ollama/gpt-oss:20b")
        seen: dict[str, bool] = {}

        def fake_run(deps: ContextChunkDeps, **_: object) -> str:
            seen["ran"] = True
            for chunk in deps.chunks:
                deps.results[chunk["id"]] = f"ctx:{chunk['id']}"
            return ""

        monkeypatch.setattr(agent, "run", fake_run)
        tree = _make_tree(_make_leaf("a"), _make_leaf("b"))
        enriched = ContextualEnricher(agent=agent).enrich_tree(tree, _make_doc())

        assert seen.get("ran")
        contexts = {n.id for n in enriched.nodes.values() if n.contextual_context}
        assert contexts == {"a", "b"}, "agentic path must set contextual_context on each leaf"

    def test_no_agent_skips(self) -> None:
        tree = _make_tree(_make_leaf("a"))
        assert ContextualEnricher(agent=None).enrich_tree(tree, _make_doc()) is tree


class TestContextChunkHeadingContract:
    """The payload carries the heading *path*, never a pre-joined string.

    ``next_chunk`` joins the parts itself; a joined string here made it join
    characters, so the agent saw "S e c t i o n" instead of "Section A".
    """

    def test_payload_carries_the_heading_path_as_a_list(self, monkeypatch: pytest.MonkeyPatch) -> None:
        agent = make_context_chunk_agent(model_string="ollama/gpt-oss:20b")
        captured: list[ContextChunk] = []

        def fake_run(deps: ContextChunkDeps, **_: object) -> str:
            captured.extend(deps.chunks)
            return ""

        monkeypatch.setattr(agent, "run", fake_run)
        ContextualEnricher(agent=agent).enrich_tree(_make_tree(_make_leaf("a")), _make_doc())

        assert captured[0]["heading_chain"] == ["Section A"]

    def test_next_chunk_renders_the_heading_path(self) -> None:
        deps = ContextChunkDeps(
            doc_title="Doc",
            doc_summary="Summary",
            chunks=[ContextChunk(id=7, heading_chain=["Chapter 1", "Section 1.1"], text="body")],
        )

        out = asyncio.run(next_chunk(cast("RunContext[ContextChunkDeps]", _ChunkCtx(deps))))

        assert "heading=Chapter 1 > Section 1.1" in out


class TestOtherAgenticSessionLimits:
    """Regression: every multi-turn session must budget its own work.

    Only the summarizer and the distiller derived a request budget; the other
    four session agents inherited pydantic-ai's implicit 50-request cap, which
    aborts a generation segment with ~16+ concepts, a verification run with
    ~16+ claims, or a large document's context pass mid-work. All four now use
    the shared ``KompendAgentBase._session_limits`` formula.
    """

    #: ``_DEFAULT_RETRIES`` with no ``llm`` - a bare int sets both categories.
    _RETRIES = 4

    def test_verification_budget_scales_with_claims(self) -> None:
        agent = make_verification_agent(model_string="ollama/gpt-oss:20b")
        claims = [VerificationClaim(id=i, text=f"claim {i}") for i in range(20)]
        limits = agent._usage_limits_for(VerificationDeps(claims=claims))  # noqa: SLF001
        assert limits is not None
        assert limits.request_limit == math.ceil((20 * 3 + 2 + self._RETRIES) * 1.1)  # 73

    def test_context_chunk_budget_scales_with_chunks(self) -> None:
        agent = make_context_chunk_agent("ollama/gpt-oss:20b")
        chunks = [ContextChunk(id=i, heading_chain=[], text="t") for i in range(10)]
        deps = ContextChunkDeps(doc_title="Doc", doc_summary="Summary", chunks=chunks)
        limits = agent._usage_limits_for(deps)  # noqa: SLF001
        assert limits is not None
        assert limits.request_limit == math.ceil((10 * 2 + 2 + self._RETRIES) * 1.1)  # 29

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


def test_build_pipeline_enricher_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """TASK-20: `search.contextual.enabled` defaults false → no enricher, and
    today's chunk-cache output is unchanged.
    """
    monkeypatch.setattr(
        "kompend.core.pipeline.stages.factory.discover_context_window",
        lambda *a, **k: ContextWindow(max_input=8192, max_output=2048, source=ContextSource.FALLBACK),
    )
    config = PipelineConfig(
        source_dir=make_tmp_vault(),
        output_dir=make_tmp_vault(),
        llm=LLMConfig(default_model="ollama/gpt-oss:20b", vlm_model="vlm"),
        embedding=EmbeddingConfig(model="hash"),
        compiler=Compiler.GRAPH,
    )
    assert build_pipeline(config).enricher is None


def test_build_pipeline_enricher_wired_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """TASK-20: enabling the gate constructs a ContextualEnricher with an agent."""
    monkeypatch.setattr(
        "kompend.core.pipeline.stages.factory.discover_context_window",
        lambda *a, **k: ContextWindow(max_input=8192, max_output=2048, source=ContextSource.FALLBACK),
    )
    config = PipelineConfig(
        source_dir=make_tmp_vault(),
        output_dir=make_tmp_vault(),
        llm=LLMConfig(default_model="ollama/gpt-oss:20b", vlm_model="vlm"),
        embedding=EmbeddingConfig(model="hash"),
        compiler=Compiler.GRAPH,
        search=SearchConfig(contextual=SearchContextualConfig(enabled=True)),
    )
    pipeline = build_pipeline(config)
    assert pipeline.enricher is not None
    assert isinstance(pipeline.enricher._agent, ContextChunkAgent)  # noqa: SLF001


def _ctx(deps: QueryAgentDeps) -> RunContext[QueryAgentDeps]:
    return cast("RunContext[QueryAgentDeps]", _Ctx(deps))


def _make_leaf(node_id: str) -> ChunkNode:
    return ChunkNode(
        id=node_id,
        heading_chain=("Section A",),
        chunk=Chunk(id=node_id, text="some text", element_types=[], source_elements=[0]),
    )


def _make_tree(*leaves: ChunkNode) -> ChunkTree:
    root = ChunkNode(id="root", children_ids=[leaf.id for leaf in leaves])
    nodes: dict[str, ChunkNode] = {"root": root}
    for leaf in leaves:
        nodes[leaf.id] = leaf
    return ChunkTree(root_id="root", nodes=nodes)


def _make_doc() -> ParsedDocument:
    return ParsedDocument(
        source_file=Path("doc.md"),
        title="Doc",
        elements=[DocumentElement(type=ElementType.HEADING, content="Introduction")],
    )

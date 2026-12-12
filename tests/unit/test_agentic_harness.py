"""Tests for the shared agentic capability bundle."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol, cast

import pytest
from pydantic_ai import RunContext
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.compaction import ContextUsageMeasuredEvent, ReportContextUsage
from pydantic_ai_harness.memory import InMemoryMemoryStore, MemoryStore
from pydantic_ai_harness.step_persistence import SqliteStepStore

import kompend.agents.base.agent as base_module
from kompend.agents.agentic_harness import AgenticHarness
from kompend.agents.base.context import UsageGauge
from kompend.agents.distill import make_distill_agent
from kompend.agents.remediate import make_remediation_agent
from kompend.agents.summarizer import make_summarizer_agent
from kompend.agents.vault_memory import DirectoryMemoryStore
from kompend.agents.verification import make_verification_agent
from kompend.core.config._configs import LLMConfig, LlmMemoryStore
from kompend.llm.usage import UsageTracker


class _MemoryCapability(Protocol):
    """Test-visible surface of the harness Memory capability (untyped upstream)."""

    store: MemoryStore


class TestAgenticHarnessCapabilities:
    def test_memory_is_off_by_default(self) -> None:
        """A notebook the prompt never mentions only invites hallucinated reads.

        ``read_memory`` answers a missing file with ``ModelRetry`` — once the
        tool-retry budget is spent the run dies and the node is left
        unsummarized.
        """
        capabilities = AgenticHarness(context_window=8192).build_capabilities()
        assert not any(cap.__class__.__name__ == "Memory" for cap in capabilities)

    def test_memory_can_be_enabled_explicitly(self) -> None:
        capabilities = AgenticHarness(context_window=8192, memory=True).build_capabilities()
        assert any(cap.__class__.__name__ == "Memory" for cap in capabilities)

    def test_the_base_stack_is_the_only_compaction_path(self) -> None:
        capabilities = AgenticHarness(context_window=8192).build_capabilities()
        names = [cap.__class__.__name__ for cap in capabilities]
        assert "SlidingWindowCompaction" not in names
        assert "ClampOversizedMessages" in names


class TestConversationSearchWindow:
    def test_a_search_hit_is_a_window_not_the_transcript(self, tmp_path: Path) -> None:
        """Ten matches with five context lines rendered ~45k chars in one result.

        That tool pair is protected from the oversized clamp, so the next
        request could not fit and the segment's history reset (run f5ac3c38).
        """
        store = SqliteStepStore(database=tmp_path / "steps.db")
        capabilities = AgenticHarness(context_window=8192, step_store=store, search_history=True).build_capabilities()
        search = next(cap for cap in capabilities if cap.__class__.__name__.endswith("ConversationSearch"))

        assert cast(Any, search).max_matches == 3
        assert cast(Any, search).context_lines == 1

    async def test_a_refused_query_answers_instead_of_spending_a_tool_retry(self, tmp_path: Path) -> None:
        """A small model that keeps writing long queries must not end the run.

        Run ca5ed259: three ``ModelRetry`` refusals exhausted the tool-retry
        budget and the compile failed after fourteen hours.
        """
        store = SqliteStepStore(database=tmp_path / "steps.db")
        capabilities = AgenticHarness(context_window=8192, step_store=store, search_history=True).build_capabilities()
        search = next(cap for cap in capabilities if cap.__class__.__name__.endswith("ConversationSearch"))
        ctx = cast(Any, SimpleNamespace(deps=None, run_id="run", conversation_id="conv"))

        answer = await cast(Any, search)._search(ctx, "x " * 5_000, None)

        assert answer.startswith("No search was run:")
        assert "Shorten the query" in answer


class TestSummarizerAgentHasNoMemory:
    def test_summarizer_agent_has_no_memory_capability(self) -> None:
        agent = make_summarizer_agent(
            "ollama/noop",
            context_window=8192,
        )
        assert not any(cap.__class__.__name__ == "Memory" for cap in agent.extra_capabilities)


class TestAgentMemoryConfig:
    """``compile.llm.agent_memory`` turns the notebook on for multi-output stages.

    The notebook is owned by one agent instance, so it only helps a stage where
    a single instance handles many outputs (summarisation, verification,
    remediation, distillation).
    """

    def test_config_default_offers_the_notebook(self) -> None:
        agent = make_summarizer_agent("ollama/noop", context_window=8192, llm=LLMConfig())
        assert any(cap.__class__.__name__ == "Memory" for cap in agent.extra_capabilities)

    def test_config_off_keeps_the_notebook_off(self) -> None:
        agent = make_summarizer_agent(
            "ollama/noop",
            context_window=8192,
            llm=LLMConfig(agent_memory=False),
        )
        assert not any(cap.__class__.__name__ == "Memory" for cap in agent.extra_capabilities)


class TestContextUsageWindow:
    """The usage gauge must measure the window the agent actually runs in.

    Regression (knox-p719): ``ReportContextUsage`` resolved the window from
    the request's model (e.g. a provider's 200000) while the compaction
    capability triggered on the pinned ``compile.llm.context_window`` — the
    reported percentage understated how full the context really was.
    """

    def test_usage_gauge_measures_the_configured_window(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured: dict[str, object] = {}

        class _RecorderReportContextUsage(ReportContextUsage):
            def __init__(self, **kwargs: Any) -> None:
                captured.update(kwargs)
                super().__init__(**kwargs)

        monkeypatch.setattr(base_module, "ReportContextUsage", _RecorderReportContextUsage)
        agent = make_summarizer_agent("ollama/noop", context_window=32768, llm=LLMConfig())
        agent.usage_tracker = UsageTracker()

        agent._build_agent()  # noqa: SLF001

        assert captured["context_window"] == 32768

    async def test_the_gauge_records_the_harness_measurement(self) -> None:
        """The event subscription replaces the deprecated ``on_usage`` callback.

        ``ReportContextUsage`` emits one ``ContextUsageMeasuredEvent`` per
        request; a break in the subscription would leave the run summary
        reporting no context usage at all, silently.
        """
        recorded: list[ContextUsageMeasuredEvent] = []
        gauge = UsageGauge(recorded.append)
        event = ContextUsageMeasuredEvent(used_tokens=4096, window_tokens=8192, resolved=True, fraction=0.5)

        ctx: RunContext[None] = RunContext(deps=None, model=TestModel(), usage=RunUsage())

        await gauge.on_event(ctx, event=event)

        assert recorded == [event]


class TestVaultMemoryStore:
    """``compile.llm.memory_store = "vault"`` backs the notebook with the
    vault-rooted :class:`DirectoryMemoryStore`.

    The store is injected by the caller (the pipeline factory passes the
    vault's agent-memory directory); the harness only chooses the default.
    """

    def test_session_store_is_the_default(self) -> None:
        capabilities = AgenticHarness(context_window=8192, memory=True).build_capabilities()
        memory = cast(_MemoryCapability, next(cap for cap in capabilities if cap.__class__.__name__ == "Memory"))
        assert isinstance(memory.store, InMemoryMemoryStore)

    def test_memory_store_is_passed_through(self, tmp_path: Any) -> None:
        store = DirectoryMemoryStore(tmp_path)
        capabilities = AgenticHarness(context_window=8192, memory=True, memory_store=store).build_capabilities()
        memory = cast(_MemoryCapability, next(cap for cap in capabilities if cap.__class__.__name__ == "Memory"))
        assert memory.store is store

    def test_vault_store_only_with_vault_config(self, tmp_path: Any) -> None:
        agent = make_summarizer_agent(
            "ollama/noop",
            context_window=8192,
            llm=LLMConfig(agent_memory=True, memory_store=LlmMemoryStore.SESSION),
            memory_dir=tmp_path,
        )
        memory = cast(_MemoryCapability, next(cap for cap in agent.extra_capabilities if cap.__class__.__name__ == "Memory"))
        assert isinstance(memory.store, InMemoryMemoryStore)

    def test_vault_config_builds_the_vault_store(self, tmp_path: Any) -> None:
        agent = make_summarizer_agent(
            "ollama/noop",
            context_window=8192,
            llm=LLMConfig(agent_memory=True, memory_store=LlmMemoryStore.VAULT),
            memory_dir=tmp_path,
        )
        memory = cast(_MemoryCapability, next(cap for cap in agent.extra_capabilities if cap.__class__.__name__ == "Memory"))
        assert isinstance(memory.store, DirectoryMemoryStore)
        assert memory.store.directory == tmp_path

    def test_store_requires_memory_enabled(self, tmp_path: Any) -> None:
        agent = make_summarizer_agent(
            "ollama/noop",
            context_window=8192,
            llm=LLMConfig(agent_memory=False, memory_store=LlmMemoryStore.VAULT),
            memory_dir=tmp_path,
        )
        assert not any(cap.__class__.__name__ == "Memory" for cap in agent.extra_capabilities)


class TestNotebookStagesShareTheVault:
    """Every notebook stage keeps its notebook in the vault, scoped by agent name.

    The harness namespaces notebook paths by the agent name, so the stages
    share one directory and never one file.
    """

    def test_verification_uses_the_vault_store(self, tmp_path: Any) -> None:
        agent = make_verification_agent(
            model_string="ollama/noop",
            context_window=8192,
            llm=LLMConfig(agent_memory=True, memory_store=LlmMemoryStore.VAULT),
            memory_dir=tmp_path,
        )
        memory = self._memory_capability(agent)
        assert isinstance(memory.store, DirectoryMemoryStore)  # type: ignore[attr-defined]
        assert memory.store.directory == tmp_path  # type: ignore[attr-defined]
        assert memory.agent_name == "verification"

    def test_remediation_uses_the_vault_store(self, tmp_path: Any) -> None:
        agent = make_remediation_agent(
            model_string="ollama/noop",
            context_window=8192,
            llm=LLMConfig(agent_memory=True, memory_store=LlmMemoryStore.VAULT),
            memory_dir=tmp_path,
        )
        memory = self._memory_capability(agent)
        assert isinstance(memory.store, DirectoryMemoryStore)  # type: ignore[attr-defined]
        assert memory.agent_name == "remediation"

    def test_distillation_uses_the_vault_store(self, tmp_path: Any) -> None:
        agent = make_distill_agent(
            "ollama/noop",
            context_window=8192,
            llm=LLMConfig(agent_memory=True, memory_store=LlmMemoryStore.VAULT),
            memory_dir=tmp_path,
        )
        memory = self._memory_capability(agent)
        assert isinstance(memory.store, DirectoryMemoryStore)  # type: ignore[attr-defined]
        assert memory.agent_name == "distill"

    def test_session_store_leaves_the_notebook_in_process(self, tmp_path: Any) -> None:
        agent = make_verification_agent(
            model_string="ollama/noop",
            context_window=8192,
            llm=LLMConfig(agent_memory=True, memory_store=LlmMemoryStore.SESSION),
            memory_dir=tmp_path,
        )
        memory = self._memory_capability(agent)
        assert isinstance(memory.store, InMemoryMemoryStore)

    @staticmethod
    def _memory_capability(agent: Any) -> Any:
        return next(cap for cap in agent.extra_capabilities if cap.__class__.__name__ == "Memory")

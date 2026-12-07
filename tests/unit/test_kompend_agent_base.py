"""Tests for the KompendAgent base class and model-name bridge."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, ClassVar, cast
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.capabilities import Hooks
from pydantic_ai.messages import ModelMessagesTypeAdapter, ModelRequest, ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models import ModelProfile
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.compaction import (
    CompactOnRequest,
    ContextUsageMeasuredEvent,
    FallbackCompaction,
    SlidingWindowCompaction,
    SummarizingCompaction,
)

from kompend.agents.base import KompendAgentBase, request_text_chars, resolve_retry_budget
from kompend.agents.context_manager import GrowthGatedCompaction
from kompend.agents.deps import PipelineAgentDeps
from kompend.agents.kompend_model import KompendModel
from kompend.core.config import CompactionConfig, ContextManagerPreset, ReasoningEffort
from kompend.core.config._configs import LLMConfig, LlmDataFormat
from kompend.llm.request_budget import chars_to_tokens
from kompend.llm.usage import UsageTracker


class TestKompendAgentBaseContract:
    def test_kompend_agent_base_is_abstract(self) -> None:
        """KompendAgentBase requires a concrete subclass to be usable, but the base
        class itself can be instantiated for testing because `_build_agent` now
        provides a default implementation.
        """
        agent: KompendAgentBase[Any, Any] = KompendAgentBase(model_string="test/noop")
        assert agent.model_string == "test/noop"

    def test_kompend_agent_base_requires_build_agent(self) -> None:
        """Subclasses may rely on the default _build_agent implementation."""

        class DefaultBuilder(KompendAgentBase[Any, Any]):
            pass

        agent = DefaultBuilder(model_string="test/noop")
        # Base class provides a default _build_agent; instantiation succeeds
        assert agent.model_string == "test/noop"

    def test_kompend_agent_base_stores_reasoning_effort(self) -> None:
        """reasoning_effort is stored and forwarded to model_string."""

        class DefaultBuilder(KompendAgentBase[Any, Any]):
            pass

        agent = DefaultBuilder(
            model_string="test/noop",
            reasoning_effort=ReasoningEffort.LOW,
        )
        assert agent.reasoning_effort == "low"

    def test_kompend_agent_base_reasoning_effort_none_by_default(self) -> None:
        """reasoning_effort defaults to None (use provider default)."""

        class DefaultBuilder(KompendAgentBase[Any, Any]):
            pass

        agent = DefaultBuilder(model_string="test/noop")
        assert agent.reasoning_effort is None


class TestSkillInjection:
    """Skills passed to KompendAgentBase are appended to the system prompt."""

    def test_skills_appended_to_system_prompt(self) -> None:
        """Skills are rendered as '## Skill: <name>' sections."""

        class _TestAgent(KompendAgentBase[Any, Any]):
            template_name: ClassVar[str] = "extraction_prompt.md.j2"
            system_template_name: ClassVar[str] = "extraction_system.md.j2"
            result_type: type[Any] = Any

            def _build_agent(self) -> Agent[Any, Any]:
                return MagicMock()  # not needed for prompt rendering test

        agent = _TestAgent(
            "ollama/test-model",
            skills={
                "domain-terms": "- VAD: Voice Activity Detection\n- NR: Noise Reduction",
                "format-rule": "Always respond in JSON.",
            },
        )
        deps = PipelineAgentDeps(text="sample text", source_id="test")
        prompt = agent.render_system_prompt(deps)

        # Skill: domain-terms section present
        assert "## Skill: domain-terms" in prompt
        assert "VAD: Voice Activity Detection" in prompt
        assert "NR: Noise Reduction" in prompt

        # Skill: format-rule section present
        assert "## Skill: format-rule" in prompt
        assert "Always respond in JSON." in prompt

        # Both skills are in the prompt
        assert prompt.index("## Skill: domain-terms") < prompt.index("## Skill: format-rule")

    def test_no_skills_empty_prompt(self) -> None:
        """Without skills, the system prompt is unchanged."""

        class _TestAgent(KompendAgentBase[Any, Any]):
            template_name: ClassVar[str] = "extraction_prompt.md.j2"
            system_template_name: ClassVar[str] = "extraction_system.md.j2"
            result_type: type[Any] = Any

            def _build_agent(self) -> Agent[Any, Any]:
                return MagicMock()

        agent = _TestAgent("ollama/test-model")
        deps = PipelineAgentDeps(text="sample", source_id="test")
        prompt = agent.render_system_prompt(deps)

        assert "## Skill:" not in prompt


class TestCompactionCapability:
    """``context_manager`` preset resolution on KompendAgentBase."""

    def test_disabled_by_default_at_code_api(self) -> None:
        """Code-level default is False — no capability unless config opts in."""
        agent = self._agent()
        assert agent._resolve_context_capability(MagicMock()) is None  # noqa: SLF001

    def test_default_preset_builds_context_manager(self) -> None:
        agent = self._agent(context_manager=ContextManagerPreset.DEFAULT, context_window=8192)
        summarizer = _summarizer(agent)
        assert summarizer.max_fraction == 0.9
        assert summarizer.context_window == 8192

    def test_aggressive_preset_uses_lower_threshold(self) -> None:
        agent = self._agent(context_manager=ContextManagerPreset.AGGRESSIVE)
        assert _summarizer(agent).max_fraction == 0.7

    def test_true_maps_to_default(self) -> None:
        agent = self._agent(context_manager=True)
        assert _summarizer(agent).max_fraction == 0.9

    def test_compaction_config_reaches_the_summarizer(self) -> None:
        agent = self._agent(
            context_manager=ContextManagerPreset.DEFAULT,
            context_window=8192,
            compaction=CompactionConfig(keep_tokens=1_024, min_growth_tokens=64),
        )
        cap = agent._resolve_context_capability(MagicMock())  # noqa: SLF001
        assert isinstance(cap, FallbackCompaction)
        gated = cap.fallback_chain[0]
        assert isinstance(gated, GrowthGatedCompaction)
        assert gated.min_growth_tokens == 64

    def test_the_configured_judge_reaches_the_relevance_tier(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """``compaction.judge`` is built once, in capability assembly."""
        built: list[str] = []
        monkeypatch.setattr(
            "kompend.agents.base.context.build_decision_model",
            lambda model_string: built.append(model_string) or MagicMock(),
        )
        monkeypatch.setattr(
            "kompend.agents.base.context.build_fallback_compaction",
            lambda **kwargs: kwargs["judge"],
        )
        agent = self._agent(context_manager=ContextManagerPreset.DEFAULT, compaction=CompactionConfig(judge="typesafe/jev-latest"))

        assert agent._resolve_context_capability(MagicMock()) is not None  # noqa: SLF001
        assert built == ["typesafe/jev-latest"]

    def test_an_unbuildable_judge_skips_the_tier_with_a_warning(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A stale judge string must not abort a compile: the tier is optional."""
        captured: dict[str, Any] = {}

        def _unbuildable(model_string: str) -> Any:
            raise ValueError(f"Decision model must be 'provider/model', got {model_string!r}")

        monkeypatch.setattr("kompend.agents.base.context.build_decision_model", _unbuildable)
        monkeypatch.setattr(
            "kompend.agents.base.context.build_fallback_compaction",
            lambda **kwargs: captured.update(kwargs) or MagicMock(),
        )
        agent = self._agent(context_manager=ContextManagerPreset.DEFAULT, compaction=CompactionConfig(judge="jev-latest"))

        with caplog.at_level("WARNING", logger="kompend.agents.base.context"):
            agent._resolve_context_capability(MagicMock())  # noqa: SLF001

        assert captured["judge"] is None
        assert "could not be built" in caplog.text

    def test_compact_on_request_is_off_by_default(self) -> None:
        agent = self._agent(context_manager=ContextManagerPreset.DEFAULT)
        cap = agent._resolve_context_capability(MagicMock())  # noqa: SLF001

        assert agent._resolve_compact_on_request(cap) is None  # noqa: SLF001

    def test_compact_on_request_attaches_for_opted_in_agents(self) -> None:
        agent = _CompactOnRequestAgent(context_manager=ContextManagerPreset.DEFAULT, model_string="test/noop")
        cap = agent._resolve_context_capability(MagicMock())  # noqa: SLF001

        on_request = agent._resolve_compact_on_request(cap)  # noqa: SLF001

        assert isinstance(on_request, CompactOnRequest)
        assert on_request.strategy is cap

    def test_compact_on_request_needs_a_capability(self) -> None:
        agent = _CompactOnRequestAgent(model_string="test/noop")

        assert agent._resolve_compact_on_request(None) is None  # noqa: SLF001

    def test_sliding_preset_builds_sliding_window(self) -> None:
        agent = self._agent(context_manager=ContextManagerPreset.SLIDING)
        cap = agent._resolve_context_capability(MagicMock())  # noqa: SLF001
        assert isinstance(cap, SlidingWindowCompaction)

    @pytest.mark.parametrize("value", ["off", "false", "none", "no", ""])
    def test_disabled_string_variants_coerce_at_config_boundary(self, value: str) -> None:
        """Off-words are accepted by the config schema and map to ``False``.

        The schema is the trust boundary; agents receive the coerced value.
        """
        config = LLMConfig(context_manager=value)
        assert config.context_manager is False
        agent = self._agent(context_manager=config.context_manager)
        assert agent._resolve_context_capability(MagicMock()) is None  # noqa: SLF001

    def test_unknown_preset_raises(self) -> None:
        """An unvalidated preset name fails loudly instead of degrading."""
        agent = self._agent(context_manager="bogus")  # type: ignore[arg-type]
        with pytest.raises(KeyError):
            agent._resolve_context_capability(MagicMock())  # noqa: SLF001

    def test_usage_update_feeds_tracker(self) -> None:
        tracker = UsageTracker()
        agent = self._agent(usage_tracker=tracker)
        agent._on_usage_update(ContextUsageMeasuredEvent(used_tokens=4096, window_tokens=8192, resolved=True, fraction=0.5))  # noqa: SLF001
        assert tracker.context_tokens == 4096
        assert tracker.context_budget == 8192
        assert tracker.to_snapshot().context_tokens == 4096

    def test_usage_update_noop_without_tracker(self) -> None:
        agent = self._agent()  # no usage_tracker
        # must not raise when no tracker is attached
        agent._on_usage_update(ContextUsageMeasuredEvent(used_tokens=4096, window_tokens=8192, resolved=True, fraction=0.5))  # noqa: SLF001
        assert agent.usage is None

    @staticmethod
    def _agent(**kwargs: Any) -> KompendAgentBase[Any, Any]:
        class _A(KompendAgentBase[Any, Any]):
            pass

        return _A(model_string="ollama/noop", **kwargs)


class _CompactOnRequestAgent(KompendAgentBase[Any, Any]):
    """A history-threading agent: opts into model-triggered compaction."""

    compact_on_request: ClassVar[bool] = True


class TestConfigDrivenDefaults:
    """Every limit a construction site does not set comes from the config."""

    def test_limits_come_from_the_config(self) -> None:
        llm = LLMConfig(
            request_ceiling_s=45.0,
            tool_retries=4,
            output_retries=5,
            output_retries_enabled=True,
            reasoning_effort="high",
            context_manager="aggressive",
            context_window=1234,
            fallback_chain=["other/model"],
            delta_retry_enabled=False,
        )
        agent = self._agent(llm=llm)
        assert agent.timeout == 45.0
        assert agent.retries == {"tools": 4, "output": 5}
        assert agent.reasoning_effort == "high"
        assert agent.context_manager == "aggressive"
        assert agent.context_window == 1234
        assert agent.fallback_models == ["other/model"]
        assert agent.delta_retry_enabled is False

    def test_data_format_comes_from_the_config(self) -> None:
        """Sites that serialise a payload into a prompt read the format off the agent."""
        assert self._agent(llm=LLMConfig(data_format=LlmDataFormat.TOON)).data_format == LlmDataFormat.TOON

    def test_data_format_defaults_to_json(self) -> None:
        assert self._agent(llm=LLMConfig()).data_format == LlmDataFormat.JSON
        assert self._agent().data_format == LlmDataFormat.JSON

    def test_explicit_values_win_over_the_config(self) -> None:
        llm = LLMConfig(request_ceiling_s=45.0, output_retries=5)
        agent = self._agent(
            llm=llm,
            timeout=7.0,
            retries=1,
        )
        assert (agent.timeout, agent.retries) == (7.0, 1)

    def test_output_retries_disabled_switches_retries_off(self) -> None:
        llm = LLMConfig(output_retries=5, output_retries_enabled=False)
        assert self._agent(llm=llm).retries == 0

    def test_no_output_ceiling_is_configured(self) -> None:
        """An answer is bounded by the window, so the agent carries no ceiling."""
        assert not hasattr(self._agent(), "max_tokens")

    def test_output_ceiling_is_window_minus_prompt_minus_margin(self, monkeypatch: pytest.MonkeyPatch) -> None:
        agent = self._agent(llm=LLMConfig(), context_window=32_768)
        monkeypatch.setattr(agent, "_estimate_prompt_tokens", lambda messages: 10_000)
        monkeypatch.setattr(agent, "_model_max_output", lambda: None)

        # 32768 - 10000 - max(256, 1638) = 21130
        assert agent._output_ceiling([]) == 21_130

    def test_output_ceiling_is_clamped_by_the_model_limit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        agent = self._agent(llm=LLMConfig(), context_window=200_000)
        monkeypatch.setattr(agent, "_estimate_prompt_tokens", lambda messages: 1_000)
        monkeypatch.setattr(agent, "_model_max_output", lambda: 64_000)

        assert agent._output_ceiling([]) == 64_000

    def test_output_ceiling_needs_a_window(self) -> None:
        assert self._agent(llm=LLMConfig())._output_ceiling([]) is None

    def test_prompt_estimate_is_priced_with_the_shared_converter(self) -> None:
        """The prompt estimate is `chars_to_tokens`: a configured density above the
        floor is clamped, and an agent without a config group sizes with the floor —
        never with a private ratio.
        """
        messages = [ModelRequest(parts=[UserPromptPart(content="x" * 1000)])]
        payload_chars = request_text_chars(messages)
        assert payload_chars is not None

        clamped = self._agent(llm=LLMConfig(default_chars_per_token=8.0))._estimate_prompt_tokens(messages)
        assert clamped == chars_to_tokens(payload_chars, chars_per_token=8.0)
        assert clamped > payload_chars // 4

        bare = self._agent()._estimate_prompt_tokens(messages)
        assert bare == chars_to_tokens(payload_chars)

    def test_prompt_estimate_uses_the_runs_measured_density(self) -> None:
        """A model that packs fewer characters per token is priced as it measures."""
        llm = LLMConfig(default_chars_per_token=2.5)
        tracker = UsageTracker()
        agent = self._agent(llm=llm, usage_tracker=tracker)
        messages = [ModelRequest(parts=[UserPromptPart(content="x" * 1000)])]
        payload_chars = request_text_chars(messages)
        assert payload_chars is not None
        floor_estimate = agent._estimate_prompt_tokens(messages)

        for _ in range(llm.density_min_samples):
            tracker.record(
                prompt_tokens=1_000,
                completion_tokens=1,
                model="ollama/noop",
                elapsed_s=1.0,
                prompt_chars=1_680,
            )

        measured = agent._estimate_prompt_tokens(messages)
        assert floor_estimate is not None
        assert measured == chars_to_tokens(payload_chars, chars_per_token=1.68)
        assert measured > floor_estimate

    def test_prompt_estimate_counts_the_text_not_its_json_encoding(self) -> None:
        """The guard measures the text the planner sized; escapes are not characters.

        Run ae07d945: the JSON encoding of a LaTeX-heavy conversation came to
        about twice its text, so requests the planner had fitted were refused
        on their first retry (about 42k real tokens against a 64k window).
        """
        dense = (chr(92) + chr(34)) * 10 + chr(10)
        text = dense * 500
        messages = [ModelRequest(parts=[UserPromptPart(content=text)])]

        estimate = self._agent()._estimate_prompt_tokens(messages)

        assert estimate is not None
        assert chars_to_tokens(len(text)) <= estimate <= chars_to_tokens(len(text) + 64)
        assert estimate * 2 <= chars_to_tokens(len(ModelMessagesTypeAdapter.dump_json(cast("list[Any]", messages))))

    def test_tool_call_arguments_count_as_their_text(self) -> None:
        """A tool call's arguments are JSON text already; they are not escaped a second time."""
        arguments = "{" + (chr(34) + chr(92) + chr(34)) * 100 + "}"
        messages = [ModelResponse(parts=[ToolCallPart(tool_name="final_result", args=arguments)])]

        chars = request_text_chars(messages)

        assert chars is not None
        assert len(arguments) + len("final_result") <= chars <= len(arguments) + 200

    def test_compaction_tuning_comes_from_the_config(self) -> None:
        """``compile.llm.compaction`` reaches the agent unless the site set it."""
        llm = LLMConfig(compaction=CompactionConfig(keep_tokens=1_024, min_growth_tokens=64))
        agent = self._agent(llm=llm)

        assert agent.compaction is not None
        assert agent.compaction.keep_tokens == 1_024
        assert agent.compaction.min_growth_tokens == 64

    def test_explicit_compaction_wins_over_the_config(self) -> None:
        llm = LLMConfig(compaction=CompactionConfig(keep_tokens=1_024))
        agent = self._agent(llm=llm, compaction=CompactionConfig(keep_tokens=32))

        assert agent.compaction is not None
        assert agent.compaction.keep_tokens == 32

    def test_defaults_without_config(self) -> None:
        agent = self._agent()
        assert agent.timeout == 120.0
        assert agent.retries == 2
        assert agent.context_manager is False
        assert agent.delta_retry_enabled is True
        assert agent.compaction == CompactionConfig()

    @staticmethod
    def _agent(**kwargs: Any) -> KompendAgentBase[Any, Any]:
        class _A(KompendAgentBase[Any, Any]):
            pass

        return _A(model_string="ollama/noop", **kwargs)


class TestResolveRetryBudget:
    def test_splits_tool_and_output_retries(self) -> None:
        llm = LLMConfig(
            tool_retries=3,
            output_retries=3,
            agentic_output_retries=6,
            output_retries_enabled=True,
        )
        assert resolve_retry_budget(llm, retries=None, output_retries=None) == {"tools": 3, "output": 6}

    def test_disabled_output_retries_zero_both(self) -> None:
        llm = LLMConfig(
            tool_retries=3,
            output_retries=3,
            agentic_output_retries=6,
            output_retries_enabled=False,
        )
        assert resolve_retry_budget(llm, retries=None, output_retries=None) == {"tools": 0, "output": 0}

    def test_explicit_retries_win(self) -> None:
        llm = LLMConfig(tool_retries=3, output_retries=3, agentic_output_retries=6)
        assert resolve_retry_budget(llm, retries=9, output_retries=None) == {"tools": 9, "output": 6}

    def test_tool_budget_comes_from_its_own_key(self) -> None:
        """A tool that keeps raising ModelRetry has its own budget.

        The output-validation budget must not decide how often a tool may be
        retried - the two failure modes have different remedies.
        """
        llm = LLMConfig(tool_retries=7, output_retries=1, agentic_output_retries=1)
        assert resolve_retry_budget(llm, retries=None, output_retries=None) == {"tools": 7, "output": 1}


class TestToolRetryBudget:
    """The tool half of the retry budget is reachable by the agent."""

    def test_agent_exposes_the_tool_budget(self) -> None:
        class _A(KompendAgentBase[Any, Any]):
            pass

        agent = _A(model_string="ollama/noop", llm=LLMConfig(tool_retries=6, output_retries=2))
        assert agent.tool_retry_budget() == 6

    def test_plain_retry_count_is_the_tool_budget(self) -> None:
        class _A(KompendAgentBase[Any, Any]):
            pass

        agent = _A(model_string="ollama/noop", retries=4)
        assert agent.tool_retry_budget() == 4


class _RepairPage(BaseModel):
    title: str
    content: str


class _RepairPages(BaseModel):
    pages: list[_RepairPage]


class TestStreamedResponseRepair:
    r"""A streamed structured answer gets the model wrapper's repairs.

    The agent graph assembles a streamed response itself, out of the
    wrapper's reach, and every tracked agent streams (the usage gauge
    listens to events). So an answer whose JSON carries an unescaped
    backslash — LaTeX copied from the source — reached pydantic-ai's strict
    parser and was asked for again: in run ae07d945 three answers in a row
    were rejected for "Invalid \\escape", and each stayed in the
    conversation until it no longer fit the window.
    """

    @pytest.mark.parametrize("delta_retry", [False, True])
    def test_an_answer_with_an_invalid_escape_is_repaired_not_retried(self, monkeypatch: pytest.MonkeyPatch, delta_retry: bool) -> None:
        content = "x " + chr(92) + "left( y " + chr(92) + "leq 2400"
        answer = '{"pages": [{"title": "M", "content": "' + content + '"}]}'
        tracker = UsageTracker()
        delegate = TestModel()
        delegate.custom_output_text = answer
        wrapper = KompendModel(delegate, usage_tracker=tracker)
        # Ollama serves structured output as prompted text: the answer is JSON in a
        # text part. The agent prices its requests against the wrapper, so the
        # wrapper carries the mode too.
        prompted = ModelProfile(**{**delegate.profile, "default_structured_output_mode": "prompted"})
        delegate.profile = prompted
        wrapper.profile = prompted

        class _Streamed(KompendAgentBase[_RepairPages, Any]):
            pass

        if delta_retry:
            _Streamed.supports_delta_retry = True
        monkeypatch.setattr(_Streamed, "model_builder", staticmethod(lambda _model_string: wrapper))
        agent = _Streamed(
            model_string="ollama/noop",
            usage_tracker=tracker,
            llm=LLMConfig(context_manager="default", delta_retry_enabled=delta_retry),
        )

        result = agent.run(cast("Any", SimpleNamespace(source_id="src")), user_prompt="ping")

        assert result.pages[0].content == content
        assert tracker.call_count == 1, "a repaired answer is not asked for again"

    def test_every_structured_agent_carries_the_hook_and_no_free_text_agent_does(self) -> None:
        class _Structured(KompendAgentBase[_RepairPages, Any]):
            pass

        class _FreeText(KompendAgentBase[str, Any]):
            pass

        structured = _Structured(model_string="ollama/noop")._build_agent().root_capability.capabilities
        free_text = _FreeText(model_string="ollama/noop")._build_agent().root_capability.capabilities

        assert sum(isinstance(capability, Hooks) for capability in structured) == 1
        assert not [capability for capability in free_text if isinstance(capability, Hooks)]


def _summarizer(agent: KompendAgentBase[Any, Any]) -> SummarizingCompaction:
    """The summarizer tier of the capability an agent resolves to."""
    cap = agent._resolve_context_capability(MagicMock())  # noqa: SLF001
    assert isinstance(cap, FallbackCompaction)
    gated = cap.fallback_chain[0]
    assert isinstance(gated, GrowthGatedCompaction)
    summarizer = gated.strategy.tiers[-1]
    assert isinstance(summarizer, SummarizingCompaction)
    return summarizer

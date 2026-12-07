"""Tests for KompendModel — the native-model wrapper with kompend enhancements.

Verifies usage tracking, debug saving, and reasoning-effort passthrough.
Salvage and retry enrichment are intentionally absent from KompendModel:
native models use ToolOutput mode for structured output (tool-call
arguments validated directly), so there is no JSON text to repair.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Never, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic_ai import RunContext
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, UserPromptPart
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.test import TestModel
from pydantic_ai.settings import ModelSettings

from kompend.agents.base import KompendAgentBase
from kompend.agents.failure import EmptyAnswerError
from kompend.agents.kompend_model import KompendModel
from kompend.compilation.schema import GenerationOutput
from kompend.core.config import LLMConfig, ReasoningEffort
from kompend.core.env import EnvVar
from kompend.llm.usage import UsageTracker


class OpenAIChatModel:  # noqa: N801 - the name is what backend detection matches
    """Stand-in for pydantic-ai's OpenAI-compatible delegate."""


class TestUsageTracking:
    @pytest.mark.asyncio
    async def test_records_usage_when_tracker_set(self) -> None:
        tracker = UsageTracker()
        delegate = TestModel()
        # Make the delegate return a fixed response with known usage.
        delegate.custom_output_text = "hi"
        wrapper = KompendModel(delegate, usage_tracker=tracker)

        # Drive a minimal request.
        params = ModelRequestParameters()
        msgs: list[ModelRequest | ModelResponse] = [ModelRequest(parts=[UserPromptPart(content="ping")])]
        await wrapper.request(msgs, None, params)

        assert tracker.prompt_tokens >= 0
        assert tracker.call_count >= 1  # model call recorded

    @pytest.mark.asyncio
    async def test_no_tracker_no_error(self) -> None:
        """Wrapper works without a usage tracker (just skips tracking)."""
        delegate = TestModel()
        wrapper = KompendModel(delegate, usage_tracker=None)
        params = ModelRequestParameters()
        msgs: list[ModelRequest | ModelResponse] = [ModelRequest(parts=[UserPromptPart(content="ping")])]
        resp = await wrapper.request(msgs, None, params)
        assert resp is not None


class TestReasoningEffort:
    def test_no_effort_returns_settings_unchanged(self) -> None:
        wrapper = KompendModel(TestModel(), reasoning_effort=None)
        settings: ModelSettings = {"timeout": 30.0}
        assert wrapper._merge_reasoning(settings) is settings

    def test_effort_injected_as_thinking(self) -> None:
        wrapper = KompendModel(TestModel(), reasoning_effort="low")
        merged = wrapper._merge_reasoning({"timeout": 30.0})
        assert merged is not None
        assert merged["thinking"] == "low"
        assert merged["timeout"] == 30.0

    def test_none_maps_to_false(self) -> None:
        """``reasoning_effort='none'`` disables thinking (``thinking=False``)."""
        wrapper = KompendModel(TestModel(), reasoning_effort="none")
        merged = wrapper._merge_reasoning(None)
        assert merged is not None
        assert merged["thinking"] is False

    def test_thinking_does_not_override_existing_setting(self) -> None:
        """If thinking already in settings, wrapper doesn't clobber it."""
        wrapper = KompendModel(TestModel(), reasoning_effort="low")
        merged = wrapper._merge_reasoning({"thinking": "high"})
        assert merged is not None
        assert merged["thinking"] == "high"

    def test_effort_creates_settings_from_none(self) -> None:
        wrapper = KompendModel(TestModel(), reasoning_effort="medium")
        merged = wrapper._merge_reasoning(None)
        assert merged is not None
        assert merged["thinking"] == "medium"

    def test_unknown_effort_raises(self) -> None:
        """An unknown effort fails at construction instead of warn+ignore."""
        with pytest.raises(ValueError, match="bogus"):
            KompendModel(TestModel(), reasoning_effort="bogus")

    def test_default_member_leaves_settings_untouched(self) -> None:
        """``default`` means "no thinking override" - nothing is injected."""
        wrapper = KompendModel(TestModel(), reasoning_effort="default")
        assert wrapper._merge_reasoning(None) is None  # noqa: SLF001

    def test_openai_backend_sends_the_native_effort_and_gate(self) -> None:
        """A model whose profile claims no thinking still gets both fields."""
        wrapper = KompendModel(self._openai(), reasoning_effort="low")
        merged = cast("dict[str, Any]", wrapper._merge_reasoning(None))  # noqa: SLF001
        assert merged["thinking"] == "low"
        assert merged["openai_reasoning_effort"] == "low"
        assert merged["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}}

    def test_openai_backend_off_closes_the_gate(self) -> None:
        wrapper = KompendModel(self._openai(), reasoning_effort="off")
        merged = cast("dict[str, Any]", wrapper._merge_reasoning(None))  # noqa: SLF001
        assert merged["thinking"] is False
        assert merged["openai_reasoning_effort"] == "none"
        assert merged["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}

    def test_explicit_value_beats_the_generic_rung(self) -> None:
        wrapper = KompendModel(
            self._openai(),
            reasoning_effort="low",
            explicit_reasoning_effort="medium",
        )
        merged = cast("dict[str, Any]", wrapper._merge_reasoning(None))  # noqa: SLF001
        assert merged["openai_reasoning_effort"] == "medium"

    def test_existing_extra_body_is_preserved(self) -> None:
        wrapper = KompendModel(self._openai(), reasoning_effort="low")
        merged = cast("dict[str, Any]", wrapper._merge_reasoning({"extra_body": {"num_ctx": 8192}}))  # noqa: SLF001
        extra = cast("dict[str, Any]", merged["extra_body"])
        assert extra["num_ctx"] == 8192
        assert extra["chat_template_kwargs"] == {"enable_thinking": True}

    @staticmethod
    def _openai() -> Model:
        """A stand-in delegate whose class name marks the OpenAI wire family."""
        return cast("Model", OpenAIChatModel())


class TestDelegation:
    def test_model_name_delegates(self) -> None:
        delegate = TestModel()
        wrapper = KompendModel(delegate)
        assert wrapper.model_name == delegate.model_name

    def test_system_delegates(self) -> None:
        delegate = TestModel()
        wrapper = KompendModel(delegate)
        assert wrapper.system == delegate.system

    def test_delegate_property_exposes_inner_model(self) -> None:
        delegate = TestModel()
        wrapper = KompendModel(delegate)
        assert wrapper.delegate is delegate

    @pytest.mark.asyncio
    async def test_request_returns_delegate_response(self) -> None:
        expected = _make_response("test-output")
        delegate = MagicMock(spec=TestModel)
        delegate.request = AsyncMock(return_value=expected)
        delegate.model_name = "test-model"
        wrapper = KompendModel(delegate)
        params = ModelRequestParameters()
        msgs: list[ModelRequest | ModelResponse] = [ModelRequest(parts=[UserPromptPart(content="x")])]
        result = await wrapper.request(msgs, None, params)
        assert result is expected


class TestRequestScopedPostprocessing:
    """A nested text call must not inherit its parent's output schema."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "summary",
        [
            '## Artifacts\nExample: [{"title": "IVAS"}]',
            '## Artifacts\nExample: {"pages": [{"title": "IVAS"}]}',
        ],
    )
    async def test_a_text_request_keeps_a_summary_containing_json(self, summary: str) -> None:
        delegate = MagicMock(spec=TestModel)
        delegate.model_name = "test-model"
        delegate.request = AsyncMock(return_value=_make_response(summary))
        wrapper = KompendModel(delegate, agent=_parent_agent())

        result = await wrapper.request(_msgs(), None, ModelRequestParameters(output_mode="text"))

        assert len(result.parts) == 1
        assert isinstance(result.parts[0], TextPart)
        assert result.parts[0].content == summary

    @pytest.mark.asyncio
    async def test_a_structured_request_still_converts_json_text(self) -> None:
        delegate = MagicMock(spec=TestModel)
        delegate.model_name = "test-model"
        delegate.request = AsyncMock(return_value=_make_response('{"pages": [{"title": "IVAS"}]}'))
        wrapper = KompendModel(delegate, agent=_parent_agent())

        result = await wrapper.request(_msgs(), None, ModelRequestParameters(output_mode="tool"))

        assert isinstance(result.parts[0], ToolCallPart)
        assert result.parts[0].tool_name == "final_result"

    @pytest.mark.asyncio
    async def test_a_streamed_text_request_keeps_a_summary_containing_json(self) -> None:
        summary = '## Artifacts\nExample: [{"title": "IVAS"}]'
        delegate = TestModel()
        delegate.custom_output_text = summary
        wrapper = KompendModel(delegate, agent=_parent_agent())

        async with wrapper.request_stream(_msgs(), None, ModelRequestParameters(output_mode="text")) as streamed:
            async for _event in streamed:
                pass
            response = streamed.get()

        assert isinstance(response.parts[0], TextPart)
        assert response.parts[0].content == summary


class TestDebugSaving:
    @pytest.mark.asyncio
    async def test_debug_not_saved_when_no_agent(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without an agent reference, debug saving is a no-op even if dir set."""
        monkeypatch.setenv(EnvVar.DEBUG_LLM_DIR, str(tmp_path))
        wrapper = KompendModel(TestModel(), agent=None)
        params = ModelRequestParameters()
        msgs: list[ModelRequest | ModelResponse] = [ModelRequest(parts=[UserPromptPart(content="ping")])]
        await wrapper.request(msgs, None, params)
        # No files written.
        assert list(tmp_path.iterdir()) == []


class TestEmptyAnswerResample:
    """A blank structured answer is sampling noise, so it is resampled once."""

    @pytest.mark.asyncio
    async def test_a_blank_answer_is_resampled_once(self) -> None:
        delegate = MagicMock(spec=TestModel)
        delegate.model_name = "test-model"
        delegate.request = AsyncMock(side_effect=[_make_response(""), _make_response("answered")])
        wrapper = KompendModel(delegate)

        result = await wrapper.request(_msgs(), None, _structured())

        assert delegate.request.await_count == 2
        assert isinstance(result.parts[0], TextPart)
        assert result.parts[0].content == "answered"

    @pytest.mark.asyncio
    async def test_a_second_blank_answer_escalates(self) -> None:
        delegate = MagicMock(spec=TestModel)
        delegate.model_name = "test-model"
        delegate.request = AsyncMock(side_effect=[_make_response(""), _make_response("   ")])
        wrapper = KompendModel(delegate)

        with pytest.raises(EmptyAnswerError, match="again"):
            await wrapper.request(_msgs(), None, _structured())

        assert delegate.request.await_count == 2

    @pytest.mark.asyncio
    async def test_a_text_request_is_never_resampled(self) -> None:
        """An empty answer is a legitimate text answer, so there is nothing to retry."""
        delegate = MagicMock(spec=TestModel)
        delegate.model_name = "test-model"
        delegate.request = AsyncMock(return_value=_make_response(""))
        wrapper = KompendModel(delegate)

        await wrapper.request(_msgs(), None, ModelRequestParameters(output_mode="text"))

        assert delegate.request.await_count == 1


class _SettingsSpy(TestModel):
    """A TestModel that remembers the settings its caller forwarded."""

    def __init__(self) -> None:
        super().__init__()
        self.seen_settings: ModelSettings | None = None

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        self.seen_settings = model_settings
        async with super().request_stream(messages, model_settings, model_request_parameters, run_context) as streamed:
            yield streamed


class TestRequestStream:
    """pydantic-ai routes every run whose agent listens to events through
    ``request_stream`` — and the usage gauge is such a listener, so this
    method is what keeps tracked agents alive on harness 0.70 (run
    5861db13: 526 reference units failed with ``does not support streamed
    requests``).
    """

    @pytest.mark.asyncio
    async def test_a_streamed_request_records_usage_and_elapsed(self) -> None:
        tracker = UsageTracker()
        delegate = TestModel()
        delegate.custom_output_text = "hi"
        wrapper = KompendModel(delegate, usage_tracker=tracker)

        async with wrapper.request_stream(_msgs(), None, ModelRequestParameters(output_mode="text")) as streamed:
            async for _event in streamed:
                pass

        assert tracker.call_count == 1
        samples = tracker.samples_for()
        assert samples, "a streamed request must leave a throughput sample"
        assert samples[-1].elapsed_s > 0

    @pytest.mark.asyncio
    async def test_a_streamed_request_forwards_the_merged_reasoning(self) -> None:
        delegate = _SettingsSpy()
        wrapper = KompendModel(delegate, reasoning_effort=ReasoningEffort.NONE)

        async with wrapper.request_stream(_msgs(), None, ModelRequestParameters(output_mode="text")) as streamed:
            async for _event in streamed:
                pass

        assert delegate.seen_settings == {"thinking": False, "openai_reasoning_effort": "none"}

    def test_an_event_listening_agent_runs_to_completion(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The gauge capability forces the streamed path; the run must survive it.

        Regression for run 5861db13: an agent with a usage tracker gets the
        ``UsageGauge`` capability (its ``@on_event`` listener makes
        pydantic-ai stream every request), and a tracked reference-extraction
        agent failed all 526 units with ``does not support streamed
        requests``. The delegate here supports ONLY streaming, so a run that
        falls back to the plain path fails loudly instead of silently.
        """
        tracker = UsageTracker()

        class _StreamOnly(TestModel):
            async def request(self, messages, model_settings=None, model_request_parameters=None) -> Never:  # noqa: ANN001, PLR6301
                raise AssertionError("the gauge must route this run through request_stream")

        wrapper = KompendModel(_StreamOnly(), usage_tracker=tracker)

        class _A(KompendAgentBase[Any, Any]):
            pass

        monkeypatch.setattr(_A, "model_builder", staticmethod(lambda _model_string: wrapper))
        # ``context_manager="default"`` is what attaches the compaction
        # capability the gauge requires (the gauge attaches only alongside it).
        agent = _A(model_string="ollama/noop", usage_tracker=tracker, llm=LLMConfig(context_manager="default"))
        deps = cast("Any", SimpleNamespace(source_id="src"))

        result = agent.run(deps, user_prompt="ping")

        assert isinstance(result, str)
        assert tracker.call_count == 1


def _parent_agent() -> Any:
    """The parent agent whose structured schema a nested text call must not inherit."""
    return SimpleNamespace(
        output_type=GenerationOutput,
        result_type=GenerationOutput,
        stage="generation",
        current_source_id="seg-1",
        _last_debug_file=None,
    )


def _msgs() -> list[ModelRequest | ModelResponse]:
    """A one-prompt history, the minimum a request needs."""
    return [ModelRequest(parts=[UserPromptPart(content="ping")])]


def _structured() -> ModelRequestParameters:
    """A prompted structured-output request: a blank answer there is a failure."""
    return ModelRequestParameters(output_mode="tool")


def _make_response(text: str = "hello", *, input_tokens: int = 10, output_tokens: int = 5) -> ModelResponse:
    """Build a ModelResponse with usage, matching native-model shape."""
    usage = MagicMock()
    usage.input_tokens = input_tokens
    usage.output_tokens = output_tokens
    return ModelResponse(
        parts=[TextPart(content=text)],
        usage=usage,
        model_name="test-model",
    )

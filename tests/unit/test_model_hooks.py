"""Tests for ModelRuntimeHooks and UsageTrackingModel (native capability path)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic_ai.exceptions import RetryModelRequest
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RequestUsage, RunUsage

from kompend.agents.base.model_hooks import ModelRuntimeHooks, UsageTrackingModel
from kompend.agents.failure import EmptyAnswerError
from kompend.compilation.schema import GenerationOutput
from kompend.llm.usage import UsageTracker


class TestModelRuntimeHooks:
    async def test_records_usage_and_repairs_json_text(self) -> None:
        tracker = UsageTracker()
        hooks = ModelRuntimeHooks(_host(), usage_tracker=tracker)
        response = _response('{"pages": [{"title": "M", "content": "hello"}]}')

        out = await hooks.after_model_request(_ctx(), request_context=_request_context(), response=response)

        assert tracker.call_count == 1
        assert tracker.prompt_tokens == 10
        assert tracker.completion_tokens == 5
        assert out.parts[0].__class__.__name__ == "ToolCallPart"

    async def test_text_mode_is_never_repaired_or_resampled(self) -> None:
        hooks = ModelRuntimeHooks(_host(), usage_tracker=UsageTracker())
        response = _response('{"pages": []}')
        out = await hooks.after_model_request(_ctx(), request_context=_request_context(output_mode="text"), response=response)
        assert out is response
        assert isinstance(out.parts[0], TextPart)

    async def test_blank_structured_answer_resamples_once_then_escalates(self) -> None:
        hooks = ModelRuntimeHooks(_host(), usage_tracker=UsageTracker())
        ctx = _ctx()
        with pytest.raises(RetryModelRequest):
            await hooks.after_model_request(ctx, request_context=_request_context(), response=_response(""))
        with pytest.raises(EmptyAnswerError):
            await hooks.after_model_request(ctx, request_context=_request_context(), response=_response("   "))


class TestUsageTrackingModel:
    async def test_records_usage_for_direct_calls(self) -> None:
        tracker = UsageTracker()
        delegate = TestModel()
        delegate.custom_output_text = "hi"
        model = UsageTrackingModel(delegate, usage_tracker=tracker)
        messages: list[ModelMessage] = [ModelRequest(parts=[])]
        await model.request(messages, None, ModelRequestParameters())
        assert tracker.call_count == 1

    async def test_forwards_profile_and_context_window(self) -> None:
        delegate = TestModel()
        model = UsageTrackingModel(delegate, usage_tracker=None)
        assert model.profile == delegate.profile
        assert model.context_window == delegate.context_window


def _host() -> Any:
    return SimpleNamespace(
        model_string="test:model",
        result_type=GenerationOutput,
        stage="test",
        current_source_id="src-1",
        _last_debug_file=None,
    )


def _ctx() -> RunContext[object]:
    return RunContext(deps=object(), model=TestModel(), usage=RunUsage())


def _request_context(*, output_mode: str = "tool") -> ModelRequestContext:
    return ModelRequestContext(
        model=TestModel(),
        messages=[ModelRequest(parts=[])],
        model_settings=None,
        model_request_parameters=ModelRequestParameters(output_mode=cast(Any, output_mode)),
    )


def _response(text: str) -> ModelResponse:
    return ModelResponse(
        parts=[TextPart(content=text)],
        usage=RequestUsage(input_tokens=10, output_tokens=5),
        model_name="test-model",
    )

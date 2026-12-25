"""Model runtime capability: usage tracking, debug dumps, repair, blank guard.

Implemented as a pydantic-ai ``AbstractCapability`` rather than a ``Model``
subclass so ``Model.prepare_request``, ``customize_request_parameters``,
``profile`` and ``context_window`` stay 100% native and ``DecisionModel``
requests (whose ``prepare_request`` translates ``output_type`` into questions)
are never intercepted as chat JSON.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from time import monotonic
from typing import Any, Protocol

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import RetryModelRequest
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart
from pydantic_ai.models import Model, ModelRequestContext, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.decision import DecisionModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import AgentDepsT, RunContext

from kompend.agents.failure import EmptyAnswerError
from kompend.llm.debug import _DebugSource, messages_to_debug_dicts, save_debug_prompt
from kompend.llm.postprocess import (
    is_blank_structured,
    prompt_text_chars,
    repair_structured_response,
    result_schema,
)
from kompend.llm.usage import UsageTracker

_EMPTY_ANSWER_RESAMPLES = 1


@dataclass
class ModelRuntimeHooks(AbstractCapability[AgentDepsT]):
    """Attach usage/debug recording and chat structured-output repair to an agent."""

    host: ModelHookHost
    usage_tracker: UsageTracker | None = None
    _resamples: dict[tuple[str | None, int], int] = field(default_factory=dict, init=False, repr=False)

    async def after_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        """Record usage/debug, then repair and guard chat structured output."""
        model_label = getattr(request_context.model, "model_id", self.host.model_string)
        elapsed_s = _elapsed_seconds(request_context, response)
        usage = response.usage
        if self.usage_tracker is not None and usage is not None:
            self.usage_tracker.record(
                prompt_tokens=usage.input_tokens or 0,
                completion_tokens=usage.output_tokens or 0,
                model=model_label,
                elapsed_s=elapsed_s,
                prompt_chars=prompt_text_chars(request_context.messages),
                stage=getattr(self.host, "stage", "unknown"),
                cache_read_tokens=getattr(usage, "cache_read_tokens", 0) or 0,
                cache_write_tokens=getattr(usage, "cache_write_tokens", 0) or 0,
                reasoning_tokens=getattr(usage, "output_reasoning_tokens", 0) or 0,
            )

        self._save_debug(response, request_context)

        if isinstance(request_context.model, DecisionModel):
            return response
        if request_context.model_request_parameters.output_mode == "text":
            return response

        repair_structured_response(response, result_schema(self.host.result_type))
        key = (ctx.run_id, ctx.run_step)
        if not is_blank_structured(response):
            self._resamples.pop(key, None)
            return response

        used = self._resamples.get(key, 0)
        if used < _EMPTY_ANSWER_RESAMPLES:
            self._resamples[key] = used + 1
            raise RetryModelRequest()
        self._resamples.pop(key, None)
        raise EmptyAnswerError(f"Model '{model_label}' returned an empty structured answer after one resample")

    def _save_debug(self, response: ModelResponse, request_context: ModelRequestContext) -> None:
        """Write a debug dump when ``KOMP_DEBUG_LLM_DIR`` is configured (handled by helper)."""
        messages = list(request_context.messages) + [response]
        user_turns = sum(1 for m in messages if isinstance(m, ModelRequest))
        content = next((p.content for p in response.parts if isinstance(p, TextPart)), "")
        finish_reason = getattr(response, "finish_reason", None) or "stop"
        filepath = save_debug_prompt(
            self.host,
            self.host.model_string,
            messages_to_debug_dicts(messages),
            {"model": self.host.model_string},  # nocheck: debug log dict, not wiki metadata
            content,
            str(finish_reason),
            user_turns=user_turns,
            assistant_turns=len(messages) - user_turns,
        )
        if filepath is not None:
            self.host._last_debug_file = filepath


class ModelHookHost(_DebugSource, Protocol):
    """Agent surface this capability reads."""

    model_string: str
    result_type: type

    @property
    def stage(self) -> str:
        """Pipeline stage label used for per-stage usage accounting."""


class UsageTrackingModel(WrapperModel):
    """Native ``WrapperModel`` recording usage for direct model calls.

    Agent runs use ``ModelRuntimeHooks``; direct calls that bypass agent
    capabilities are recorded by this wrapper at the model boundary.
    ``WrapperModel`` forwards ``prepare_request``, ``profile`` and
    ``context_window`` to the wrapped model unchanged.
    """

    def __init__(self, wrapped: Model, *, usage_tracker: UsageTracker | None) -> None:
        super().__init__(wrapped)
        self._usage_tracker = usage_tracker

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        started = monotonic()
        response = await super().request(messages, model_settings, model_request_parameters)
        self._record(messages, response, monotonic() - started)
        return response

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        started = monotonic()
        async with super().request_stream(messages, model_settings, model_request_parameters, run_context) as streamed:
            yield streamed
            try:
                response = streamed.get()
            except RuntimeError:
                return
            self._record(messages, response, monotonic() - started)

    def _record(self, messages: list[ModelMessage], response: ModelResponse, elapsed_s: float) -> None:
        if self._usage_tracker is None or response.usage is None:
            return
        self._usage_tracker.record(
            prompt_tokens=response.usage.input_tokens or 0,
            completion_tokens=response.usage.output_tokens or 0,
            model=self.model_id,
            elapsed_s=elapsed_s,
            prompt_chars=prompt_text_chars(messages),
        )


def _elapsed_seconds(request_context: ModelRequestContext, response: ModelResponse) -> float:
    """Wall time from the newest request timestamp to the response timestamp."""
    for message in reversed(request_context.messages):
        if isinstance(message, ModelRequest) and message.timestamp is not None and response.timestamp is not None:
            return max(0.0, (response.timestamp - message.timestamp).total_seconds())
    return 0.0

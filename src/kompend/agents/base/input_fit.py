"""Refuse a model request whose input cannot fit the window.

The send path prices the first request of a run
(:func:`kompend.agents.base.retries.require_input_fit`); a run makes more
than one. pydantic-ai retries a rejected answer inside the same run with
that answer still in the history, so the next request can be larger than
the window. This capability prices every request at the per-request seam
and refuses an oversized one with the typed overflow the stages re-plan on:
extraction halves the batch, generation halves the segment. Nothing is
cropped - the request is refused and the stage splits the payload.

The refusal carries the measured parts: the newest request, the older
history, the pinned task and the largest single message. A stage can tell a
payload problem from a history problem without re-reading the transcript.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, ToolReturnPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_harness.compaction import estimate_message_tokens, is_pinned

from kompend.agents.context.report import ContextOverflow, ContextSizes
from kompend.core.utils.exceptions import LLMContextOverflowError

__all__ = ["RequestFitGuard", "attribute_request", "input_fit_message", "input_fit_refusal"]


@dataclass
class RequestFitGuard(AbstractCapability[AgentDepsT]):
    """Refuse each model request whose input alone does not fit the window.

    The agent supplies the estimator; the capability only carries it to the
    per-request seam. An unknown size leaves the request alone - the
    provider's own rejection stays the backstop there.

    *sizes_for* is optional and diagnostic: when supplied, the refusal is a
    :class:`~kompend.agents.context.report.ContextOverflow` carrying the cause
    and the measured parts. Without it the guard keeps the historical
    :class:`LLMContextOverflowError` shape for callers that only need "no".
    """

    agent_name: str
    context_window: int
    tokens_for: Callable[[list[ModelMessage]], int | None]
    sizes_for: Callable[[list[ModelMessage]], ContextSizes] | None = None

    async def before_model_request(
        self,
        ctx: RunContext[AgentDepsT] | None,
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Price this request's messages and refuse an oversized one."""
        del ctx  # the estimate depends on the messages, not on the deps
        messages = list(request_context.messages)
        tokens = self.tokens_for(messages)
        if tokens is not None and tokens > self.context_window:
            if self.sizes_for is not None:
                sizes = self.sizes_for(messages)
                raise ContextOverflow(
                    input_fit_message(self.agent_name, tokens, self.context_window),
                    cause=sizes.cause(),
                    sizes=sizes,
                    agent_name=self.agent_name,
                )
            raise input_fit_refusal(self.agent_name, tokens, self.context_window)
        return request_context


def input_fit_refusal(agent_name: str, tokens: int, window: int) -> LLMContextOverflowError:
    """The typed refusal both send-path checks raise for an oversized input."""
    return LLMContextOverflowError(input_fit_message(agent_name, tokens, window), stated_limit=window)


def input_fit_message(agent_name: str, tokens: int, window: int) -> str:
    """The one wording every input-fit refusal uses."""
    return (
        f"Agent '{agent_name}' refused to send a ~{tokens}-token prompt to a {window}-token window: "
        "the input alone does not fit, so the provider would reject it. Nothing was cropped - split the payload "
        "into smaller requests, or raise the model's context window."
    )


def attribute_request(
    messages: Sequence[ModelMessage],
    tokenizer: Callable[[str], int],
    *,
    window: int,
) -> ContextSizes:
    """Measure the parts of one request, using the harness's usage-aware count.

    The newest message is priced as the current payload; the messages before it
    are the history. A pinned message is counted separately, and the largest
    single message is named so a large tool return is visible in the report.
    """
    counts = estimate_message_tokens(messages, tokenizer)
    total = sum(counts)
    pinned = sum(count for message, count in zip(messages, counts, strict=True) if any(is_pinned(part) for part in message.parts))
    newest = counts[-1] if counts else 0
    newest_is_tool = bool(messages) and any(isinstance(part, ToolReturnPart) for part in messages[-1].parts)
    return ContextSizes(
        window=window,
        total=total,
        pinned=pinned,
        history=max(0, total - pinned - newest),
        payload=newest,
        largest=max(counts, default=0),
        message_count=len(counts),
        payload_is_tool=newest_is_tool,
    )

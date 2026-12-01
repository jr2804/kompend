"""Abort a response that spends more than the answer reserve.

The request planner promises a model an answer it can finish: the window minus
the answer reserve is what the payload may use, so the reserve is the most a
response can contain and still be a complete answer. A model that ignores that
promise - a runaway prose block, or a thinking loop that never gets to the
answer - otherwise burns the whole remaining window: run d2aa99bf produced a
single text part of ~97 800 tokens, which no compaction tier can trim, so the
session's history stayed above its own window and every later request in it
failed.

The watchdog decides from the *stream*, not from the provider: kompend still
sends no ``max_tokens`` (see ``kompend.llm.AGENTS.md``), and a server that has
no ceiling of its own is bounded here instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, on_event
from pydantic_ai.messages import (
    PartDeltaEvent,
    PartStartEvent,
    TextPartDelta,
    ThinkingPartDelta,
    ToolCallPartDelta,
)
from pydantic_ai.models import ModelRequestContext

from kompend.core.text.density import CONSERVATIVE_CHARS_PER_TOKEN
from kompend.core.utils.exceptions import OutputBudgetExceeded

__all__ = ["AnswerBudgetWatchdog", "OutputBudgetExceeded"]


@dataclass
class AnswerBudgetWatchdog(AbstractCapability[object]):
    """Stop a response at the answer reserve instead of at the window edge.

    Counts every delta of the current response - thinking, text and tool-call
    arguments alike - and raises :class:`OutputBudgetExceeded` the moment the
    conservative token estimate crosses *answer_tokens*. The caller treats that
    as a payload-size verdict (the payload is split and retried smaller), which
    is the honest remedy: a request whose answer cannot fit did not fit.
    """

    answer_tokens: int
    chars_per_token: float = CONSERVATIVE_CHARS_PER_TOKEN
    _spent_chars: int = field(default=0, init=False)
    _aborted: bool = field(default=False, init=False)

    async def before_model_request(
        self,
        ctx: RunContext[object],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Give every model request the full reserve.

        The budget is per request, not per run: a summarizer session asks
        several times in a tool loop, and each answer is a separate promise.
        Resetting on ``PartStartEvent.previous_part_kind is None`` looked
        equivalent but is not - a reasoning model opens a *new part* every
        time it resumes thinking (run 47ecb878: 54 904 tokens generated
        against an 8 192 reserve, because each resumed part restarted the
        count).
        """
        del ctx
        self._spent_chars = 0
        self._aborted = False
        return request_context

    @on_event(PartStartEvent)
    async def _on_part_start(self, ctx: RunContext[object], event: PartStartEvent) -> None:
        del ctx
        if self._aborted:
            # The verdict is already in; a later part would only inflate the
            # number in the message (run ced917d3 reported ~158 250 tokens for
            # a response that had crossed the reserve long before).
            return
        # A non-streaming server delivers the whole part here and never sends a
        # delta - that is the 97k-token text part of run d2aa99bf, so the
        # start event counts too.
        self._account(_part_chars(event.part))

    @on_event(PartDeltaEvent)
    async def _on_part_delta(self, ctx: RunContext[object], event: PartDeltaEvent) -> None:
        del ctx
        if self._aborted:
            return
        self._account(_delta_chars(event.delta))

    def _account(self, chars: int) -> None:
        if chars <= 0:
            return
        self._spent_chars += chars
        spent = int(self._spent_chars / self.chars_per_token)
        if spent <= self.answer_tokens:
            return
        self._aborted = True
        raise OutputBudgetExceeded(
            f"response exceeded the answer reserve of {self.answer_tokens} token(s) (~{spent} generated); the request cannot deliver a complete answer"
        )


def _part_chars(part: object) -> int:
    """Answer characters carried by a fully delivered part."""
    content = getattr(part, "content", None)
    if isinstance(content, str):
        return len(content)
    args = getattr(part, "args", None)
    return len(args) if isinstance(args, str) else 0


def _delta_chars(delta: object) -> int:
    """Answer characters carried by one streamed delta."""
    if isinstance(delta, TextPartDelta | ThinkingPartDelta):
        return len(delta.content_delta or "")
    if isinstance(delta, ToolCallPartDelta):
        return len(delta.args_delta or "")
    # Signature and provider-specific deltas carry no answer text.
    return 0

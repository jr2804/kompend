"""Abort a response that outgrows what the context window has left.

The request planner leaves an *answer reserve* free when it sizes a payload,
but the reserve is a planning assumption, not a cap: a prompt that ends up
smaller than planned leaves the model more room, and a provider that streams
its reasoning spends tokens the planner did not budget for. The bound that
actually protects the session is the window itself - a response larger than
``window - prompt - safety`` cannot coexist with its own prompt. Run d2aa99bf
produced a single text part of ~97 800 tokens against a 64k window; no
compaction tier can trim a message that large, so every later request in that
session overflowed.

Reasoning is metered separately. Each rung of the reasoning ladder carries a
share of the answer reserve (:func:`thinking_budget_fraction`); a server that
ignores the off switch still burns the window on thinking, so the watchdog
aborts once the thinking channel has spent its rung's share, before it can
starve the answer. Text and tool-call arguments share the rest of the window -
they are the answer.

The watchdog decides from the *stream*, not from the provider: kompend still
sends no ``max_tokens`` (see ``kompend.llm.AGENTS.md``), and a server that has
no ceiling of its own is bounded here instead. Both sides of the window are
counted at :data:`~kompend.core.text.density.BOUND_CHARS_PER_TOKEN` - the
corpus median, not the planner's pessimistic floor - because a bound that
fires on valid work is a lost result: at the floor a complete 55 234-character
extraction answer read as "22 093 tokens" and was discarded (run 0c881fc1),
and generation paid an abort on every segment (run 0c881fc1). The planner
still sizes requests at the floor, so the payload is planned conservatively;
when a prompt really is too large for the provider, its rejection is the
backstop and the stage that sent it splits.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, on_event
from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolCallPart,
    ToolCallPartDelta,
)
from pydantic_ai.models import InstructionPart, ModelRequestContext

from kompend.core.text.density import BOUND_CHARS_PER_TOKEN
from kompend.core.utils.exceptions import OutputBudgetExceeded
from kompend.llm.context_window import answer_reserve_tokens

__all__ = ["AnswerBudgetWatchdog", "OutputBudgetExceeded"]

_THINKING = "thinking"
_TEXT = "text"
_TOOL = "tool"

logger = logging.getLogger(__name__)


@dataclass
class AnswerBudgetWatchdog(AbstractCapability[object]):
    """Stop a response that cannot fit beside its own prompt.

    *window_tokens* is the model's full window; every request computes what
    the prompt (messages plus instruction parts) leaves of it - minus
    *safety_tokens* - and that remainder is the most the response may generate. *thinking_tokens* caps the reasoning
    channel separately: ``0`` because the configured rung is "off" (a server
    that still thinks is talking past the gate), a positive share of the
    answer reserve for an on rung, ``None`` when the provider default stands
    and only the window bounds thinking.

    The abort raises :class:`OutputBudgetExceeded`, which the caller treats as
    a payload-size verdict (the payload is split and retried smaller), and it
    logs the composition of the response - thinking, text and tool-call
    characters - because an abort that does not say what it contained leaves
    the operator guessing which channel ran away.
    """

    window_tokens: int
    thinking_tokens: int | None = None
    safety_tokens: int = 0
    #: The bound counts both the prompt and the answer at the corpus median,
    #: not the planner's floor: at the floor a complete 55 234-character answer
    #: was discarded as "22 093 tokens" against 22 091 available (run
    #: 0c881fc1), and every generation segment aborted once on a prompt the
    #: provider would have accepted. A provider that does reject an oversized
    #: prompt is the backstop - the stage that sent it halves the payload.
    chars_per_token: float = BOUND_CHARS_PER_TOKEN
    #: The prompt is measured where the run can: once this model's own prompt
    #: density is known, that is a better estimate of what the window holds
    #: than any constant. The median over-counted a 21 262-token prompt as
    #: ~25 449 and the bound lost 4 187 tokens of answer room (run 0c881fc1).
    prompt_chars_per_token: float = BOUND_CHARS_PER_TOKEN
    _prompt_tokens: int = field(default=0, init=False)
    _answer_tokens: int = field(default=0, init=False)
    _spent: dict[str, int] = field(default_factory=dict, init=False)
    _aborted: bool = field(default=False, init=False)

    async def before_model_request(
        self,
        ctx: RunContext[object],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Give every model request the window it actually has left.

        The budget is per request, not per run: a summarizer session asks
        several times in a tool loop, and each request carries a different
        history. Resetting on ``PartStartEvent.previous_part_kind is None``
        looked equivalent but is not - a reasoning model opens a *new part*
        every time it resumes thinking (run 47ecb878: 54 904 tokens generated
        against an 8 192 reserve, because each resumed part restarted the
        count).
        """
        del ctx
        self._begin_request(
            _prompt_tokens(
                request_context.messages,
                self.prompt_chars_per_token,
                request_context.model_request_parameters.instruction_parts,
            )
        )
        return request_context

    def _begin_request(self, prompt_tokens: int | None) -> None:
        """Open a request with *prompt_tokens* (``None`` when unsized)."""
        self._aborted = False
        self._spent = {_THINKING: 0, _TEXT: 0, _TOOL: 0}
        if prompt_tokens is None:
            # The prompt would not serialize: fall back to the planner's
            # reserve, the bound every request promised before the watchdog
            # could see the real prompt.
            self._prompt_tokens = 0
            self._answer_tokens = answer_reserve_tokens(self.window_tokens)
            return
        self._prompt_tokens = prompt_tokens
        self._answer_tokens = max(1, self.window_tokens - prompt_tokens - self.safety_tokens)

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
        self._account(*_part_charge(event.part))

    @on_event(PartDeltaEvent)
    async def _on_part_delta(self, ctx: RunContext[object], event: PartDeltaEvent) -> None:
        del ctx
        if self._aborted:
            return
        self._account(*_delta_charge(event.delta))

    def _account(self, channel: str, chars: int) -> None:
        if chars <= 0:
            return
        self._spent[channel] += chars
        thinking = self._tokens(self._spent[_THINKING])
        if self.thinking_tokens is not None and thinking > self.thinking_tokens:
            self._abort("thinking", thinking)
        spent = self._tokens(sum(self._spent.values()))
        if spent > self._answer_tokens:
            self._abort("window", spent)

    def _tokens(self, chars: int) -> int:
        return int(chars / self.chars_per_token)

    def _abort(self, verdict: str, spent: int) -> None:
        self._aborted = True
        thinking = self._tokens(self._spent[_THINKING])
        text = self._tokens(self._spent[_TEXT])
        tool = self._tokens(self._spent[_TOOL])
        budget = "none" if self.thinking_tokens is None else str(self.thinking_tokens)
        logger.info(
            "Response aborted at the %s bound: thinking=%d chars (~%d tok, budget %s), text=%d chars (~%d tok), tool=%d chars (~%d tok); "
            "%d tok generated of %d available (prompt ~%d, window %d, safety %d)",
            verdict,
            self._spent[_THINKING],
            thinking,
            budget,
            self._spent[_TEXT],
            text,
            self._spent[_TOOL],
            tool,
            spent,
            self._answer_tokens,
            self._prompt_tokens,
            self.window_tokens,
            self.safety_tokens,
        )
        if verdict == "thinking":
            raise OutputBudgetExceeded(
                f"response spent ~{thinking} thinking token(s) against a budget of {self.thinking_tokens}; "
                "the thinking channel may not take the room the answer needs"
            )
        raise OutputBudgetExceeded(
            f"response exceeded the {self._answer_tokens} token(s) the context window had left after a ~{self._prompt_tokens}-token prompt "
            f"(~{spent} generated); the request cannot deliver a complete answer"
        )


def _prompt_tokens(
    messages: list[ModelMessage],
    chars_per_token: float,
    instruction_parts: list[InstructionPart] | None = None,
) -> int | None:
    """Conservative token count of the prompt about to be sent, or ``None``.

    The instructions are not part of the message list - they live in the
    request parameters - but they occupy the same window, and a rendered
    system prompt with skills can be thousands of tokens.
    """
    try:
        payload = ModelMessagesTypeAdapter.dump_json(messages)
    except (ValueError, TypeError):
        logger.debug("Prompt size is unknown; bounding the response by the answer reserve")
        return None
    chars = len(payload) + sum(len(part.content) for part in instruction_parts or ())
    return max(1, int(chars / chars_per_token))


def _part_charge(part: object) -> tuple[str, int]:
    """Channel and characters carried by a fully delivered part."""
    if isinstance(part, ThinkingPart):
        return _THINKING, len(part.content or "")
    if isinstance(part, TextPart):
        return _TEXT, len(part.content or "")
    if isinstance(part, ToolCallPart):
        args = part.args
        return _TOOL, len(args) if isinstance(args, str) else 0
    # Signature and provider-specific parts carry no answer text.
    return _TEXT, 0


def _delta_charge(delta: object) -> tuple[str, int]:
    """Channel and characters carried by one streamed delta."""
    if isinstance(delta, ThinkingPartDelta):
        return _THINKING, len(delta.content_delta or "")
    if isinstance(delta, TextPartDelta):
        return _TEXT, len(delta.content_delta or "")
    if isinstance(delta, ToolCallPartDelta):
        return _TOOL, len(delta.args_delta or "")
    # Signature and provider-specific deltas carry no answer text.
    return _TEXT, 0

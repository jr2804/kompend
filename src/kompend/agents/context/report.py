"""Typed context reports, causes and outcomes.

Every context refusal or adaptation carries the numbers that made it happen:
the window, the answer reserve, the fixed reservations, the payload, the
history, the pinned share and the largest single message. A log line without
these is a mystery; with them it is a diagnosis.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from kompend.agents.context.contract import ContextShape, ContextUnit
from kompend.core.models.enums import MetadataField
from kompend.core.utils.exceptions import LLMContextOverflowError, LLMOutputError

__all__ = [
    "ContextAction",
    "ContextCause",
    "ContextOutcome",
    "ContextOverflow",
    "ContextReport",
    "ContextSizes",
    "ContextStalled",
]


class ContextAction(StrEnum):
    """What the governor does about a cause."""

    SPLIT = "split"
    DROP_TOOL_RESULTS = "drop_tool_results"
    COMPACT = "compact"
    RESET = "reset"
    WINDOW_TOOL_RESULT = "window_tool_result"
    FAIL = "fail"


class ContextCause(StrEnum):
    """Why a request does not fit."""

    FIXED_OVERHEAD = "fixed_overhead"
    PAYLOAD = "payload"
    HISTORY = "history"
    PINNED = "pinned"
    TOOL_ROUND = "tool_round"
    OUTPUT_LIMIT = "output_limit"


@dataclass(frozen=True)
class ContextSizes:
    """The measured parts of one request, in tokens."""

    window: int
    total: int
    pinned: int
    history: int
    payload: int
    largest: int
    message_count: int
    payload_is_tool: bool = False

    def cause(self) -> ContextCause:
        """The most specific reason this request is over, for the guard.

        The stage's plan is authoritative; this attribution is what the
        per-request seam can say without the stage's splitter.
        """
        if self.pinned > self.window:
            return ContextCause.PINNED
        if self.payload_is_tool and self.payload >= self.history:
            return ContextCause.TOOL_ROUND
        if self.payload >= self.history:
            return ContextCause.PAYLOAD
        return ContextCause.HISTORY

    def as_extra(self) -> dict[str, int | bool]:
        return {
            MetadataField.CONTEXT_WINDOW.value: self.window,
            "context_total": self.total,
            "context_pinned": self.pinned,
            "context_history": self.history,
            "context_payload": self.payload,
            "context_largest": self.largest,
            "context_messages": self.message_count,
            "context_payload_is_tool": self.payload_is_tool,
        }


@dataclass(frozen=True)
class ContextReport:
    """One planned or adapted request, ready for a structured log line."""

    stage: str
    unit_id: str
    shape: ContextShape
    cause: ContextCause | None
    action: ContextAction | None
    attempt: int
    window: int
    answer: int
    safety: int
    reserved: int
    usable: int
    content: int
    payload_tokens: int
    history_tokens: int
    pinned_tokens: int
    largest_message: int
    target_tokens: int
    priced_before: int
    priced_after: int
    outcome: str

    def as_extra(self) -> dict[str, Any]:
        """Structured fields for the run log; one prefix so they group."""
        return {
            "context_stage": self.stage,
            "context_unit": self.unit_id,
            "context_shape": str(self.shape),
            "context_cause": str(self.cause) if self.cause else "",
            "context_action": str(self.action) if self.action else "",
            "context_attempt": self.attempt,
            MetadataField.CONTEXT_WINDOW.value: self.window,
            "context_answer": self.answer,
            "context_safety": self.safety,
            "context_reserved": self.reserved,
            "context_usable": self.usable,
            "context_content": self.content,
            "context_payload_tokens": self.payload_tokens,
            "context_history_tokens": self.history_tokens,
            "context_pinned_tokens": self.pinned_tokens,
            "context_largest_message": self.largest_message,
            "context_target_tokens": self.target_tokens,
            "context_priced_before": self.priced_before,
            "context_priced_after": self.priced_after,
            "context_outcome": self.outcome,
        }


@dataclass(frozen=True)
class ContextOutcome:
    """The governor's decision for one unit.

    ``units`` is non-empty for ``SPLIT`` and ``RESET``. ``COMPACT`` and
    ``DROP_TOOL_RESULTS`` are decisions the history engine executes before the
    next plan; they carry no replacement unit. ``terminal`` means the stage
    must apply its failure policy.
    """

    action: ContextAction | None
    cause: ContextCause | None
    report: ContextReport
    units: tuple[ContextUnit, ...] = ()
    terminal: bool = False


class ContextOverflow(LLMContextOverflowError):
    """A priced request that does not fit, with its cause and sizes.

    Subclasses :class:`LLMContextOverflowError`, so every existing handler that
    catches the old refusal keeps working while the stage gains the numbers to
    decide what to do next.
    """

    def __init__(
        self,
        message: str,
        *,
        cause: ContextCause,
        sizes: ContextSizes,
        agent_name: str,
        unit_id: str = "",
    ) -> None:
        super().__init__(message, stated_limit=sizes.window)
        self.cause = cause
        self.sizes = sizes
        self.agent_name = agent_name
        self.unit_id = unit_id


class ContextStalled(LLMOutputError):
    """An adaptation that did not reduce the priced request.

    A retry of the same size is the failure this class exists to prevent: the
    stage stops, records the report and applies its failure policy instead of
    paying for the same refusal again.
    """

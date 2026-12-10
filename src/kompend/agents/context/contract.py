"""Declarative context policy for one stage.

A contract is data. It says what the stage can do when a unit does not fit —
split it, reset its conversation, which tool results are rehydratable, and
what a terminal failure means — but not how to compute the window. That
arithmetic stays in :mod:`kompend.llm.request_budget` and the governor.

The stage builds the contract from its runtime (window, config, measured
sizes) and may pass a per-unit contract when a unit is smaller or larger than
the stage default. No agent class inherits anything from this module.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any

from pydantic_ai.messages import ModelMessage

from kompend.llm.context_window import ContextWindow
from kompend.llm.request_budget import DEFAULT_CHARS_PER_TOKEN

__all__ = [
    "ContextContract",
    "ContextFailurePolicy",
    "ContextShape",
    "ContextUnit",
]


class ContextFailurePolicy(StrEnum):
    """What a terminal context failure means for the stage.

    The governor decides *when* a unit is terminal; the stage declares what
    the run does with it.
    """

    FAIL_RUN = "fail_run"
    HOLE = "hole"
    SKIP_UNIT = "skip_unit"
    DEGRADE = "degrade"


class ContextShape(StrEnum):
    """How a stage talks to the model.

    ``SINGLE`` is one request per unit; ``WINDOWED`` pre-splits content into
    request-sized units; ``SESSION`` threads a conversation and tools;
    ``NESTED`` is a call made by another capability (compaction summarizer,
    relevance judge, RLM child).
    """

    SINGLE = "single"
    WINDOWED = "windowed"
    SESSION = "session"
    NESTED = "nested"


@dataclass(frozen=True)
class ContextUnit:
    """One request the stage wants to send.

    ``payload`` is the rendered new content. ``history`` is the conversation
    already sent, if any. The governor prices the sum; it never edits either.
    """

    stage: str
    unit_id: str
    payload: str
    history: Sequence[ModelMessage] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def with_payload(self, payload: str, *, unit_id: str | None = None) -> ContextUnit:
        """Return a copy with a new payload, keeping the history."""
        return replace(self, payload=payload, unit_id=unit_id or self.unit_id)

    def without_history(self) -> ContextUnit:
        """Return a copy with no conversation history."""
        return replace(self, history=None)


@dataclass(frozen=True)
class ContextContract:
    """How one stage manages the context of its units.

    Parameters
    ----------
    stage:
        Stage name for reports and failures.
    shape:
        Single, windowed, session or nested — selects the features.
    window:
        The discovered model window this stage plans against.
    reserved:
        Named fixed payloads that are not the unit's content (system prompt,
        prompt template, known titles, pinned facts, tool framing).
    answer_tokens / safety_tokens:
        Defaults from the window. Pass an explicit value only with a measured
        reason.
    utilization:
        Share of the remaining content budget the stage may fill; the rest is
        headroom for the next turn.
    next_turn_reserve:
        Tokens kept free for one future tool result (or a retry). This is the
        reserve the incident was missing.
    chars_per_token:
        The measured density the stage sizes with. Defaults to the shared
        conservative floor.
    split:
        Semantic splitter. ``None`` means the unit is atomic.
    reset:
        Return the unit with a fresh conversation (the pinned task and the
        current payload stay). ``None`` means the stage cannot reset.
    rehydratable:
        Tool names whose results compaction may drop; the model can call the
        tool again to re-read them.
    max_adaptations:
        Terminal cap on the governor's decisions for one unit.
    failure:
        What a terminal context failure means for the run.
    allow_model_compaction:
        Whether the model may trigger a fold itself (the old
        ``compact_on_request`` flag).
    """

    stage: str
    shape: ContextShape
    window: ContextWindow
    reserved: Mapping[str, int] = field(default_factory=dict)
    answer_tokens: int | None = None
    safety_tokens: int | None = None
    utilization: float = 1.0
    next_turn_reserve: int = 0
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN
    split: Callable[[ContextUnit], tuple[ContextUnit, ContextUnit] | None] | None = None
    reset: Callable[[ContextUnit], ContextUnit] | None = None
    rehydratable: frozenset[str] = frozenset()
    max_adaptations: int = 2
    failure: ContextFailurePolicy = ContextFailurePolicy.FAIL_RUN
    allow_model_compaction: bool = False

"""Composed context management for every LLM stage.

The arithmetic lives in :mod:`kompend.llm.request_budget`; this package owns
the decision layer: a declarative :class:`ContextContract` per stage, a
:class:`ContextGovernor` that plans and adapts, and the typed reports every
refusal carries.

Nothing here is inherited by an agent. The governor is a service; the
pydantic-ai capability is a thin adapter around it.
"""

from __future__ import annotations

from kompend.agents.context.contract import (
    ContextContract,
    ContextFailurePolicy,
    ContextShape,
    ContextUnit,
)
from kompend.agents.context.governor import ContextGovernor, ContextPlan
from kompend.agents.context.history import (
    estimate_history_tokens,
    history_target_tokens,
    history_tokenizer,
    session_history_chars,
)
from kompend.agents.context.report import (
    ContextAction,
    ContextCause,
    ContextOutcome,
    ContextOverflow,
    ContextReport,
    ContextSizes,
    ContextStalled,
)

__all__ = [
    "ContextAction",
    "ContextCause",
    "ContextContract",
    "ContextFailurePolicy",
    "ContextGovernor",
    "ContextOutcome",
    "ContextOverflow",
    "ContextPlan",
    "ContextReport",
    "ContextShape",
    "ContextSizes",
    "ContextStalled",
    "ContextUnit",
    "estimate_history_tokens",
    "history_target_tokens",
    "history_tokenizer",
    "session_history_chars",
]

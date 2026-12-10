"""History targets shared by compaction and session-payload sizing.

Compaction triggers on a fraction of the usable window; a stage that hands a
payload to a session must keep it below the same line, or the harness folds
the content it just received on the first request. Both numbers are derived
from :class:`~kompend.llm.request_budget.RequestBudget` here so the
governor's target (window minus answer, safety, reserved payloads and the
next-turn reserve) is the one number every caller reads.
"""

from __future__ import annotations

from kompend.llm.context_window import ContextWindow
from kompend.llm.request_budget import RequestBudget


def history_bounded_chars(
    window: ContextWindow,
    *,
    chars_per_token: float,
    trigger_fraction: float,
    share: float = 0.5,
    reserved: int = 0,
    next_turn_reserve: int = 0,
) -> int:
    """Characters a session may deliver without compacting its own history.

    *share* leaves room inside the trigger for the system prompt, the plan
    view and the answers the session writes before compaction fires.
    """
    target = history_target_tokens(window, reserved=reserved, next_turn_reserve=next_turn_reserve)
    return max(1, int(target * trigger_fraction * share * chars_per_token))


def history_target_tokens(
    window: ContextWindow,
    *,
    reserved: int = 0,
    next_turn_reserve: int = 0,
) -> int:
    """Tokens a conversation history may occupy before compaction must act.

    *reserved* is fixed payload the request carries besides the history (the
    system prompt and tool framing); *next_turn_reserve* is room for the tool
    result that follows the request. The result is the sendable tail, not a
    fraction of the window: a caller that sizes a payload against it cannot
    hand the agent more than compaction would immediately fold.
    """
    budget = RequestBudget(
        window=window,
        reserved={"fixed": reserved} if reserved else {},
        next_turn_reserve=next_turn_reserve,
    )
    return budget.history_target

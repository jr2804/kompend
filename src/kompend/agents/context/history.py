"""History targets shared by compaction and session-payload sizing.

Compaction triggers on a fraction of the usable window; a stage that hands a
payload to a session must keep it below the same line, or the harness folds
the content it just received on the first request. Both numbers are derived
from the governor's :class:`~kompend.llm.request_budget.RequestBudget`
(window minus answer, safety, reserved payloads and the next-turn reserve) so
the target is the one number every caller reads.
"""

from __future__ import annotations

from collections.abc import Callable

from pydantic_ai.messages import ModelMessage
from pydantic_ai_harness.compaction import estimate_message_tokens

from kompend.agents.context.contract import ContextContract, ContextShape
from kompend.agents.context.governor import ContextGovernor
from kompend.llm.context_window import ContextWindow
from kompend.llm.request_budget import chars_to_tokens


def estimate_history_tokens(history: list[ModelMessage], *, chars_per_token: float) -> int:
    """Tokens a threaded conversation occupies in the next request.

    The harness estimator is anchored on provider usage and counts every
    message part, so extraction compaction, the generation fit guard and the
    governor price history with one function instead of three string walks.
    """
    return sum(estimate_message_tokens(history, history_tokenizer(chars_per_token)))


def history_tokenizer(chars_per_token: float) -> Callable[[str], int]:
    """The shared history tokenizer: the configured density as a token count."""
    return lambda text: chars_to_tokens(len(text), chars_per_token=chars_per_token)


def session_history_chars(
    contract: ContextContract,
    *,
    chars_per_token: float,
    trigger_fraction: float,
    share: float = 0.5,
) -> int:
    """Characters a session may deliver without compacting its own history.

    The target comes from the governor's budget for *contract*; *share*
    leaves room inside the trigger for the system prompt, the plan view and
    the answers the session writes before compaction fires.
    """
    target = ContextGovernor().budget_for(contract).history_target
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
    contract = ContextContract(
        stage="history",
        shape=ContextShape.SESSION,
        window=window,
        reserved={"fixed": reserved} if reserved else {},
        next_turn_reserve=next_turn_reserve,
    )
    return ContextGovernor().budget_for(contract).history_target

"""Adapter from generation overflow evidence to the context governor.

A generation segment request is measured at the fit gate and arrives here as
:class:`ContextSizes`. The adapter turns those measured parts into a
:class:`ContextPlan` against the generation contract; the governor decides
whether the failure is a split, a conversation reset or a terminal refusal.
The generation flow still owns the semantic segment split and the broker
bookkeeping.
"""

from __future__ import annotations

from dataclasses import replace

from pydantic_ai.messages import ModelMessage

from kompend.agents.context import (
    ContextCause,
    ContextContract,
    ContextGovernor,
    ContextOutcome,
    ContextPlan,
    ContextShape,
    ContextSizes,
    ContextUnit,
)
from kompend.llm.context_window import ContextSource, ContextWindow
from kompend.llm.request_budget import DEFAULT_CHARS_PER_TOKEN, RequestBudget, chars_to_tokens

__all__ = ["adapt_generation_context", "generation_context_contract", "plan_generation_request"]

_FALLBACK_WINDOW_TOKENS: int = 64_000
_FALLBACK_MAX_OUTPUT_TOKENS: int = 8_192


def adapt_generation_context(
    *,
    unit_id: str,
    payload: str,
    cause: ContextCause,
    sizes: ContextSizes | None,
    attempt: int,
    max_adaptations: int,
    budget: RequestBudget | None = None,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
    stage: str = "generation:agentic",
    prepass: bool = False,
) -> ContextOutcome:
    """Ask the governor what to do with one failed generation request.

    *sizes* is the measured parts from ContextOverflow; when a caller has
    only the cause (direct stage calls and unit tests) the sizes are derived
    from the contract so the same plan/cause path still runs. A refused
    pre-pass request can only split the segment: no pass ran yet to own a
    conversation reset, so a history or tool-round refusal is priced as a
    payload split while fixed and pinned refusals stay terminal.
    """
    contract = generation_context_contract(
        stage=stage,
        max_adaptations=max_adaptations,
        chars_per_token=chars_per_token,
        budget=budget,
    )
    if budget is None and cause is ContextCause.FIXED_OVERHEAD:
        contract = replace(contract, reserved={"fixed": contract.window.max_input})
    governor = ContextGovernor()
    unit = ContextUnit(stage=stage, unit_id=unit_id, payload=payload)
    payload_tokens = chars_to_tokens(len(payload), chars_per_token=chars_per_token) if payload else 0
    if prepass and cause not in (ContextCause.FIXED_OVERHEAD, ContextCause.PINNED):
        measured = _synthesized_sizes(contract, ContextCause.PAYLOAD, payload_tokens)
    else:
        measured = sizes if sizes is not None else _synthesized_sizes(contract, cause, payload_tokens)
    plan = governor.plan_from_sizes(contract, measured)
    outcome = governor.adapt(unit, plan, contract, attempt=attempt)
    ContextGovernor.record(outcome.report, terminal=outcome.terminal)
    return outcome


def plan_generation_request(
    *,
    unit_id: str,
    payload: str,
    history: list[ModelMessage] | None,
    max_adaptations: int,
    budget: RequestBudget | None = None,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
    stage: str = "generation:agentic",
) -> ContextPlan:
    """Price one generation request before its first pass.

    The pre-pass fit gate asks the governor instead of the bare budget, so a
    resumed thread that no longer fits is attributed to the same cause the
    post-pass guard would report.
    """
    contract = generation_context_contract(
        stage=stage,
        max_adaptations=max_adaptations,
        chars_per_token=chars_per_token,
        budget=budget,
    )
    unit = ContextUnit(stage=stage, unit_id=unit_id, payload=payload, history=history)
    return ContextGovernor().plan(unit, contract)


def generation_context_contract(
    *,
    stage: str,
    max_adaptations: int,
    chars_per_token: float,
    budget: RequestBudget | None = None,
) -> ContextContract:
    """The generation SESSION contract, declaring split and reset callbacks."""
    if budget is not None:
        return ContextContract(
            stage=stage,
            shape=ContextShape.SESSION,
            window=budget.window,
            reserved=budget.reserved,
            answer_tokens=budget.answer_tokens,
            safety_tokens=budget.safety_tokens,
            utilization=budget.utilization,
            next_turn_reserve=budget.next_turn_reserve,
            chars_per_token=chars_per_token,
            split=_halve_payload,
            reset=_reset_history,
            max_adaptations=max_adaptations,
        )
    window = ContextWindow(
        max_input=_FALLBACK_WINDOW_TOKENS,
        max_output=_FALLBACK_MAX_OUTPUT_TOKENS,
        source=ContextSource.FALLBACK,
    )
    base = ContextContract(
        stage=stage,
        shape=ContextShape.SESSION,
        window=window,
        chars_per_token=chars_per_token,
        split=_halve_payload,
        reset=_reset_history,
        max_adaptations=max_adaptations,
    )
    base_budget = ContextGovernor.budget_for(base)
    return replace(base, next_turn_reserve=max(1, base_budget.content_tokens // 3))


def _halve_payload(unit: ContextUnit) -> tuple[ContextUnit, ContextUnit] | None:
    """Split the rendered request payload into two strictly smaller halves."""
    text = unit.payload
    if len(text) < 2:
        return None
    cut = max(1, len(text) // 2)
    return (
        unit.with_payload(text[:cut], unit_id=f"{unit.unit_id}:a"),
        unit.with_payload(text[cut:], unit_id=f"{unit.unit_id}:b"),
    )


def _reset_history(unit: ContextUnit) -> ContextUnit:
    """Keep the segment payload, drop the conversation that overflowed."""
    return unit.without_history()


def _synthesized_sizes(contract: ContextContract, cause: ContextCause, payload_tokens: int) -> ContextSizes:
    """Build measured parts for a cause-only call, matching *contract*'s budget."""
    budget = ContextGovernor.budget_for(contract)
    window = budget.window.max_input
    content = budget.content_tokens
    if cause is ContextCause.PINNED:
        pinned = window + max(1, content)
        return ContextSizes(
            window=window,
            total=pinned + payload_tokens,
            pinned=pinned,
            history=0,
            payload=payload_tokens,
            largest=pinned,
            message_count=2,
        )
    if cause is ContextCause.HISTORY:
        history_tokens = max(1, budget.history_target + max(1, content // 10))
        return ContextSizes(
            window=window,
            total=payload_tokens + history_tokens,
            pinned=0,
            history=history_tokens,
            payload=payload_tokens,
            largest=payload_tokens,
            message_count=2,
        )
    if cause is ContextCause.TOOL_ROUND:
        next_turn = max(1, contract.next_turn_reserve)
        payload = max(payload_tokens, content - next_turn + max(1, content // 100))
        history_tokens = min(budget.history_target, max(1, content - payload + max(1, content // 10)))
        return ContextSizes(
            window=window,
            total=payload + history_tokens,
            pinned=0,
            history=history_tokens,
            payload=payload,
            largest=payload,
            message_count=4,
            payload_is_tool=True,
        )
    # Above the usable budget, not just the content share: a payload that
    # still fits the usable window would be attributed to TOOL_ROUND when the
    # contract keeps a next-turn reserve.
    payload = max(payload_tokens, budget.available_tokens + max(1, content // 10))
    return ContextSizes(
        window=window,
        total=payload,
        pinned=0,
        history=0,
        payload=payload,
        largest=payload,
        message_count=2,
    )

"""One planner and adaptation loop for every LLM stage.

The governor answers three questions and nothing else:

1. **Does this unit fit?** :meth:`ContextGovernor.plan` prices the payload,
   the history, the pinned task and the fixed reserves with the shared
   :class:`~kompend.llm.request_budget.RequestBudget`.
2. **Why not?** The plan carries a typed :class:`ContextCause` and the sizes.
3. **What next?** :meth:`ContextGovernor.adapt` applies the stage's declared
   split or reset, checks that the next request actually shrank, and stops
   when it did not.

The stage owns the semantic splitter and the failure policy; the governor
owns the accounting and the loop. No agent class inherits from this module.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from pydantic_ai_harness.compaction import estimate_message_tokens, is_pinned

from kompend.agents.context.contract import ContextContract, ContextUnit
from kompend.agents.context.report import (
    ContextAction,
    ContextCause,
    ContextOutcome,
    ContextReport,
    ContextSizes,
    ContextStalled,
)
from kompend.llm.request_budget import RequestBudget, chars_to_tokens
from kompend.logging import get_logger

__all__ = ["ContextGovernor", "ContextPlan"]

logger = get_logger(__name__)


@dataclass(frozen=True)
class ContextPlan:
    """The measured fit of one unit, with the reason when it does not fit."""

    budget: RequestBudget
    content_tokens: int
    history_target: int
    payload_tokens: int
    history_tokens: int
    pinned_tokens: int
    largest_message: int
    priced_tokens: int
    cause: ContextCause | None


class ContextGovernor:
    """Plan, classify and adapt the context of one stage's units."""

    def plan(self, unit: ContextUnit, contract: ContextContract) -> ContextPlan:
        """Price *unit* against *contract* and name the cause when over."""
        budget = self.budget_for(contract)
        history = list(unit.history or ())
        tokenizer = self._tokenizer(contract)
        counts = estimate_message_tokens(history, tokenizer) if history else []
        history_tokens = sum(counts)
        pinned_tokens = sum(count for message, count in zip(history, counts, strict=True) if any(is_pinned(part) for part in message.parts))
        payload_tokens = self._tokens(unit.payload, contract)
        priced = history_tokens + payload_tokens
        content = budget.content_tokens
        target = budget.history_target
        cause = self._cause(
            budget=budget,
            contract=contract,
            pinned=pinned_tokens,
            history=history_tokens,
            payload=payload_tokens,
            priced=priced,
            content=content,
            target=target,
        )
        return ContextPlan(
            budget=budget,
            content_tokens=content,
            history_target=target,
            payload_tokens=payload_tokens,
            history_tokens=history_tokens,
            pinned_tokens=pinned_tokens,
            largest_message=max(counts, default=0),
            priced_tokens=priced,
            cause=cause,
        )

    def plan_from_sizes(self, contract: ContextContract, sizes: ContextSizes) -> ContextPlan:
        """Price a measured request *sizes* against *contract*.

        Stages that receive a :class:`ContextSizes` from a refused request
        (the agent fit gate) build the same plan :meth:`plan` would build,
        sharing its budget and cause rules instead of re-deriving them.
        *sizes.history* excludes the pinned messages, while a planned history
        includes them, so the plan reports the two together.
        """
        budget = self.budget_for(contract)
        history = sizes.history + sizes.pinned
        content = budget.content_tokens
        target = budget.history_target
        cause = self._cause(
            budget=budget,
            contract=contract,
            pinned=sizes.pinned,
            history=history,
            payload=sizes.payload,
            priced=sizes.total,
            content=content,
            target=target,
        )
        return ContextPlan(
            budget=budget,
            content_tokens=content,
            history_target=target,
            payload_tokens=sizes.payload,
            history_tokens=history,
            pinned_tokens=sizes.pinned,
            largest_message=sizes.largest,
            priced_tokens=sizes.total,
            cause=cause,
        )

    def adapt(
        self,
        unit: ContextUnit,
        plan: ContextPlan,
        contract: ContextContract,
        *,
        attempt: int = 0,
    ) -> ContextOutcome:
        """Apply one action for *plan*, or stop when no action can help.

        The progress invariant is enforced whenever an action produces a next
        unit: the next priced request must be smaller than the current one by
        at least :func:`_minimum_progress` tokens. A split that returns equal
        halves, or a reset that leaves the same history, raises
        :class:`ContextStalled` instead of being retried.
        """
        report = self._report(unit, contract, plan, action=None, attempt=attempt, outcome="planned")
        cause = plan.cause
        if cause is None:
            return ContextOutcome(action=None, cause=None, report=report, units=(unit,), terminal=False)
        if attempt >= contract.max_adaptations:
            self._report(unit, contract, plan, action=ContextAction.FAIL, attempt=attempt, outcome="adaptations spent")
            raise ContextStalled(
                f"{unit.stage} {unit.unit_id}: context adaptations spent ({attempt}/{contract.max_adaptations}) "
                f"at {plan.priced_tokens} tokens against a {plan.budget.window.max_input}-token window"
            )

        if cause is ContextCause.PAYLOAD:
            return self._split(unit, plan, contract, report, attempt)
        if cause in (ContextCause.HISTORY, ContextCause.TOOL_ROUND):
            return self._history(unit, plan, contract, report, attempt)
        action = ContextAction.FAIL
        terminal = self._terminal_report(unit, contract, plan, action, attempt, outcome=str(cause))
        return ContextOutcome(action=action, cause=cause, report=terminal, terminal=True)

    @staticmethod
    def record(report: ContextReport, *, terminal: bool = False) -> None:
        """Emit one structured context line; warnings only when unsendable."""
        emit = logger.warning if terminal else logger.info
        emit(
            "context %s %s: %s%s",
            report.stage,
            report.unit_id,
            report.cause or "fits",
            f" ({report.action.value})" if report.action else "",
            extra=report.as_extra(),
        )

    # -- accounting ------------------------------------------------------

    @staticmethod
    def budget_for(contract: ContextContract) -> RequestBudget:
        """The request budget *contract* declares, shared with every planner."""
        return RequestBudget(
            window=contract.window,
            reserved=contract.reserved,
            answer_tokens=contract.answer_tokens,
            safety_tokens=contract.safety_tokens,
            utilization=contract.utilization,
            next_turn_reserve=contract.next_turn_reserve,
        )

    # -- decisions -------------------------------------------------------

    def _split(
        self,
        unit: ContextUnit,
        plan: ContextPlan,
        contract: ContextContract,
        report: ContextReport,
        attempt: int,
    ) -> ContextOutcome:
        if contract.split is None:
            return ContextOutcome(
                action=ContextAction.FAIL,
                cause=ContextCause.PAYLOAD,
                report=self._terminal_report(unit, contract, plan, ContextAction.FAIL, attempt, "payload is atomic"),
                terminal=True,
            )
        halves = contract.split(unit)
        if halves is None:
            return ContextOutcome(
                action=ContextAction.FAIL,
                cause=ContextCause.PAYLOAD,
                report=self._terminal_report(unit, contract, plan, ContextAction.FAIL, attempt, "splitter declined"),
                terminal=True,
            )
        left, right = halves
        left_plan = self.plan(left, contract)
        right_plan = self.plan(right, contract)
        before = plan.priced_tokens
        self._require_progress(before, left_plan.priced_tokens, unit, "split left")
        self._require_progress(before, right_plan.priced_tokens, unit, "split right")
        split_report = self._report(
            unit,
            contract,
            plan,
            action=ContextAction.SPLIT,
            attempt=attempt,
            outcome="split",
            priced_after=max(left_plan.priced_tokens, right_plan.priced_tokens),
        )
        return ContextOutcome(action=ContextAction.SPLIT, cause=ContextCause.PAYLOAD, report=split_report, units=(left, right), terminal=False)

    def _history(
        self,
        unit: ContextUnit,
        plan: ContextPlan,
        contract: ContextContract,
        report: ContextReport,
        attempt: int,
    ) -> ContextOutcome:
        cause = plan.cause or ContextCause.HISTORY
        if contract.reset is not None:
            reset_unit = contract.reset(unit)
            reset_plan = self.plan(reset_unit, contract)
            self._require_progress(plan.priced_tokens, reset_plan.priced_tokens, unit, "reset")
            if reset_plan.cause is not None:
                return ContextOutcome(
                    action=ContextAction.FAIL,
                    cause=reset_plan.cause,
                    report=self._terminal_report(unit, contract, reset_plan, ContextAction.FAIL, attempt, "reset still does not fit"),
                    terminal=True,
                )
            reset_report = self._report(
                unit,
                contract,
                plan,
                action=ContextAction.RESET,
                attempt=attempt,
                outcome="reset",
                priced_after=reset_plan.priced_tokens,
            )
            return ContextOutcome(action=ContextAction.RESET, cause=cause, report=reset_report, units=(reset_unit,), terminal=False)
        action = ContextAction.COMPACT if cause is ContextCause.HISTORY else ContextAction.DROP_TOOL_RESULTS
        return ContextOutcome(
            action=action,
            cause=cause,
            report=self._report(unit, contract, plan, action=action, attempt=attempt, outcome="deferred to the history engine"),
            units=(),
            terminal=False,
        )

    def _require_progress(self, before: int, after: int, unit: ContextUnit, action: str) -> None:
        minimum = self._minimum_progress(before)
        if after > before - minimum:
            raise ContextStalled(f"{unit.stage} {unit.unit_id}: {action} did not shrink the request ({before} -> {after} tokens, minimum progress {minimum})")

    @staticmethod
    def _cause(
        *,
        budget: RequestBudget,
        contract: ContextContract,
        pinned: int,
        history: int,
        payload: int,
        priced: int,
        content: int,
        target: int,
    ) -> ContextCause | None:
        if budget.available_tokens <= 0:
            return ContextCause.FIXED_OVERHEAD
        if pinned > budget.window.max_input:
            return ContextCause.PINNED
        if priced <= content:
            return None
        if history > target:
            return ContextCause.HISTORY
        if contract.next_turn_reserve and priced <= budget.available_tokens and payload + contract.next_turn_reserve > content:
            return ContextCause.TOOL_ROUND
        return ContextCause.PAYLOAD

    @staticmethod
    def _report(
        unit: ContextUnit,
        contract: ContextContract,
        plan: ContextPlan,
        *,
        action: ContextAction | None,
        attempt: int,
        outcome: str,
        priced_after: int = 0,
    ) -> ContextReport:
        budget = plan.budget
        return ContextReport(
            stage=unit.stage,
            unit_id=unit.unit_id,
            shape=contract.shape,
            cause=plan.cause,
            action=action,
            attempt=attempt,
            window=budget.window.max_input,
            answer=budget.answer_reserve,
            safety=budget.safety,
            reserved=budget.reserved_total,
            usable=budget.available_tokens,
            content=plan.content_tokens,
            payload_tokens=plan.payload_tokens,
            history_tokens=plan.history_tokens,
            pinned_tokens=plan.pinned_tokens,
            largest_message=plan.largest_message,
            target_tokens=plan.history_target,
            priced_before=plan.priced_tokens,
            priced_after=priced_after or plan.priced_tokens,
            outcome=outcome,
        )

    @staticmethod
    def _terminal_report(
        unit: ContextUnit,
        contract: ContextContract,
        plan: ContextPlan,
        action: ContextAction,
        attempt: int,
        outcome: str,
    ) -> ContextReport:
        return ContextGovernor._report(unit, contract, plan, action=action, attempt=attempt, outcome=outcome)

    @staticmethod
    def _minimum_progress(before: int) -> int:
        return max(1024, int(before * 0.02))

    @staticmethod
    def _tokens(text: str, contract: ContextContract) -> int:
        if not text:
            return 0
        return chars_to_tokens(len(text), chars_per_token=contract.chars_per_token)

    @staticmethod
    def _tokenizer(contract: ContextContract) -> Callable[[str], int]:
        def count(text: str) -> int:
            return chars_to_tokens(len(text), chars_per_token=contract.chars_per_token)

        return count

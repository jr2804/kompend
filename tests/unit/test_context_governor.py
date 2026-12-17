"""Tests for the unified context governor.

The governor is the decision layer above ``RequestBudget``. These tests pin
the causes, the two adaptations phase 0 implements (split and reset), the
progress invariant, and the fact that a request is refused with numbers a
stage can act on.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic_ai.messages import ModelRequest, ToolReturnPart
from pydantic_ai_harness.compaction import pin

from kompend.agents.context import (
    ContextAction,
    ContextCause,
    ContextContract,
    ContextGovernor,
    ContextShape,
    ContextSizes,
    ContextStalled,
    ContextUnit,
)
from kompend.llm.context_window import ContextSource, ContextWindow


class TestPlan:
    def test_fixed_overhead_fails_before_any_content(self) -> None:
        window = _window(1_000)
        contract = _contract(window, reserved={"system": 1_001})

        plan = ContextGovernor().plan(_unit("x"), contract)

        assert plan.cause is ContextCause.FIXED_OVERHEAD
        assert plan.budget.available_tokens < 0

    def test_an_oversized_payload_is_a_payload_cause(self) -> None:
        window = _window(1_000)
        contract = _contract(window)

        plan = ContextGovernor().plan(_unit("x" * 3_000), contract)

        assert plan.cause is ContextCause.PAYLOAD
        assert plan.payload_tokens == 1_200

    def test_an_oversized_history_is_a_history_cause(self) -> None:
        window = _window(2_000)
        contract = _contract(window)
        history = [_tool_return("h" * 6_000)]

        plan = ContextGovernor().plan(_unit("p" * 100, history), contract)

        assert plan.cause is ContextCause.HISTORY
        assert plan.history_tokens == 2_400
        assert plan.pinned_tokens == 0

    def test_a_pinned_message_over_the_window_is_pinned(self) -> None:
        window = _window(1_000)
        contract = _contract(window)
        history = [_pinned("task " * 1_000)]

        plan = ContextGovernor().plan(_unit("p" * 10, history), contract)

        assert plan.cause is ContextCause.PINNED
        assert plan.pinned_tokens > window.max_input

    def test_a_future_tool_round_is_reserved(self) -> None:
        window = _window(2_000)
        contract = _contract(window, next_turn_reserve=500)
        history = [_tool_return("h" * 500)]

        plan = ContextGovernor().plan(_unit("p" * 3_500, history), contract)

        assert plan.cause is ContextCause.TOOL_ROUND
        assert plan.budget.next_turn_reserve == 500

    def test_a_fitting_unit_has_no_cause(self) -> None:
        plan = ContextGovernor().plan(_unit("small"), _contract(_window()))

        assert plan.cause is None


class TestBudgetFor:
    def test_budget_for_exposes_the_contract_budget(self) -> None:
        window = _window(2_000)
        contract = _contract(window, reserved={"system": 200}, utilization=0.5, next_turn_reserve=100)

        budget = ContextGovernor().budget_for(contract)

        assert budget.window is window
        assert budget.reserved_total == 200
        assert budget.next_turn_reserve == 100
        assert budget.content_tokens == int((budget.available_tokens - 100) * 0.5)


class TestPlanFromSizes:
    def test_a_measured_request_plans_like_the_unit_it_came_from(self) -> None:
        window = _window(2_000)
        contract = _contract(window)
        governor = ContextGovernor()
        history = [_pinned("task " * 20), _tool_return("h" * 1_000)]
        unit = _unit("p" * 100, history)
        plan = governor.plan(unit, contract)
        sizes = ContextSizes(
            window=window.max_input,
            total=plan.priced_tokens,
            pinned=plan.pinned_tokens,
            history=plan.history_tokens - plan.pinned_tokens,
            payload=plan.payload_tokens,
            largest=plan.largest_message,
            message_count=len(history),
        )

        sized = governor.plan_from_sizes(contract, sizes)

        assert sized.cause is plan.cause
        assert sized.budget == plan.budget
        assert sized.content_tokens == plan.content_tokens
        assert sized.history_target == plan.history_target
        assert sized.payload_tokens == plan.payload_tokens
        assert sized.history_tokens == plan.history_tokens
        assert sized.pinned_tokens == plan.pinned_tokens
        assert sized.largest_message == plan.largest_message
        assert sized.priced_tokens == plan.priced_tokens

    def test_a_tool_round_check_counts_the_pinned_messages_in_the_total(self) -> None:
        window = _window(2_000)
        contract = _contract(window, next_turn_reserve=500)
        sizes = ContextSizes(
            window=window.max_input,
            total=2_700,
            pinned=1_000,
            history=500,
            payload=1_200,
            largest=1_000,
            message_count=3,
            payload_is_tool=True,
        )

        plan = ContextGovernor().plan_from_sizes(contract, sizes)

        assert plan.priced_tokens == 2_700
        assert plan.history_tokens == 1_500
        assert plan.cause is ContextCause.PAYLOAD


class TestAdapt:
    def test_a_payload_splits_into_two_smaller_units(self) -> None:
        window = _window(10_000)

        def splitter(unit: ContextUnit) -> tuple[ContextUnit, ContextUnit]:
            return (
                unit.with_payload(unit.payload[: len(unit.payload) // 2], unit_id="left"),
                unit.with_payload(unit.payload[len(unit.payload) // 2 :], unit_id="right"),
            )

        contract = _contract(window, split=splitter)
        governor = ContextGovernor()
        unit = _unit("x" * 30_000)
        plan = governor.plan(unit, contract)

        outcome = governor.adapt(unit, plan, contract)

        assert outcome.action is ContextAction.SPLIT
        assert len(outcome.units) == 2
        assert all(governor.plan(part, contract).priced_tokens < plan.priced_tokens for part in outcome.units)

    def test_a_split_that_does_not_shrink_raises_stalled(self) -> None:
        window = _window(10_000)
        contract = _contract(window, split=lambda unit: (unit, unit))
        governor = ContextGovernor()
        unit = _unit("x" * 30_000)
        plan = governor.plan(unit, contract)

        with pytest.raises(ContextStalled, match="did not shrink"):
            governor.adapt(unit, plan, contract)

    def test_a_history_reset_clears_the_conversation(self) -> None:
        window = _window(10_000)
        contract = _contract(window, reset=lambda unit: unit.without_history())
        governor = ContextGovernor()
        history = [_tool_return("h" * 30_000)]
        unit = _unit("p" * 100, history)
        plan = governor.plan(unit, contract)

        outcome = governor.adapt(unit, plan, contract)

        assert plan.cause is ContextCause.HISTORY
        assert outcome.action is ContextAction.RESET
        assert outcome.units[0].history is None

    def test_a_history_without_reset_defers_to_compaction(self) -> None:
        window = _window(2_000)
        contract = _contract(window)
        governor = ContextGovernor()
        unit = _unit("p" * 100, [_tool_return("h" * 6_000)])
        plan = governor.plan(unit, contract)

        outcome = governor.adapt(unit, plan, contract)

        assert outcome.action is ContextAction.COMPACT
        assert outcome.units == ()

    def test_the_adaptation_budget_is_terminal(self) -> None:
        window = _window(1_000)
        contract = _contract(window, max_adaptations=2)
        governor = ContextGovernor()
        unit = _unit("x" * 3_000)
        plan = governor.plan(unit, contract)

        with pytest.raises(ContextStalled, match="adaptations spent"):
            governor.adapt(unit, plan, contract, attempt=2)

    def test_a_fitting_unit_is_returned_unchanged(self) -> None:
        governor = ContextGovernor()
        unit = _unit("small")
        contract = _contract(_window())

        outcome = governor.adapt(unit, governor.plan(unit, contract), contract)

        assert outcome.action is None
        assert outcome.units == (unit,)


class TestReport:
    def test_a_report_carries_the_measured_parts(self) -> None:
        window = _window(2_000)
        contract = _contract(window)
        governor = ContextGovernor()
        plan = governor.plan(_unit("p" * 100, [_tool_return("h" * 6_000)]), contract)

        report = governor.adapt(_unit("p" * 100, [_tool_return("h" * 6_000)]), plan, contract).report
        extra = report.as_extra()

        assert extra["context_cause"] == "history"
        assert extra["context_history_tokens"] == 2_400
        assert extra["context_window"] == 2_000
        assert extra["context_target_tokens"] == 2_000


def _window(max_input: int = 10_000, *, content_window_tokens: int | None = None) -> ContextWindow:
    return ContextWindow(
        max_input=max_input,
        max_output=max_input,
        source=ContextSource.FALLBACK,
        content_window_tokens=content_window_tokens,
    )


def _contract(window: ContextWindow, **kwargs: object) -> ContextContract:
    defaults: dict[str, Any] = {
        "stage": "test",
        "shape": ContextShape.SESSION,
        "window": window,
        "answer_tokens": 0,
        "safety_tokens": 0,
        "utilization": 1.0,
        "chars_per_token": 2.5,
    }
    defaults.update(kwargs)
    return ContextContract(**defaults)


def _unit(payload: str, history: list[ModelRequest] | None = None) -> ContextUnit:
    return ContextUnit(stage="test", unit_id="unit", payload=payload, history=history)


def _pinned(text: str) -> ModelRequest:
    return ModelRequest(parts=[pin(text)])


def _tool_return(text: str) -> ModelRequest:
    return ModelRequest(parts=[ToolReturnPart(tool_name="read_segment", content=text, tool_call_id="call-1")])

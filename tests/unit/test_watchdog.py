"""Tests for the answer-budget watchdog (``kompend.agents.base.watchdog``)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import cast

import pytest
from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import (
    ModelMessage,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from kompend.agents.base.watchdog import AnswerBudgetWatchdog, OutputBudgetExceeded
from kompend.chunking.summarizer import _is_oversize_payload


class TestAnswerBudgetWatchdog:
    @pytest.mark.asyncio
    async def test_a_response_under_the_reserve_is_left_alone(self) -> None:
        watchdog = AnswerBudgetWatchdog(answer_tokens=100)
        await watchdog._on_part_start(cast("RunContext[object]", None), _start())
        await watchdog._on_part_delta(cast("RunContext[object]", None), _delta("x" * 20))

        assert watchdog._spent_chars == 20

    @pytest.mark.asyncio
    async def test_a_response_past_the_reserve_is_aborted(self) -> None:
        """10 tokens ≈ 25 chars at the conservative density."""
        watchdog = AnswerBudgetWatchdog(answer_tokens=10)
        await watchdog._on_part_start(cast("RunContext[object]", None), _start())

        with pytest.raises(OutputBudgetExceeded, match="answer reserve of 10 token"):
            await watchdog._on_part_delta(cast("RunContext[object]", None), _delta("x" * 100))

    @pytest.mark.asyncio
    async def test_thinking_counts_towards_the_reserve(self) -> None:
        """A thinking loop is the case the reserve is meant to stop."""
        watchdog = AnswerBudgetWatchdog(answer_tokens=10)
        await watchdog._on_part_start(cast("RunContext[object]", None), _start("thinking"))

        with pytest.raises(OutputBudgetExceeded):
            await watchdog._on_part_delta(cast("RunContext[object]", None), _delta("t" * 100, thinking=True))

    @pytest.mark.asyncio
    async def test_a_new_response_starts_with_a_clean_counter(self) -> None:
        """A session's later requests are not punished for an earlier answer."""
        watchdog = AnswerBudgetWatchdog(answer_tokens=10)
        await watchdog._on_part_start(cast("RunContext[object]", None), _start())
        await watchdog._on_part_delta(cast("RunContext[object]", None), _delta("x" * 20))
        await watchdog._on_part_start(cast("RunContext[object]", None), _start())

        await watchdog._on_part_delta(cast("RunContext[object]", None), _delta("x" * 20))

        assert watchdog._spent_chars == 20

    def test_the_summarizer_treats_it_as_an_oversized_payload(self) -> None:
        assert _is_oversize_payload(OutputBudgetExceeded("too long"))
        assert not _is_oversize_payload(RuntimeError("something else"))


class TestStreamingIntegration:
    def test_a_runaway_stream_raises_the_reserve_error(self) -> None:
        """The abort travels out of the agent run, not just out of a handler."""

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            yield "x" * 200

        agent = Agent(
            FunctionModel(stream_function=stream),
            capabilities=[AnswerBudgetWatchdog(answer_tokens=10)],
        )

        with pytest.raises(OutputBudgetExceeded):
            agent.run_sync("summarize this")


def _start(kind: str = "text") -> PartStartEvent:
    part = TextPart(content="") if kind == "text" else ThinkingPart(content="")
    return PartStartEvent(index=0, part=part, previous_part_kind=None)


def _delta(text: str, *, thinking: bool = False) -> PartDeltaEvent:
    delta = ThinkingPartDelta(content_delta=text) if thinking else TextPartDelta(content_delta=text)
    return PartDeltaEvent(index=0, delta=delta)

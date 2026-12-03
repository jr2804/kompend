"""Tests for the answer-budget watchdog (``kompend.agents.base.watchdog``)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import cast

import pytest
from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    UserPromptPart,
)
from pydantic_ai.models import InstructionPart, ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, FunctionModel

from kompend.agents.base.watchdog import AnswerBudgetWatchdog, OutputBudgetExceeded
from kompend.chunking.summarizer import _is_oversize_payload
from kompend.llm.context_window import answer_reserve_tokens

_CTX = cast("RunContext[object]", None)


class TestAnswerBudgetWatchdog:
    @pytest.mark.asyncio
    async def test_an_answer_within_the_window_remainder_is_left_alone(self) -> None:
        watchdog = AnswerBudgetWatchdog(window_tokens=1000, safety_tokens=0)
        watchdog._begin_request(400)
        await watchdog._on_part_delta(_CTX, _delta("x" * 20))

        assert watchdog._spent == {"thinking": 0, "text": 20, "tool": 0}
        assert watchdog._answer_tokens == 600

    @pytest.mark.asyncio
    async def test_a_response_past_the_window_remainder_is_aborted(self) -> None:
        """10 tokens = 25 chars at the conservative density."""
        watchdog = AnswerBudgetWatchdog(window_tokens=100, safety_tokens=0)
        watchdog._begin_request(0)

        with pytest.raises(OutputBudgetExceeded, match="the 100 token"):
            await watchdog._on_part_delta(_CTX, _delta("x" * 300))

    @pytest.mark.asyncio
    async def test_a_small_prompt_may_buy_an_answer_past_the_old_reserve(self) -> None:
        """The bound is the window, not the 8 192-token reserve.

        A 400-token prompt leaves ~58 480 of a 64 000-token window; a 9 000
        token answer fits and must not be cut just because it is larger than
        the planning reserve.
        """
        watchdog = AnswerBudgetWatchdog(window_tokens=64_000, safety_tokens=5_120)
        watchdog._begin_request(400)
        await watchdog._on_part_delta(_CTX, _delta("x" * 22_500))

        assert watchdog._spent["text"] == 22_500

    @pytest.mark.asyncio
    async def test_an_unsized_prompt_falls_back_to_the_reserve(self) -> None:
        watchdog = AnswerBudgetWatchdog(window_tokens=64_000)
        watchdog._begin_request(None)

        assert watchdog._answer_tokens == answer_reserve_tokens(64_000)

    @pytest.mark.asyncio
    async def test_before_model_request_sizes_the_actual_prompt(self) -> None:
        watchdog = AnswerBudgetWatchdog(window_tokens=64_000, safety_tokens=5_120)
        messages = [ModelRequest(parts=[UserPromptPart(content="x" * 10_000)])]
        parameters = ModelRequestParameters(instruction_parts=[InstructionPart(content="y" * 5_000)])
        request_context = cast(
            "ModelRequestContext",
            SimpleNamespace(messages=messages, model_request_parameters=parameters),
        )

        await watchdog.before_model_request(_CTX, request_context)

        # 15 000 characters at the conservative 2.5 chars/token: the 5 000
        # characters of instructions are part of the prompt too.
        assert watchdog._prompt_tokens > 4_000
        assert watchdog._answer_tokens == 64_000 - watchdog._prompt_tokens - 5_120

    @pytest.mark.asyncio
    async def test_thinking_is_metered_apart_from_the_answer(self) -> None:
        """A thinking loop is the case the thinking budget is meant to stop."""
        watchdog = AnswerBudgetWatchdog(window_tokens=1_000, thinking_tokens=4)
        watchdog._begin_request(0)

        with pytest.raises(OutputBudgetExceeded, match="against a budget of 4"):
            await watchdog._on_part_delta(_CTX, _delta("t" * 20, thinking=True))

    @pytest.mark.asyncio
    async def test_a_thinking_budget_of_zero_stops_the_first_thinking_token(self) -> None:
        """Reasoning is configured off; a server that thinks anyway is cut."""
        watchdog = AnswerBudgetWatchdog(window_tokens=1_000, thinking_tokens=0)
        watchdog._begin_request(0)
        await watchdog._on_part_start(_CTX, _start("thinking"))

        with pytest.raises(OutputBudgetExceeded, match="budget of 0"):
            await watchdog._on_part_delta(_CTX, _delta("t" * 3, thinking=True))

    @pytest.mark.asyncio
    async def test_no_thinking_budget_leaves_thinking_to_the_window(self) -> None:
        """The provider default stands; only the window bounds the response."""
        watchdog = AnswerBudgetWatchdog(window_tokens=100, thinking_tokens=None)
        watchdog._begin_request(0)
        await watchdog._on_part_delta(_CTX, _delta("t" * 200, thinking=True))

        assert watchdog._spent["thinking"] == 200

        with pytest.raises(OutputBudgetExceeded, match="context window had left"):
            await watchdog._on_part_delta(_CTX, _delta("t" * 100, thinking=True))

    @pytest.mark.asyncio
    async def test_each_model_request_starts_with_a_clean_counter(self) -> None:
        """A session's later requests are not punished for an earlier answer."""
        watchdog = AnswerBudgetWatchdog(window_tokens=100)
        watchdog._begin_request(0)
        await watchdog._on_part_delta(_CTX, _delta("x" * 20))
        watchdog._begin_request(0)

        await watchdog._on_part_delta(_CTX, _delta("x" * 20))

        assert watchdog._spent["text"] == 20

    @pytest.mark.asyncio
    async def test_a_resumed_part_does_not_restart_the_count(self) -> None:
        """A reasoning model opens a new part whenever it resumes thinking.

        Run 47ecb878 generated 54 904 tokens against an 8 192 reserve because
        every resumed part was read as a fresh response; the counter must span
        the whole request, part boundaries included.
        """
        watchdog = AnswerBudgetWatchdog(window_tokens=10)
        watchdog._begin_request(0)
        await watchdog._on_part_start(_CTX, _start("thinking"))
        await watchdog._on_part_delta(_CTX, _delta("t" * 20, thinking=True))
        await watchdog._on_part_start(_CTX, _start("thinking"))

        with pytest.raises(OutputBudgetExceeded):
            await watchdog._on_part_delta(_CTX, _delta("t" * 20, thinking=True))

    @pytest.mark.asyncio
    async def test_the_abort_logs_what_the_response_contained(self, caplog: pytest.LogCaptureFixture) -> None:
        """An abort that does not say which channel ran away leaves guessing."""
        watchdog = AnswerBudgetWatchdog(window_tokens=100)
        watchdog._begin_request(0)
        caplog.set_level(logging.INFO, logger="kompend.agents.base.watchdog")

        await watchdog._on_part_delta(_CTX, _delta("t" * 100, thinking=True))

        with pytest.raises(OutputBudgetExceeded):
            await watchdog._on_part_delta(_CTX, _delta("x" * 200))

        assert "Response aborted at the window bound" in caplog.text
        assert "thinking=100 chars" in caplog.text
        assert "text=200 chars" in caplog.text

    def test_the_summarizer_treats_it_as_an_oversized_payload(self) -> None:
        assert _is_oversize_payload(OutputBudgetExceeded("too long"))
        assert not _is_oversize_payload(RuntimeError("something else"))


class TestStreamingIntegration:
    def test_a_runaway_stream_raises_the_window_error(self) -> None:
        """The abort travels out of the agent run, not just out of a handler."""

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            yield "x" * 400

        agent = Agent(
            FunctionModel(stream_function=stream),
            capabilities=[AnswerBudgetWatchdog(window_tokens=100)],
        )

        with pytest.raises(OutputBudgetExceeded):
            agent.run_sync("summarize this")

    def test_the_same_abort_surfaces_through_run_stream_sync(self) -> None:
        """The extraction agents read a streamed run; the abort must escape it."""

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            yield "x" * 400

        agent = Agent(
            FunctionModel(stream_function=stream),
            capabilities=[AnswerBudgetWatchdog(window_tokens=100)],
        )

        with pytest.raises(OutputBudgetExceeded), agent.run_stream_sync("summarize this") as result:
            result.get_output()


def _start(kind: str = "text") -> PartStartEvent:
    part = TextPart(content="") if kind == "text" else ThinkingPart(content="")
    return PartStartEvent(index=0, part=part, previous_part_kind=None)


def _delta(text: str, *, thinking: bool = False) -> PartDeltaEvent:
    delta = ThinkingPartDelta(content_delta=text) if thinking else TextPartDelta(content_delta=text)
    return PartDeltaEvent(index=0, delta=delta)

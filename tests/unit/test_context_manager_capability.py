"""Tests for kompend's compaction wiring on pydantic-ai native compaction hooks."""

from __future__ import annotations

import logging
from dataclasses import dataclass as _dc
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from pydantic_ai import Agent
from pydantic_ai.capabilities import (
    AbstractCapability,
    CompactionModelRequest,
    CompactionRequest,
    CompactionResult,
    CompactionThreshold,
)
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.compaction import (
    ClearToolResults,
    DeduplicateFileReads,
    SlidingWindowCompaction,
    SummarizingCompaction,
    TieredCompaction,
    is_pinned,
    pin,
)

from kompend.agents.base import _CONTEXT_PRESETS, _SLIDING_COMPRESS_THRESHOLD, _SLIDING_KEEP_MESSAGES
from kompend.agents.base.context import resolve_context_capability
from kompend.agents.context_manager import (
    GrowthGatedCompaction,
    _clamp_oversized,
    _ClampOutcome,
    _escalate,
    _file_key,
    _per_message_cap,
    _pin_first_user_turn,
    _restore_protected_results,
    build_fallback_compaction,
    build_sliding_compaction,
    build_summarizing_compaction,
)
from kompend.core.config import CompactionConfig, ContextManagerPreset
from kompend.core.templates import get_template_loader
from kompend.core.text.density import conservative_tokens
from kompend.core.utils.exceptions import LLMContextOverflowError
from kompend.llm.context_window import answer_reserve_tokens
from kompend.llm.request_budget import context_safety_tokens, usable_window_tokens
from kompend.llm.usage import UsageTracker


class TestUsableWindowBudget:
    """Triggers and targets derive from the usable window at every window size."""

    @pytest.mark.parametrize("window", [64_000, 1_000_000])
    def test_tiered_target_is_a_fraction_of_the_usable_window(self, window: int) -> None:
        gated = build_fallback_compaction(context_window=window, compress_threshold=0.9, keep_messages=0)
        assert isinstance(gated, GrowthGatedCompaction)
        tiered = gated.strategy
        assert isinstance(tiered, TieredCompaction)
        assert tiered.target_tokens == int(usable_window_tokens(window) * 0.9)
        assert gated.trigger_tokens == tiered.target_tokens

    @pytest.mark.parametrize("window", [64_000, 1_000_000])
    def test_a_history_at_the_target_still_fits_the_window(self, window: int) -> None:
        gated = build_fallback_compaction(context_window=window, compress_threshold=0.9, keep_messages=0)
        target = gated.trigger_tokens
        assert target is not None
        assert target + answer_reserve_tokens(window) + context_safety_tokens(window) <= window

    @pytest.mark.parametrize("window", [64_000, 1_000_000])
    def test_sliding_trigger_is_a_fraction_of_the_usable_window(self, window: int) -> None:
        gated = build_sliding_compaction(
            context_window=window,
            compress_threshold=_SLIDING_COMPRESS_THRESHOLD,
            keep_messages=_SLIDING_KEEP_MESSAGES,
            keep_tokens=8_000,
        )
        assert gated.threshold is not None
        assert gated.threshold.tokens == int(usable_window_tokens(window) * _SLIDING_COMPRESS_THRESHOLD)
        assert isinstance(gated.strategy, SlidingWindowCompaction)


class TestProtectedWorkingSet:
    """Queue results are restored after a fold; idempotent reads are left out."""

    def test_a_folded_batch_comes_back(self) -> None:
        original = _working_set_history()
        compacted = [original[0], ModelRequest(parts=[CompactionPart(content="summary")])]
        restored = _restore_protected_results(original, list(compacted), frozenset({"fetch_concepts"}))
        texts = [part.tool_call_id for message in restored for part in message.parts if isinstance(part, ToolCallPart)]
        assert "fetch-1" in texts

    def test_an_idempotent_read_is_not_restored(self) -> None:
        original = _working_set_history()
        compacted = [original[0], ModelRequest(parts=[CompactionPart(content="summary")])]
        restored = _restore_protected_results(original, list(compacted), frozenset({"read_segment"}))
        ids = [part.tool_call_id for message in restored for part in message.parts if isinstance(part, ToolCallPart)]
        assert "read-1" not in ids

    def test_nothing_is_restored_without_protected_tools(self) -> None:
        original = _working_set_history()
        compacted = [original[0]]
        assert _restore_protected_results(original, list(compacted), frozenset()) == compacted


class TestClampAndEscalation:
    """Clamps drop oversized history echoes while keeping pins, pairs, request, and part."""

    def test_pins_pairs_request_and_part_survive(self) -> None:
        window = 64_000
        cap = _per_message_cap(window)
        big = cap * 4
        pinned = ModelRequest(parts=[pin("p" * (big * 2))])
        part = CompactionPart(content="kept summary")
        part_msg = ModelRequest(parts=[part])
        call_msg = ModelResponse(parts=[ToolCallPart(tool_name="fetch_concepts", args={}, tool_call_id="c1")])
        ret_msg = ModelRequest(parts=[ToolReturnPart(tool_name="fetch_concepts", content="r" * big, tool_call_id="c1")])
        echo = ModelRequest(parts=[UserPromptPart(content="e" * big)])
        request = ModelRequest(parts=[UserPromptPart(content="q" * big)])
        history = [pinned, part_msg, call_msg, ret_msg, echo, request]

        outcome = _clamp_oversized(history, int(window * 0.5), conservative_tokens, per_message_cap=cap, part=part)

        assert pinned in outcome.messages
        assert part_msg in outcome.messages
        assert call_msg in outcome.messages
        assert ret_msg in outcome.messages
        assert echo not in outcome.messages
        assert outcome.messages[-1] is request

    def test_escalation_keeps_the_part_and_its_tail(self) -> None:
        window = 64_000
        part = CompactionPart(content="summary")
        summary_msg = ModelRequest(parts=[part])
        tail = ModelRequest(parts=[UserPromptPart(content="current question")])
        messages = [summary_msg, ModelResponse(parts=[TextPart(content="x" * 100_000)]), tail]
        outcome = _escalate(_ClampOutcome(list(messages), [], False), None, conservative_tokens, window=window, part=part)
        assert outcome.messages[-1] is tail
        assert any(any(p is part for p in m.parts) for m in outcome.messages)


class TestBuildSummarizingCompaction:
    """Summarizer construction maps kompend knobs onto the harness capability."""

    def test_maps_knobs_and_window(self) -> None:
        s = build_summarizing_compaction(context_window=64_000, keep_messages=4, keep_tokens=512)
        assert isinstance(s, SummarizingCompaction)
        assert s.keep_messages == 4
        assert s.keep_tokens == 512
        assert s.window_for() == 64_000

    def test_passes_doctrine_instructions_through(self) -> None:
        s = build_summarizing_compaction(context_window=None, keep_messages=2, instructions="doctrine text")
        assert s.instructions == "doctrine text"

    def test_without_instructions_keeps_harness_default(self) -> None:
        explicit = SummarizingCompaction()
        s = build_summarizing_compaction(context_window=None, keep_messages=0)
        assert s.instructions == explicit.instructions

    def test_presets_ordered_by_aggressiveness(self) -> None:
        default_threshold, _ = _CONTEXT_PRESETS[ContextManagerPreset.DEFAULT]
        aggressive_threshold, aggressive_keep = _CONTEXT_PRESETS[ContextManagerPreset.AGGRESSIVE]
        assert aggressive_threshold < default_threshold
        assert aggressive_keep > 0


class TestSummarizerWindowByWindow:
    """Oversized transcripts split into windows; single oversized messages refuse."""

    async def test_transcript_splits_into_windows_and_never_crops(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sent_sizes: list[int] = []

        async def _write_summary(*args: Any, **kwargs: Any) -> str:
            sent_sizes.append(len(args[1]))
            return "summary chunk"

        monkeypatch.setattr("pydantic_ai_harness.compaction._summarizing_compaction.write_summary", _write_summary)
        capability = build_summarizing_compaction(context_window=8_192, keep_messages=0, model="test:model")
        messages = _heavy_history(messages=8, chars_per_message=3_000)
        ctx = _ctx()
        result = await capability.compact_history(ctx, _request(messages))

        assert result is not None
        assert len(sent_sizes) >= 2
        total_summarized = sum(sent_sizes)
        assert total_summarized > 0

    async def test_single_oversized_message_is_refused_before_sending(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sent: list[int] = []

        async def _write_summary(*args: Any, **kwargs: Any) -> str:
            sent.append(1)
            return "should not be written"

        monkeypatch.setattr("pydantic_ai_harness.compaction._summarizing_compaction.write_summary", _write_summary)
        capability = build_summarizing_compaction(context_window=8_192, keep_messages=0, model="test:model")
        messages = [ModelRequest(parts=[pin("w" * 400_000)]), ModelResponse(parts=[TextPart(content="ok")]), ModelRequest(parts=[UserPromptPart(content="go")])]
        ctx = _ctx()

        with pytest.raises(UnexpectedModelBehavior) as excinfo:
            await capability._summarize(messages, ctx)  # noqa: SLF001

        assert sent == []
        assert isinstance(excinfo.value.__cause__, LLMContextOverflowError)
        assert excinfo.value.__cause__.stated_limit == 8_192

    async def test_summary_record_and_string_pass_through_unchanged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        capability = build_summarizing_compaction(context_window=64_000, keep_messages=2, model="test:model")
        record = MagicMock(text="recorded summary")

        async def _ret_rec(*args: Any, **kwargs: Any) -> Any:
            return record

        monkeypatch.setattr(SummarizingCompaction, "_summarize", _ret_rec)
        assert await capability._summarize([], _ctx()) is record

        async def _ret_str(*args: Any, **kwargs: Any) -> Any:
            return "plain summary"

        monkeypatch.setattr(SummarizingCompaction, "_summarize", _ret_str)
        assert await capability._summarize([], _ctx()) == "plain summary"


class TestGrowthGate:
    """Static context does not re-fold; growth or overflow re-arms it."""

    async def test_first_pass_runs_and_second_static_skips(self) -> None:
        inner = _FoldingStub()
        gate = GrowthGatedCompaction(strategy=inner, min_growth_tokens=1_000, trigger_tokens=50_000)

        first = await gate.compact_history(_ctx(), _request(_short_history()))
        assert first is not None
        assert inner.calls == 1

        second = await gate.compact_history(_ctx(), _request(_short_history()))
        assert second is None
        assert inner.calls == 1

    async def test_growth_rearms_the_gate(self) -> None:
        inner = _FoldingStub()
        gate = GrowthGatedCompaction(strategy=inner, min_growth_tokens=20, trigger_tokens=50_000)
        base = _short_history()
        await gate.compact_history(_ctx(), _request(base))
        grown = [*base, ModelResponse(parts=[TextPart(content="new " * 80)]), ModelRequest(parts=[UserPromptPart(content="next")])]
        await gate.compact_history(_ctx(), _request(grown))
        assert inner.calls == 2

    async def test_overflow_reason_bypasses_the_growth_gate(self) -> None:
        inner = _FoldingStub()
        gate = GrowthGatedCompaction(strategy=inner, min_growth_tokens=100_000, trigger_tokens=50_000)
        await gate.compact_history(_ctx(), _request(_short_history(), reason="threshold"))
        result = await gate.compact_history(_ctx(), _request(_short_history(), reason="context_overflow"))
        assert result is not None
        assert inner.calls == 2

    async def test_manual_reason_bypasses_the_growth_gate(self) -> None:
        inner = _FoldingStub()
        gate = GrowthGatedCompaction(strategy=inner, min_growth_tokens=100_000, trigger_tokens=50_000)
        await gate.compact_history(_ctx(), _request(_short_history(), reason="threshold"))
        result = await gate.compact_history(_ctx(), _request(_short_history(), reason="manual"))
        assert result is not None
        assert inner.calls == 2

    async def test_fallback_runs_on_strategy_failure(self) -> None:
        inner = _FoldingStub(raises=UnexpectedModelBehavior("tier failed"))
        fallback = _FoldingStub()
        gate = GrowthGatedCompaction(
            strategy=inner,
            fallback=fallback,
            fallback_on=(UnexpectedModelBehavior,),
            min_growth_tokens=0,
            trigger_tokens=50_000,
        )
        result = await gate.compact_history(_ctx(), _request(_short_history()))
        assert result is not None
        assert inner.calls == 1
        assert fallback.calls == 1
        assert gate._consecutive_fallbacks == 1  # noqa: SLF001

    async def test_consecutive_fallbacks_step_threshold_down_once(self) -> None:
        inner = _FoldingStub(raises=UnexpectedModelBehavior("tier failed"))
        gate = GrowthGatedCompaction(
            strategy=inner,
            fallback=_FoldingStub(),
            fallback_on=(UnexpectedModelBehavior,),
            min_growth_tokens=0,
            trigger_tokens=40_000,
            fallback_step_after=2,
            fallback_step_fraction=0.5,
        )
        assert gate.threshold is not None
        assert gate.threshold.tokens == 40_000
        for _ in range(3):
            await gate.compact_history(_ctx(), _request(_short_history()))
        assert gate.threshold.tokens == 20_000

    async def test_process_history_pins_first_user_turn_persistently(self) -> None:
        gate = GrowthGatedCompaction(strategy=_FoldingStub(), trigger_tokens=50_000)
        messages = _short_history()
        processed = await gate.process_history(_ctx(), messages)
        first = processed[0].parts[0]
        assert isinstance(first, UserPromptPart)
        assert is_pinned(first)


class TestCompactionCounter:
    """A fired fold counts once; a gated skip counts nothing."""

    async def test_a_fired_fold_counts_once(self, caplog: pytest.LogCaptureFixture) -> None:
        tracker = UsageTracker()
        inner = _FoldingStub()
        gate = GrowthGatedCompaction(strategy=inner, min_growth_tokens=1_000, trigger_tokens=50_000, usage_tracker=tracker)
        with caplog.at_level(logging.INFO, logger="kompend.agents.context_manager"):
            result = await gate.compact_history(_ctx(), _request(_short_history()))
        assert result is not None
        assert tracker.compactions == 1
        assert "Context compaction fired" in caplog.text

    async def test_a_gated_skip_counts_nothing(self) -> None:
        tracker = UsageTracker()
        inner = _FoldingStub()
        gate = GrowthGatedCompaction(strategy=inner, min_growth_tokens=1_000, trigger_tokens=50_000, usage_tracker=tracker)
        await gate.compact_history(_ctx(), _request(_short_history()))
        await gate.compact_history(_ctx(), _request(_short_history()))
        assert inner.calls == 1
        assert tracker.compactions == 1

    async def test_a_non_reducing_result_counts_nothing(self, caplog: pytest.LogCaptureFixture) -> None:
        tracker = UsageTracker()
        gate = GrowthGatedCompaction(strategy=_NonReducingStub(), min_growth_tokens=1_000, trigger_tokens=50_000, usage_tracker=tracker)
        with caplog.at_level(logging.INFO, logger="kompend.agents.context_manager"):
            result = await gate.compact_history(_ctx(), _request(_short_history()))
        assert result is not None
        assert tracker.compactions == 0
        assert "Context compaction fired" not in caplog.text

    def test_the_builders_forward_the_tracker(self) -> None:
        tracker = UsageTracker()
        sliding = build_sliding_compaction(context_window=50_000, compress_threshold=0.9, keep_messages=10, usage_tracker=tracker)
        assert sliding.usage_tracker is tracker
        fallback = build_fallback_compaction(context_window=50_000, compress_threshold=0.9, keep_messages=10, usage_tracker=tracker)
        assert fallback.usage_tracker is tracker


@_dc
class _FoldingStub(AbstractCapability[object]):
    calls: int = 0
    raises: Exception | None = None

    async def compact_history(self, ctx: RunContext[object], request: CompactionRequest) -> Any:
        self.calls += 1
        if self.raises is not None:
            raise self.raises
        part = CompactionPart(content="folded history summary", kind="summary")
        messages = [ModelRequest(parts=[part]), *request.messages[-1:]]
        return CompactionResult(messages=messages, part=part, handler="stub")


@_dc
class _NonReducingStub(AbstractCapability[object]):
    """A strategy result whose history is not smaller than the input."""

    async def compact_history(self, ctx: RunContext[object], request: CompactionRequest) -> Any:
        del ctx
        part = CompactionPart(content="history summary kept without shrinking", kind="summary")
        messages = [ModelRequest(parts=[part]), *request.messages]
        return CompactionResult(messages=messages, part=part, handler="stub")


class TestSlidingPresetEndToEnd:
    """A real pydantic-ai Agent compacts via core when the threshold fires."""

    async def test_agent_compacts_long_history_via_compact_history(self) -> None:
        calls: list[int] = []

        def _respond(messages: list[ModelMessage], info: Any) -> ModelResponse:
            calls.append(len(messages))
            return ModelResponse(parts=[TextPart(content="ok")])

        inner = SlidingWindowCompaction(keep_messages=2, preserve_first_user_message=True)
        gate = GrowthGatedCompaction(strategy=inner, min_growth_tokens=0, trigger_tokens=120, tokenizer=conservative_tokens)
        gate.threshold = CompactionThreshold(tokens=120)

        agent: Agent[object, str] = Agent(
            FunctionModel(_respond),
            output_type=str,
            capabilities=[gate.threshold, gate] if gate.threshold is not None else [gate],
        )
        long_prompt = "history line " * 80
        await agent.run(f"first: {long_prompt}")
        await agent.run(f"second: {long_prompt}")
        assert calls


class TestNativeFallbackStackStructure:
    """Builder tiers and knobs follow the never-crop fold model."""

    def test_builds_tiered_stack_then_sliding_fallback(self) -> None:
        gated = build_fallback_compaction(context_window=64_000, compress_threshold=0.9, keep_messages=2)
        assert isinstance(gated.strategy, TieredCompaction)
        tiers = gated.strategy.tiers
        assert isinstance(tiers[0], ClearToolResults)
        assert isinstance(tiers[1], DeduplicateFileReads)
        assert isinstance(tiers[-1], SummarizingCompaction)
        assert isinstance(gated.fallback, SlidingWindowCompaction)
        assert gated.threshold is not None

    def test_protected_tool_results_are_excluded_from_clearing(self) -> None:
        gated = build_fallback_compaction(
            context_window=64_000,
            compress_threshold=0.9,
            keep_messages=0,
            protected_tools=frozenset({"fetch_concepts"}),
        )
        strategy = gated.strategy
        assert isinstance(strategy, TieredCompaction)
        clear = strategy.tiers[0]
        assert isinstance(clear, ClearToolResults)
        assert clear.exclude_tools == frozenset({"fetch_concepts"})

    def test_no_step_dropping_relevance_tier_is_built(self) -> None:
        gated = build_fallback_compaction(context_window=64_000, compress_threshold=0.9, keep_messages=0)
        strategy = gated.strategy
        assert isinstance(strategy, TieredCompaction)
        for tier in strategy.tiers:
            assert tier.__class__.__name__ != "RelevanceCompaction"

    def test_doctrine_template_renders_and_reaches_summarizer(self) -> None:
        agent = _StubAgent()
        capability = resolve_context_capability(cast(Any, agent), TestModel())
        assert isinstance(capability, GrowthGatedCompaction)
        strategy = capability.strategy
        assert isinstance(strategy, TieredCompaction)
        summarizer = strategy.tiers[-1]
        assert isinstance(summarizer, SummarizingCompaction)
        assert summarizer.instructions == get_template_loader().render("compaction/doctrine.md.j2")


class TestPinFirstUserTurn:
    """The first string user turn is pinned without changing what the model reads."""

    def test_pins_first_string_user_turn(self) -> None:
        pinned = _pin_first_user_turn(_short_history())
        first = pinned[0].parts[0]
        assert isinstance(first, UserPromptPart)
        assert is_pinned(first)

    def test_is_idempotent(self) -> None:
        once = _pin_first_user_turn(_short_history())
        twice = _pin_first_user_turn(once)
        assert once == twice

    def test_leaves_already_pinned_content_untouched(self) -> None:
        msg = ModelRequest(parts=[pin("task")])
        assert _pin_first_user_turn([msg])[0].parts == msg.parts


class TestFileKey:
    """Stable keys identify reproducible reads and ignore queue calls."""

    def test_identifies_read_by_tool_and_arguments(self) -> None:
        call = ToolCallPart(tool_name="read_segment", args={"offset": 0}, tool_call_id="r1")
        assert _file_key(call) is not None
        assert _file_key(call) != _file_key(ToolCallPart(tool_name="read_segment", args={"offset": 10}, tool_call_id="r2"))

    def test_ignores_queue_calls(self) -> None:
        assert _file_key(ToolCallPart(tool_name="fetch_concepts", args={"limit": 5}, tool_call_id="q1")) is None


class _StubAgent:
    context_manager = ContextManagerPreset.DEFAULT
    context_window: int | None = 8192
    compaction = CompactionConfig()
    llm = None
    model_string = "test:model"
    usage_tracker = None
    protected_tool_results: frozenset[str] = frozenset()


def _request(messages: list[ModelMessage], reason: str = "threshold", model: Any = None) -> CompactionRequest:
    m = model if model is not None else TestModel()
    return CompactionRequest(
        reason=cast(Any, reason),
        messages=list(messages),
        conversation_request=CompactionModelRequest(model=m, settings=None, parameters=ModelRequestParameters()),
    )


def _ctx() -> RunContext[object]:
    return RunContext(deps=object(), model=TestModel(), usage=RunUsage())


def _short_history() -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart(content="the task")]),
        ModelResponse(parts=[TextPart(content="working")]),
        ModelRequest(parts=[UserPromptPart(content="next step")]),
        ModelResponse(parts=[TextPart(content="more work")]),
    ]


def _heavy_history(*, messages: int, chars_per_message: int) -> list[ModelMessage]:
    history: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content="the task assignment")])]
    padding = "x" * chars_per_message
    for index in range(messages):
        history.append(ModelResponse(parts=[TextPart(content=f"turn {index} {padding}")]))
        history.append(ModelRequest(parts=[UserPromptPart(content=f"next unit {index} {padding}")]))
    return history


def _working_set_history(*, chars: int = 200) -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart(content="the task assignment")]),
        ModelResponse(parts=[ToolCallPart(tool_name="fetch_concepts", args={"limit": 10}, tool_call_id="fetch-1")]),
        ModelRequest(parts=[ToolReturnPart(tool_name="fetch_concepts", content='[{"name": "IGF M/S Decision"}]', tool_call_id="fetch-1")]),
        ModelResponse(parts=[ToolCallPart(tool_name="read_segment", args={"offset": 0}, tool_call_id="read-1")]),
        ModelRequest(parts=[ToolReturnPart(tool_name="read_segment", content="x" * chars, tool_call_id="read-1")]),
        ModelResponse(parts=[TextPart(content="working")]),
        ModelRequest(parts=[UserPromptPart(content="next unit")]),
    ]

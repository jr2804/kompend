"""Tests for the throughput tracker (tok/s) and provider connection limits."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterator

import pytest
from pydantic_ai.models.concurrency import ConcurrencyLimitedModel

from kompend.agents.base import models as base_models
from kompend.agents.base.models import build_capped_model
from kompend.llm.providers import effective_concurrency, effective_workers, provider_max_connections, set_provider_configs
from kompend.llm.usage import UsageTracker, tokens_per_second


class TestTokensPerSecond:
    def test_plain_rate(self) -> None:
        assert tokens_per_second(100, 2.0) == pytest.approx(50.0)

    def test_zero_tokens_or_time(self) -> None:
        assert tokens_per_second(0, 2.0) == 0.0
        assert tokens_per_second(100, 0.0) == 0.0


class _FakeClock:
    """Deterministic stand-in for ``time.monotonic`` — advance manually."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestUsageTracker:
    def test_empty_tracker_rates_zero(self) -> None:
        t = UsageTracker()
        assert t.overall_rate() == 0.0
        assert t.recent_rate() == 0.0
        assert t.to_snapshot().overall_tok_s == 0.0

    def test_single_call_has_no_recent_interval(self) -> None:
        t = UsageTracker()
        t.record(prompt_tokens=10, completion_tokens=500, model="m")
        assert t.overall_rate() == 0.0  # no measurable span with one event
        assert t.recent_rate() == 0.0

    def test_overall_and_recent_rates(self) -> None:
        clock = _FakeClock()
        t = UsageTracker(_clock=clock)
        t.record(prompt_tokens=10, completion_tokens=500, model="m")
        clock.advance(2.0)
        t.record(prompt_tokens=10, completion_tokens=1500, model="m")
        # overall: 2000 tokens over the full 2.0 s span.
        assert t.overall_rate() == 1000.0
        # recent (window 1000): only the last 1500-token call, starting after
        # the first completion -> 1500 tokens over 2.0 s.
        assert t.recent_rate() == 750.0
        assert t.completion_tokens == 2000
        assert t.call_count == 2

    def test_window_limits_events(self) -> None:
        clock = _FakeClock()
        t = UsageTracker(throughput_window_tokens=100, _clock=clock)
        # First call: 500 tokens, long gap. Then 5 calls of 100 tokens each
        # 1 s apart. Events: (0.0, 500), (10..14, 100).
        t.record(prompt_tokens=5, completion_tokens=500, model="m")
        clock.advance(10.0)
        for _ in range(5):
            t.record(prompt_tokens=5, completion_tokens=100, model="m")
            clock.advance(1.0)
        # Window 100 -> only the newest 100-token call; its interval starts
        # at the previous completion (t=13) and ends at t=14 -> 100 tok/s.
        assert t.recent_rate() == 100.0
        # overall: 1000 tokens across the whole 14 s span.
        assert t.overall_rate() == pytest.approx(1000 / 14)
        assert t.recent_rate() > t.overall_rate()

    def test_record_is_thread_safe(self) -> None:
        t = UsageTracker()
        errors: list[Exception] = []

        def worker() -> None:
            try:
                for _ in range(20):
                    t.record(prompt_tokens=1, completion_tokens=10, model="m")
            except Exception as exc:  # pragma: no cover - only on failure
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        assert not errors
        assert t.completion_tokens == 800
        assert t.call_count == 80

    def test_to_snapshot_includes_rates(self) -> None:
        t = UsageTracker()
        t.record(prompt_tokens=5, completion_tokens=50, model="m")
        snapshot = t.to_snapshot()
        assert snapshot.overall_tok_s >= 0.0
        assert snapshot.recent_tok_s >= 0.0
        assert snapshot.completion_tokens == 50

    def test_records_per_stage_cache_and_reasoning_tokens(self) -> None:
        t = UsageTracker()
        t.record(
            prompt_tokens=100,
            completion_tokens=20,
            model="m",
            elapsed_s=2.0,
            stage="extraction",
            cache_read_tokens=80,
            cache_write_tokens=10,
            reasoning_tokens=7,
        )
        t.record(prompt_tokens=50, completion_tokens=10, model="m", elapsed_s=1.0, stage="agentic_generation")
        stage = t.per_stage["extraction"]
        assert stage["prompt"] == 100
        assert stage["completion"] == 20
        assert stage["reasoning"] == 7
        assert stage["cache_read"] == 80
        assert stage["cache_write"] == 10
        assert stage["calls"] == 1
        snapshot = t.to_snapshot()
        assert snapshot.per_stage["agentic_generation"]["prompt"] == 50


class TestMeasuredDensity:
    """The run's own chars-per-token, once enough requests exist.

    Prompt text (measured where the request is built) over the provider's
    own prompt-token count (read from ``response.usage``): the fit that lets
    sizing self-calibrate to the deployed tokenizer. Samples without a char
    count predate the measurement and never join the fit.
    """

    def test_no_samples_is_no_density(self) -> None:
        assert UsageTracker().measured_chars_per_token("m", min_samples=5) is None

    def test_few_samples_wait_for_the_window(self) -> None:
        t = UsageTracker()
        for _ in range(4):
            t.record(prompt_tokens=1000, completion_tokens=10, model="m", elapsed_s=1.0, prompt_chars=2000)
        assert t.measured_chars_per_token("m", min_samples=5) is None

    def test_density_is_total_chars_over_total_tokens(self) -> None:
        t = UsageTracker()
        for _ in range(5):
            t.record(prompt_tokens=1000, completion_tokens=10, model="m", elapsed_s=1.0, prompt_chars=2000)
        assert t.measured_chars_per_token("m", min_samples=5) == 2.0

    def test_samples_without_a_char_count_do_not_fit(self) -> None:
        t = UsageTracker()
        for _ in range(10):
            t.record(prompt_tokens=1000, completion_tokens=10, model="m", elapsed_s=1.0)
        assert t.measured_chars_per_token("m", min_samples=5) is None

    def test_density_is_per_model(self) -> None:
        t = UsageTracker()
        for _ in range(5):
            t.record(prompt_tokens=1000, completion_tokens=10, model="dense", elapsed_s=1.0, prompt_chars=2000)
            t.record(prompt_tokens=1000, completion_tokens=10, model="sparse", elapsed_s=1.0, prompt_chars=3800)
        assert t.measured_chars_per_token("dense", min_samples=5) == 2.0
        assert t.measured_chars_per_token("sparse", min_samples=5) == 3.8
        assert t.measured_chars_per_token("unknown", min_samples=5) is None


class TestProviderMaxConnections:
    def test_no_limit_by_default(self) -> None:
        set_provider_configs({"my-llm": {"base_url": "http://x", "max_connections": None}})
        assert provider_max_connections("my-llm") is None
        assert effective_workers("my-llm/model", 4) == 4

    def test_limit_clips_workers(self) -> None:
        set_provider_configs({"my-llm": {"base_url": "http://x", "max_connections": 2}})
        assert provider_max_connections("my-llm") == 2
        assert effective_workers("my-llm/model", 1) == 1  # under limit untouched
        assert effective_workers("my-llm/model", 4) == 2  # clipped

    def test_override_only_block_for_integrated_provider(self) -> None:
        # [providers.ollama] with no base_url — override-only block.
        set_provider_configs({"ollama": {"max_connections": 1, "base_url": None}})
        assert provider_max_connections("ollama") == 1
        assert effective_workers("ollama/gemma", 8) == 1

    def test_unknown_provider_not_clipped(self) -> None:
        assert provider_max_connections("nope") is None
        assert effective_workers("nope/model", 5) == 5

    def test_no_slash_model_string(self) -> None:
        set_provider_configs({"foo": {"max_connections": 1}})
        assert effective_workers("foo", 3) == 1

    def test_effective_concurrency_uses_provider_cap(self) -> None:
        set_provider_configs({"my-llm": {"base_url": "http://x", "max_connections": 2}})
        assert effective_concurrency("my-llm/model", 5) == 2
        assert effective_concurrency("my-llm/model", 1) == 1
        set_provider_configs({})
        assert effective_concurrency("my-llm/model", 5) == 5

    def test_build_capped_model_shares_provider_limiter(self) -> None:

        set_provider_configs({"my-llm": {"base_url": "http://x", "max_connections": 3}})
        first = build_capped_model("my-llm/model-a", max_concurrency=5)
        second = build_capped_model("my-llm/model-b", max_concurrency=5)
        assert isinstance(first, ConcurrencyLimitedModel)
        assert isinstance(second, ConcurrencyLimitedModel)
        assert ("my-llm", 3) in base_models._CONCURRENCY_LIMITERS
        assert first._limiter is second._limiter  # noqa: SLF001

    def test_shared_limiter_releases_across_event_loops_and_threads(self) -> None:

        limiter = base_models.ThreadSafeConcurrencyLimiter(1)
        holder_acquired = threading.Event()
        release_holder = threading.Event()
        waiter_acquired = threading.Event()
        errors: list[BaseException] = []

        def holder() -> None:
            async def run() -> None:
                await limiter.acquire("holder")
                holder_acquired.set()
                while not release_holder.is_set():
                    await asyncio.sleep(0.005)
                limiter.release()

            try:
                asyncio.run(run())
            except BaseException as exc:  # pragma: no cover - failure path
                errors.append(exc)

        def waiter() -> None:
            async def run() -> None:
                await limiter.acquire("waiter")
                waiter_acquired.set()
                limiter.release()

            try:
                asyncio.run(run())
            except BaseException as exc:  # pragma: no cover - failure path
                errors.append(exc)

        first = threading.Thread(target=holder)
        first.start()
        assert holder_acquired.wait(2.0)
        second = threading.Thread(target=waiter)
        second.start()
        assert not waiter_acquired.wait(0.05)
        release_holder.set()
        first.join(5.0)
        second.join(5.0)
        assert not first.is_alive()
        assert not second.is_alive()
        assert waiter_acquired.is_set()
        assert errors == []


class TestCompactionCounter:
    """The compaction counter rides the tracker into the wiki snapshot."""

    def test_defaults_to_zero(self) -> None:
        assert UsageTracker().to_snapshot().compactions == 0

    def test_counts_fired_events(self) -> None:
        tracker = UsageTracker()
        tracker.record_compaction()
        tracker.record_compaction()
        assert tracker.compactions == 2
        assert tracker.to_snapshot().compactions == 2


@pytest.fixture(autouse=True)
def _reset_providers() -> Iterator[None]:
    set_provider_configs({})
    yield
    set_provider_configs({})

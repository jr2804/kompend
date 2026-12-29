"""LLM usage tracking — accumulates token counts across LLM calls.

Single source of truth for both token accounting and throughput (tok/s):
all rate arithmetic lives here, and every consumer (compile progress,
log.md lines, doctor probes) reads from :class:`UsageTracker` /
:func:`tokens_per_second`. Token counts are the *real* values reported
by the provider in the response usage — never character-based estimates.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from kompend.llm.throughput import CallSample, Throughput, fit


@dataclass
class UsageTracker:
    """Accumulates LLM usage statistics across complete() calls.

    Each :class:`LLMClient` holds one instance. After pipeline runs,
    the caller reads ``client.usage`` to populate the wiki log.

    Also keeps a timestamped event log of completion tokens (stamped at
    response-completion time) so throughput can be reported as an
    overall average and as a rolling average across the last N output
    tokens (:attr:`throughput_window_tokens`), and the per-call samples the
    two-term cost model is fitted from (:meth:`throughput`).
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    call_count: int = 0
    total_ttft_s: float = 0.0
    per_model: dict[str, dict[str, int]] = field(default_factory=dict)
    #: Per-stage token/time totals keyed by agent stage name.
    per_stage: dict[str, dict[str, float]] = field(default_factory=dict)
    #: Compaction events the run folded - fired by the compaction capability
    #: when a fold actually ran; zero for a run that never compacts.
    compactions: int = 0
    # Latest context-window utilization reported by ContextManagerCapability.
    context_tokens: int = 0
    context_budget: int = 0
    #: Rolling-window size for :meth:`recent_rate`, in output tokens.
    throughput_window_tokens: int = 1000
    #: Per-call samples retained for the cost fit; older ones are dropped.
    sample_window: int = 200

    #: (monotonic timestamp, completion tokens) per finished call, oldest first.
    _events: deque[tuple[float, int]] = field(default_factory=deque, repr=False)
    #: (model, prompt, completion, elapsed) per finished call, oldest first.
    _samples: deque[tuple[str, CallSample]] = field(default_factory=deque, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _clock: Callable[[], float] = field(default=time.monotonic, repr=False)
    """Monotonic clock used to stamp completion events; injectable for tests."""

    def record(
        self,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        model: str,
        ttft_s: float = 0.0,
        elapsed_s: float = 0.0,
        prompt_chars: int = 0,
        stage: str = "",
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
        reasoning_tokens: int = 0,
    ) -> None:
        """Record one successful completion. Thread-safe.

        *elapsed_s* is the wall clock the provider spent on the request. It is
        what makes the cost model measurable: without it the only surviving
        number is the aggregate token count, and "how long will this payload
        take" can only be guessed from a global rate that mixes a 200-token
        call with a 49,000-token one.

        *prompt_chars* is the raw prompt text length that produced
        *prompt_tokens* (see :func:`measured_chars_per_token`). Samples that
        predate the measurement leave it at ``0`` and are excluded from the
        density fit.
        """
        with self._lock:
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens
            self.call_count += 1
            self.total_ttft_s += ttft_s
            entry = self.per_model.setdefault(model, {"prompt": 0, "completion": 0, "calls": 0})
            entry["prompt"] += prompt_tokens
            entry["completion"] += completion_tokens
            entry["calls"] += 1
            if stage:
                stage_entry = self.per_stage.setdefault(
                    stage,
                    {
                        "prompt": 0,
                        "completion": 0,
                        "reasoning": 0,
                        "cache_read": 0,
                        "cache_write": 0,
                        "calls": 0,
                        "elapsed_s": 0.0,
                    },
                )
                stage_entry["prompt"] += prompt_tokens
                stage_entry["completion"] += completion_tokens
                stage_entry["reasoning"] += reasoning_tokens
                stage_entry["cache_read"] += cache_read_tokens
                stage_entry["cache_write"] += cache_write_tokens
                stage_entry["calls"] += 1
                stage_entry["elapsed_s"] += elapsed_s
            if completion_tokens > 0:
                self._events.append((self._clock(), completion_tokens))
            if elapsed_s > 0.0:
                self._samples.append((model, CallSample(prompt_tokens, completion_tokens, elapsed_s, prompt_chars)))
                while len(self._samples) > self.sample_window:
                    self._samples.popleft()

    def measured_chars_per_token(self, model: str | None = None, *, min_samples: int) -> float | None:
        """Measured prompt density (chars per token), or ``None`` without enough data.

        Aggregates the samples that carry a prompt-char measurement: total
        chars over total tokens, so one long request weighs more than a
        short one. Fewer than *min_samples* measured samples — or none for
        *model* — returns ``None``, and the caller keeps the pessimistic
        floor: a density fit from two calls is a guess, not a measurement.

        The fit only ever tightens sizing (see
        :func:`~kompend.llm.request_budget.calibrated_density`): a measured
        density sparser than the floor is information about the deployed
        tokenizer, never a licence to grow the payload.
        """
        with self._lock:
            measured = [sample for owner, sample in self._samples if (model is None or owner == model) and sample.prompt_chars > 0 and sample.prompt_tokens > 0]
        if len(measured) < min_samples:
            return None
        return sum(s.prompt_chars for s in measured) / sum(s.prompt_tokens for s in measured)

    def record_context_usage(self, current: int, max_tokens: int) -> None:
        """Record the latest context-window utilization.

        Called by ``ContextManagerCapability.on_usage_update`` on each token
        update. Keeps the most-recent snapshot (the capability fires repeatedly
        as the conversation grows).
        """
        self.context_tokens = current
        self.context_budget = max_tokens

    def record_compaction(self) -> None:
        """Count one compaction event (thread-safe).

        Fired by the compaction capability when a fold actually reduced the
        history (a strategy result that did not shrink it counts nothing); the
        counter stays zero for a run that never compacts, and the snapshot
        carries it into ``WikiField.LLM_USAGE`` metadata.
        """
        with self._lock:
            self.compactions += 1

    @property
    def avg_ttft(self) -> float:
        """Average time-to-first-token across all recorded calls."""
        return self.total_ttft_s / self.call_count if self.call_count else 0.0

    def overall_rate(self) -> float:
        """Output tokens/second across all recorded calls (0.0 if none)."""
        with self._lock:
            if not self._events:
                return 0.0
            first, last = self._events[0][0], self._events[-1][0]
            tokens = sum(t for _, t in self._events)
        return tokens_per_second(tokens, last - first)

    def recent_rate(self, window_tokens: int | None = None) -> float:
        """Rolling output tokens/second across the last *window_tokens*.

        Walks events newest→oldest until the window's token budget is
        consumed (the crossing call counts fully). The interval starts at
        the completion of the event *before* the window's oldest member —
        the best available proxy for when that call started — and ends at
        the newest completion. Returns 0.0 when the window spans fewer
        than two completions (no measurable interval).
        """
        window = self.throughput_window_tokens if window_tokens is None else window_tokens
        with self._lock:
            if len(self._events) < 2:
                return 0.0
            events = list(self._events)
        accumulated = 0
        start_idx = 0  # oldest event index inside the window
        for i in range(len(events) - 1, -1, -1):
            accumulated += events[i][1]
            start_idx = i
            if accumulated >= window:
                break
        # Interval start: completion of the event preceding the window
        # (proxy for the window's first call having started after it).
        span_start = events[start_idx - 1][0] if start_idx > 0 else events[0][0]
        span = events[-1][0] - span_start
        return tokens_per_second(accumulated, span)

    def samples_for(self, model: str | None = None) -> list[CallSample]:
        """Recorded call samples, newest last, optionally for one model."""
        with self._lock:
            return [sample for owner, sample in self._samples if model is None or owner == model]

    def throughput(self, model: str | None = None) -> Throughput | None:
        """Fitted prefill/decode rates, or ``None`` before enough samples exist.

        Pass a model string to fit only that model's calls: two models in one
        pipeline (a fast generator and a slow summariser) have nothing to say
        about each other's cost.
        """
        return fit(self.samples_for(model))

    def average_prompt_tokens(self, model: str | None = None) -> int:
        """Mean prompt size per call - the shape a session's turns start from."""
        with self._lock:
            if model is None:
                return self.prompt_tokens // self.call_count if self.call_count else 0
            counts = self.per_model.get(model)
            if not counts or not counts["calls"]:
                return 0
            return counts["prompt"] // counts["calls"]

    def average_completion_tokens(self, model: str | None = None) -> int:
        """Mean answer size per call - what a request must leave time for."""
        with self._lock:
            if model is None:
                return self.completion_tokens // self.call_count if self.call_count else 0
            counts = self.per_model.get(model)
            if not counts or not counts["calls"]:
                return 0
            return counts["completion"] // counts["calls"]

    def to_snapshot(self) -> UsageSnapshot:
        """Serialize to a validated snapshot for ``wiki.metadata`` / lint history."""
        return UsageSnapshot(
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            call_count=self.call_count,
            avg_ttft=round(self.avg_ttft, 2),
            overall_tok_s=round(self.overall_rate(), 2),
            recent_tok_s=round(self.recent_rate(), 2),
            per_model={model: dict(counts) for model, counts in self.per_model.items()},
            per_stage={stage: dict(counts) for stage, counts in self.per_stage.items()},
            compactions=self.compactions,
            context_tokens=self.context_tokens,
            context_budget=self.context_budget,
        )


class UsageSnapshot(BaseModel):
    """One snapshot of token accounts — the wire shape of :meth:`UsageTracker.to_snapshot`."""

    prompt_tokens: int
    completion_tokens: int
    call_count: int
    avg_ttft: float
    overall_tok_s: float
    recent_tok_s: float
    per_model: dict[str, dict[str, int]]
    per_stage: dict[str, dict[str, float]] = Field(default_factory=dict)
    context_tokens: int
    context_budget: int
    compactions: int = 0


def tokens_per_second(tokens: int, elapsed_s: float) -> float:
    """Throughput for one completed interval (0.0 when nothing/zero time)."""
    if tokens <= 0 or elapsed_s <= 0.0:
        return 0.0
    return tokens / elapsed_s

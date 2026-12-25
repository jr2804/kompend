"""Model wiring for the agent base: native model construction and prompt pricing.

Models come from ``kompend.llm.models.build_model`` unwrapped, so pydantic-ai's
native ``profile``, ``context_window`` and ``prepare_request`` stay intact.
Provider ``max_connections`` is enforced via pydantic-ai's native
``ConcurrencyLimitedModel`` wrapper; failover uses the ``ModelFallback``
capability on the agent; usage recording and response repair run in
``ModelRuntimeHooks``.
"""

from __future__ import annotations

import asyncio
import base64
import threading
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic_ai.concurrency import AbstractConcurrencyLimiter
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter
from pydantic_ai.models import Model
from pydantic_ai.models.concurrency import ConcurrencyLimitedModel
from pydantic_ai_harness.compaction import estimate_context_tokens

from kompend.agents.base.protocols import ModelHost
from kompend.core.config import ReasoningEffort
from kompend.llm.model_id import provider_id_of
from kompend.llm.models import build_model
from kompend.llm.providers import effective_concurrency, provider_max_connections
from kompend.llm.request_budget import calibrated_density_for, chars_to_tokens

#: Poll interval for waiters in ThreadSafeConcurrencyLimiter.
#: Waiting is async polling rather than a blocking primitive because one
#: limiter is shared across threads, each with its own event loop.
_LIMITER_POLL_SECONDS: float = 0.005


#: Shared limiters by (provider, effective limit): every agent/model built for
#: one provider shares the same limiter, so concurrent agent runs cannot
#: overshoot the configured budget.
_CONCURRENCY_LIMITERS: dict[tuple[str, int], ThreadSafeConcurrencyLimiter] = {}


class ThreadSafeConcurrencyLimiter(AbstractConcurrencyLimiter):
    """Cross-thread, cross-event-loop limiter for shared provider budgets.

    pydantic-ai's ConcurrencyLimiter wraps an anyio.Semaphore bound to the
    event loop that created it. Kompend runs synchronous agents on per-call
    event loops in worker threads, and a release from one thread's loop
    never wakes a waiter parked on another loop's semaphore. This limiter
    uses a thread-safe semaphore and polls it asynchronously, so slots are
    shared correctly across threads and loops while cancellation stays
    prompt.
    """

    def __init__(self, max_running: int, *, name: str | None = None) -> None:
        if max_running < 1:
            raise ValueError(f"max_running must be >= 1, got {max_running}")
        self._max_running = max_running
        self._name = name
        self._semaphore = threading.Semaphore(max_running)
        self._lock = threading.Lock()
        self._waiting = 0

    @property
    def name(self) -> str | None:
        """Limiter name for observability."""
        return self._name

    @property
    def max_running(self) -> int:
        """Maximum concurrent operations allowed."""
        return self._max_running

    @property
    def waiting_count(self) -> int:
        """Number of operations currently waiting for a slot."""
        with self._lock:
            return self._waiting

    @property
    def running_count(self) -> int:
        """Number of slots currently held."""
        return self._max_running - self._semaphore._value  # noqa: SLF001 - read-only gauge

    @property
    def available_count(self) -> int:
        """Number of slots currently free."""
        return self._semaphore._value  # noqa: SLF001 - read-only gauge

    async def acquire(self, source: str) -> None:
        """Acquire a slot, waiting without blocking the event loop."""
        if self._semaphore.acquire(blocking=False):
            return
        with self._lock:
            self._waiting += 1
        try:
            while not self._semaphore.acquire(blocking=False):
                await asyncio.sleep(_LIMITER_POLL_SECONDS)
        finally:
            with self._lock:
                self._waiting -= 1

    def release(self) -> None:
        """Release a slot; safe from any task or thread."""
        self._semaphore.release()


def thinking_setting(effort: ReasoningEffort | None) -> Any:
    """Map kompend ``reasoning_effort`` to pydantic-ai's native ``thinking`` value."""
    if effort is None:
        return None
    value = effort.value if isinstance(effort, ReasoningEffort) else str(effort)
    if value == ReasoningEffort.DEFAULT.value:
        return None
    if value == ReasoningEffort.NONE.value:
        return False
    return value


def build_top_level_model(agent: ModelHost) -> Model:
    """Build the agent's primary model (fallbacks attach via ModelFallback)."""
    max_concurrency = agent.llm.max_concurrency if agent.llm is not None else None
    return build_capped_model(agent.model_string, max_concurrency=max_concurrency)


def build_capped_model(model_string: str, *, max_concurrency: int | None = None) -> Model:
    """Native model wrapped with pydantic-ai ConcurrencyLimitedModel.

    Effective limit is min(global compile.llm.max_concurrency when given,
    provider max_connections when set). All models for a provider share one
    ConcurrencyLimiter; default global 1 serializes local servers.
    """
    model = build_model(model_string)
    pid = provider_id_of(model_string) or model_string
    provider_limit = provider_max_connections(pid)
    if max_concurrency is None and provider_limit is None:
        return model
    requested = max_concurrency if max_concurrency is not None else (provider_limit or 1)
    limit = effective_concurrency(model_string, requested)
    return ConcurrencyLimitedModel(model, limiter=_limiter_for(model_string, limit))


def _limiter_for(model_string: str, limit: int) -> ThreadSafeConcurrencyLimiter:
    pid = provider_id_of(model_string) or model_string
    key = (pid, limit)
    limiter = _CONCURRENCY_LIMITERS.get(key)
    if limiter is None:
        limiter = ThreadSafeConcurrencyLimiter(limit, name=f"provider:{pid}")
        _CONCURRENCY_LIMITERS[key] = limiter
    return limiter


def estimate_prompt_tokens(agent: ModelHost, messages: Sequence[ModelMessage]) -> int | None:
    """Token count of a request payload, priced like the compaction harness."""
    density = calibrated_density_for(agent.llm, agent.usage_tracker, agent.model_string) if agent.llm is not None else None

    def count(text: str) -> int:
        return chars_to_tokens(len(text), chars_per_token=density)

    return estimate_context_tokens(list(messages), count)


def request_text_chars(messages: Sequence[ModelMessage]) -> int | None:
    """Raw unescaped character size of strings in *messages*, ``None`` if unserializable."""
    try:
        payload = ModelMessagesTypeAdapter.dump_python(list(messages))
    except (ValueError, TypeError):
        return None
    return _text_chars(payload)


def _text_chars(value: object) -> int:
    match value:
        case str():
            return len(value)
        case bytes():
            return len(base64.b64encode(value))
        case Mapping():
            return sum(_text_chars(item) for item in value.values())
        case list() | tuple():
            return sum(_text_chars(item) for item in value)
        case _:
            return 0

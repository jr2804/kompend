"""Exception formatting helpers for log/error messages.

Centralised so that formatting stays consistent across the codebase
and so that smarter formatting (e.g. extracting the most relevant line
from a multi-line stacktrace) can be added in one place.
"""

from __future__ import annotations


class LLMOutputError(Exception):
    """Raised when an LLM cannot produce valid structured output.

    The model is considered not suitable for compilation — no fallback,
    no retry.  The caller should abort compilation with a clear message.
    """


class LLMTransientError(LLMOutputError):
    """Raised when an LLM call failed for a reason worth repeating.

    Timeouts, dropped connections and retryable server statuses (see
    :func:`kompend.llm.errors.is_transient_error`) say nothing about the
    model's suitability: the same request may well succeed on the next
    attempt. Callers catch this class before :class:`LLMOutputError` and
    retry with backoff instead of skipping the unit of work.
    """


class LLMContextOverflowError(LLMOutputError):
    """Raised when the provider rejected a request as too large for its window.

    The provider's own limit is carried in *stated_limit* when the message
    named one (e.g. ``32768`` for "exceeds the available context size
    (32768 tokens)"). That number is authoritative — it is what the server
    enforces — so the caller can lower the effective window and re-plan
    instead of failing the run.
    """

    def __init__(self, message: str, *, stated_limit: int | None = None) -> None:
        super().__init__(message)
        self.stated_limit = stated_limit


class OutputBudgetExceeded(LLMOutputError):
    """Raised when one response generates more than the answer reserve allows.

    The reserve is the reply the request planner promised the model (window
    minus payload minus safety), so a response that crosses it can never be
    delivered whole. It lives here rather than next to the watchdog that
    raises it because the failure classifier must recognise it without
    importing the agent stack.
    """

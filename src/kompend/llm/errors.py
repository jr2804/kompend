"""Failure classification for LLM calls using pydantic-ai's error categories.

pydantic-ai normalizes provider SDK exceptions into ``ModelAPIError``
subclasses (``ModelRateLimitError`` for throttling vs ``ModelQuotaExceededError``
for an exhausted allowance, ``ModelContextWindowExceededError``,
``ModelUnavailableError``/``ModelOverloadedError``/``ModelServerError``/
``ModelConnectionError``/``ModelTimeoutError``). Classification reads
exception types and status codes, walking ``__cause__``/``__context__`` only
to unwrap pipeline wrappers. Overflow also matches provider wording
pydantic-ai does not categorize (llama.cpp and similar gateways).
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Final

import httpx
import httpx2
from pydantic_ai.capabilities import TRANSIENT_MODEL_ERRORS
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelContextWindowExceededError,
    ModelOverloadedError,
    ModelQuotaExceededError,
    ModelTimeoutError,
)

#: Transport/timeout categories outside TRANSIENT_MODEL_ERRORS.
_TRANSIENT_EXTRA: Final[tuple[type[BaseException], ...]] = (
    ModelOverloadedError,
    ModelTimeoutError,
    TimeoutError,
    ConnectionError,
    httpx.TimeoutException,
    httpx.NetworkError,
    httpx.RemoteProtocolError,
    httpx2.TimeoutException,
    httpx2.NetworkError,
    httpx2.RemoteProtocolError,
)

#: HTTP statuses that indicate a retryable server/transport condition.
_TRANSIENT_STATUS_CODES: Final[frozenset[int]] = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})

#: Cause-chain depth bound when unwrapping wrapped pipeline exceptions.
_MAX_CAUSE_DEPTH: Final[int] = 5

#: Overflow wordings providers use that pydantic-ai does not categorize.
_OVERFLOW_PHRASES: Final[tuple[str, ...]] = (
    "exceeds the available context size",
    "fills the context",
    "context_length_exceeded",
    "maximum context length",
    "reduce the length of the messages",
    "reduce the length of your input",
)

_STATED_SIZE_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"exceeds the available context size[^0-9]{0,40}?(\d[\d_,]*)"),
    re.compile(r"maximum context length[^0-9]{0,40}?(\d[\d_,]*)"),
    re.compile(r"context (?:window|length)[^0-9]{0,20}?(?:is|of)[^0-9]{0,20}?(\d[\d_,]*)"),
    re.compile(r"prompt of (\d[\d_,]*) tokens fills the context"),
)


def is_transient_error(exc: BaseException) -> bool:
    """True when *exc* is a transient model/transport failure worth retrying."""
    for link in _cause_chain(exc):
        if isinstance(link, ModelQuotaExceededError):
            return False
        if isinstance(link, ModelContextWindowExceededError):
            continue
        if isinstance(link, (_TRANSIENT_EXTRA, TRANSIENT_MODEL_ERRORS)):
            return True
        status = getattr(link, "status_code", None)
        if isinstance(link, ModelAPIError) and status is None:
            # No HTTP response ever arrived (connection refused, stream aborted).
            return True
        if isinstance(status, int) and status in _TRANSIENT_STATUS_CODES:
            return True
    return False


def is_quota_refusal(exc: BaseException) -> bool:
    """True when the provider reported an exhausted model quota/allowance."""
    return find_in_chain(exc, ModelQuotaExceededError) is not None


def is_context_overflow(exc: BaseException) -> bool:
    """True when *exc* is a context-window overflow (native category or provider wording)."""
    if find_in_chain(exc, ModelContextWindowExceededError) is not None:
        return True
    for link in _cause_chain(exc):
        text = str(link).lower()
        if any(phrase in text for phrase in _OVERFLOW_PHRASES):
            return True
    return False


def find_in_chain(exc: BaseException, exc_type: type[BaseException]) -> BaseException | None:
    """First exception of type *exc_type* in *exc* and its cause chain, if any."""
    for link in _cause_chain(exc):
        if isinstance(link, exc_type):
            return link
    return None


def stated_context_size(exc: BaseException) -> int | None:
    """Token limit a provider named in an overflow message, or ``None``."""
    for link in _cause_chain(exc):
        blob = str(link)
        for pattern in _STATED_SIZE_PATTERNS:
            match = pattern.search(blob)
            if match:
                size = int(match.group(1).replace(",", "").replace("_", ""))
                if size > 0:
                    return size
    return None


def _cause_chain(exc: BaseException) -> Iterator[BaseException]:
    """Yield *exc* and up to ``_MAX_CAUSE_DEPTH`` causes without loops."""
    seen: set[int] = set()
    current: BaseException | None = exc
    depth = 0
    while current is not None and depth <= _MAX_CAUSE_DEPTH and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__
        depth += 1

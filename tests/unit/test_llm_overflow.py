"""Tests for native provider-overflow handling and effective-window clamping."""

from __future__ import annotations

import pytest
from pydantic_ai.exceptions import ModelAPIError, ModelContextWindowExceededError, ModelQuotaExceededError, ModelRateLimitError

from kompend.core.utils.exceptions import LLMContextOverflowError
from kompend.llm.context_window import ContextSource, ContextWindow
from kompend.llm.errors import is_context_overflow, is_quota_refusal, is_transient_error, stated_context_size
from kompend.llm.request_budget import EffectiveWindow


def test_native_overflow_category_is_recognised() -> None:
    exc = ModelContextWindowExceededError("model", "maximum context length is 8192 tokens")
    assert is_context_overflow(exc)
    assert not is_transient_error(exc)


def test_llama_cpp_phrasing_is_recognised_via_fallback() -> None:
    # pydantic-ai maps these llama.cpp messages to ModelRequestRejectedError, so
    # kompend keeps the phrase fallback for servers behind OpenAI-compatible APIs.
    assert is_context_overflow(ModelAPIError("m", "request (33145 tokens) exceeds the available context size (32768 tokens)"))
    assert is_context_overflow(ModelAPIError("m", "prompt of 36656 tokens fills the context"))


def test_a_different_failure_is_not_an_overflow() -> None:
    assert not is_context_overflow(ModelAPIError("m", "500 internal server error"))


def test_the_overflow_is_found_through_the_exception_chain() -> None:
    with pytest.raises(ValueError, match="provider call failed") as caught:
        _wrapped_overflow()
    assert is_context_overflow(caught.value)
    assert stated_context_size(caught.value) == 32768


def _wrapped_overflow() -> ValueError:
    try:
        raise ModelContextWindowExceededError("m", "request (33145 tokens) exceeds the available context size (32768 tokens)")
    except ModelContextWindowExceededError as inner:
        raise ValueError("provider call failed") from inner


def test_quota_is_not_transient_but_throttle_is() -> None:
    assert is_quota_refusal(ModelQuotaExceededError("m", "quota exhausted"))
    assert not is_transient_error(ModelQuotaExceededError("m", "quota exhausted"))
    assert is_transient_error(ModelRateLimitError("m", "slow down"))


def test_the_stated_limit_is_read_from_the_message() -> None:
    exc = RuntimeError("request (33145 tokens) exceeds the available context size (32768 tokens), try increasing it")
    assert stated_context_size(exc) == 32768


def test_a_thousand_separator_does_not_break_the_limit() -> None:
    assert stated_context_size(RuntimeError("maximum context length is 131,072 tokens")) == 131072


def test_no_limit_in_the_message_means_no_limit() -> None:
    assert stated_context_size(RuntimeError("request exceeds the available context size")) is None


def test_the_requested_size_is_not_mistaken_for_the_limit() -> None:
    limit = stated_context_size(RuntimeError("request (33145 tokens) exceeds the available context size (32768 tokens)"))
    assert limit == 32768
    assert limit != 33145


def test_the_window_starts_at_the_discovered_one() -> None:
    window = _window()
    effective = EffectiveWindow(window)
    assert effective.current == window
    assert not effective.clamped


def test_a_provider_limit_lowers_the_window() -> None:
    effective = EffectiveWindow(_window(max_input=64000))
    assert effective.clamp(32768, reason="provider enforces 32768 tokens")
    assert effective.current.max_input == 32768
    assert effective.clamped
    assert effective.reason == "provider enforces 32768 tokens"


def test_the_window_is_never_raised_again() -> None:
    effective = EffectiveWindow(_window(max_input=64000))
    effective.clamp(32768, reason="provider enforces 32768 tokens")
    assert not effective.clamp(64000, reason="provider enforces 64000 tokens")
    assert effective.current.max_input == 32768


def test_a_limit_above_the_current_window_is_ignored() -> None:
    effective = EffectiveWindow(_window(max_input=32768))
    assert not effective.clamp(64000, reason="noise")
    assert effective.current.max_input == 32768


def test_the_discovered_window_is_remembered() -> None:
    effective = EffectiveWindow(_window(max_input=64000))
    effective.clamp(32768, reason="provider enforces 32768 tokens")
    assert effective.discovered is not None
    assert effective.discovered.max_input == 64000
    assert "64000" in effective.report()
    assert "32768" in effective.report()


def test_the_clamped_window_is_marked_as_a_fallback() -> None:
    effective = EffectiveWindow(_window(max_input=64000))
    effective.clamp(32768, reason="provider enforces 32768 tokens")
    assert effective.current.source == ContextSource.FALLBACK


def test_the_overflow_exception_carries_the_limit() -> None:
    exc = LLMContextOverflowError("too big", stated_limit=32768)
    assert exc.stated_limit == 32768


def test_the_overflow_exception_may_carry_no_limit() -> None:
    exc = LLMContextOverflowError("too big")
    assert exc.stated_limit is None


def _window(max_input: int = 65536, max_output: int = 8192) -> ContextWindow:
    return ContextWindow(max_input=max_input, max_output=max_output, source=ContextSource.OLLAMA)

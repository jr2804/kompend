"""Tests for the shared request-fit planner.

Every stage that sends a request to a model sizes it against the same
window. These tests pin the planner's arithmetic: the answer reserve and the
safety margin are always paid, the reserved payloads are named and summed,
and a request that cannot fit fails loudly instead of being cropped.
"""

from __future__ import annotations

import pytest
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart

from kompend.agents.context import ContextContract, ContextShape, estimate_history_tokens, session_history_chars
from kompend.compilation.two_phase import context_safety_tokens as reexported_safety_tokens
from kompend.core.config.models.llm import LLMConfig
from kompend.core.text.density import CONSERVATIVE_CHARS_PER_TOKEN
from kompend.core.utils.exceptions import LLMOutputError
from kompend.llm.context_window import ContextSource, ContextWindow
from kompend.llm.request_budget import (
    CONTEXT_SAFETY_FRACTION,
    CONTEXT_SAFETY_TOKENS,
    DEFAULT_CHARS_PER_TOKEN,
    RequestBudget,
    calibrated_density_for,
    chars_to_tokens,
    context_safety_tokens,
    tokens_to_chars,
)
from kompend.llm.usage import UsageTracker


class TestSessionHistoryChars:
    """A session's payload stays under the trigger that would fold it."""

    def test_half_the_trigger_at_64k(self) -> None:
        # usable 50 688 tokens, trigger 45 619, half of it 22 809 tokens
        chars = session_history_chars(_session_contract(_window(64_000)), chars_per_token=2.5, trigger_fraction=0.9)
        assert chars == 57_024
        assert chars < RequestBudget(window=_window(64_000)).content_chars(2.5)

    def test_it_scales_with_the_window(self) -> None:
        contract = _session_contract(_window(1_000_000))
        assert session_history_chars(contract, chars_per_token=2.5, trigger_fraction=0.9) == 1_025_784

    def test_the_shared_estimator_prices_history_in_the_same_density(self) -> None:

        history = [
            ModelRequest(parts=[UserPromptPart(content="x" * 400)]),
            ModelResponse(parts=[TextPart(content="y" * 40)]),
        ]
        assert estimate_history_tokens(history, chars_per_token=2.5) == chars_to_tokens(400, chars_per_token=2.5) + chars_to_tokens(40, chars_per_token=2.5)


def _session_contract(window: ContextWindow) -> ContextContract:
    return ContextContract(stage="test:session", shape=ContextShape.SESSION, window=window)


# -- the shared safety margin ------------------------------------------------


def test_safety_margin_is_a_fraction_of_the_window() -> None:
    assert context_safety_tokens(65536) == round(CONTEXT_SAFETY_FRACTION * 65536)


def test_safety_margin_has_a_floor_for_narrow_windows() -> None:
    assert context_safety_tokens(2048) == CONTEXT_SAFETY_TOKENS


def test_safety_margin_is_shared_by_every_stage() -> None:
    """The margin is defined once — the compilation layer re-exports it.

    A second definition is how the stages drifted apart on how much of the
    window was really available.
    """
    assert reexported_safety_tokens is context_safety_tokens


# -- chars/token conversion --------------------------------------------------


def test_an_optimistic_ratio_cannot_size_a_request() -> None:
    """A configured density above the floor is a guess, and a costly one.

    Planning at the corpus median is how a payload sized for a 64 k window
    arrived as ~78 k tokens and overflowed; the guard uses the floor, so a
    larger configured value can only be ignored, never trusted.
    """
    assert tokens_to_chars(100, chars_per_token=4.0) == int(100 * CONSERVATIVE_CHARS_PER_TOKEN)
    assert chars_to_tokens(400, chars_per_token=4.0) == int(400 / CONSERVATIVE_CHARS_PER_TOKEN)


def test_a_pessimistic_ratio_is_honoured() -> None:
    """Making the estimate denser than the floor is always allowed."""
    assert tokens_to_chars(100, chars_per_token=2.0) == 200
    assert chars_to_tokens(400, chars_per_token=2.0) == 200


def test_conversion_defaults_to_the_shared_ratio() -> None:
    assert tokens_to_chars(100) == int(100 * DEFAULT_CHARS_PER_TOKEN)
    assert chars_to_tokens(int(100 * DEFAULT_CHARS_PER_TOKEN)) == 100


def test_conversion_never_returns_zero_tokens() -> None:
    """A non-empty string is at least one token; zero would hide content."""
    assert chars_to_tokens(1, chars_per_token=4.0) == 1


# -- the budget ---------------------------------------------------------------


def test_budget_pays_the_answer_reserve_and_the_safety_margin() -> None:
    window = _window()
    budget = RequestBudget(window=window, reserved={"system": 1200})

    assert budget.answer_reserve == window.answer_reserve
    assert budget.safety == context_safety_tokens(window.max_input)
    assert budget.reserved_total == 1200
    assert budget.available_tokens == window.max_input - window.answer_reserve - budget.safety - 1200
    assert budget.content_tokens == budget.available_tokens


def test_reserved_payloads_are_summed_and_named() -> None:
    budget = RequestBudget(window=_window(), reserved={"system": 100, "known_titles": 4000})
    assert budget.reserved_total == 4100
    assert "known_titles=4000" in budget.report()


def test_next_turn_reserve_reduces_content_and_history_target() -> None:
    window = _window(max_input=64_000)
    base = RequestBudget(window=window)
    reserved = RequestBudget(window=window, next_turn_reserve=5_000)

    assert reserved.content_tokens == base.available_tokens - 5_000
    assert reserved.history_target == base.available_tokens - 5_000
    assert "next_turn=5000" in reserved.report()


def test_zero_next_turn_reserve_keeps_the_budget_unchanged() -> None:
    budget = RequestBudget(window=_window(max_input=64_000))

    assert budget.content_tokens == budget.available_tokens
    assert budget.history_target == budget.available_tokens
    assert "next_turn=" not in budget.report()


def test_utilization_scales_the_content_budget() -> None:
    budget = RequestBudget(window=_window(), reserved={"system": 0}, utilization=0.5)
    assert budget.content_tokens == int(budget.available_tokens * 0.5)


def test_content_budget_is_never_negative() -> None:
    """An impossible budget yields 1 token, not a negative size.

    The failure is reported by :meth:`require`, not by a negative budget that
    would silently skip content.
    """
    budget = RequestBudget(window=_window(max_input=2048), reserved={"system": 100_000})
    assert budget.available_tokens < 0
    assert budget.content_tokens == 1


def test_fits_reports_whether_content_fits() -> None:
    budget = RequestBudget(window=_window(), reserved={"system": 1000})
    assert budget.fits(budget.content_tokens)
    assert not budget.fits(budget.content_tokens + 1)


def test_require_raises_and_names_the_components() -> None:
    budget = RequestBudget(window=_window(max_input=8192), reserved={"system": 1200})
    with pytest.raises(LLMOutputError) as excinfo:
        budget.require(budget.content_tokens + 1, stage="Extraction batch")

    message = str(excinfo.value)
    assert "Extraction batch" in message
    assert "8192-token context window" in message
    assert "system=1200" in message
    # The message must say that content is not cropped — that is the rule.
    assert "never cropped" in message


def test_require_is_silent_when_the_content_fits() -> None:
    budget = RequestBudget(window=_window(), reserved={"system": 1000})
    budget.require(budget.content_tokens, stage="Extraction batch")


def test_content_chars_never_exceeds_the_floor_density() -> None:
    """A stage asking for a roomier ratio gets the floor instead.

    `content_chars` is where a request is actually sized, so this is the one
    place an optimistic density used to leak through: the summarizer sized a
    "64 k window" payload at 3.85 chars/token, the provider received ~78 k
    tokens, and the context compactor could not shrink a single pinned part.
    """
    budget = RequestBudget(window=_window(), reserved={"system": 0})
    assert budget.content_chars(4.0) == int(budget.content_tokens * CONSERVATIVE_CHARS_PER_TOKEN)
    assert budget.content_chars(2.0) == budget.content_tokens * 2


def test_explicit_answer_and_safety_override_the_window_defaults() -> None:
    """A stage with a measured reason to differ may pass its own numbers."""
    window = _window()
    budget = RequestBudget(window=window, reserved={}, answer_tokens=1024, safety_tokens=0)
    assert budget.answer_reserve == 1024
    assert budget.safety == 0
    assert budget.available_tokens == window.max_input - 1024


def test_the_window_content_ceiling_sizes_the_payload() -> None:
    """``compile.llm.content_window_tokens`` sizes content below what the window could hold."""
    budget = RequestBudget(window=_window(max_input=65536, content_window_tokens=16000), reserved={})

    assert budget.available_tokens > 16000
    assert budget.content_tokens == 16000
    assert "window=16000" in budget.report()


def test_the_content_window_never_raises_the_payload() -> None:
    """A window larger than the remaining budget changes nothing."""
    uncapped = RequestBudget(window=_window(max_input=8192), reserved={"system": 1000})
    capped = RequestBudget(window=_window(max_input=8192, content_window_tokens=10**6), reserved={"system": 1000})

    assert capped.content_tokens == uncapped.content_tokens
    assert "window=" not in uncapped.report()


def test_the_content_utilization_defaults_to_a_headroom_ratio() -> None:
    """Content is capped at a fraction of usable, never at the full window.

    Sizing to 100% of usable is how a nominally exact-fit batch arrived at
    63961/64000 tokens with zero room left and was refused at the window
    edge. The default keeps the headroom; the value stays a ratio so the
    same setting shapes every window size.
    """
    llm = LLMConfig()
    assert llm.request_utilization == 0.9
    assert 0.0 < llm.request_utilization <= 1.0
    budget = RequestBudget(window=_window(), reserved={}, utilization=llm.request_utilization)
    assert budget.content_tokens == int(budget.available_tokens * 0.9)


def test_a_request_never_exceeds_the_window_once_density_is_measured() -> None:
    """A stub provider that raises at the window edge never fires.

    The deployed tokenizer is denser than the floor (1.5 chars/token: every
    floor-sized payload arrives two-thirds over its plan). Five measured
    calls teach the run its own density, and the calibrated sizing plus the
    utilization headroom keeps the true prompt inside the window. The
    floor-sized arm shows the failure this replaces: it trips the edge.
    """
    window = _window(max_input=8192)
    tracker = UsageTracker()
    for _ in range(5):
        tracker.record(prompt_tokens=1000, completion_tokens=50, model="stub", elapsed_s=1.0, prompt_chars=1500)

    llm = LLMConfig()
    cpt = calibrated_density_for(llm, tracker, "stub")
    assert cpt == 1.5
    budget = RequestBudget(window=window, reserved={"system": 0}, utilization=llm.request_utilization)
    true_prompt_tokens = int(budget.content_chars(cpt) / 1.5)
    _require_inside_window(true_prompt_tokens, window.max_input)

    old_budget = RequestBudget(window=window, reserved={"system": 0}, utilization=1.0)
    old_chars = old_budget.content_chars(CONSERVATIVE_CHARS_PER_TOKEN)
    with pytest.raises(LLMOutputError):
        _require_inside_window(int(old_chars / 1.5), window.max_input)


def _require_inside_window(prompt_tokens: int, max_input: int) -> None:
    """A stub provider edge: prompt tokens past the window are refused."""
    if prompt_tokens > max_input:
        raise LLMOutputError(f"request ({prompt_tokens} tokens) exceeds the available context size ({max_input} tokens)")


def _window(max_input: int = 65536, max_output: int = 8192, content_window_tokens: int | None = None) -> ContextWindow:
    return ContextWindow(
        max_input=max_input,
        max_output=max_output,
        source=ContextSource.FALLBACK,
        content_window_tokens=content_window_tokens,
    )

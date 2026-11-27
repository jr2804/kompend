"""Tests for the generic reasoning ladder (`kompend.llm.reasoning`)."""

from __future__ import annotations

import pytest

from kompend.core.config import ReasoningEffort
from kompend.llm.reasoning import (
    _ladder_index,
    detect_backend,
    render_wire,
    thinking_budget_fraction,
    wire_for,
)


class OpenAIChatModel:  # noqa: N801 - the name is what detect_backend matches
    """Stand-in for pydantic-ai's delegate (detection reads the class name)."""


class AnthropicModel:  # noqa: N801
    """Stand-in for pydantic-ai's Anthropic delegate."""


class OllamaModel:  # noqa: N801
    """Stand-in for pydantic-ai's Ollama delegate."""


class SomethingElse:
    """A delegate kompend does not know."""


class TestVocabulary:
    def test_the_ladder_has_exactly_five_rungs(self) -> None:
        rungs = [member for member in ReasoningEffort if member is not ReasoningEffort.DEFAULT]
        assert rungs == [
            ReasoningEffort.NONE,
            ReasoningEffort.LOW,
            ReasoningEffort.MEDIUM,
            ReasoningEffort.HIGH,
            ReasoningEffort.MAX,
        ]

    @pytest.mark.parametrize(
        ("spelling", "member"),
        [
            ("off", ReasoningEffort.NONE),
            ("minimal", ReasoningEffort.LOW),
            ("xhigh", ReasoningEffort.MAX),
            ("ultra", ReasoningEffort.MAX),
            ("HIGH", ReasoningEffort.HIGH),
        ],
    )
    def test_legacy_spellings_still_parse(self, spelling: str, member: ReasoningEffort) -> None:
        assert ReasoningEffort(spelling) is member

    def test_rung_numbers(self) -> None:
        assert ReasoningEffort.NONE.level == 0
        assert ReasoningEffort.LOW.level == 1
        assert ReasoningEffort.MAX.level == 4
        assert ReasoningEffort.DEFAULT.level is None

    def test_thinking_budget_fraction_tracks_the_rung(self) -> None:
        assert thinking_budget_fraction(ReasoningEffort.NONE) == 0.0
        assert thinking_budget_fraction(ReasoningEffort.LOW) == 1 / 8
        assert thinking_budget_fraction(ReasoningEffort.MEDIUM) == 1 / 4
        assert thinking_budget_fraction(ReasoningEffort.HIGH) == 1 / 2
        assert thinking_budget_fraction(ReasoningEffort.MAX) == 1.0
        assert thinking_budget_fraction(None) == 0.0


class TestBackendDetection:
    def test_known_delegates(self) -> None:
        assert detect_backend(OpenAIChatModel()) == "openai-chat"
        assert detect_backend(AnthropicModel()) == "anthropic"
        assert detect_backend(OllamaModel()) == "ollama"

    def test_unknown_delegate_is_generic(self) -> None:
        assert detect_backend(SomethingElse()) == "generic"


class TestLadderInterpolation:
    @pytest.mark.parametrize(
        ("length", "expected"),
        [
            (1, (0, 0, 0, 0)),
            (2, (0, 0, 1, 1)),
            (3, (0, 1, 1, 2)),
            (4, (0, 1, 2, 3)),
        ],
    )
    def test_rungs_never_overshoot_the_ladder(self, length: int, expected: tuple[int, ...]) -> None:

        assert tuple(_ladder_index(rung, length) or 0 for rung in range(1, 5)) == expected

    def test_openai_effort_is_the_rung_name(self) -> None:
        wire = wire_for(ReasoningEffort.MAX, backend="openai-chat")
        assert wire is not None
        assert (wire.effort, wire.thinking, wire.enable_thinking) == ("xhigh", "xhigh", True)

    def test_off_is_a_gate_on_every_backend(self) -> None:
        for backend in ("openai-chat", "openai-responses", "anthropic", "ollama", "generic"):
            wire = wire_for(ReasoningEffort.NONE, backend=backend)  # type: ignore[arg-type]
            assert wire is not None, backend
            assert wire.thinking is False, backend

    def test_default_injects_nothing(self) -> None:
        assert wire_for(ReasoningEffort.DEFAULT, backend="openai-chat") is None
        assert wire_for(None, backend="openai-chat") is None


class TestExplicitOverride:
    def test_explicit_wins_and_is_forwarded_verbatim(self) -> None:
        wire = wire_for(ReasoningEffort.LOW, backend="openai-chat", explicit="minimal")
        assert wire is not None
        assert wire.effort == "minimal"
        assert wire.enable_thinking is True

    def test_explicit_set_without_a_generic_rung_still_applies(self) -> None:
        wire = wire_for(None, backend="openai-chat", explicit="low")
        assert wire is not None
        assert wire.effort == "low"

    def test_explicit_off_disables_thinking(self) -> None:
        wire = wire_for(None, backend="openai-chat", explicit="off")
        assert wire is not None
        assert wire.enable_thinking is False


class TestRender:
    def test_openai_carries_the_chat_template_gate(self) -> None:
        wire = wire_for(ReasoningEffort.LOW, backend="openai-chat")
        settings = render_wire(wire, backend="openai-chat")
        assert settings["openai_reasoning_effort"] == "low"
        assert settings["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}}

    def test_ollama_carries_the_native_think_field(self) -> None:
        wire = wire_for(ReasoningEffort.NONE, backend="ollama")
        settings = render_wire(wire, backend="ollama")
        assert settings["extra_body"] == {"think": False}

    def test_nothing_for_an_unset_level(self) -> None:
        assert render_wire(None, backend="openai-chat") == {}

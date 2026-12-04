"""Generic reasoning levels translated onto each backend's own ladder.

kompend exposes exactly five reasoning rungs — ``none``/``off``, ``low``,
``medium``, ``high``, ``max`` — plus ``default`` (unset). A backend rarely
offers all five, so it declares the ordered list of *on* settings it can
distinguish, and the rung is linearly interpolated onto that list. ``off`` is
not part of the ladder: it is the on/off gate, and every backend must be able
to express it.

The mapping degrades downward only: a rung above the backend's ladder takes
the nearest lower setting, so asking for ``low`` never spends more thinking
than ``low``. A server that honours only the gate (rusting-strata ignores
``reasoning_effort`` entirely) is still fully served by rung 0 plus the
thinking budget a caller may derive from the rung — an honest "off, or this
much" rather than a fiction of five levels.

pydantic-ai's unified ``thinking`` setting is still emitted for backends it
covers; the backend-specific extras (``openai_reasoning_effort``,
``chat_template_kwargs``, ``think``) carry the part the unified key cannot
express on servers whose profile claims no thinking support.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final

from kompend.core.config import ReasoningEffort

__all__ = [
    "ReasoningBackend",
    "ReasoningWire",
    "describe_wire",
    "detect_backend",
    "render_wire",
    "thinking_budget_fraction",
    "wire_for",
]


class ReasoningBackend(StrEnum):
    """The wire family a model speaks.

    ``GENERIC`` is the fallback for a delegate kompend does not recognise
    (tests, future providers): it gets the unified ``thinking`` setting and no
    backend-specific extras beyond the historical effort field.
    """

    OPENAI_CHAT = "openai-chat"
    OPENAI_RESPONSES = "openai-responses"
    ANTHROPIC = "anthropic"
    OLLAMA = "ollama"
    GENERIC = "generic"


#: Ordered *on* ladders per backend, weakest first. An empty tuple means the
#: backend has no continuous control and the gate is the whole knob.
_LADDERS: Final[dict[ReasoningBackend, tuple[str, ...]]] = {
    ReasoningBackend.OPENAI_CHAT: ("low", "medium", "high", "xhigh"),
    ReasoningBackend.OPENAI_RESPONSES: ("low", "medium", "high", "xhigh"),
    ReasoningBackend.ANTHROPIC: ("low", "medium", "high", "xhigh"),
    ReasoningBackend.OLLAMA: ("low", "medium", "high", "high"),
    # Unknown delegates keep the historical pass-through: the five rungs map
    # to pydantic-ai's four named levels, top rung to ``xhigh``.
    ReasoningBackend.GENERIC: ("low", "medium", "high", "xhigh"),
}

#: Fraction of :attr:`ContextWindow.answer_reserve` a rung may spend thinking.
#: ``knox-v6ff.10`` multiplies the reserve by this to get its abort deadline.
_THINKING_FRACTIONS: Final[dict[ReasoningEffort, float]] = {
    ReasoningEffort.NONE: 0.0,
    ReasoningEffort.LOW: 1 / 8,
    ReasoningEffort.MEDIUM: 1 / 4,
    ReasoningEffort.HIGH: 1 / 2,
    ReasoningEffort.MAX: 1.0,
}

#: Spellings an ``explicit_reasoning_effort`` may use to mean "no thinking".
_OFF_VALUES: Final[frozenset[str]] = frozenset({"none", "off", "false", "disabled"})


@dataclass(frozen=True, slots=True)
class ReasoningWire:
    """One resolved setting, ready to be laid over ``ModelSettings``."""

    #: Value for the unified pydantic-ai ``thinking`` setting.
    thinking: Any | None = None
    #: Value for ``openai_reasoning_effort`` (bypasses the profile gate).
    effort: str | None = None
    #: Value for ``extra_body.chat_template_kwargs.enable_thinking``.
    enable_thinking: bool | None = None
    #: Value for Ollama's native ``think`` field.
    think: str | bool | None = None


def thinking_budget_fraction(effort: ReasoningEffort | None) -> float:
    """Share of the answer reserve a rung may spend thinking (0.0 for unset)."""
    if effort is None:
        return 0.0
    return _THINKING_FRACTIONS.get(effort, 0.0)


def detect_backend(model: object) -> ReasoningBackend:
    """The wire family of *model*, from its class name; ``GENERIC`` when unknown.

    Matching on the class name avoids importing the provider modules (and
    their SDKs) at wrapper construction time.
    """
    name = type(model).__name__
    if name == "OpenAIResponsesModel":
        return ReasoningBackend.OPENAI_RESPONSES
    if name == "AnthropicModel":
        return ReasoningBackend.ANTHROPIC
    if name == "OllamaModel":
        return ReasoningBackend.OLLAMA
    if name == "OpenAIChatModel":
        return ReasoningBackend.OPENAI_CHAT
    return ReasoningBackend.GENERIC


def wire_for(
    effort: ReasoningEffort | str | None,
    *,
    backend: ReasoningBackend | str = ReasoningBackend.GENERIC,
    explicit: str | None = None,
) -> ReasoningWire | None:
    """Resolve *effort* for *backend*; ``None`` when nothing should be sent.

    Args:
        effort: The configured generic level. ``None``/``default`` injects
            nothing.
        backend: The wire family the model speaks.
        explicit: A per-model raw value that bypasses the ladder. Forwarded
            verbatim; the on/off gate is still derived from it.

    Returns:
        A :class:`ReasoningWire`, or ``None`` when the provider default stands.
    """
    backend = ReasoningBackend(backend)

    if explicit is not None:
        return _explicit_wire(explicit, backend)

    if effort is None:
        return None
    level = ReasoningEffort(effort) if not isinstance(effort, ReasoningEffort) else effort
    if level is ReasoningEffort.DEFAULT:
        return None

    rung = level.level
    if rung is None:  # pragma: no cover - level and DEFAULT are exhaustive
        return None
    return _off_wire(backend) if rung == 0 else _on_wire(rung, backend)


def _explicit_wire(raw_text: str, backend: ReasoningBackend) -> ReasoningWire | None:
    """A per-model raw value, forwarded verbatim with the gate derived."""
    raw = raw_text.strip()
    if not raw:
        return None
    thinking_on = raw.lower() not in _OFF_VALUES
    if backend is ReasoningBackend.ANTHROPIC:
        return ReasoningWire(thinking=raw if thinking_on else False)
    if backend is ReasoningBackend.OLLAMA:
        return ReasoningWire(think=raw) if thinking_on else ReasoningWire(thinking=False, think=False)
    if backend in {ReasoningBackend.OPENAI_CHAT, ReasoningBackend.OPENAI_RESPONSES}:
        return ReasoningWire(effort=raw, enable_thinking=thinking_on)
    return ReasoningWire(thinking=raw if thinking_on else False)


def _off_wire(backend: ReasoningBackend) -> ReasoningWire:
    """Rung 0: the gate, expressed the way *backend* understands it."""
    if backend is ReasoningBackend.ANTHROPIC:
        return ReasoningWire(thinking=False)
    if backend is ReasoningBackend.OLLAMA:
        return ReasoningWire(thinking=False, think=False)
    if backend in {ReasoningBackend.OPENAI_CHAT, ReasoningBackend.OPENAI_RESPONSES}:
        return ReasoningWire(thinking=False, effort="none", enable_thinking=False)
    # Unknown wire: keep the effort the historical wrapper sent (it bypassed
    # pydantic-ai's profile gate) and send no chat-template extras that a
    # non-OpenAI server would not understand.
    return ReasoningWire(thinking=False, effort="none")


def _on_wire(rung: int, backend: ReasoningBackend) -> ReasoningWire:
    """Rungs 1–4: interpolate onto the backend's *on* ladder."""
    ladder = _LADDERS.get(backend, ())
    index = _ladder_index(rung, len(ladder))
    if index is None:
        # No continuous control: the gate is the whole knob.
        return ReasoningWire(thinking=True)
    setting = ladder[index]
    if backend in {ReasoningBackend.OPENAI_CHAT, ReasoningBackend.OPENAI_RESPONSES}:
        return ReasoningWire(thinking=setting, effort=setting, enable_thinking=True)
    if backend is ReasoningBackend.OLLAMA:
        return ReasoningWire(thinking=setting, think=setting)
    return ReasoningWire(thinking=setting)


def describe_wire(wire: ReasoningWire | None, *, backend: ReasoningBackend | str) -> str:
    """One line naming what the resolved setting will actually send."""
    if wire is None:
        return "provider default (no setting sent)"
    if wire.thinking is False:
        gate = " + chat-template gate" if wire.enable_thinking is False else ""
        return f"off{gate}"
    level = wire.effort or (wire.thinking if isinstance(wire.thinking, str) else "on")
    return f"{level} via {backend}"


def _ladder_index(rung: int, length: int) -> int | None:
    """Interpolate a rung (1..4) onto an *on* ladder of *length* entries.

    Integer half-up, never above the last entry: ``(rung - 1) * (n - 1) / 3``
    rounded to the nearest index. Python's ``round`` is banker's rounding and
    would send rung 2 to index 0 on a two-entry ladder.
    """
    if length <= 0:
        return None
    return ((rung - 1) * (length - 1) + 1) // 3


def render_wire(wire: ReasoningWire | None, *, backend: ReasoningBackend | str) -> dict[str, Any]:
    """The ``ModelSettings`` fragment for *wire* on *backend*."""
    if wire is None:
        return {}
    backend = ReasoningBackend(backend)
    settings: dict[str, Any] = {}
    if wire.thinking is not None:
        settings["thinking"] = wire.thinking
    if backend is not ReasoningBackend.ANTHROPIC and backend is not ReasoningBackend.OLLAMA:
        if wire.effort is not None:
            settings["openai_reasoning_effort"] = wire.effort
        if wire.enable_thinking is not None:
            settings["extra_body"] = {"chat_template_kwargs": {"enable_thinking": wire.enable_thinking}}
    elif backend is ReasoningBackend.OLLAMA and wire.think is not None:
        settings["extra_body"] = {"think": wire.think}
    return settings

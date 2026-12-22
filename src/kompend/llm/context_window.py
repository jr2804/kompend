"""Context-window planning values derived from native pydantic-ai model profiles.

Token limits come from ``model.context_window`` / ``model.profile`` (which
pydantic-ai fills from provider profiles and the bundled genai-prices data),
overridable by ``[providers.<name>].context_window`` or
``[providers.<name>.models."<model>"].context_window``. When a model is unknown to
the profile, ``[compile.llm].fallback_max_input`` / ``fallback_max_output``
supply the planning window. These values size request windows for splitting;
they never crop content or shorten a model's answer.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from pydantic_ai.models import Model

from kompend.core.config import LLMConfig
from kompend.llm.model_id import model_slug, provider_id_of
from kompend.llm.models import build_model
from kompend.llm.providers import provider_configs
from kompend.logging import get_logger

_ANSWER_RESERVE_FRACTION: Final[float] = 0.25
_ANSWER_RESERVE_MAX: Final[int] = 8192
_ANSWER_RESERVE_MIN: Final[int] = 512

logger = get_logger(__name__)


class ContextSource(StrEnum):
    """Where a planning window's input limit came from (diagnostic label)."""

    USER_PROVIDER = "user_provider"
    SERVER = "server"
    OLLAMA = "ollama"
    MODELS_DEV = "models_dev"
    MODEL_PROFILE = "model_profile"
    FALLBACK = "fallback"


@dataclass(frozen=True)
class ContextWindow:
    """Input/output token budgets derived from a model's context window."""

    max_input: int
    max_output: int
    source: ContextSource = ContextSource.MODEL_PROFILE
    content_window_tokens: int | None = None

    @property
    def answer_reserve(self) -> int:
        """Tokens a planner leaves free for the answer."""
        return answer_reserve_tokens(self.max_input)

    def input_budget(self, reserved_tokens: int = 0) -> int:
        """Tokens available for prompt content after answer reserve and overhead."""
        return max(1, self.max_input - self.answer_reserve - reserved_tokens)


def answer_reserve_tokens(context_window: int) -> int:
    """Planning answer reserve: a quarter of the window, clamped to 512..8192."""
    return max(_ANSWER_RESERVE_MIN, min(_ANSWER_RESERVE_MAX, int(context_window * _ANSWER_RESERVE_FRACTION)))


def discover_context_window(
    model: str | Model,
    *,
    fallback_max_input: int | None = None,
    fallback_max_output: int | None = None,
    context_window_cap: int | str | None = None,
    llm_config: LLMConfig | None = None,
) -> ContextWindow:
    """Resolve planning budgets for a model string or built ``Model``.

    Order: explicit ``context_window`` config override (per-model or provider) ->
    ``model.context_window`` (native profile) -> ``fallback_max_input`` /
    ``llm_config.fallback_max_input`` -> ``LookupError``. The optional
    ``context_window_cap`` / ``llm_config.context_window`` cap bounds the result.
    """
    built: Model | None = None
    build_error: ValueError | None = None
    if isinstance(model, str):
        try:
            built = build_model(model)
        except ValueError as exc:
            build_error = exc
        provider_id = provider_id_of(model) or ""
        model_name = model_slug(model)
    else:
        built = model
        provider_id = built.model_id.partition(":")[0]
        model_name = built.model_name
    p_cfg = provider_configs().get(provider_id)
    override: int | None = None
    if p_cfg is not None:
        m_cfg = p_cfg.models.get(model_name)
        override = (m_cfg.context_window if m_cfg else None) or p_cfg.context_window

    cap = _coerce_context_window_cap(context_window_cap if context_window_cap is not None else (llm_config.context_window if llm_config else None))

    max_input: int | None = override
    source = ContextSource.USER_PROVIDER if override is not None else ContextSource.MODEL_PROFILE
    if max_input is None and built is not None and built.context_window and built.context_window > 0:
        max_input = built.context_window

    fallback_in = fallback_max_input if fallback_max_input is not None else (llm_config.fallback_max_input if llm_config else None)
    if max_input is None:
        if fallback_in is None:
            label = built.model_id if built is not None else str(model)
            raise LookupError(
                f"Context window unknown for {label!r}: set [providers.<name>].context_window or [compile.llm].fallback_max_input."
            ) from build_error
        max_input = fallback_in
        source = ContextSource.FALLBACK

    fallback_out = fallback_max_output if fallback_max_output is not None else (llm_config.fallback_max_output if llm_config else None)
    max_output = fallback_out if fallback_out is not None else max_input

    if cap is not None:
        max_input = min(max_input, cap)
        max_output = min(max_output, cap)

    return ContextWindow(
        max_input=max_input,
        max_output=max_output,
        source=source,
        content_window_tokens=llm_config.content_window_tokens if llm_config else None,
    )


def _coerce_context_window_cap(value: int | str | None) -> int | None:
    """Coerce a config ``context_window`` value (string env placeholders = unset)."""
    if value is None or isinstance(value, int):
        return value
    text = str(value).strip()
    if not text or "$" in text:
        return None
    try:
        return int(text)
    except ValueError:
        logger.warning("context_window %r is not a valid integer; ignoring", value)
        return None

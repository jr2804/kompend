"""Single entry point building native pydantic-ai Model instances.

Model strings use pydantic-ai's ``<provider>:<model>`` form (``openai:gpt-5``,
``google:gemini-3.5-flash``, ``ollama:qwen3:latest``, ``system-one:...``) or the
legacy ``<provider>/<model>`` form. Built-in providers resolve through
``pydantic_ai.models.infer_model`` (which selects model class, provider and
profile natively, including family profiles and genai-prices context windows).
Custom ``[providers.<name>]`` blocks with a ``base_url`` resolve per model from
``[providers.<name>.models."<model>"]`` overrides onto native pydantic-ai
provider and model classes, so one provider block can span OpenAI, Anthropic,
Google or SystemOne endpoints under one key.

One function serves chat, vision and decision models: a model string's
``api_type`` (or native prefix) chooses the protocol, never the calling agent.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Callable
from importlib import import_module
from typing import Any, Final, cast

from pydantic_ai.models import Model, infer_model
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.providers import Provider, infer_provider_class
from pydantic_ai.settings import ModelSettings

from kompend.core.config.enums import LlmApiType
from kompend.llm.constants import OLLAMA_CONTEXT_LENGTH_ENV
from kompend.llm.model_id import model_slug, provider_id_of
from kompend.llm.providers import (
    build_endpoint_provider,
    native_provider_for,
    provider_configs,
)
from kompend.logging import get_logger

logger = get_logger(__name__)

__all__ = [
    "build_model",
    "model_supports_vision",
    "resolve_vlm_model",
]

_API_MODEL_PATHS: Final[dict[LlmApiType, tuple[str, str]]] = {
    LlmApiType.OPENAI_CHAT: ("pydantic_ai.models.openai", "OpenAIChatModel"),
    LlmApiType.OPENAI_RESPONSES: ("pydantic_ai.models.openai", "OpenAIResponsesModel"),
    LlmApiType.ANTHROPIC: ("pydantic_ai.models.anthropic", "AnthropicModel"),
    LlmApiType.GOOGLE: ("pydantic_ai.models.google", "GoogleModel"),
    LlmApiType.SYSTEM_ONE: ("pydantic_ai.models.system_one", "SystemOneModel"),
    LlmApiType.TYPESAFE: ("pydantic_ai.models.typesafe", "TypeSafeModel"),
    LlmApiType.OPENAI_DECISIONS: ("pydantic_ai.models.openai_decisions", "OpenAIDecisionsModel"),
    LlmApiType.GOOGLE_DECISIONS: ("pydantic_ai.models.google_decisions", "GoogleDecisionsModel"),
}

_OFF_WORDS: Final[frozenset[str]] = frozenset({"none", "off", "false", "disabled"})
_NUM_CTX_CACHE_MAX: Final[int] = 256


def resolve_vlm_model(default_model: str | None, vlm_model: str | None) -> str | None:
    """Effective VLM model: explicit VLM wins, else default model if vision-capable."""
    if vlm_model:
        return vlm_model
    if default_model and model_supports_vision(default_model):
        return default_model
    return None


@functools.cache
def model_supports_vision(model_string: str) -> bool:
    """Whether the model's profile (or Ollama capability probe) declares image input."""
    try:
        built = build_model(model_string)
    except ValueError:
        return False
    if provider_id_of(model_string) == "ollama":
        return bool(_vision_from_ollama(model_slug(model_string)))
    return bool(built.profile.get("supports_image_input"))


def build_model(model_string: str) -> Model:
    """Build a native pydantic-ai ``Model`` from a model string.

    Raises ``ValueError`` for malformed or unknown model strings (pydantic-ai's
    ``UserError`` is normalized to ``ValueError`` for existing callers).
    """
    if not model_string or " " in model_string:
        raise ValueError(f"Invalid model string {model_string!r}: use '<provider>:<model>' or '<provider>/<model>' with no spaces.")
    if model_string.startswith("gateway/"):
        return _infer(model_string)

    provider_id, model_name, colon_form = _split_ref(model_string)
    p_cfg = provider_configs().get(provider_id)

    if p_cfg is not None and p_cfg.base_url and (not colon_form or not _is_native_prefix(provider_id)):
        return _build_custom_endpoint(provider_id, model_name, p_cfg)

    if provider_id == "ollama":
        return _build_ollama(model_name, p_cfg)

    native_ref = f"{provider_id}:{model_name}" if not colon_form else model_string
    provider = native_provider_for(provider_id, p_cfg)
    if provider is None:
        return _infer(native_ref)
    return _infer(native_ref, provider_factory=lambda _name: provider)


def _build_custom_endpoint(provider_id: str, model_name: str, p_cfg: Any) -> Model:
    """Build a model on a ``[providers.<name>]`` endpoint with per-model overrides."""
    m_cfg = p_cfg.models.get(model_name)
    api_type = (m_cfg.api_type if m_cfg else None) or p_cfg.api_type
    base_url = (m_cfg.base_url if m_cfg else None) or p_cfg.base_url
    api_key = (m_cfg.api_key if m_cfg else None) or p_cfg.api_key
    provider = build_endpoint_provider(api_type, name=provider_id, base_url=base_url, api_key=api_key)

    profile: dict[str, Any] = dict(m_cfg.profile) if m_cfg is not None and m_cfg.profile else {}
    context_window = (m_cfg.context_window if m_cfg else None) or p_cfg.context_window
    if context_window is not None:
        profile.setdefault("context_window", context_window)

    settings = _explicit_settings(m_cfg.explicit_reasoning_effort if m_cfg else None, api_type)
    module_path, class_name = _API_MODEL_PATHS[api_type]
    model_cls = getattr(import_module(module_path), class_name)
    return model_cls(model_name, provider=provider, profile=profile or None, settings=settings)


def _build_ollama(model_name: str, p_cfg: Any) -> Model:
    """Native ``OllamaModel`` with configured/queried ``num_ctx`` and window."""
    ollama_models = import_module("pydantic_ai.models.ollama")
    provider = cast("Any", native_provider_for("ollama", p_cfg))
    ctx = p_cfg.context_window if p_cfg and p_cfg.context_window else _cached_ollama_num_ctx(model_name)
    profile = ModelProfile(context_window=ctx) if ctx else None
    settings = ModelSettings(extra_body={"options": {"num_ctx": ctx}}) if ctx is not None else None
    return ollama_models.OllamaModel(model_name, provider=provider, profile=profile, settings=settings)


@functools.lru_cache(maxsize=_NUM_CTX_CACHE_MAX)
def _cached_ollama_num_ctx(model_name: str) -> int | None:
    """Cached per-model Ollama served context probe (never per request)."""
    return _query_ollama_num_ctx(model_name)


def _infer(native_ref: str, provider_factory: Callable[[str], Provider[Any]] | None = None) -> Model:
    """``infer_model`` with pydantic-ai ``UserError`` normalized to ``ValueError``."""
    user_error_cls = import_module("pydantic_ai.exceptions").UserError
    try:
        if provider_factory is None:
            return infer_model(native_ref)
        return infer_model(native_ref, provider_factory=provider_factory)
    except (user_error_cls, ValueError) as exc:
        raise ValueError(str(exc)) from exc


def _is_native_prefix(provider_id: str) -> bool:
    """Whether pydantic-ai ships a native provider class for ``provider_id``."""
    try:
        infer_provider_class(provider_id)
        return True
    except ValueError:
        return False


def _split_ref(model_string: str) -> tuple[str, str, bool]:
    """Split into ``(provider, model_name, is_colon_form)``."""
    slash = model_string.find("/")
    colon = model_string.find(":")
    if slash > 0 and (colon == -1 or slash < colon):
        return model_string[:slash], model_string[slash + 1 :], False
    if colon > 0:
        return model_string[:colon], model_string[colon + 1 :], True
    raise ValueError(f"Invalid model string {model_string!r}. Use '<provider>:<model>' or '<provider>/<model>' (e.g. 'ollama/qwen3').")


def _explicit_settings(raw: str | None, api_type: LlmApiType) -> dict[str, Any] | None:
    """Map ``explicit_reasoning_effort`` onto native ``ModelSettings`` keys."""
    if raw is None or not raw.strip():
        return None
    text = raw.strip()
    settings: dict[str, Any] = {}
    if text.lower() in _OFF_WORDS:
        settings["thinking"] = False
        return settings
    if api_type == LlmApiType.ANTHROPIC:
        settings["thinking"] = text
    elif api_type in (LlmApiType.OPENAI_CHAT, LlmApiType.OPENAI_RESPONSES):
        settings["openai_reasoning_effort"] = text
    else:
        settings["thinking"] = text
    return settings


def _vision_from_ollama(model_name: str) -> bool:
    """Probe of Ollama's native ``capabilities`` list."""
    ollama = import_module("ollama")
    try:
        caps = ollama.show(model_name).capabilities
        return bool(caps and "vision" in caps)
    except Exception:
        logger.debug("ollama.show() vision probe failed for %s", model_name, exc_info=True)
        return False


def _query_ollama_num_ctx(model_name: str) -> int | None:
    """Query Ollama for the context window it actually serves (``num_ctx``)."""
    ollama = import_module("ollama")
    env_val = os.getenv(OLLAMA_CONTEXT_LENGTH_ENV)
    env_ctx: int | None = None
    if env_val:
        try:
            parsed = int(env_val)
            env_ctx = parsed if parsed > 0 else None
        except ValueError:
            logger.warning("%s=%r is not a valid integer", OLLAMA_CONTEXT_LENGTH_ENV, env_val, exc_info=True)
    loaded_ctx: int | None = None
    param_ctx: int | None = None
    native_ctx: int | None = None
    try:
        for ps_model in ollama.ps().models:
            for ps_id in (ps_model.model, ps_model.name):
                if ps_id is not None and (ps_id == model_name or ps_id.split(":")[0] == model_name.split(":", maxsplit=1)[0]):
                    loaded_ctx = ps_model.context_length
                    break
            else:
                continue
            break
    except Exception:
        logger.debug("ollama.ps() failed for %s", model_name, exc_info=True)
    try:
        resp = ollama.show(model_name)
        params_str = resp.parameters or ""
        for line in params_str.splitlines():
            stripped = line.strip()
            if stripped.startswith("num_ctx") and stripped[len("num_ctx") :].strip().isdigit():
                param_ctx = int(stripped[len("num_ctx") :].strip())
                break
        for key, val in (resp.modelinfo or {}).items():
            if key.endswith(".original_context_length") and isinstance(val, int) and val > 0:
                native_ctx = val
                break
        if native_ctx is None:
            for key, val in (resp.modelinfo or {}).items():
                if key.endswith(".context_length") and isinstance(val, int) and val > 0:
                    native_ctx = val
                    break
    except Exception:
        logger.debug("ollama.show() failed for %s", model_name, exc_info=True)
    candidates = [c for c in (env_ctx, loaded_ctx, param_ctx, native_ctx) if c is not None]
    return min(candidates) if candidates else None

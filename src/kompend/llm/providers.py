"""Provider configuration registry and native pydantic-ai Provider factory.

Reads ``[providers.<name>]`` entries from resolved config via a ``ContextVar``
(set by ``resolve_config``) so callers and tests share one resolution rule
without mutating module-global dicts. Provider construction delegates to
pydantic-ai's native provider classes (``OpenAICompatibleProvider`` for custom
OpenAI-compatible endpoints, ``AnthropicProvider``, ``GoogleProvider``,
``SystemOneProvider``, ...). Credentials and URLs come from config (or native
env defaults when a block omits them); environment variables are never mutated.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from contextvars import ContextVar
from importlib import import_module
from types import MappingProxyType
from typing import Any, Final

from pydantic_ai.providers import Provider, infer_provider_class

from kompend.core.config.enums import LlmApiType
from kompend.core.config.models.llm import ProviderEndpoint
from kompend.llm.constants import OLLAMA_DEFAULT_BASE_URL
from kompend.llm.model_id import provider_id_of
from kompend.logging import get_logger

_ENV_REF_RE: Final[re.Pattern[str]] = re.compile(r"\$\{(\w+)\}")

#: Provider config key naming the model context window (legacy cap migrates here).
_CONTEXT_WINDOW_KEY: Final[str] = "context_window"

_PROVIDER_CONFIGS: ContextVar[Mapping[str, ProviderEndpoint]] = ContextVar(
    "kompend_provider_configs",
    default=MappingProxyType({}),
)

logger = get_logger(__name__)


def set_provider_configs(providers: Mapping[str, ProviderEndpoint | Mapping[str, Any]]) -> dict[str, Any]:
    """Register provider configs for this context and return a normalized raw mapping.

    Accepts both typed ``ProviderEndpoint`` values and raw TOML dicts. Migrates
    the retired ``context_window_cap`` spelling to ``context_window`` on the
    returned copy so schema validation sees only canonical keys.
    """
    raw: dict[str, Any] = {}
    typed: dict[str, ProviderEndpoint] = {}
    for name, entry in providers.items():
        if isinstance(entry, ProviderEndpoint):
            typed[name] = entry
            raw[name] = entry.model_dump(exclude_none=True)
            continue
        data = dict(entry)
        legacy_cap = data.pop("context_window_cap", None)
        if legacy_cap is not None and data.get(_CONTEXT_WINDOW_KEY) is None:
            data[_CONTEXT_WINDOW_KEY] = legacy_cap
        raw[name] = data
        typed[name] = ProviderEndpoint.model_validate(data)
    _PROVIDER_CONFIGS.set(MappingProxyType(typed))
    return raw


def effective_workers(model_string: str, requested: int) -> int:
    """Clip a worker count to the provider's ``max_connections`` budget."""
    provider_id = provider_id_of(model_string) or model_string
    limit = provider_max_connections(provider_id)
    if limit is None or requested <= limit:
        return requested
    logger.warning(
        "Worker count clipped: %d requested, %s.max_connections=%d - using %d",
        requested,
        provider_id,
        limit,
        limit,
    )
    return limit


def effective_concurrency(model_string: str, requested: int) -> int:
    """Clip a global concurrency limit to the provider's max_connections cap."""
    provider_id = provider_id_of(model_string) or model_string
    limit = provider_max_connections(provider_id)
    if limit is None or limit <= 0 or requested <= limit:
        return max(1, requested)
    logger.info(
        "Concurrency clipped: %d requested, %s.max_connections=%d - using %d",
        requested,
        provider_id,
        limit,
        limit,
    )
    return limit


def provider_max_connections(provider_id: str) -> int | None:
    """``max_connections`` configured on ``[providers.<provider_id>]``, if any."""
    cfg = provider_configs().get(provider_id)
    return cfg.max_connections if cfg is not None else None


def provider_configs() -> Mapping[str, ProviderEndpoint]:
    """Provider configs registered for the current context."""
    return _PROVIDER_CONFIGS.get()


def build_endpoint_provider(
    api_type: LlmApiType,
    *,
    name: str,
    base_url: str | None,
    api_key: str | None,
) -> Provider[Any]:
    """Construct a native pydantic-ai ``Provider`` for an endpoint protocol."""
    key = resolve_api_key(api_key)
    base = base_url.rstrip("/") if base_url else None

    if api_type in (LlmApiType.OPENAI_CHAT, LlmApiType.OPENAI_RESPONSES):
        if not base:
            raise ValueError(f"Provider {name!r} with api_type {api_type!r} requires base_url")
        mod = import_module("pydantic_ai.providers.openai_compatible")
        return mod.OpenAICompatibleProvider(name=name, base_url=base, api_key=key)

    if api_type == LlmApiType.ANTHROPIC:
        mod = import_module("pydantic_ai.providers.anthropic")
        kwargs: dict[str, Any] = {}
        if base_url:
            kwargs["base_url"] = base_url  # Anthropic SDK appends /v1/messages
        if key:
            kwargs["api_key"] = key
        return mod.AnthropicProvider(**kwargs)

    if api_type in (LlmApiType.GOOGLE, LlmApiType.GOOGLE_DECISIONS):
        mod = import_module("pydantic_ai.providers.google")
        gkwargs: dict[str, Any] = {}
        if base_url:
            gkwargs["base_url"] = base_url
        if key:
            gkwargs["api_key"] = key
        return mod.GoogleProvider(**gkwargs)

    if api_type == LlmApiType.SYSTEM_ONE:
        if not base:
            raise ValueError(f"Provider {name!r} with api_type {api_type!r} requires base_url")
        mod = import_module("pydantic_ai.providers.system_one")
        return mod.SystemOneProvider(base_url=base, api_key=key)

    if api_type == LlmApiType.TYPESAFE:
        mod = import_module("pydantic_ai.providers.typesafe")
        tkwargs: dict[str, Any] = {}
        if base:
            tkwargs["base_url"] = base
        if key:
            tkwargs["api_key"] = key
        return mod.TypeSafeProvider(**tkwargs)

    if api_type == LlmApiType.OPENAI_DECISIONS:
        mod = import_module("pydantic_ai.providers.openai")
        okwargs: dict[str, Any] = {}
        if base:
            okwargs["base_url"] = base
        if key:
            okwargs["api_key"] = key
        return mod.OpenAIProvider(**okwargs)

    raise ValueError(f"Unsupported api_type {api_type!r} for provider {name!r}")


def native_provider_for(provider_id: str, cfg: ProviderEndpoint | None) -> Provider[Any] | None:
    """Build a native provider with ``[providers.<id>]`` overrides, or ``None`` for defaults.

    ``ollama`` always gets an explicit provider so local default base URL applies
    without requiring ``OLLAMA_BASE_URL``. Other native providers use overrides
    when configured and pydantic-ai's own provider default otherwise.
    """
    if provider_id == "ollama":
        ollama_mod = import_module("pydantic_ai.providers.ollama")
        base = (cfg.base_url if cfg else None) or os.getenv("OLLAMA_BASE_URL") or OLLAMA_DEFAULT_BASE_URL
        key = resolve_api_key(cfg.api_key) if cfg and cfg.api_key else None
        kwargs: dict[str, Any] = {"base_url": base}
        if key:
            kwargs["api_key"] = key
        return ollama_mod.OllamaProvider(**kwargs)

    if cfg is None or (not cfg.base_url and not cfg.api_key):
        return None

    cls = infer_provider_class(provider_id)
    kwargs: dict[str, Any] = {}
    if cfg.base_url:
        kwargs["base_url"] = cfg.base_url
    if cfg.api_key:
        key = resolve_api_key(cfg.api_key)
        if key:
            kwargs["api_key"] = key
    return cls(**kwargs)


def resolve_api_key(raw_key: str | None) -> str | None:
    """Resolve an optional ``api_key`` value (literal or ``${VAR}`` reference)."""
    if not raw_key:
        return None
    return resolve_env_ref(raw_key)


def resolve_env_ref(value: str) -> str:
    """Resolve ``${VAR_NAME}`` references in a credential value to env values."""
    return _ENV_REF_RE.sub(lambda m: os.environ.get(m.group(1), m.group(0)), value)

"""Discover a model's context window from Ollama or models.dev.

This module is the canonical way to determine how many tokens a model can
accept and generate. It is used by the agent layer and the doctor command.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

import httpx

from kompend.core.config import LLMConfig
from kompend.core.utils.exceptions import LLMConfigurationError
from kompend.llm import catalog
from kompend.llm.models import _profile_context_window, _query_ollama_num_ctx, _user_providers, resolve_model_limits
from kompend.logging import get_logger

#: Share of the window a planner leaves free for the model's answer. No stage
#: declares its own output ceiling: the answer is bounded by physics (window
#: minus prompt), so the only planning question is how much of the window a
#: request must leave unused for the answer it is about to ask for.
_ANSWER_RESERVE_FRACTION: Final[float] = 0.25
#: Ceiling for that reserve. A larger window does not mean a longer answer —
#: a wiki page or a record set tops out well below this.
_ANSWER_RESERVE_MAX: Final[int] = 8192
#: Floor for that reserve, so a tiny window still gets a usable answer.
_ANSWER_RESERVE_MIN: Final[int] = 512


#: Seconds a served-window probe may take. Discovery runs once per agent build
#: and must not delay a compile when the endpoint is slow to answer.
_PROBE_TIMEOUT_S: Final[float] = 1.5

#: (base_url, model) -> the window the server declared, or ``None`` when it
#: declared none. Discovery runs for every agent a process builds, so the
#: answer is remembered instead of probed again.
_SERVED_WINDOWS: dict[tuple[str, str], int | None] = {}

logger = get_logger(__name__)


class ContextSource(StrEnum):
    USER_PROVIDER = "user_provider"
    SERVER = "server"
    OLLAMA = "ollama"
    MODELS_DEV = "models_dev"
    MODEL_PROFILE = "model_profile"
    FALLBACK = "fallback"


@dataclass(frozen=True)
class ContextWindow:
    """Discovered context window limits for a model.

    ``max_input`` and ``max_output`` are in **tokens**.
    ``source`` records where the values came from for diagnostics.
    ``content_window_tokens`` (``compile.llm.content_window_tokens``) is how many
    tokens of content one request should carry — smaller than the window when a
    model answers long prompts badly. It sizes a window: stages split their
    payload across more requests, and no content is dropped.
    """

    max_input: int
    max_output: int
    source: ContextSource
    content_window_tokens: int | None = None

    @property
    def answer_reserve(self) -> int:
        """Tokens a request must leave free for the answer."""
        return answer_reserve_tokens(self.max_input)

    def input_budget(self, reserved_tokens: int = 0) -> int:
        """Tokens available for prompt content after the answer reserve.

        *reserved_tokens* is any further fixed overhead the caller knows
        about (a measured system prompt, tool framing, a safety margin).
        """
        return max(1, self.max_input - self.answer_reserve - reserved_tokens)


def answer_reserve_tokens(context_window: int) -> int:
    """Tokens to leave free for the answer when planning a request.

    Derived from the window alone: a quarter of it, bounded to
    ``[_ANSWER_RESERVE_MIN, _ANSWER_RESERVE_MAX]``. It is a *planning*
    assumption, not a limit sent to the provider — kompend sends no
    ``max_tokens``, so a model may use more than this when its prompt ended
    up smaller than planned, and the window is what stops it.
    """
    return max(_ANSWER_RESERVE_MIN, min(_ANSWER_RESERVE_MAX, int(context_window * _ANSWER_RESERVE_FRACTION)))


def discover_context_window(  # noqa: PLR0915
    model: str,
    *,
    fallback_max_input: int | None = None,
    fallback_max_output: int | None = None,
    context_window_cap: int | str | None = None,
    llm_config: LLMConfig | None = None,
) -> ContextWindow:
    """Discover the context window for *model*.

    Strategy (first hit wins; each step fills only the values still missing):
    1. ``[providers.<name>]`` override (from kompend.toml) — explicit user
       config beats any discovered value, the same precedence rule
       ``build_model()`` uses for endpoints. Applies to both user-defined
       and integrated providers (e.g. ``[providers.ollama].context_window``).
       Finest granularity wins: per-model → provider-level.
    2. For ``ollama/`` models, query via ``ollama.show()`` — checks
       ``OLLAMA_CONTEXT_LENGTH`` env var then GGUF ``context_length`` metadata.
    3. Query the ``models.dev`` catalog - covers most cloud providers
       and custom OpenAI-compatible mirrors.
    3b. Query pydantic-ai's model profile (provider profile plus genai-prices),
       which also knows native models the catalogue omits (TypeSafe Jev's 32k
       decision window). Metadata-only: no provider is constructed.
    4. If *fallback_max_input* is provided (from ``[compile.llm]`` config),
       use it as-is with **no clamping** — the value the user configured.
       If neither source resolves AND no fallback is provided, raise
       ``LookupError`` — a missing context window usually means the model
       name is wrong, the provider is unreachable, or config needs fixing.

    The typed *llm_config* can be passed instead of individual
    *fallback_max_input* / *fallback_max_output* / *context_window_cap*
    or to supply defaults that explicit parameters override.

    Values from steps 1–2 are used **as-is** — never clamped or capped
    (except by *context_window_cap* if set).  Silently clamping a
    discovered value to a hardcoded range masks misconfiguration (a wrong
    model name or an unreachable provider then looks like a small model)
    instead of surfacing it.
    If *context_window_cap* is set (non-``None``), it caps both
    ``max_input`` and ``max_output`` to that value.  Use this when you
    want to restrict a model's native context window.
    """
    max_input: int | None = None
    max_output: int | None = None
    source: ContextSource | None = None

    if " " in model:
        msg = (
            f"Invalid model name {model!r}: contains spaces. "
            "Did you include a CLI command (e.g. 'ollama run ...') in the model string?\n"
            "Use 'provider/<model-name>' format (e.g. 'ollama/qwen3')"
        )
        raise ValueError(msg)

    # 1. Explicit [providers.<name>] override (from kompend.toml) — finest
    # granularity wins: per-model context_window → provider-level
    # context_window.  Checked before the probes so user config always beats
    # auto-discovery, mirroring build_model()'s "explicit user config beats
    # implicit catalog".  (``context_window_cap`` is migrated to
    # ``context_window`` when providers are registered — see
    # kompend.llm.user_providers.)
    provider_id, model_name = _split_model(model)
    cfg = _user_providers.get(provider_id)
    if cfg:
        model_cfg = cfg.get("models", {}).get(model_name, {})
        per_model = model_cfg.get("context_window") if isinstance(model_cfg, dict) else None  # nocheck: provider config schema key
        override = per_model if per_model is not None else cfg.get("context_window")  # nocheck: provider config schema key
        if override is not None:
            max_input = int(override)
            max_output = int(override)
            source = ContextSource.USER_PROVIDER

    # 1b. Ask the server how much context it is actually serving. An endpoint
    # declared in the config can still be a server started with a smaller
    # slot: llama.cpp rejects anything above it with 400 "prompt of 36656
    # tokens fills the context" (run 191e31e6: config said 64 000, the server
    # served 4 096, the summarizer sized 36 656-token prompts). The server
    # enforces the window, so a served window larger than the configured one
    # is irrelevant (the config is the target) - but a served window smaller
    # than the configured one makes the configuration impossible, and the run
    # stops with the numbers and the fix instead of silently sizing down.
    if cfg and cfg.get("base_url") and cfg.get("api_type", "openai-chat") != "anthropic":
        served_ctx = _query_served_num_ctx(
            str(cfg["base_url"]),
            model_name,
            cfg.get("api_key") if isinstance(cfg.get("api_key"), str) else None,
        )
        if served_ctx is not None and max_input is not None and served_ctx < max_input:
            # A configuration that promises more than the server serves is a
            # misconfiguration, not something to paper over by silently
            # sizing every request down: the operator set the window on
            # purpose (a local model capped for performance), and the run
            # must say which number is impossible instead of hiding it.
            msg = (
                f"The server at {cfg['base_url']} serves {model_name} with a {served_ctx}-token context window, "
                f"but [providers.{provider_id}].context_window is {max_input}. Requests above the served "
                "window are rejected, so this configuration cannot work. Decrease "
                f"[providers.{provider_id}].context_window to {served_ctx} or less, or restart the server "
                "with a larger slot (-c/--context-length)."
            )
            raise LLMConfigurationError(msg)
        if served_ctx is not None and max_input is None:
            max_input = served_ctx
            max_output = served_ctx
            source = ContextSource.SERVER

    # 2. Integrated provider auto-discovery: live Ollama probe, then catalog.
    if max_input is None and model.startswith("ollama/"):
        ollama_ctx = _query_ollama_num_ctx(model.removeprefix("ollama/"))
        if ollama_ctx is not None:
            max_input = ollama_ctx
            max_output = ollama_ctx
            source = ContextSource.OLLAMA

    catalog_missed = False
    if max_input is None or max_output is None:
        try:
            md_input, md_output = resolve_model_limits(model)
            if max_input is None:
                max_input = md_input
            if max_output is None:
                max_output = md_output
            source = ContextSource.MODELS_DEV
        except (KeyError, LookupError):
            catalog_missed = True

    # 3b. pydantic-ai's model profile carries provider defaults and genai-prices
    # limits for models the catalogue misses (e.g. TypeSafe's Jev decision model
    # has a 32k state-plus-question window). Metadata-only: no provider is built.
    if max_input is None or max_output is None:
        profile_window = _profile_context_window(model)
        if profile_window is not None:
            if max_input is None:
                max_input = profile_window
            if max_output is None:
                max_output = profile_window
            source = ContextSource.MODEL_PROFILE

    # Extract values from typed LLMConfig if provided.
    if llm_config is not None:
        if fallback_max_input is None:
            fallback_max_input = llm_config.fallback_max_input
        if fallback_max_output is None:
            fallback_max_output = llm_config.fallback_max_output
        if context_window_cap is None:
            context_window_cap = llm_config.context_window

    # Apply explicit fallback from config if provided.
    if max_input is None and fallback_max_input is not None:
        max_input = fallback_max_input
        source = ContextSource.FALLBACK
    if max_output is None and fallback_max_output is not None:
        max_output = fallback_max_output
        source = ContextSource.FALLBACK

    # A catalogue provider that still has no matching model entry should not
    # degrade silently to the small fallback window: name the model and the
    # two fixes (refresh the catalogue or pin the window).
    if catalog_missed and source is ContextSource.FALLBACK and catalog.provider(provider_id) is not None:
        logger.warning(
            "No models.dev limits for '%s' on provider '%s'; using fallback context window %d in / %d out. "
            "Refresh the catalogue with 'kompend doctor' or set [providers.%s.models.%r].context_window.",
            model_name,
            provider_id,
            max_input,
            max_output,
            provider_id,
            model_name,
        )

    # Nothing resolved, no fallback configured - this indicates a real problem.
    if max_input is None or max_output is None or source is None:
        msg = (
            f"Context window not found for {model!r}: "
            "Ollama API and models.dev catalog both returned no results, "
            "and no fallback_max_input was configured. "
            "Check that the model name is correct, the provider is reachable, "
            "and/or set fallback_max_input in [compile.llm] in your config."
        )
        raise LookupError(msg)

    cap = _coerce_context_window_cap(context_window_cap)
    if cap is not None:
        max_input = min(max_input, cap)
        max_output = min(max_output, cap)

    return ContextWindow(
        max_input=max_input,
        max_output=max_output,
        source=source,
        content_window_tokens=llm_config.content_window_tokens if llm_config is not None else None,
    )


def _coerce_context_window_cap(value: int | str | None) -> int | None:
    """Coerce a raw config ``context_window`` value to ``int | None``.

    Config values reach this point as strings when loaded from TOML with
    env-var interpolation (e.g. ``context_window = "${CTX_WINDOW}"``),
    since the surrounding quotes force a string type. Unset env vars
    leave a literal ``${...}`` placeholder, which is treated as "unset"
    (returns ``None``) rather than crashing.
    """
    if value is None:
        return None
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if not text or "$" in text:
        # Empty string or an unexpanded ``${VAR}`` placeholder — treat as unset.
        logger.warning("context_window %r is not a valid integer; ignoring", value)
        return None
    try:
        return int(text)
    except ValueError:
        logger.warning("context_window %r is not a valid integer; ignoring", value)
        return None


def _query_served_num_ctx(base_url: str, model_name: str, api_key: str | None) -> int | None:
    """The context window an OpenAI-compatible server says it is serving.

    llama.cpp (and servers built on it) answer ``GET /v1/models`` with the slot
    they actually loaded: ``{"id": "...", "meta": {"n_ctx": 4096,
    "n_ctx_train": 262144}}``. ``n_ctx`` is the number that decides whether a
    prompt fits; ``n_ctx_train`` is only what the weights could handle in
    principle. A server that publishes no ``meta``, or cannot be reached,
    returns ``None`` and discovery keeps the configured value.

    Never raises: a probe failure is not a configuration error.
    """
    key = (base_url.rstrip("/"), model_name)
    if key in _SERVED_WINDOWS:
        return _SERVED_WINDOWS[key]
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    served: int | None = None
    try:
        response = httpx.get(f"{key[0]}/models", headers=headers, timeout=_PROBE_TIMEOUT_S)
        response.raise_for_status()
        payload = response.json()
        entries = payload.get("data") if isinstance(payload, dict) else None
        for entry in entries if isinstance(entries, list) else []:
            if not isinstance(entry, dict):
                continue
            declared_id = str(entry.get("id", ""))
            if declared_id and declared_id != model_name:
                continue
            meta = entry.get("meta")
            raw = meta.get("n_ctx") if isinstance(meta, dict) else None
            served = int(raw) if raw is not None else None
            break
    except Exception as exc:  # any transport/parse failure degrades to "no served window"
        logger.debug("Could not ask %s for its served context window: %s", base_url, exc)
        served = None
    _SERVED_WINDOWS[key] = served if served and served > 0 else None
    return _SERVED_WINDOWS[key]


def _split_model(model_string: str) -> tuple[str, str]:
    """Split ``provider/model`` into *(provider, model_name)*."""
    slash = model_string.find("/")
    colon = model_string.find(":")
    candidates = [p for p in (slash, colon) if p > 0]
    if not candidates:
        return ("", model_string)
    pos = min(candidates)
    return model_string[:pos], model_string[pos + 1 :]

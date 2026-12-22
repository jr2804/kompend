"""LLM utilities for kompend.

Provides context window discovery, format utilities (JSON/TOML), model
construction, and usage tracking. Business modules build models via
:func:`kompend.llm.models.build_model` — never construct pydantic-ai models
directly.

Heavy submodules (``models``, ``postprocess``, ``context_window``, …) are
imported lazily via ``lazy_loader``, so importing anything under ``kompend.llm.*``
— e.g. the lightweight :mod:`kompend.llm.user_providers` used by config
resolution — does not pull in pydantic-ai and the provider SDKs on every
``kompend`` invocation (notably ``--help``). Pattern per scientific-python
SPEC-0001; ``EAGER_IMPORT=1`` disables it for debugging.
"""

from __future__ import annotations

import lazy_loader as lazy

__getattr__, __dir__, __all__ = lazy.attach(
    __name__,
    submod_attrs={
        "context_window": ["ContextSource", "ContextWindow", "discover_context_window", "answer_reserve_tokens"],
        "postprocess": [
            "is_blank_structured",
            "prompt_text_chars",
            "repair_structured_response",
            "result_schema",
            "scrub_surrogates",
        ],
        "models": ["build_model"],
        "model_id": ["model_slug", "provider_id_of"],
        "request_budget": [
            "EffectiveWindow",
            "RequestBudget",
            "chars_to_tokens",
            "context_safety_tokens",
            "tokens_to_chars",
        ],
        "errors": ["is_context_overflow", "is_quota_refusal", "is_transient_error", "stated_context_size"],
        "debug": ["messages_to_debug_dicts", "save_debug_prompt"],
        "format": ["salvage_json", "strip_reasoning"],
        "usage": ["UsageTracker"],
    },
)

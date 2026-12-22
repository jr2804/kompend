"""Model wiring for the agent base: native model construction and prompt pricing.

Models come from ``kompend.llm.models.build_model`` unwrapped, so pydantic-ai's
native ``profile``, ``context_window`` and ``prepare_request`` stay intact.
Provider ``max_connections`` is enforced via pydantic-ai's native
``ConcurrencyLimitedModel`` wrapper; failover uses the ``ModelFallback``
capability on the agent; usage recording and response repair run in
``ModelRuntimeHooks``.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter
from pydantic_ai.models import Model
from pydantic_ai.models.concurrency import ConcurrencyLimitedModel
from pydantic_ai_harness.compaction import estimate_context_tokens

from kompend.agents.base.protocols import ModelHost
from kompend.core.config import ReasoningEffort
from kompend.llm.model_id import provider_id_of
from kompend.llm.models import build_model
from kompend.llm.providers import provider_max_connections
from kompend.llm.request_budget import calibrated_density_for, chars_to_tokens


def thinking_setting(effort: ReasoningEffort | None) -> Any:
    """Map kompend ``reasoning_effort`` to pydantic-ai's native ``thinking`` value."""
    if effort is None:
        return None
    value = effort.value if isinstance(effort, ReasoningEffort) else str(effort)
    if value == ReasoningEffort.DEFAULT.value:
        return None
    if value == ReasoningEffort.NONE.value:
        return False
    return value


def build_top_level_model(agent: ModelHost) -> Model:
    """Build the agent's primary model (fallbacks attach via ``ModelFallback``)."""
    return build_capped_model(agent.model_string)


def build_capped_model(model_string: str) -> Model:
    """Native model wrapped with ``ConcurrencyLimitedModel`` when ``max_connections`` is set."""
    model = build_model(model_string)
    pid = provider_id_of(model_string)
    limit = provider_max_connections(pid) if pid else None
    if limit is not None and limit > 0:
        return ConcurrencyLimitedModel(model, limiter=limit)
    return model


def estimate_prompt_tokens(agent: ModelHost, messages: Sequence[ModelMessage]) -> int | None:
    """Token count of a request payload, priced like the compaction harness."""
    density = calibrated_density_for(agent.llm, agent.usage_tracker, agent.model_string) if agent.llm is not None else None

    def count(text: str) -> int:
        return chars_to_tokens(len(text), chars_per_token=density)

    return estimate_context_tokens(list(messages), count)


def request_text_chars(messages: Sequence[ModelMessage]) -> int | None:
    """Raw unescaped character size of strings in *messages*, ``None`` if unserializable."""
    try:
        payload = ModelMessagesTypeAdapter.dump_python(list(messages))
    except (ValueError, TypeError):
        return None
    return _text_chars(payload)


def _text_chars(value: object) -> int:
    match value:
        case str():
            return len(value)
        case bytes():
            return len(base64.b64encode(value))
        case Mapping():
            return sum(_text_chars(item) for item in value.values())
        case list() | tuple():
            return sum(_text_chars(item) for item in value)
        case _:
            return 0

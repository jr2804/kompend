"""Model wiring for the agent base: top-level model and output ceilings.

``build_top_level_model`` builds the failover chain wrapped in
:class:`KompendModel` for usage tracking; the ceiling helpers derive the
protocol-mandated ``max_tokens`` per request (window minus prompt minus
margin, clamped by the catalog's output limit). All of them read only
construction state off the agent, so they live here as free functions;
the agent class keeps thin delegating methods.

The agent is typed as :class:`~kompend.agents.base.protocols.ModelHost`
rather than :class:`KompendAgentBase`: ``agent.py`` imports this module,
so naming the class at runtime would close the cycle.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence

from pydantic import BaseModel
from pydantic_ai import ModelRequestContext, RunContext
from pydantic_ai.agent import AgentModelSettings
from pydantic_ai.capabilities import Hooks
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter, ModelResponse
from pydantic_ai.models import Model
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.settings import ModelSettings

from kompend.agents.base.protocols import ModelHost
from kompend.agents.kompend_model import KompendModel
from kompend.llm.models import build_model, resolve_model_limits
from kompend.llm.postprocess import repair_pipeline
from kompend.llm.reasoning import describe_wire, detect_backend, wire_for
from kompend.llm.request_budget import calibrated_density_for, chars_to_tokens
from kompend.llm.user_providers import explicit_reasoning_effort
from kompend.logging import get_logger

#: Share of the window kept free on top of the estimated prompt when a
#: protocol demands an explicit output ceiling.
_CEILING_MARGIN_FRACTION: float = 0.05

#: Floor for that margin, in tokens.
_CEILING_MARGIN_MIN: int = 256


#: ``(model_string, resolved setting)`` pairs already reported this process.
#: Many agents share one model; the level is worth one line, not one per agent.
_REASONING_REPORTED: set[tuple[str, str]] = set()

logger = get_logger(__name__)


def build_top_level_model(agent: ModelHost) -> Model:
    """Build the model (with failover + kompend wrapper) for the Agent."""
    primary = _wrapped_model(agent, agent.model_string)
    if not agent.fallback_models:
        return primary

    return FallbackModel(
        primary,
        *(_wrapped_model(agent, m) for m in agent.fallback_models),
    )


def _wrapped_model(agent: ModelHost, model_string: str) -> KompendModel:
    """One delegate, its wire family, and the resolved reasoning setting."""
    delegate = build_model(model_string)
    backend = detect_backend(delegate)
    explicit = explicit_reasoning_effort(model_string)
    wire = wire_for(agent.reasoning_effort, backend=backend, explicit=explicit)
    description = describe_wire(wire, backend=backend)
    key = (model_string, description)
    if key not in _REASONING_REPORTED:
        _REASONING_REPORTED.add(key)
        logger.info("Reasoning for %s: %s", model_string, description)
    return KompendModel(
        delegate,
        usage_tracker=agent.usage_tracker,
        agent=agent,
        reasoning_effort=agent.reasoning_effort,
        backend=backend,
        explicit_reasoning_effort=explicit,
    )


def ceiling_model_settings(
    agent: ModelHost,
    base: ModelSettings,
) -> AgentModelSettings:
    """Per-request settings that add the protocol-mandated ``max_tokens``.

    Only protocols that reject an unset value use this (see
    :func:`kompend.llm.models.requires_output_ceiling`); everything else
    keeps the plain dict and sends no ceiling at all.
    """

    def _settings(ctx: RunContext) -> ModelSettings:
        ceiling = agent._output_ceiling(ctx.messages)
        if ceiling is None:
            return base
        return {**base, "max_tokens": ceiling}

    return _settings


def output_ceiling(agent: ModelHost, messages: Sequence[ModelMessage]) -> int | None:
    """Tokens this request may generate, or ``None`` when nothing is sent.

    The value is the physical maximum, not a configured cap: the model's
    window minus the prompt about to be sent, minus a margin, clamped by
    the model's own output limit when the catalog knows it.
    """
    window = agent.context_window
    if not window:
        return None
    prompt_tokens = agent._estimate_prompt_tokens(messages)
    if prompt_tokens is None:
        return None
    margin = max(_CEILING_MARGIN_MIN, int(window * _CEILING_MARGIN_FRACTION))
    available = window - prompt_tokens - margin
    limit = agent._model_max_output()
    if limit is not None:
        available = min(available, limit)
    return max(1, available)


def estimate_prompt_tokens(agent: ModelHost, messages: Sequence[ModelMessage]) -> int | None:
    """Rough token count of the request payload, ``None`` when unknown.

    An estimate of zero is not an answer, so an unknown size is reported as
    ``None`` and the caller skips both the ceiling and the input-fit gate —
    the request itself is still made, and the provider's own rejection is the
    backstop.
    """
    chars = request_text_chars(messages)
    if chars is None:
        return None
    # No config group → ``chars_to_tokens`` falls back to the shared pessimistic
    # bound, never the harness's 4: an agent without a config group must not size
    # its payload optimistically. With a config group and enough measured
    # samples, the run's own density replaces the floor.
    if agent.llm is None:
        return chars_to_tokens(chars)
    density = calibrated_density_for(agent.llm, agent.usage_tracker, agent.model_string)
    return chars_to_tokens(chars, chars_per_token=density)


def request_text_chars(messages: Sequence[ModelMessage]) -> int | None:
    """Characters of text *messages* carry, ``None`` when they cannot be measured.

    The planner sizes a payload from its characters; the request-fit guard
    has to measure the same text by the same rule. So this counts every
    string of the messages unescaped — a quote, a backslash or a line break
    is one character, as the tokenizer sees it — and never the JSON encoding
    the transport uses, where each of them grows and every part carries its
    bookkeeping. That encoding priced a LaTeX-heavy conversation at about
    twice its text (run ae07d945): segments the planner had fitted were
    refused on their first retry. Binary content keeps the length of its
    base64 transport form, as the encoding counted it.
    """
    try:
        payload = ModelMessagesTypeAdapter.dump_python(list(messages))
    except (ValueError, TypeError) as exc:
        # The type adapter signals an unserialisable message through pydantic's
        # ``ValueError``-derived serialization errors; anything else is a bug.
        logger.debug("Prompt size is unknown (%s): %s", type(exc).__name__, exc)
        return None
    return _text_chars(payload)


def _text_chars(value: object) -> int:
    """Length of every string inside *value*, at its unescaped size."""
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


def model_max_output(agent: ModelHost) -> int | None:
    """The model's own output limit from the catalog, or ``None`` if unknown."""
    try:
        _, max_output = resolve_model_limits(agent.model_string)
    except (KeyError, LookupError, ValueError):
        return None
    return max_output or None


def make_response_repair_hook(agent: ModelHost) -> Hooks:
    """Create an ``after_model_request`` hook that repairs a structured answer before it is validated.

    :meth:`KompendModel.request` repairs the response it returns — JSON in a
    text part becomes the ``final_result`` call, a malformed escape is
    salvaged — but a streamed response is assembled by the agent graph, out
    of the wrapper's reach, and every tracked agent streams (the usage gauge
    listens to events). So a structured answer reached pydantic-ai's strict
    parser unrepaired: in run ae07d945 three answers in a row were rejected
    for an invalid escape — LaTeX copied from the source — and each stayed in
    the conversation until it no longer fit the window. The hook gives the
    graph's copy the same repairs. It is listed before the delta-retry hook,
    and ``after_model_request`` hooks run in reverse list order, so delta-retry
    (when enabled) still sees the text and keeps its correction message.
    """
    hooks = Hooks()
    repair = repair_pipeline(schema_resolver=lambda: _result_schema(agent.result_type))

    @hooks.on.after_model_request
    async def _repair(
        ctx: RunContext,
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        del ctx, request_context  # the repair reads the response only
        repair(response)
        return response

    return hooks


def _result_schema(result_type: type) -> type[BaseModel] | None:
    """The agent's output schema, ``None`` for a free-text agent."""
    if isinstance(result_type, type) and issubclass(result_type, BaseModel):
        return result_type
    return None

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

from collections.abc import Sequence

from pydantic_ai import RunContext
from pydantic_ai.agent import AgentModelSettings
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter
from pydantic_ai.models import Model
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.settings import ModelSettings

from kompend.agents.base.protocols import ModelHost
from kompend.agents.kompend_model import KompendModel
from kompend.llm.models import build_model, resolve_model_limits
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
    try:
        payload = ModelMessagesTypeAdapter.dump_json(list(messages))
    except (ValueError, TypeError) as exc:
        # ``dump_json`` signals an unserialisable message through pydantic's
        # ``ValueError``-derived serialization errors; anything else is a bug.
        logger.debug("Prompt size is unknown (%s): %s", type(exc).__name__, exc)
        return None
    # No config group → ``chars_to_tokens`` falls back to the shared pessimistic
    # bound, never the harness's 4: an agent without a config group must not size
    # its payload optimistically. With a config group and enough measured
    # samples, the run's own density replaces the floor.
    if agent.llm is None:
        return chars_to_tokens(len(payload))
    density = calibrated_density_for(agent.llm, agent.usage_tracker, agent.model_string)
    return chars_to_tokens(len(payload), chars_per_token=density)


def model_max_output(agent: ModelHost) -> int | None:
    """The model's own output limit from the catalog, or ``None`` if unknown."""
    try:
        _, max_output = resolve_model_limits(agent.model_string)
    except (KeyError, LookupError, ValueError):
        return None
    return max_output or None

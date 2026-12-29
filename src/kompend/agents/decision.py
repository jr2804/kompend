"""DecisionAgent - asks a decision model what to do with a failed step.

The model is a TypeSafe decision model reached through pydantic-ai's
``typesafe`` provider, so it is configured like any other model
(``provider/model`` plus the provider key) instead of through a bespoke client.

Usage::

    from kompend.agents.decision import decide_error_action

    outcome = decide_error_action(config.decision, error=..., stage=..., attempt=1, max_attempts=3)
    # ErrorActionOutcome: ANSWERED carries .action, NOT_CONFIGURED means the
    # sidecar is off, UNAVAILABLE means no decision model answered.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Final

from pydantic_ai.exceptions import ModelQuotaExceededError

from kompend.agents.base import AgentSpec, KompendAgentBase
from kompend.compilation.adaptation import AdaptationSignal
from kompend.core.config._configs import DecisionConfig
from kompend.core.utils.exceptions import LLMTransientError
from kompend.llm.decision import (
    CitationPresenceVerdict,
    ConceptClusterDecision,
    ConceptMergeDecision,
    ConceptMergeOutcome,
    DecisionState,
    ErrorActionOutcome,
    ErrorDecision,
    FigureRelevanceDecision,
    NavigationOutcome,
    QueryIntentDecision,
    QueryIntentVerdict,
    ReferenceListVerdict,
    RefinementGateDecision,
    RefinementGateOutcome,
    UnitAdaptationOutcome,
    decision_model_string,
)
from kompend.llm.errors import is_quota_refusal
from kompend.logging import get_logger

logger = get_logger(__name__)


@dataclass
class DecisionDeps:
    """Deps for the error-triage decision.

    Attributes:
        stage: Pipeline stage that failed.
        error: The error text the pipeline would log.
        attempt: Which attempt just failed (1-based).
        max_attempts: How many attempts the caller would allow.
        context: Optional run context (model string, token usage).
        timeout: Per-call timeout in seconds.
        source_id: Log/provenance label.
    """

    stage: str
    error: str
    attempt: int
    max_attempts: int
    context: str = ""
    timeout: float = 30.0
    source_id: str = "decision"


SPEC_DECISION: Final[AgentSpec] = AgentSpec(
    name="decision",
    result_type=ErrorDecision,
    deps_type=DecisionDeps,
    template_name="error_triage.md.j2",
    system_template_name="error_triage_system.md.j2",
    template_prefix="decision/",
    temperature=0.0,
)


class DecisionAgent(KompendAgentBase[ErrorDecision, DecisionDeps]):
    """PydanticAI agent backed by a decision model (TypeSafe Jev)."""

    spec: ClassVar[AgentSpec | None] = SPEC_DECISION
    temperature: float | None = 0.0


SPEC_ADAPTATION: Final[AgentSpec] = AgentSpec(
    name="adaptation",
    result_type=ErrorDecision,
    deps_type=DecisionDeps,
    template_name="adaptation_triage.md.j2",
    system_template_name="error_triage_system.md.j2",
    template_prefix="decision/",
    temperature=0.0,
)


@dataclass
class QueryIntentDeps:
    """Deps for the query-intent decision.

    Attributes:
        query: The user's message, verbatim.
        timeout: Per-call timeout in seconds.
        source_id: Log/provenance label (satisfies the agent deps protocol).
    """

    query: str
    timeout: float = 10.0
    source_id: str = "query_intent"


class AdaptationAgent(DecisionAgent):
    """Decision model for ambiguous generation failures (Loop 2).

    Same verdict schema as error triage plus the shrink remedy: the model
    sees the compact failure record and decides whether one more halving
    is worth trying.
    """

    spec: ClassVar[AgentSpec | None] = SPEC_ADAPTATION


SPEC_QUERY_INTENT: Final[AgentSpec] = AgentSpec(
    name="query_intent",
    result_type=QueryIntentDecision,
    deps_type=QueryIntentDeps,
    template_name="query_intent.md.j2",
    system_template_name="query_intent_system.md.j2",
    template_prefix="decision/",
    temperature=0.0,
)


@dataclass
class FigureRelevanceDeps:
    """Deps for the figure-relevance decision.

    Attributes:
        context: What surrounds the figure — the same rendering the caption
            prompt gets (section and neighbouring text).
            The figure image itself is never sent; the judgement is made
            from the surrounding text alone.
        source_id: Log/provenance label.
        timeout: Per-call timeout in seconds.
    """

    context: str = ""
    source_id: str = "vlm-relevance"
    timeout: float = 10.0


@dataclass
class ReferenceNavigationDeps:
    """Deps for one reference-navigation judgement: one piece of a document.

    Attributes:
        material: The text being judged - a section under its heading path, or
            a window of one when the section is longer than the judge budget.
            Never truncated by the caller: an oversized piece is split first.
        heading_path: The document's own heading path for the material, empty
            when the piece has none.
        timeout: Per-call timeout in seconds.
        source_id: Log/provenance label.
    """

    material: str
    heading_path: str = ""
    timeout: float = 30.0
    source_id: str = "reference-navigation"


#: Builds (or reuses) the agent for one navigation question. A caller that
#: judges many pieces supplies a per-thread cache here; the default builds a
#: fresh agent per call.
type NavigationAgentFactory = Callable[
    [type[KompendAgentBase[Any, ReferenceNavigationDeps]], str],
    KompendAgentBase[Any, ReferenceNavigationDeps],
]


class QueryIntentAgent(KompendAgentBase[QueryIntentDecision, QueryIntentDeps]):
    """Decision model that classifies what a user query is asking for."""

    spec: ClassVar[AgentSpec | None] = SPEC_QUERY_INTENT
    temperature: float | None = 0.0


def decide_query_intent(
    config: DecisionConfig | None,
    *,
    query: str,
) -> QueryIntentVerdict | None:
    """Ask the decision model what kind of message *query* is.

    Returns the verdict, or ``None`` when no decision model is configured or
    the call failed - callers then keep their deterministic classifier.
    """
    model_string = decision_model_string(config)
    if model_string is None or config is None:
        return None

    agent = QueryIntentAgent(model_string=model_string, timeout=config.timeout, retries=0)
    try:
        decision = agent.run(QueryIntentDeps(query=query, timeout=config.timeout))
    except Exception as exc:  # ponytail: a sidecar failure must never break a query
        logger.warning("Decision model unavailable (%s) - falling back to the deterministic classifier", exc)
        return None
    logger.info("Decision model: query intent %s", decision.intent)
    return decision.intent


def decide_error_action(
    config: DecisionConfig | None,
    *,
    error: str,
    stage: str,
    attempt: int,
    max_attempts: int,
    context: str = "",
    fallback_models: Sequence[str] | None = None,
) -> ErrorActionOutcome:
    """Ask the decision model what to do with a failed LLM call.

    Returns an :class:`ErrorActionOutcome`: ``ANSWERED`` carries the decided
    action, ``NOT_CONFIGURED`` means the sidecar is off (the caller keeps
    its deterministic fallback, exactly as before), and ``UNAVAILABLE``
    means a decision model is configured but none answered — the caller
    must degrade the run and say so, not silently fall back.

    A quota-dead primary fails over to the configured fallback chain
    (``compile.llm.fallback_chain`` — typically a local model) before the
    call is declared unavailable.
    """
    model_string = decision_model_string(config)
    if model_string is None or config is None:
        return ErrorActionOutcome(state=DecisionState.NOT_CONFIGURED)

    models = [model_string, *_failover_candidates(model_string, fallback_models)]
    last_exc: Exception | None = None
    for position, candidate in enumerate(models):
        agent = DecisionAgent(model_string=candidate, timeout=config.timeout, retries=0)
        try:
            decision = agent.run(
                DecisionDeps(
                    stage=stage,
                    error=error,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    context=context,
                    timeout=config.timeout,
                )
            )
        except Exception as exc:  # ponytail: a sidecar failure must never break the pipeline
            last_exc = exc
            if _is_dead_model_error(exc) and position + 1 < len(models):
                logger.warning(
                    "Decision model '%s' is dead (%s) - failing over to '%s'",
                    candidate,
                    exc,
                    models[position + 1],
                )
                continue
            logger.warning("Decision model unavailable (%s) - falling back to the deterministic classification", exc)
            return ErrorActionOutcome(state=DecisionState.UNAVAILABLE)
        if position > 0:
            logger.info("Decision model failed over to '%s'", candidate)
        logger.info("Decision model: %s for %s after attempt %d/%d", decision.action, stage, attempt, max_attempts)
        return ErrorActionOutcome(state=DecisionState.ANSWERED, action=decision.action)
    logger.warning("Decision model unavailable (%s) - falling back to the deterministic classification", last_exc)
    return ErrorActionOutcome(state=DecisionState.UNAVAILABLE)


def decide_unit_adaptation(
    config: DecisionConfig | None,
    *,
    signal: AdaptationSignal,
    stage: str,
    max_adaptations: int,
    fallback_models: Sequence[str] | None = None,
) -> UnitAdaptationOutcome:
    """Ask the decision model whether a declined unit deserves one more split.

    Returns a :class:`UnitAdaptationOutcome`: ``ANSWERED`` carries the
    model's verdict, ``NOT_CONFIGURED`` means the sidecar is off, and
    ``UNAVAILABLE`` means a decision model is configured but none answered.
    Consumes only the compact failure record, never request content. A
    quota-dead primary fails over to the configured fallback chain before
    the call is declared unavailable.
    """
    model_string = decision_model_string(config)
    if model_string is None or config is None:
        return UnitAdaptationOutcome(state=DecisionState.NOT_CONFIGURED)

    models = [model_string, *_failover_candidates(model_string, fallback_models)]
    last_exc: Exception | None = None
    for position, candidate in enumerate(models):
        agent = AdaptationAgent(model_string=candidate, timeout=config.timeout, retries=0)
        try:
            decision = agent.run(
                DecisionDeps(
                    stage=stage,
                    error=signal.last_error,
                    attempt=signal.adaptations_used + 1,
                    max_attempts=max_adaptations,
                    context=signal.describe(),
                    timeout=config.timeout,
                )
            )
        except Exception as exc:  # ponytail: a sidecar failure must never break the pipeline
            last_exc = exc
            if _is_dead_model_error(exc) and position + 1 < len(models):
                logger.warning(
                    "Decision model '%s' is dead (%s) - failing over to '%s'",
                    candidate,
                    exc,
                    models[position + 1],
                )
                continue
            logger.warning("Decision model unavailable (%s) - falling back to the deterministic path", exc)
            return UnitAdaptationOutcome(state=DecisionState.UNAVAILABLE)
        if position > 0:
            logger.info("Decision model failed over to '%s'", candidate)
        return UnitAdaptationOutcome(state=DecisionState.ANSWERED, decision=decision)
    logger.warning("Decision model unavailable (%s) - falling back to the deterministic path", last_exc)
    return UnitAdaptationOutcome(state=DecisionState.UNAVAILABLE)


SPEC_REFERENCE_LIST: Final[AgentSpec] = AgentSpec(
    name="reference_navigation_list",
    result_type=ReferenceListVerdict,
    deps_type=ReferenceNavigationDeps,
    template_name="reference_navigation_list.md.j2",
    system_template_name="reference_navigation_list_system.md.j2",
    template_prefix="decision/",
    temperature=0.0,
)


SPEC_CITATION_PRESENCE: Final[AgentSpec] = AgentSpec(
    name="reference_navigation_citation",
    result_type=CitationPresenceVerdict,
    deps_type=ReferenceNavigationDeps,
    template_name="reference_navigation_citation.md.j2",
    system_template_name="reference_navigation_citation_system.md.j2",
    template_prefix="decision/",
    temperature=0.0,
)


@dataclass
class ConceptMergeDeps:
    """Deps for one borderline concept-pair adjudication.

    Attributes:
        name_a: First entry's name, verbatim.
        definition_a: First entry's definition, verbatim (may be empty).
        type_a: First entry's kind/type label (default ``concept``).
        name_b: Second entry's name, verbatim.
        definition_b: Second entry's definition, verbatim (may be empty).
        type_b: Second entry's kind/type label (default ``concept``).
        timeout: Per-call timeout in seconds.
        source_id: Log/provenance label.
    """

    name_a: str
    definition_a: str = ""
    type_a: str = "concept"
    name_b: str = ""
    definition_b: str = ""
    type_b: str = "concept"
    timeout: float = 10.0
    source_id: str = "concept-merge"


class ReferenceListAgent(KompendAgentBase[ReferenceListVerdict, ReferenceNavigationDeps]):
    """Decision model that says whether a piece of a document holds bibliographic entries."""

    spec: ClassVar[AgentSpec | None] = SPEC_REFERENCE_LIST


class CitationPresenceAgent(KompendAgentBase[CitationPresenceVerdict, ReferenceNavigationDeps]):
    """Decision model that says whether a piece of a document cites other works."""

    spec: ClassVar[AgentSpec | None] = SPEC_CITATION_PRESENCE


def decide_reference_list(
    config: DecisionConfig | None,
    *,
    material: str,
    heading_path: str = "",
    fallback_models: Sequence[str] | None = None,
    agent_factory: NavigationAgentFactory | None = None,
) -> NavigationOutcome:
    """Ask the decision model whether *material* holds bibliographic entries.

    Returns a :class:`NavigationOutcome`: ``ANSWERED`` carries the verdict,
    ``NOT_CONFIGURED`` means the sidecar is off, ``UNAVAILABLE`` means one
    was configured but none answered. A caller must treat the last two as
    "unjudged", never as a negative answer.
    """
    return _decide_navigation(
        ReferenceListAgent,
        config,
        material=material,
        heading_path=heading_path,
        fallback_models=fallback_models,
        field="has_list",
        agent_factory=agent_factory,
    )


def decide_citation_presence(
    config: DecisionConfig | None,
    *,
    material: str,
    heading_path: str = "",
    fallback_models: Sequence[str] | None = None,
    agent_factory: NavigationAgentFactory | None = None,
) -> NavigationOutcome:
    """Ask the decision model whether *material* cites other works.

    Same three states as :func:`decide_reference_list`.
    """
    return _decide_navigation(
        CitationPresenceAgent,
        config,
        material=material,
        heading_path=heading_path,
        fallback_models=fallback_models,
        field="cites",
        agent_factory=agent_factory,
    )


def _decide_navigation(
    agent_cls: type[KompendAgentBase[Any, ReferenceNavigationDeps]],
    config: DecisionConfig | None,
    *,
    material: str,
    heading_path: str,
    fallback_models: Sequence[str] | None,
    field: str,
    agent_factory: NavigationAgentFactory | None = None,
) -> NavigationOutcome:
    """Run one navigation question on the decision model, with the failover chain.

    The verdict field is read by name from the typed result, so the two
    questions share one path instead of two near-identical functions.
    """
    model_string = decision_model_string(config)
    if model_string is None or config is None:
        return NavigationOutcome(state=DecisionState.NOT_CONFIGURED)
    models = [model_string, *_failover_candidates(model_string, fallback_models)]
    last_exc: Exception | None = None
    for position, candidate in enumerate(models):
        agent = agent_factory(agent_cls, candidate) if agent_factory is not None else agent_cls(model_string=candidate, timeout=config.timeout, retries=0)
        try:
            verdict = agent.run(ReferenceNavigationDeps(material=material, heading_path=heading_path, timeout=config.timeout))
        except Exception as exc:  # ponytail: a sidecar failure must never break the pipeline
            last_exc = exc
            if _is_dead_model_error(exc) and position + 1 < len(models):
                logger.warning("Decision model '%s' is dead (%s) - failing over to '%s'", candidate, exc, models[position + 1])
                continue
            logger.warning("Decision model unavailable (%s) - leaving the piece unjudged", exc)
            return NavigationOutcome(state=DecisionState.UNAVAILABLE)
        if position > 0:
            logger.info("Decision model failed over to '%s'", candidate)
        return NavigationOutcome(state=DecisionState.ANSWERED, verdict=bool(getattr(verdict, field)))
    logger.warning("Decision model unavailable (%s) - leaving the piece unjudged", last_exc)
    return NavigationOutcome(state=DecisionState.UNAVAILABLE)


SPEC_CONCEPT_MERGE: Final[AgentSpec] = AgentSpec(
    name="concept_merge",
    result_type=ConceptMergeDecision,
    deps_type=ConceptMergeDeps,
    template_name="concept_merge.md.j2",
    system_template_name="concept_merge_system.md.j2",
    template_prefix="decision/",
    temperature=0.0,
)


class ConceptMergeAgent(KompendAgentBase[ConceptMergeDecision, ConceptMergeDeps]):
    """Decision model that says whether two borderline concepts are one concept."""

    spec: ClassVar[AgentSpec | None] = SPEC_CONCEPT_MERGE
    temperature: float | None = 0.0


#: Builds (or reuses) the decision agent for one model string. Concurrent
#: callers supply a per-thread cache so a worker reuses its agent per model.
type ConceptMergeAgentFactory = Callable[[str], KompendAgentBase[ConceptMergeDecision, ConceptMergeDeps]]


@dataclass(frozen=True)
class ConceptClusterEntry:
    """One concept a cluster review judges: name, type label, full definition."""

    name: str
    type_label: str = "concept"
    definition: str = ""


@dataclass
class ConceptClusterDeps:
    """Deps for one cluster review.

    Attributes:
        entries: The cluster's members - every name, type and FULL definition,
            never cropped.
        timeout: Per-call timeout in seconds.
        source_id: Log/provenance label.
    """

    entries: tuple[ConceptClusterEntry, ...]
    timeout: float = 10.0
    source_id: str = "concept-cluster"


SPEC_CONCEPT_CLUSTER: Final[AgentSpec] = AgentSpec(
    name="concept_cluster",
    result_type=ConceptClusterDecision,
    deps_type=ConceptClusterDeps,
    template_name="concept_cluster.md.j2",
    system_template_name="concept_cluster_system.md.j2",
    template_prefix="decision/",
    temperature=0.0,
)


class ConceptClusterAgent(KompendAgentBase[ConceptClusterDecision, ConceptClusterDeps]):
    """Decision model that says whether a cluster's entries belong on one coarse page."""

    spec: ClassVar[AgentSpec | None] = SPEC_CONCEPT_CLUSTER
    temperature: float | None = 0.0


#: Builds (or reuses) the cluster-review agent for one model string, mirroring
#: :data:`ConceptMergeAgentFactory` for cluster verdicts.
type ConceptClusterAgentFactory = Callable[[str], KompendAgentBase[ConceptClusterDecision, ConceptClusterDeps]]


@dataclass
class RefinementGateDeps:
    """Deps for one borderline refinement-candidate adjudication.

    Attributes:
        baseline_metrics: The baseline's gate metrics, rendered compactly
            (probe count, passed, catastrophic, mean score, citation coverage).
        candidate_metrics: The candidate's metrics over the same probe set.
        context: Optional run context (target pages, iteration).
        timeout: Per-call timeout in seconds.
        source_id: Log/provenance label.
    """

    baseline_metrics: str
    candidate_metrics: str
    context: str = ""
    timeout: float = 10.0
    source_id: str = "refine-gate"


def decide_concept_merge(
    config: DecisionConfig | None,
    *,
    name_a: str,
    name_b: str,
    definition_a: str = "",
    definition_b: str = "",
    type_a: str = "concept",
    type_b: str = "concept",
    fallback_models: Sequence[str] | None = None,
    agent_factory: ConceptMergeAgentFactory | None = None,
) -> ConceptMergeOutcome:
    """Ask the decision model whether two borderline concepts are one concept.

    Returns a :class:`ConceptMergeOutcome`: ``ANSWERED`` carries the verdict,
    ``NOT_CONFIGURED`` means the sidecar is off (caller keeps the deterministic
    path), ``UNAVAILABLE`` means a configured model did not answer (the caller
    keeps the pair separate - fail closed). A quota-dead primary fails over to
    the configured fallback chain before the call is declared unavailable.
    """
    model_string = decision_model_string(config)
    if model_string is None or config is None:
        return ConceptMergeOutcome(state=DecisionState.NOT_CONFIGURED)
    models = [model_string, *_failover_candidates(model_string, fallback_models)]
    last_exc: Exception | None = None
    for position, candidate in enumerate(models):
        agent = agent_factory(candidate) if agent_factory is not None else ConceptMergeAgent(model_string=candidate, timeout=config.timeout, retries=0)
        try:
            decision = agent.run(
                ConceptMergeDeps(
                    name_a=name_a,
                    definition_a=definition_a,
                    type_a=type_a,
                    name_b=name_b,
                    definition_b=definition_b,
                    type_b=type_b,
                    timeout=config.timeout,
                )
            )
        except Exception as exc:  # ponytail: a sidecar failure must never break the pipeline
            last_exc = exc
            if _is_dead_model_error(exc) and position + 1 < len(models):
                logger.warning(
                    "Decision model '%s' is dead (%s) - failing over to '%s'",
                    candidate,
                    exc,
                    models[position + 1],
                )
                continue
            logger.warning("Decision model unavailable (%s) - keeping the borderline pair separate", exc)
            return ConceptMergeOutcome(state=DecisionState.UNAVAILABLE)
        if position > 0:
            logger.info("Decision model failed over to '%s'", candidate)
        return ConceptMergeOutcome(state=DecisionState.ANSWERED, same_concept=bool(decision.same_concept))
    logger.warning("Decision model unavailable (%s) - keeping the borderline pair separate", last_exc)
    return ConceptMergeOutcome(state=DecisionState.UNAVAILABLE)


def decide_concept_cluster(
    config: DecisionConfig | None,
    *,
    entries: tuple[ConceptClusterEntry, ...],
    fallback_models: Sequence[str] | None = None,
    agent_factory: ConceptClusterAgentFactory | None = None,
) -> ConceptMergeOutcome:
    """Ask the decision model whether a cluster's entries belong on one coarse page.

    The cluster analogue of :func:`decide_concept_merge`: the entries already
    cleared the corpus's embedding similarity threshold, and this verdict
    decides whether they collapse onto one page under the coarse-category
    policy (a topic family / umbrella concept, not only exact synonyms).
    Returns a :class:`ConceptMergeOutcome` with the same three states -
    ``ANSWERED`` carries the verdict (``one_page`` as ``same_concept``),
    ``NOT_CONFIGURED`` means the sidecar is off, ``UNAVAILABLE`` means a
    configured model did not answer (the caller keeps the members separate -
    fail closed). A quota-dead primary fails over to the configured fallback
    chain before the call is declared unavailable.
    """
    model_string = decision_model_string(config)
    if model_string is None or config is None:
        return ConceptMergeOutcome(state=DecisionState.NOT_CONFIGURED)
    models = [model_string, *_failover_candidates(model_string, fallback_models)]
    last_exc: Exception | None = None
    for position, candidate in enumerate(models):
        agent = agent_factory(candidate) if agent_factory is not None else ConceptClusterAgent(model_string=candidate, timeout=config.timeout, retries=0)
        try:
            decision = agent.run(ConceptClusterDeps(entries=entries, timeout=config.timeout))
        except Exception as exc:  # ponytail: a sidecar failure must never break the pipeline
            last_exc = exc
            if _is_dead_model_error(exc) and position + 1 < len(models):
                logger.warning(
                    "Decision model '%s' is dead (%s) - failing over to '%s'",
                    candidate,
                    exc,
                    models[position + 1],
                )
                continue
            logger.warning("Decision model unavailable (%s) - keeping the cluster's members separate", exc)
            return ConceptMergeOutcome(state=DecisionState.UNAVAILABLE)
        if position > 0:
            logger.info("Decision model failed over to '%s'", candidate)
        return ConceptMergeOutcome(state=DecisionState.ANSWERED, same_concept=bool(decision.one_page))
    logger.warning("Decision model unavailable (%s) - keeping the cluster's members separate", last_exc)
    return ConceptMergeOutcome(state=DecisionState.UNAVAILABLE)


SPEC_REFINEMENT_GATE: Final[AgentSpec] = AgentSpec(
    name="refinement_gate",
    result_type=RefinementGateDecision,
    deps_type=RefinementGateDeps,
    template_name="refinement_gate.md.j2",
    system_template_name="refinement_gate_system.md.j2",
    template_prefix="decision/",
    temperature=0.0,
)


class RefinementGateAgent(KompendAgentBase[RefinementGateDecision, RefinementGateDeps]):
    """Decision model that adjudicates a borderline refinement candidate."""

    spec: ClassVar[AgentSpec | None] = SPEC_REFINEMENT_GATE
    temperature: float | None = 0.0


def decide_refinement_gate(
    config: DecisionConfig | None,
    *,
    baseline_metrics: str,
    candidate_metrics: str,
    context: str = "",
    fallback_models: Sequence[str] | None = None,
) -> RefinementGateOutcome:
    """Ask the decision model whether a borderline candidate is worth keeping.

    Only the marginal band reaches this call: the deterministic gate already
    accepted strict improvements and rejected strict regressions. Returns a
    :class:`RefinementGateOutcome`: ``ANSWERED`` carries the verdict,
    ``NOT_CONFIGURED`` means the sidecar is off (the caller keeps the
    baseline — fail closed), ``UNAVAILABLE`` means a configured model did not
    answer (same remedy). A quota-dead primary fails over to the configured
    fallback chain before the call is declared unavailable.
    """
    model_string = decision_model_string(config)
    if model_string is None or config is None:
        return RefinementGateOutcome(state=DecisionState.NOT_CONFIGURED)
    models = [model_string, *_failover_candidates(model_string, fallback_models)]
    last_exc: Exception | None = None
    for position, candidate in enumerate(models):
        agent = RefinementGateAgent(model_string=candidate, timeout=config.timeout, retries=0)
        try:
            decision = agent.run(
                RefinementGateDeps(
                    baseline_metrics=baseline_metrics,
                    candidate_metrics=candidate_metrics,
                    context=context,
                    timeout=config.timeout,
                )
            )
        except Exception as exc:  # ponytail: a sidecar failure must never break the pipeline
            last_exc = exc
            if _is_dead_model_error(exc) and position + 1 < len(models):
                logger.warning(
                    "Decision model '%s' is dead (%s) - failing over to '%s'",
                    candidate,
                    exc,
                    models[position + 1],
                )
                continue
            logger.warning("Decision model unavailable (%s) - keeping the baseline", exc)
            return RefinementGateOutcome(state=DecisionState.UNAVAILABLE)
        if position > 0:
            logger.info("Decision model failed over to '%s'", candidate)
        logger.info("Decision model: refinement gate accept=%s", decision.accept)
        return RefinementGateOutcome(state=DecisionState.ANSWERED, accept=bool(decision.accept))
    logger.warning("Decision model unavailable (%s) - keeping the baseline", last_exc)
    return RefinementGateOutcome(state=DecisionState.UNAVAILABLE)


def _failover_candidates(primary: str, fallback_models: Sequence[str] | None) -> list[str]:
    """Fallback-chain entries worth asking after the primary decision model died.

    The primary is skipped (asking it again would refuse instantly) and
    empties are dropped; order is the operator's chain order.
    """
    if not fallback_models:
        return []
    return [model for model in fallback_models if model and model != primary]


def _is_dead_model_error(exc: BaseException) -> bool:
    """Whether *exc* means the model is dead rather than the question bad.

    Quota/breaker refusals and an exhausted transient budget say the model
    cannot answer right now, so a fallback chain entry may still answer. A
    config error (bad model string, unknown provider) or a model error says
    the question or the configuration is wrong — failing over would mask it.
    """
    if isinstance(exc, ModelQuotaExceededError):
        return True
    if isinstance(exc, LLMTransientError):
        return True
    return is_quota_refusal(exc)


SPEC_FIGURE_RELEVANCE: Final[AgentSpec] = AgentSpec(
    name="figure_relevance",
    result_type=FigureRelevanceDecision,
    deps_type=FigureRelevanceDeps,
    template_name="figure_relevance.md.j2",
    system_template_name="figure_relevance_system.md.j2",
    template_prefix="decision/",
    temperature=0.0,
)


class FigureRelevanceAgent(KompendAgentBase[FigureRelevanceDecision, FigureRelevanceDeps]):
    """Decision-model agent that judges whether a figure deserves a caption.

    Judges from the surrounding text only — the figure image itself is
    never sent, so the decision sidecar's text-only transport is not a
    limitation. The prompt is conservative: only a context that clearly
    indicates decoration answers ``decorative``; anything ambiguous
    answers ``informative`` so no caption is lost.
    """

    spec: ClassVar[AgentSpec | None] = SPEC_FIGURE_RELEVANCE

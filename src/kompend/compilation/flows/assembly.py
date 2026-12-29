"""Assembly flow — wiki node assembly, edge building, and concept merging.

Extracted from :class:`TwoPhaseCompiler` — pure functions that operate
on extracted data without depending on compiler instance state.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections import defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any, Final

from kompend.agents.decision import (
    ConceptClusterAgent,
    ConceptClusterEntry,
    ConceptMergeAgent,
    decide_concept_cluster,
    decide_concept_merge,
)
from kompend.compilation.asset_registry import AssetIdMap
from kompend.compilation.asset_summarizer import summarize_asset
from kompend.compilation.concept_keys import normalize_concept_key, parenthetical_acronyms
from kompend.compilation.two_phase import ExtractionSet
from kompend.core.cache.store import CacheStore
from kompend.core.config._configs import BudgetConfig, ConceptMergeProfile, DecisionConfig
from kompend.core.models import ChunkTree, GraphEdge, ResolvedChunk, StructuredFigure, WikiNode
from kompend.core.models.enums import EdgeType, MetadataField
from kompend.core.models.structured import StructuredEquation, structured_to_text
from kompend.core.templates import get_template_loader
from kompend.core.text.matching import cosine, similarity
from kompend.llm.decision import ConceptClusterDecision, ConceptMergeOutcome, DecisionState
from kompend.logging import get_logger
from kompend.rag.embedding_pydantic import make_provider

logger = get_logger(__name__)


class AliasMatch(StrEnum):
    """Why two names are deterministically the same, before embeddings."""

    NORMALIZED_KEY = "normalized_key"
    REORDERED_WORDS = "reordered_words"
    ACRONYM = "acronym"
    PARENTHETICAL_ACRONYM = "parenthetical_acronym"
    EXPLICIT = "explicit"


# ── Concept merge tuning, signals and diagnostics ───────────────────────


class MergeStrategy(StrEnum):
    """Which merge path produced a result."""

    EMBEDDING = "embedding"
    STRING = "string"
    DOMINANT_FALLBACK = "dominant_fallback"
    GUARD_FALLBACK = "guard_fallback"


def merge_concepts_for_budget(
    concepts: list[dict[str, Any]],
    embedding_model: str,
    budget: BudgetConfig,
    *,
    decision: DecisionConfig | None = None,
    fallback_models: Sequence[str] | None = None,
    cache: CacheStore | None = None,
    cache_identity: Mapping[str, str] | None = None,
    ignore_model: bool = False,
) -> list[dict[str, Any]]:
    """Merge concepts with the resolved budget and any per-model calibration profile.

    The one call site a pipeline needs: the profile matching *embedding_model*
    overrides the scalar values in *budget*, and *decision* enables borderline
    adjudication when a decision model is configured.
    """
    settings = ConceptMergeSettings.from_budget(budget, embedding_model)
    return merge_similar_concepts(
        concepts,
        embedding_model,
        threshold=settings.threshold,
        string_threshold=settings.string_threshold,
        jaccard_min_token_len=budget.jaccard_min_token_len,
        max_sources=settings.max_sources,
        max_cluster_size=settings.max_cluster_size,
        similarity_margin=settings.similarity_margin,
        name_weight=settings.name_weight,
        name_min_similarity=settings.name_min_similarity,
        dominant_share=settings.dominant_share,
        collapse_share=settings.collapse_share,
        stability_delta=settings.stability_delta,
        borderline_band=settings.borderline_band,
        decision_max_pairs=settings.decision_max_pairs,
        review_clusters=settings.review_clusters,
        review_min_size=settings.review_min_size,
        review_max_clusters=settings.review_max_clusters,
        decision=decision,
        fallback_models=fallback_models,
        cache=cache,
        cache_identity=cache_identity,
        ignore_model=ignore_model,
    )


def merge_similar_concepts(
    concepts: list[dict[str, Any]],
    embedding_model: str,
    *,
    threshold: float,
    string_threshold: float,
    jaccard_min_token_len: int,
    max_sources: int = 0,
    max_cluster_size: int = 0,
    similarity_margin: float = 1.0,
    name_weight: float = 0.5,
    name_min_similarity: float = 0.5,
    dominant_share: float = 0.5,
    collapse_share: float = 1.0,
    stability_delta: float = 0.0,
    borderline_band: float = 0.03,
    decision_max_pairs: int = 32,
    review_clusters: bool = False,
    review_min_size: int = 4,
    review_max_clusters: int = 64,
    decision: DecisionConfig | None = None,
    fallback_models: Sequence[str] | None = None,
    cache: CacheStore | None = None,
    cache_identity: Mapping[str, str] | None = None,
    ignore_model: bool = False,
) -> list[dict[str, Any]]:
    """Merge concept pages whose names are close and whose definitions agree.

    The merge is deterministic and bounded on six axes:

    * **Name gate and weighted signal.** The merge score is
      ``name_weight * name_similarity + (1 - name_weight) * full_similarity``,
      where *name_similarity* is the best of lexical normalized-name similarity
      and the name-only embedding cosine, and *full_similarity* is the cosine
      of the name+definition embeddings. A pair whose name similarity is below
      *name_min_similarity* cannot merge, so a shared domain-template definition
      cannot drag distinct concepts together. Two distinct acronyms never merge
      without an alias match.
    * **Deterministic aliases and types.** Normalized-key equality, reordered
      tokens, acronym/expansion pairs (including parenthetical acronyms) and
      explicit ``aliases`` fields are duplicate signals before any embedding
      is compared. Entries of different types (concept, entity, person,
      organization, standard, ...) never merge without an explicit alias.
    * **Complete-linkage clustering.** A cluster is built so every pair of its
      members clears the active threshold - not centroid attachment and not
      transitive closure. A chain of near pairs that are not near each other
      cannot absorb the pool.
    * **Local caps and guard fallback.** *max_sources* and *max_cluster_size*
      (both disabled at ``0``) bound one merged concept; a cluster over
      either cap is merged pairwise (:func:`_top_k_merge`) with pairs ranked
      within *similarity_margin* of the cluster's own best pair and a cap
      derived only from the caps. A dominant cluster (*dominant_share*), a
      collapse across the largest clusters (*collapse_share*) or a threshold
      on a stability cliff (*stability_delta*) skips the embedding merge and
      falls back to the deterministic string/alias merge.
    * **Stability.** When *stability_delta* > 0 the borderline-adjusted matrix
      is re-clustered at ``threshold * (1 - delta)`` and
      ``threshold * (1 + delta)``; a reduction that changes by more than a
      factor of two either way falls back to the string/alias merge.
    * **Cluster review.** When *review_clusters* is set and a decision model is
      configured, clusters of at least *review_min_size* concepts - largest
      first, up to *review_max_clusters* - are judged on whether their entries
      name one concept; a rejected or unjudged cluster keeps its members
      separate (fail closed).

    When embeddings are unavailable (``embedding_model == "hash"`` or provider
    creation/embedding fails), the deterministic string/alias merge runs at
    *string_threshold* (0-1 scale). When a decision model is configured
    (*decision*) and *borderline_band* > 0, up to *decision_max_pairs* eligible
    pairs in ``[threshold - borderline_band, threshold)`` are adjudicated by
    the decision model (one pair per request, cached, bounded concurrency). An
    accepted pair merges; a rejected or unavailable one stays separate (fail
    closed). Obvious pairs outside the band never cost a model call.
    """
    settings = ConceptMergeSettings(
        threshold=threshold,
        string_threshold=string_threshold,
        max_sources=max_sources,
        max_cluster_size=max_cluster_size,
        similarity_margin=similarity_margin,
        name_weight=name_weight,
        name_min_similarity=name_min_similarity,
        dominant_share=dominant_share,
        collapse_share=collapse_share,
        stability_delta=stability_delta,
        borderline_band=borderline_band,
        decision_max_pairs=decision_max_pairs,
        review_clusters=review_clusters,
        review_min_size=review_min_size,
        review_max_clusters=review_max_clusters,
    )
    execution = _execute_concept_merge(
        concepts,
        embedding_model,
        settings=settings,
        decision=decision,
        fallback_models=fallback_models,
        cache=cache,
        cache_identity=cache_identity,
        ignore_model=ignore_model,
        include_sensitivity=False,
        sweep_thresholds=None,
    )
    return execution.concepts


def diagnose_concepts_for_budget(
    concepts: list[dict[str, Any]],
    embedding_model: str,
    budget: BudgetConfig,
    *,
    decision: DecisionConfig | None = None,
    fallback_models: Sequence[str] | None = None,
    cache: CacheStore | None = None,
    cache_identity: Mapping[str, str] | None = None,
    ignore_model: bool = False,
    adjudicate: bool = True,
    sweep: Sequence[float] | None = None,
) -> ConceptMergeDiagnostics:
    """Dry-run a merge with the resolved budget and per-model profile."""
    settings = ConceptMergeSettings.from_budget(budget, embedding_model)
    return diagnose_concept_merge(
        concepts,
        embedding_model,
        threshold=settings.threshold,
        string_threshold=settings.string_threshold,
        name_weight=settings.name_weight,
        name_min_similarity=settings.name_min_similarity,
        dominant_share=settings.dominant_share,
        collapse_share=settings.collapse_share,
        stability_delta=settings.stability_delta,
        borderline_band=settings.borderline_band,
        decision_max_pairs=settings.decision_max_pairs,
        review_clusters=settings.review_clusters,
        review_min_size=settings.review_min_size,
        review_max_clusters=settings.review_max_clusters,
        max_sources=settings.max_sources,
        max_cluster_size=settings.max_cluster_size,
        similarity_margin=settings.similarity_margin,
        decision=decision,
        fallback_models=fallback_models,
        cache=cache,
        cache_identity=cache_identity,
        ignore_model=ignore_model,
        adjudicate=adjudicate,
        sweep=sweep,
    )


def diagnose_concept_merge(
    concepts: list[dict[str, Any]],
    embedding_model: str,
    *,
    threshold: float,
    string_threshold: float,
    name_weight: float = 0.5,
    name_min_similarity: float = 0.5,
    dominant_share: float = 0.5,
    collapse_share: float = 1.0,
    stability_delta: float = 0.0,
    borderline_band: float = 0.03,
    decision_max_pairs: int = 32,
    review_clusters: bool = False,
    review_min_size: int = 4,
    review_max_clusters: int = 64,
    max_sources: int = 0,
    max_cluster_size: int = 0,
    similarity_margin: float = 1.0,
    decision: DecisionConfig | None = None,
    fallback_models: Sequence[str] | None = None,
    cache: CacheStore | None = None,
    cache_identity: Mapping[str, str] | None = None,
    ignore_model: bool = False,
    adjudicate: bool = True,
    sweep: Sequence[float] | None = None,
) -> ConceptMergeDiagnostics:
    """Dry-run a concept merge and return the full calibration report.

    The report carries the pool's nearest-neighbor similarity distribution,
    eligible candidate pairs and their component scores, the clusters and what
    the guards/top-k would merge, decision-model outcomes and review queue, and
    a threshold sweep showing how the outcome moves with the threshold. Input
    concepts are never mutated.
    """
    settings = ConceptMergeSettings(
        threshold=threshold,
        string_threshold=string_threshold,
        max_sources=max_sources,
        max_cluster_size=max_cluster_size,
        similarity_margin=similarity_margin,
        name_weight=name_weight,
        name_min_similarity=name_min_similarity,
        dominant_share=dominant_share,
        collapse_share=collapse_share,
        stability_delta=stability_delta,
        borderline_band=borderline_band,
        decision_max_pairs=decision_max_pairs,
        review_clusters=review_clusters,
        review_min_size=review_min_size,
        review_max_clusters=review_max_clusters,
    )
    execution = _execute_concept_merge(
        concepts,
        embedding_model,
        settings=settings,
        decision=decision if adjudicate else None,
        fallback_models=fallback_models,
        cache=cache,
        cache_identity=cache_identity,
        ignore_model=ignore_model,
        include_sensitivity=True,
        sweep_thresholds=list(sweep) if sweep is not None else None,
    )
    return execution.diagnostics


#: Alias relations strong enough to merge entries of different types.
_CROSS_TYPE_ALIASES: Final[frozenset[AliasMatch]] = frozenset({AliasMatch.NORMALIZED_KEY, AliasMatch.EXPLICIT, AliasMatch.PARENTHETICAL_ACRONYM})

#: Words ignored when matching an acronym to a name's initials.
_ACRONYM_STOPWORDS: Final[frozenset[str]] = frozenset({"a", "an", "and", "for", "in", "of", "on", "or", "the", "to", "with"})

#: Ineligible pair score: finite scores are in [0, 1].
_INELIGIBLE_SCORE: Final[float] = -1.0

#: Cache layer and templates of a concept-merge decision verdict.
_DECISION_CACHE_LAYER: Final[str] = "decision"
_CONCEPT_MERGE_TEMPLATES: Final[tuple[str, ...]] = (
    "decision/concept_merge.md.j2",
    "decision/concept_merge_system.md.j2",
)

#: Templates of the cluster-review verdict (part of its cache identity).
_CONCEPT_CLUSTER_TEMPLATES: Final[tuple[str, ...]] = (
    "decision/concept_cluster.md.j2",
    "decision/concept_cluster_system.md.j2",
)

#: Decision calls in flight at once, mirroring source search and reference navigation.
_CONCEPT_MERGE_DECISION_CONCURRENCY: Final[int] = 8

#: Fractions of the active threshold swept by the default sensitivity report.
_DEFAULT_SWEEP_DELTAS: Final[tuple[float, ...]] = (-0.06, -0.03, 0.0, 0.03, 0.06)

#: Smallest pool for which a majority cluster counts as a mis-calibrated domain
#: cluster. In a pool of two or three, one genuine duplicate pair is already
#: the majority - the fallback targets corpus-level collapse, not a pair.
_DOMINANT_MIN_POOL: Final[int] = 8

#: Number of largest clusters whose potential reductions the collapse guard
#: compares against the pool's total potential reduction.
_COLLAPSE_TOP_CLUSTERS: Final[int] = 3


@dataclass(frozen=True)
class ConceptMergeSettings:
    """Resolved tuning for one concept merge run.

    Mirrors the ``compile.budget`` concept-merge keys. ``from_budget`` applies
    the per-embedding-model ``concept_merge_profiles`` override on top.
    """

    threshold: float
    string_threshold: float
    max_sources: int = 0
    max_cluster_size: int = 0
    similarity_margin: float = 1.0
    name_weight: float = 0.5
    name_min_similarity: float = 0.5
    dominant_share: float = 0.5
    collapse_share: float = 1.0
    stability_delta: float = 0.0
    borderline_band: float = 0.03
    decision_max_pairs: int = 32
    review_clusters: bool = False
    review_min_size: int = 4
    review_max_clusters: int = 64

    @classmethod
    def from_budget(cls, budget: BudgetConfig, embedding_model: str) -> ConceptMergeSettings:
        """Resolve the budget scalars with the model's calibration profile."""
        profile = _profile_for_model(budget, embedding_model)
        return cls(
            threshold=_first_set(profile.threshold, budget.concept_merge_threshold),
            string_threshold=_first_set(profile.string_threshold, budget.concept_string_merge_threshold),
            max_sources=_first_set(profile.max_sources, budget.concept_merge_max_sources),
            max_cluster_size=_first_set(profile.max_cluster_size, budget.concept_merge_max_cluster_size),
            similarity_margin=_first_set(profile.similarity_margin, budget.concept_merge_similarity_margin),
            name_weight=_first_set(profile.name_weight, budget.concept_merge_name_weight),
            name_min_similarity=_first_set(profile.name_min_similarity, budget.concept_merge_name_min_similarity),
            dominant_share=_first_set(profile.dominant_share, budget.concept_merge_dominant_share),
            collapse_share=_first_set(profile.collapse_share, budget.concept_merge_collapse_share),
            stability_delta=_first_set(profile.stability_delta, budget.concept_merge_stability_delta),
            borderline_band=_first_set(profile.borderline_band, budget.concept_merge_borderline_band),
            decision_max_pairs=_first_set(profile.decision_max_pairs, budget.concept_merge_decision_max_pairs),
            review_clusters=_first_set(profile.review_clusters, budget.concept_merge_review_clusters),
            review_min_size=_first_set(profile.review_min_size, budget.concept_merge_review_min_size),
            review_max_clusters=_first_set(profile.review_max_clusters, budget.concept_merge_review_max_clusters),
        )


@dataclass(frozen=True)
class ConceptPairScore:
    """One candidate pair's component scores and eligibility."""

    left: str
    right: str
    score: float
    name_similarity: float
    lexical_name_similarity: float
    embedded_name_similarity: float | None
    full_similarity: float | None
    alias: AliasMatch | None
    eligible: bool
    above_threshold: bool
    borderline: bool


@dataclass(frozen=True)
class NearestNeighborSummary:
    """Distribution of each concept's best eligible similarity to another."""

    count: int
    minimum: float | None
    p25: float | None
    median: float | None
    p75: float | None
    p90: float | None
    p95: float | None
    maximum: float | None
    mean: float | None


@dataclass(frozen=True)
class ConceptNearestNeighbor:
    """One concept's closest eligible neighbor in the pool."""

    name: str
    neighbor: str
    score: float
    name_similarity: float
    full_similarity: float | None
    alias: AliasMatch | None


@dataclass(frozen=True)
class ConceptDecisionRecord:
    """One borderline pair's decision-model outcome."""

    left: str
    right: str
    score: float
    state: str
    same_concept: bool | None
    accepted: bool
    cached: bool


@dataclass(frozen=True)
class ConceptClusterDecisionRecord:
    """One cluster's decision-model review outcome."""

    names: tuple[str, ...]
    size: int
    accepted: bool
    state: str
    cached: bool


@dataclass(frozen=True)
class ConceptClusterOutcome:
    """What the guards and top-k merge would do with one multi-member cluster."""

    names: tuple[str, ...]
    size: int
    sources: int
    outcome: str
    merged_pairs: int
    total_pairs: int
    guard: str
    merged_groups: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class ThresholdSensitivityEntry:
    """The merge outcome at one swept threshold (no decision calls)."""

    threshold: float
    strategy: str
    cluster_count: int
    largest_cluster: int
    largest_share: float
    dominant: bool
    merged_concepts: int
    removed: int
    guard_refusals: int


@dataclass(frozen=True)
class ConceptMergeDiagnostics:
    """Complete dry-run report of a concept merge."""

    embedding_model: str
    strategy: MergeStrategy
    pool_size: int
    settings: ConceptMergeSettings
    nearest_neighbor: NearestNeighborSummary
    nearest_neighbors: tuple[ConceptNearestNeighbor, ...]
    candidate_pairs: tuple[ConceptPairScore, ...]
    decisions: tuple[ConceptDecisionRecord, ...] = ()
    review_queue: tuple[ConceptDecisionRecord, ...] = ()
    cluster_decisions: tuple[ConceptClusterDecisionRecord, ...] = ()
    clusters: tuple[ConceptClusterOutcome, ...] = ()
    fallback_reason: str = ""
    dominant: bool = False
    largest_cluster: int = 0
    largest_cluster_share: float = 0.0
    merged_names: tuple[str, ...] = ()
    removed: int = 0
    threshold_sensitivity: tuple[ThresholdSensitivityEntry, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable report."""
        return asdict(self)

    def to_json(self) -> str:
        """Pretty-printed JSON report."""
        return json.dumps(self.to_dict(), indent=2, default=str)


@dataclass(frozen=True)
class _ConceptFeatures:
    """Precomputed deterministic name/type features of one concept."""

    name: str
    norm: str
    tokens: tuple[str, ...]
    type_key: str
    type_label: str
    explicit_aliases: frozenset[str]
    parentheticals: frozenset[str]
    acronym_tokens: frozenset[str]
    initials: str
    is_acronym: bool


@dataclass(frozen=True)
class _MergeExecution:
    """Internal result: merged concepts plus the diagnostics of how it happened."""

    concepts: list[dict[str, Any]]
    diagnostics: ConceptMergeDiagnostics


@dataclass(frozen=True)
class _MergePlan:
    """What the merge strategy actually did with the pool."""

    strategy: MergeStrategy
    result: list[dict[str, Any]]
    outcomes: list[ConceptClusterOutcome]
    decisions: list[ConceptDecisionRecord]
    review_queue: list[ConceptDecisionRecord]
    fallback_reason: str = ""
    cluster_decisions: tuple[ConceptClusterDecisionRecord, ...] = ()


class _ThreadLocalConceptMergeAgents:
    """One concept-merge agent per model per worker thread, reused across pairs."""

    def __init__(self, config: DecisionConfig) -> None:
        self._config = config
        self._local = threading.local()

    def __call__(self, model_string: str) -> ConceptMergeAgent:
        agents: dict[str, ConceptMergeAgent] | None = getattr(self._local, "agents", None)
        if agents is None:
            agents = {}
            self._local.agents = agents
        agent = agents.get(model_string)
        if agent is None:
            agent = ConceptMergeAgent(model_string=model_string, timeout=self._config.timeout, retries=0)
            agents[model_string] = agent
        return agent


class _ThreadLocalConceptClusterAgents:
    """One cluster-review agent per model per worker thread, reused across clusters."""

    def __init__(self, config: DecisionConfig) -> None:
        self._config = config
        self._local = threading.local()

    def __call__(self, model_string: str) -> ConceptClusterAgent:
        agents: dict[str, ConceptClusterAgent] | None = getattr(self._local, "agents", None)
        if agents is None:
            agents = {}
            self._local.agents = agents
        agent = agents.get(model_string)
        if agent is None:
            agent = ConceptClusterAgent(model_string=model_string, timeout=self._config.timeout, retries=0)
            agents[model_string] = agent
        return agent


def _profile_for_model(budget: BudgetConfig, embedding_model: str) -> ConceptMergeProfile:
    """The calibration profile whose key matches *embedding_model*, or empty.

    A key matches the full model string or its slug after the provider
    separator (``ollama/embeddinggemma:440m`` -> ``embeddinggemma:440m``),
    case-insensitively. First matching key wins in declaration order.
    """
    profiles = budget.concept_merge_profiles
    if not profiles:
        return ConceptMergeProfile()
    candidates = {embedding_model.casefold()}
    if "/" in embedding_model:
        candidates.add(embedding_model.split("/", 1)[1].casefold())
    for key, profile in profiles.items():
        if key.casefold() in candidates:
            return profile
    return ConceptMergeProfile()


def _first_set[T](value: T | None, fallback: T) -> T:
    """*value* when set, else *fallback* (0 is a set value, not unset)."""
    return fallback if value is None else value


def _execute_concept_merge(
    concepts: list[dict[str, Any]],
    embedding_model: str,
    *,
    settings: ConceptMergeSettings,
    decision: DecisionConfig | None,
    fallback_models: Sequence[str] | None,
    cache: CacheStore | None,
    cache_identity: Mapping[str, str] | None,
    ignore_model: bool,
    include_sensitivity: bool,
    sweep_thresholds: Sequence[float] | None,
) -> _MergeExecution:
    """Run the merge and build its diagnostics in one deterministic pass."""
    pool_size = len(concepts)
    if pool_size < 2:
        diagnostics = ConceptMergeDiagnostics(
            embedding_model=embedding_model,
            strategy=MergeStrategy.STRING,
            pool_size=pool_size,
            settings=settings,
            nearest_neighbor=_summarize_values([]),
            nearest_neighbors=(),
            candidate_pairs=(),
            merged_names=tuple(str(c.get("name", "")) for c in concepts),
        )
        return _MergeExecution(concepts=list(concepts), diagnostics=diagnostics)

    ordered = sorted(concepts, key=_merge_sort_key)
    features = [_concept_features(concept) for concept in ordered]
    definitions = [_concept_definition_text(concept) for concept in ordered]
    name_vecs, full_vecs = _embed_concept_vectors(ordered, embedding_model)
    embedding_available = name_vecs is not None and full_vecs is not None
    strategy = MergeStrategy.EMBEDDING if embedding_available else MergeStrategy.STRING
    scores = _build_score_matrix(features, name_vecs, full_vecs, strategy, settings)
    active_threshold = settings.threshold if embedding_available else settings.string_threshold
    report_threshold = active_threshold
    report_band = settings.borderline_band if embedding_available else 0.0

    clusters = _similarity_clusters(pool_size, scores, active_threshold)
    largest = max((len(members) for members in clusters.values()), default=0)
    largest_share = largest / pool_size if pool_size else 0.0
    dominant = _is_dominant(largest, pool_size, settings.dominant_share)

    string_matrix: list[list[float]] | None = None
    string_clusters: dict[int, list[int]] | None = None

    def _ensure_string_merge() -> tuple[list[list[float]], dict[int, list[int]]]:
        nonlocal string_matrix, string_clusters
        if string_matrix is None:
            string_matrix = _build_score_matrix(features, None, None, MergeStrategy.STRING, settings)
        if string_clusters is None:
            string_clusters = _similarity_clusters(pool_size, string_matrix, settings.string_threshold)
        return string_matrix, string_clusters

    plan = _run_merge_plan(
        ordered,
        features,
        definitions,
        embedding_available=embedding_available,
        scores=scores,
        clusters=clusters,
        largest=largest,
        largest_share=largest_share,
        dominant=dominant,
        settings=settings,
        decision=decision,
        fallback_models=fallback_models,
        cache=cache,
        cache_identity=cache_identity,
        ignore_model=ignore_model,
        ensure_string_merge=_ensure_string_merge,
    )
    candidates = _candidate_pair_report(
        pool_size,
        features,
        name_vecs,
        full_vecs,
        scores,
        embedding_available=embedding_available,
        settings=settings,
        report_threshold=report_threshold,
        report_band=report_band,
    )
    neighbors, neighbor_summary = _nearest_neighbors(
        features,
        name_vecs,
        full_vecs,
        scores,
        strategy,
        settings,
        report_threshold,
        report_band,
    )
    sensitivity: tuple[ThresholdSensitivityEntry, ...] = ()
    if include_sensitivity:
        sensitivity = _threshold_sensitivity(
            ordered,
            features,
            name_vecs,
            full_vecs,
            scores,
            embedding_available=embedding_available,
            settings=settings,
            sweep_thresholds=sweep_thresholds,
            ensure_string_merge=_ensure_string_merge,
        )
    diagnostics = ConceptMergeDiagnostics(
        embedding_model=embedding_model,
        strategy=plan.strategy,
        pool_size=pool_size,
        settings=settings,
        nearest_neighbor=neighbor_summary,
        nearest_neighbors=tuple(neighbors),
        candidate_pairs=tuple(candidates),
        decisions=tuple(plan.decisions),
        review_queue=tuple(plan.review_queue),
        cluster_decisions=tuple(plan.cluster_decisions),
        clusters=tuple(plan.outcomes),
        fallback_reason=plan.fallback_reason,
        dominant=dominant and embedding_available,
        largest_cluster=largest,
        largest_cluster_share=largest_share,
        merged_names=tuple(str(concept.get("name", "")) for concept in plan.result),
        removed=pool_size - len(plan.result),
        threshold_sensitivity=sensitivity,
    )
    return _MergeExecution(concepts=plan.result, diagnostics=diagnostics)


def _merge_sort_key(concept: dict[str, Any]) -> tuple[str, str, str, tuple[str, ...], tuple[str, ...]]:
    """Permutation-invariant order for the merge: normalized key, then content.

    The tie-breakers make the order total over the fields the merge reads, so
    two runs over the same pool in different input orders sort identically.
    """
    sources = concept.get("sources") or []
    definitions = concept.get("definitions") or []
    return (
        normalize_concept_key(str(concept.get("name", ""))),
        str(concept.get("name", "")),
        _concept_embed_text(concept),
        tuple(sorted(str(source) for source in sources)),
        tuple(str(definition) for definition in definitions),
    )


def _concept_definition_text(concept: dict[str, Any]) -> str:
    """All definitions of a concept joined, for decision-model adjudication."""
    defs = concept.get("definitions") or concept.get("definition")
    if isinstance(defs, list):
        return "\n".join(str(d) for d in defs if str(d).strip())
    if isinstance(defs, str):
        return defs
    return ""


def _concept_features(concept: dict[str, Any]) -> _ConceptFeatures:
    """Precompute name, alias and type features for one concept."""
    name = str(concept.get("name", ""))
    norm = normalize_concept_key(name)
    word_tokens = tuple(norm.split())
    tokens = tuple(sorted(word_tokens))
    kind = str(concept.get("kind") or "concept").strip().casefold() or "concept"
    type_name = str(concept.get("type") or "").strip().casefold()
    type_label = f"{kind}:{type_name}" if type_name else kind
    raw_aliases = concept.get("aliases") or concept.get("alias")
    aliases: list[str] = []
    if isinstance(raw_aliases, str):
        aliases.append(raw_aliases)
    elif isinstance(raw_aliases, (list, tuple, set, frozenset)):
        aliases.extend(str(alias) for alias in raw_aliases)
    explicit = frozenset(normalize_concept_key(alias) for alias in aliases if normalize_concept_key(alias))
    parentheticals = frozenset(normalize_concept_key(acro) for acro in parenthetical_acronyms(name) if normalize_concept_key(acro))
    is_acronym = _looks_like_acronym(name)
    acronym_tokens = frozenset({normalize_concept_key(name)} if is_acronym else set())
    initials = _initials(word_tokens)
    return _ConceptFeatures(
        name=name,
        norm=norm,
        tokens=tokens,
        type_key=type_label,
        type_label=kind if not type_name else f"{kind}/{type_name}",
        explicit_aliases=explicit,
        parentheticals=parentheticals,
        acronym_tokens=acronym_tokens,
        initials=initials,
        is_acronym=is_acronym,
    )


def _looks_like_acronym(name: str) -> bool:
    """Whether a raw name is a single all-alphabetic acronym-shaped token."""
    token = name.strip()
    if not token or not token.isalpha() or not (2 <= len(token) <= 8):
        return False
    letters = [char for char in token if char.isalpha()]
    if not letters:
        return False
    return sum(char.isupper() for char in letters) / len(letters) >= 0.6


def _initials(tokens: tuple[str, ...]) -> str:
    """Initial letters of the significant words of a normalized name, in order."""
    significant = [token for token in tokens if token not in _ACRONYM_STOPWORDS]
    return "".join(token[0] for token in significant if token and token[0].isalpha())


def _build_score_matrix(
    features: list[_ConceptFeatures],
    name_vecs: list[list[float]] | None,
    full_vecs: list[list[float]] | None,
    strategy: MergeStrategy,
    settings: ConceptMergeSettings,
) -> list[list[float]]:
    """Symmetric pair-score matrix; ineligible pairs hold _INELIGIBLE_SCORE."""
    n = len(features)
    matrix = [[_INELIGIBLE_SCORE] * n for _ in range(n)]
    for index in range(n):
        matrix[index][index] = 1.0
    for i in range(n):
        left = features[i]
        name_i = name_vecs[i] if name_vecs is not None else None
        full_i = full_vecs[i] if full_vecs is not None else None
        for j in range(i + 1, n):
            right = features[j]
            name_j = name_vecs[j] if name_vecs is not None else None
            full_j = full_vecs[j] if full_vecs is not None else None
            score = _matrix_score(left, right, name_i, name_j, full_i, full_j, strategy, settings)
            matrix[i][j] = score
            matrix[j][i] = score
    return matrix


def _matrix_score(
    left: _ConceptFeatures,
    right: _ConceptFeatures,
    name_vec_left: list[float] | None,
    name_vec_right: list[float] | None,
    full_vec_left: list[float] | None,
    full_vec_right: list[float] | None,
    strategy: MergeStrategy,
    settings: ConceptMergeSettings,
) -> float:
    """Effective pair similarity in [0, 1], or _INELIGIBLE_SCORE."""
    alias = _alias_match(left, right)
    if not _pair_allowed(left, right, alias):
        return _INELIGIBLE_SCORE
    if alias is not None:
        return 1.0
    lexical = similarity(left.norm, right.norm) / 100.0
    if strategy is MergeStrategy.STRING or name_vec_left is None or full_vec_left is None:
        return lexical
    if name_vec_right is None or full_vec_right is None:
        return lexical
    name_cosine = _clamp01(cosine(name_vec_left, name_vec_right))
    name_similarity = max(lexical, name_cosine)
    if name_similarity < settings.name_min_similarity:
        return _INELIGIBLE_SCORE
    full_cosine = _clamp01(cosine(full_vec_left, full_vec_right))
    return settings.name_weight * name_similarity + (1.0 - settings.name_weight) * full_cosine


def _nearest_neighbors(
    features: list[_ConceptFeatures],
    name_vecs: list[list[float]] | None,
    full_vecs: list[list[float]] | None,
    scores: list[list[float]],
    strategy: MergeStrategy,
    settings: ConceptMergeSettings,
    report_threshold: float,
    report_band: float,
) -> tuple[list[ConceptNearestNeighbor], NearestNeighborSummary]:
    """Each concept's best eligible neighbor and the distribution summary."""
    n = len(features)
    neighbors: list[ConceptNearestNeighbor] = []
    for i in range(n):
        best_j = -1
        best_score = _INELIGIBLE_SCORE
        for j in range(n):
            if i == j:
                continue
            if scores[i][j] > best_score:
                best_score = scores[i][j]
                best_j = j
        if best_j < 0 or best_score <= _INELIGIBLE_SCORE:
            continue
        detail = _pair_detail(i, best_j, features, name_vecs, full_vecs, strategy, settings, report_threshold, report_band)
        neighbors.append(
            ConceptNearestNeighbor(
                name=features[i].name,
                neighbor=features[best_j].name,
                score=best_score,
                name_similarity=detail.name_similarity,
                full_similarity=detail.full_similarity,
                alias=detail.alias,
            )
        )
    values = sorted(neighbor.score for neighbor in neighbors)
    return neighbors, _summarize_values(values)


def _summarize_values(values: list[float]) -> NearestNeighborSummary:
    """Count, range, mean and percentiles of a sorted score list."""
    if not values:
        return NearestNeighborSummary(count=0, minimum=None, p25=None, median=None, p75=None, p90=None, p95=None, maximum=None, mean=None)
    return NearestNeighborSummary(
        count=len(values),
        minimum=values[0],
        p25=_percentile(values, 0.25),
        median=_percentile(values, 0.50),
        p75=_percentile(values, 0.75),
        p90=_percentile(values, 0.90),
        p95=_percentile(values, 0.95),
        maximum=values[-1],
        mean=sum(values) / len(values),
    )


def _percentile(sorted_values: list[float], quantile: float) -> float:
    """Linear-interpolated percentile of a non-empty sorted list."""
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = (len(sorted_values) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (position - lower)


def _embed_concept_vectors(
    ordered: list[dict[str, Any]],
    embedding_model: str,
) -> tuple[list[list[float]] | None, list[list[float]] | None]:
    """Name vectors and name+definition vectors, or (None, None) on failure."""
    if not embedding_model or embedding_model == "hash":
        return None, None
    try:
        provider = make_provider(embedding_model)
        name_texts = [str(concept.get("name", "")) for concept in ordered]
        full_texts = [_concept_embed_text(concept) for concept in ordered]
        unique_texts: list[str] = []
        seen_texts: set[str] = set()
        for name_text, full_text in zip(name_texts, full_texts, strict=True):
            for text in (name_text, full_text):
                if text not in seen_texts:
                    seen_texts.add(text)
                    unique_texts.append(text)
        embedded = {text: provider.embed(text) for text in unique_texts}
        return [embedded[text] for text in name_texts], [embedded[text] for text in full_texts]
    except Exception as exc:  # ponytail: provider errors vary widely
        logger.warning(
            "Embedding merge disabled (%s); falling back to string similarity: %s",
            embedding_model,
            exc,
        )
        return None, None


def _concept_embed_text(concept: dict[str, Any]) -> str:
    """Build the text to embed for a concept: name + first definition.

    Embedding the definition alongside the name catches surface-variant
    duplicates (e.g. ``"MTD"`` <-> ``"Mean Temporal Distance"``) whose
    definitions reveal they are the same concept. The separate name embedding
    and the name gate keep that same definition from dominating the signal.
    """
    name = concept.get("name", "")
    defs = concept.get("definitions") or concept.get("definition")
    first_def = ""
    if isinstance(defs, list) and defs:
        first_def = str(defs[0])
    elif isinstance(defs, str):
        first_def = defs
    combined = f"{name}. {first_def}".strip(". ")
    return combined or str(name)


def _candidate_pair_report(
    pool_size: int,
    features: list[_ConceptFeatures],
    name_vecs: list[list[float]] | None,
    full_vecs: list[list[float]] | None,
    scores: list[list[float]],
    *,
    embedding_available: bool,
    settings: ConceptMergeSettings,
    report_threshold: float,
    report_band: float,
) -> list[ConceptPairScore]:
    """Eligible pairs at or near the threshold, strongest first."""
    report_strategy = MergeStrategy.EMBEDDING if embedding_available else MergeStrategy.STRING
    floor = report_threshold - report_band
    candidates: list[ConceptPairScore] = []
    for i in range(pool_size):
        for j in range(i + 1, pool_size):
            score = scores[i][j]
            if not math.isfinite(score) or score < floor:
                continue
            candidates.append(_pair_detail(i, j, features, name_vecs, full_vecs, report_strategy, settings, report_threshold, report_band))
    candidates.sort(key=lambda pair: (-pair.score, pair.left, pair.right))
    return candidates


def _pair_detail(
    i: int,
    j: int,
    features: list[_ConceptFeatures],
    name_vecs: list[list[float]] | None,
    full_vecs: list[list[float]] | None,
    strategy: MergeStrategy,
    settings: ConceptMergeSettings,
    report_threshold: float,
    report_band: float,
) -> ConceptPairScore:
    """Recompute the full component score of one pair for the report."""
    left = features[i]
    right = features[j]
    alias = _alias_match(left, right)
    allowed = _pair_allowed(left, right, alias)
    lexical = similarity(left.norm, right.norm) / 100.0
    embedded_name: float | None = None
    full_similarity: float | None = None
    if strategy is MergeStrategy.EMBEDDING and name_vecs is not None and full_vecs is not None:
        embedded_name = _clamp01(cosine(name_vecs[i], name_vecs[j]))
        full_similarity = _clamp01(cosine(full_vecs[i], full_vecs[j]))
        name_similarity = max(lexical, embedded_name)
    else:
        name_similarity = lexical
    if alias is not None:
        eligible = allowed
        score = 1.0 if eligible else 0.0
    elif strategy is MergeStrategy.EMBEDDING and full_similarity is not None:
        eligible = allowed and name_similarity >= settings.name_min_similarity
        score = settings.name_weight * name_similarity + (1.0 - settings.name_weight) * full_similarity
    else:
        eligible = allowed
        score = lexical
    above = eligible and score >= report_threshold
    borderline = eligible and report_band > 0.0 and report_threshold - report_band <= score < report_threshold
    return ConceptPairScore(
        left=left.name,
        right=right.name,
        score=score,
        name_similarity=name_similarity,
        lexical_name_similarity=lexical,
        embedded_name_similarity=embedded_name,
        full_similarity=full_similarity,
        alias=alias,
        eligible=eligible,
        above_threshold=above,
        borderline=borderline,
    )


def _alias_match(left: _ConceptFeatures, right: _ConceptFeatures) -> AliasMatch | None:
    """Deterministic alias relation between two concepts, or None.

    Checked before embeddings: normalized-key equality, explicit aliases,
    reordered tokens, parenthetical acronyms and acronym/initials expansions.
    """
    if left.norm and left.norm == right.norm:
        return AliasMatch.NORMALIZED_KEY
    if (left.explicit_aliases and (right.norm in left.explicit_aliases or bool(left.explicit_aliases & right.explicit_aliases))) or (
        right.explicit_aliases and left.norm in right.explicit_aliases
    ):
        return AliasMatch.EXPLICIT
    if left.tokens and left.tokens == right.tokens:
        return AliasMatch.REORDERED_WORDS
    for acronym in left.parentheticals:
        if acronym and (acronym in (right.norm, right.initials) or acronym in right.acronym_tokens):
            return AliasMatch.PARENTHETICAL_ACRONYM
    for acronym in right.parentheticals:
        if acronym and (acronym in (left.norm, left.initials) or acronym in left.acronym_tokens):
            return AliasMatch.PARENTHETICAL_ACRONYM
    for acronym in left.acronym_tokens:
        if acronym and acronym in (right.norm, right.initials):
            return AliasMatch.ACRONYM
    for acronym in right.acronym_tokens:
        if acronym and acronym in (left.norm, left.initials):
            return AliasMatch.ACRONYM
    return None


def _pair_allowed(left: _ConceptFeatures, right: _ConceptFeatures, alias: AliasMatch | None) -> bool:
    """Whether two entries may merge at all: type rules and acronym guard."""
    if alias is not None:
        if left.type_key == right.type_key:
            return True
        return alias in _CROSS_TYPE_ALIASES
    if left.type_key != right.type_key:
        return False
    return not (left.is_acronym and right.is_acronym)


def _clamp01(value: float) -> float:
    """Clamp a cosine into [0, 1] for the combined score."""
    return max(0.0, min(1.0, value))


def _run_merge_plan(
    ordered: list[dict[str, Any]],
    features: list[_ConceptFeatures],
    definitions: list[str],
    *,
    embedding_available: bool,
    scores: list[list[float]],
    clusters: dict[int, list[int]],
    largest: int,
    largest_share: float,
    dominant: bool,
    settings: ConceptMergeSettings,
    decision: DecisionConfig | None,
    fallback_models: Sequence[str] | None,
    cache: CacheStore | None,
    cache_identity: Mapping[str, str] | None,
    ignore_model: bool,
    ensure_string_merge: Callable[[], tuple[list[list[float]], dict[int, list[int]]]],
) -> _MergePlan:
    """Pick the strategy (embedding, string, dominant or guard fallback) and apply it."""
    pool_size = len(ordered)
    if embedding_available and dominant:
        logger.warning(
            "Concept merge: largest cluster holds %d of %d concepts (%.0f%%) - the similarity threshold is matching a domain "
            "rather than a concept; skipping embedding merge and falling back to string/alias merge (raise "
            "concept_merge_threshold for this embedding model or configure a concept_merge_profiles entry)",
            largest,
            pool_size,
            100.0 * largest_share,
        )
        fallback_matrix, fallback_clusters = ensure_string_merge()
        result, outcomes = _plan_merge_groups(
            ordered,
            fallback_clusters,
            max_sources=settings.max_sources,
            max_cluster_size=settings.max_cluster_size,
            similarity_margin=settings.similarity_margin,
            pair_similarity=_matrix_group_similarity(fallback_matrix),
        )
        if len(result) < pool_size:
            logger.info(
                "String fallback merge: %d → %d concepts (string_threshold=%.2f, dominant cluster skipped)",
                pool_size,
                len(result),
                settings.string_threshold,
            )
        return _MergePlan(MergeStrategy.DOMINANT_FALLBACK, result, outcomes, [], [], "dominant")

    strategy = MergeStrategy.EMBEDDING if embedding_available else MergeStrategy.STRING
    adjusted = scores
    decisions: list[ConceptDecisionRecord] = []
    review_queue: list[ConceptDecisionRecord] = []
    if strategy is MergeStrategy.EMBEDDING:
        adjusted, decisions, review_queue = _adjudicate_borderline(
            features,
            definitions,
            scores,
            threshold=settings.threshold,
            settings=settings,
            decision=decision,
            fallback_models=fallback_models,
            cache=cache,
            cache_identity=cache_identity,
            ignore_model=ignore_model,
        )
        if any(record.accepted for record in decisions):
            clusters = _similarity_clusters(pool_size, adjusted, settings.threshold)
    fallback_reason = ""
    if strategy is MergeStrategy.EMBEDDING:
        reduction_total = _potential_reduction(clusters)
        reductions = sorted((len(members) - 1 for members in clusters.values() if len(members) > 1), reverse=True)
        top_three = sum(reductions[:_COLLAPSE_TOP_CLUSTERS])
        top_share = top_three / reduction_total if reduction_total > 0 else 0.0
        if settings.collapse_share < 1.0 and reduction_total > 0 and top_share > settings.collapse_share:
            logger.warning(
                "Concept merge: three largest clusters hold %d of %d potential reductions (%.0f%% > %.0f%%) - "
                "the similarity threshold is matching a domain rather than a concept; skipping embedding merge "
                "and falling back to string/alias merge (raise concept_merge_threshold for this embedding model "
                "or configure a concept_merge_profiles entry)",
                top_three,
                reduction_total,
                100.0 * top_share,
                100.0 * settings.collapse_share,
            )
            fallback_reason = "collapse_share"
        elif settings.stability_delta > 0.0:
            delta = settings.stability_delta
            low_threshold = round(max(0.0, min(1.0, settings.threshold * (1.0 - delta))), 4)
            high_threshold = round(max(0.0, min(1.0, settings.threshold * (1.0 + delta))), 4)
            removed_low = _potential_reduction(_similarity_clusters(pool_size, adjusted, low_threshold))
            removed_high = _potential_reduction(_similarity_clusters(pool_size, adjusted, high_threshold))
            if removed_high < 0.5 * reduction_total or removed_low > 2.0 * reduction_total:
                logger.warning(
                    "Concept merge: threshold %.2f sits on a stability cliff (potential reductions: %d at %.4f, "
                    "%d at %.2f, %d at %.4f) - skipping embedding merge and falling back to string/alias merge",
                    settings.threshold,
                    removed_low,
                    low_threshold,
                    reduction_total,
                    settings.threshold,
                    removed_high,
                    high_threshold,
                )
                fallback_reason = "stability"
    if fallback_reason:
        fallback_matrix, fallback_clusters = ensure_string_merge()
        result, outcomes = _plan_merge_groups(
            ordered,
            fallback_clusters,
            max_sources=settings.max_sources,
            max_cluster_size=settings.max_cluster_size,
            similarity_margin=settings.similarity_margin,
            pair_similarity=_matrix_group_similarity(fallback_matrix),
        )
        if len(result) < pool_size:
            logger.info(
                "String fallback merge: %d → %d concepts (string_threshold=%.2f, %s triggered)",
                pool_size,
                len(result),
                settings.string_threshold,
                fallback_reason,
            )
        return _MergePlan(MergeStrategy.GUARD_FALLBACK, result, outcomes, [], [], fallback_reason)
    vetoed: set[int] = set()
    cluster_decisions: tuple[ConceptClusterDecisionRecord, ...] = ()
    if strategy is MergeStrategy.EMBEDDING:
        vetoed, cluster_decisions = _review_clusters(
            features,
            definitions,
            clusters,
            settings=settings,
            decision=decision,
            fallback_models=fallback_models,
            cache=cache,
            cache_identity=cache_identity,
            ignore_model=ignore_model,
        )
    result, outcomes = _plan_merge_groups(
        ordered,
        clusters,
        max_sources=settings.max_sources,
        max_cluster_size=settings.max_cluster_size,
        similarity_margin=settings.similarity_margin,
        pair_similarity=_matrix_group_similarity(adjusted),
        vetoed=vetoed,
    )
    if len(result) < pool_size:
        label = "Embedding merge" if strategy is MergeStrategy.EMBEDDING else "String merge"
        logger.info(
            "%s: %d → %d concepts (threshold=%.2f, largest=%d/%d, decisions accepted=%d rejected=%d unavailable=%d)",
            label,
            pool_size,
            len(result),
            settings.threshold if strategy is MergeStrategy.EMBEDDING else settings.string_threshold,
            largest,
            pool_size,
            sum(1 for record in decisions if record.accepted),
            sum(1 for record in decisions if record.state == DecisionState.ANSWERED.value and not record.accepted),
            sum(1 for record in decisions if record.state == DecisionState.UNAVAILABLE.value),
        )
    return _MergePlan(strategy, result, outcomes, decisions, review_queue, "", cluster_decisions)


def _adjudicate_borderline(
    features: list[_ConceptFeatures],
    definitions: list[str],
    scores: list[list[float]],
    *,
    threshold: float,
    settings: ConceptMergeSettings,
    decision: DecisionConfig | None,
    fallback_models: Sequence[str] | None,
    cache: CacheStore | None,
    cache_identity: Mapping[str, str] | None,
    ignore_model: bool,
) -> tuple[list[list[float]], list[ConceptDecisionRecord], list[ConceptDecisionRecord]]:
    """Ask the decision model about borderline pairs in a bounded band.

    Only eligible pairs with threshold - band <= score < threshold are
    candidates; at most decision_max_pairs (highest score first) are asked,
    one pair per request, concurrently bounded. Answers are cached in the
    decision layer. An accepted pair is promoted to a full similarity; every
    rejected or unjudged pair stays below the threshold (fail closed).
    """
    if decision is None or settings.borderline_band <= 0.0 or settings.decision_max_pairs <= 0 or decision.resolved_model() is None:
        return scores, [], []
    selected = _borderline_candidates(len(features), scores, threshold, settings.borderline_band, settings.decision_max_pairs)
    if not selected:
        return scores, [], []
    identity = _decision_identity(decision, cache_identity, ignore_model)
    adjusted = [list(row) for row in scores]
    records: dict[tuple[int, int], ConceptDecisionRecord] = {}
    pending: list[tuple[int, int]] = []
    deps_by_pair: dict[tuple[int, int], dict[str, str]] = {}
    for score, i, j in selected:
        deps = _decision_deps(features, definitions, i, j, identity)
        deps_by_pair[(i, j)] = deps
        cached = cache.get_dict(_DECISION_CACHE_LAYER, deps) if cache is not None else None
        if isinstance(cached, dict) and isinstance(cached.get("same_concept"), bool):
            hit = ConceptMergeOutcome(state=DecisionState.ANSWERED, same_concept=bool(cached["same_concept"]))
            records[(i, j)] = _decision_record(features, i, j, score, hit, cached=True)
        else:
            pending.append((i, j))
    outcomes = _run_decision_pool(pending, features, definitions, decision, fallback_models)
    accepted = 0
    rejected = 0
    unavailable = 0
    for score, i, j in selected:
        record = records.get((i, j))
        if record is None:
            outcome = outcomes.get((i, j))
            record = _decision_record(features, i, j, score, outcome)
            records[(i, j)] = record
            if cache is not None and outcome is not None and outcome.state is DecisionState.ANSWERED and outcome.same_concept is not None:
                cache.set(_DECISION_CACHE_LAYER, deps_by_pair[(i, j)], {"same_concept": bool(outcome.same_concept)})
        if record.accepted:
            accepted += 1
            adjusted[i][j] = 1.0
            adjusted[j][i] = 1.0
        elif record.state == DecisionState.ANSWERED.value:
            rejected += 1
        else:
            unavailable += 1
    ordered_records = [records[(i, j)] for _score, i, j in selected]
    review_queue = [record for record in ordered_records if not record.accepted]
    if ordered_records:
        logger.info(
            "Concept merge decision model: %d borderline pair(s) judged - %d accepted, %d rejected, %d unavailable",
            len(ordered_records),
            accepted,
            rejected,
            unavailable,
        )
    if unavailable:
        logger.warning(
            "Concept merge: decision model unavailable for %d borderline pair(s) - keeping them separate",
            unavailable,
        )
    return adjusted, ordered_records, review_queue


def _borderline_candidates(
    pool_size: int,
    scores: list[list[float]],
    threshold: float,
    band: float,
    max_pairs: int,
) -> list[tuple[float, int, int]]:
    """Eligible pairs in [threshold - band, threshold), closest first."""
    floor = threshold - band
    candidates: list[tuple[float, int, int]] = []
    for i in range(pool_size):
        for j in range(i + 1, pool_size):
            score = scores[i][j]
            if math.isfinite(score) and floor <= score < threshold:
                candidates.append((score, i, j))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    return candidates[:max_pairs]


def _decision_identity(
    decision: DecisionConfig,
    cache_identity: Mapping[str, str] | None,
    ignore_model: bool,
) -> dict[str, str]:
    """The non-text cache identity of a concept-merge verdict."""
    identity = dict(cache_identity) if cache_identity is not None else concept_merge_cache_identity(decision, ignore_model=ignore_model)
    if "prompt" not in identity:
        identity["prompt"] = concept_merge_prompt_identity()
    model = decision.resolved_model()
    if model and not ignore_model and MetadataField.MODEL.value not in identity:
        identity[MetadataField.MODEL.value] = model
    return identity


def concept_merge_cache_identity(decision: DecisionConfig | None, *, ignore_model: bool) -> dict[str, str]:
    """The non-text half of a concept-merge verdict's cache key."""
    identity = {"prompt": concept_merge_prompt_identity()}
    model = decision.resolved_model() if decision is not None else None
    if model and not ignore_model:
        identity[MetadataField.MODEL.value] = model
    return identity


def concept_merge_prompt_identity() -> str:
    """A hash of the concept-merge decision templates (part of the cache key)."""
    loader = get_template_loader()
    parts: list[str] = []
    for template in _CONCEPT_MERGE_TEMPLATES:
        try:
            parts.append(loader.get_text(template))
        except FileNotFoundError:
            parts.append(template)
    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()[:16]


def _decision_deps(
    features: list[_ConceptFeatures],
    definitions: list[str],
    i: int,
    j: int,
    identity: Mapping[str, str],
) -> dict[str, str]:
    """Cache deps of one concept-pair verdict."""
    return {
        "question": "concept_merge",
        "left": _entry_digest(features[i], definitions[i]),
        "right": _entry_digest(features[j], definitions[j]),
        **identity,
    }


def _run_decision_pool(
    pending: list[tuple[int, int]],
    features: list[_ConceptFeatures],
    definitions: list[str],
    decision: DecisionConfig,
    fallback_models: Sequence[str] | None,
) -> dict[tuple[int, int], ConceptMergeOutcome]:
    """Ask the decision model about pending pairs with bounded concurrency.

    The first unavailable answer stops new submissions; calls already in
    flight finish and their answered verdicts are kept.
    """
    outcomes: dict[tuple[int, int], ConceptMergeOutcome] = {}
    if not pending:
        return outcomes
    factory = _ThreadLocalConceptMergeAgents(decision)
    workers = min(_CONCEPT_MERGE_DECISION_CONCURRENCY, len(pending))
    failed = False
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="concept-merge-decision") as pool:
        in_flight: dict[Future[ConceptMergeOutcome], tuple[int, int]] = {}
        next_index = 0

        def submit_next() -> None:
            nonlocal next_index
            i, j = pending[next_index]
            future = pool.submit(
                decide_concept_merge,
                decision,
                name_a=features[i].name,
                name_b=features[j].name,
                definition_a=definitions[i],
                definition_b=definitions[j],
                type_a=features[i].type_label,
                type_b=features[j].type_label,
                fallback_models=fallback_models,
                agent_factory=factory,
            )
            in_flight[future] = (i, j)
            next_index += 1

        for _ in range(workers):
            submit_next()
        while in_flight and not failed:
            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in done:
                pair_key = in_flight.pop(future)
                outcome = future.result()
                outcomes[pair_key] = outcome
                if outcome.state is DecisionState.UNAVAILABLE:
                    failed = True
                    break
            while not failed and len(in_flight) < workers and next_index < len(pending):
                submit_next()
    return outcomes


def _decision_record(
    features: list[_ConceptFeatures],
    i: int,
    j: int,
    score: float,
    outcome: ConceptMergeOutcome | None,
    *,
    cached: bool = False,
) -> ConceptDecisionRecord:
    """One record from a verdict, cache hit or unjudged outcome."""
    if cached:
        verdict = None if outcome is None or outcome.same_concept is None else bool(outcome.same_concept)
        return ConceptDecisionRecord(
            left=features[i].name,
            right=features[j].name,
            score=score,
            state=DecisionState.ANSWERED.value,
            same_concept=verdict,
            accepted=verdict is True,
            cached=True,
        )
    if outcome is None or outcome.state is DecisionState.UNAVAILABLE or outcome.same_concept is None:
        return ConceptDecisionRecord(
            left=features[i].name,
            right=features[j].name,
            score=score,
            state=DecisionState.UNAVAILABLE.value,
            same_concept=None,
            accepted=False,
            cached=False,
        )
    verdict = bool(outcome.same_concept)
    return ConceptDecisionRecord(
        left=features[i].name,
        right=features[j].name,
        score=score,
        state=outcome.state.value,
        same_concept=verdict,
        accepted=verdict,
        cached=False,
    )


def _review_clusters(
    features: list[_ConceptFeatures],
    definitions: list[str],
    clusters: dict[int, list[int]],
    *,
    settings: ConceptMergeSettings,
    decision: DecisionConfig | None,
    fallback_models: Sequence[str] | None,
    cache: CacheStore | None,
    cache_identity: Mapping[str, str] | None,
    ignore_model: bool,
) -> tuple[set[int], tuple[ConceptClusterDecisionRecord, ...]]:
    """Ask the decision model whether each large cluster belongs on one coarse page.

    The A1 judge layer of the merge: clusters with at least
    ``settings.review_min_size`` members, largest first (up to
    ``settings.review_max_clusters``), are judged before the plan. The
    question carries the coarse-category policy - one topic family / umbrella
    concept sharing a page, not merely exact synonyms. An accepted cluster is
    planned as usual - the local caps may still split it; a rejected or
    unavailable cluster keeps its members separate (fail closed). Verdicts are
    cached in the decision layer, accepted and rejected alike.
    """
    if decision is None or not settings.review_clusters or settings.review_max_clusters <= 0 or decision.resolved_model() is None:
        return set(), ()
    selected = _review_candidates(clusters, settings.review_min_size, settings.review_max_clusters)
    if not selected:
        return set(), ()
    identity = _cluster_decision_identity(decision, cache_identity, ignore_model)
    records: dict[int, ConceptClusterDecisionRecord] = {}
    pending: list[tuple[int, list[int]]] = []
    deps_by_key: dict[int, dict[str, str]] = {}
    for key, members in selected:
        deps = _cluster_decision_deps(features, definitions, members, identity)
        deps_by_key[key] = deps
        cached = cache.get_dict(_DECISION_CACHE_LAYER, deps) if cache is not None else None
        if isinstance(cached, dict) and isinstance(cached.get("same_concept"), bool):
            hit = ConceptMergeOutcome(state=DecisionState.ANSWERED, same_concept=bool(cached["same_concept"]))
            records[key] = _cluster_record(features, members, hit, cached=True)
        else:
            pending.append((key, members))
    outcomes = _run_cluster_decision_pool(pending, features, definitions, decision, fallback_models)
    accepted = 0
    rejected = 0
    unavailable = 0
    cached_hits = 0
    vetoed: set[int] = set()
    for key, members in selected:
        record = records.get(key)
        if record is None:
            outcome = outcomes.get(key)
            record = _cluster_record(features, members, outcome)
            records[key] = record
            if cache is not None and record.state == DecisionState.ANSWERED.value:
                cache.set(_DECISION_CACHE_LAYER, deps_by_key[key], {"same_concept": record.accepted})
        if record.cached:
            cached_hits += 1
        if record.accepted:
            accepted += 1
        elif record.state == DecisionState.ANSWERED.value:
            rejected += 1
            vetoed.add(key)
        else:
            unavailable += 1
            vetoed.add(key)
    ordered_records = tuple(records[key] for key, _members in selected)
    if ordered_records:
        logger.info(
            "Concept merge cluster review: %d cluster(s) judged - %d accepted, %d rejected, %d unavailable (cached hits: %d)",
            len(ordered_records),
            accepted,
            rejected,
            unavailable,
            cached_hits,
        )
        for record in ordered_records:
            logger.debug("Concept merge cluster detail: %s - %s (%d concepts)", ", ".join(record.names), record.state, record.size)
    if unavailable:
        logger.warning(
            "Concept merge: decision model unavailable for %d cluster(s) - keeping their members separate",
            unavailable,
        )
    return vetoed, ordered_records


def _review_candidates(clusters: dict[int, list[int]], min_size: int, max_clusters: int) -> list[tuple[int, list[int]]]:
    """Clusters worth a judge call: at least *min_size* members, largest first.

    The order is deterministic: size descending, then the cluster's leader key
    ascending.
    """
    candidates = [(key, members) for key, members in clusters.items() if len(members) >= min_size]
    candidates.sort(key=lambda item: (-len(item[1]), item[0]))
    return candidates[:max_clusters]


def _cluster_decision_deps(
    features: list[_ConceptFeatures],
    definitions: list[str],
    members: list[int],
    identity: Mapping[str, str],
) -> dict[str, str]:
    """Cache deps of one cluster verdict."""
    return {
        "question": "concept_cluster",
        "members": json.dumps([_entry_digest(features[m], definitions[m]) for m in sorted(members)], ensure_ascii=False),
        **identity,
    }


def _entry_digest(feature: _ConceptFeatures, definition: str) -> str:
    """Short stable identity of one concept entry as the decision model sees it."""
    payload = json.dumps([feature.name, feature.type_label, definition], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _cluster_decision_identity(
    decision: DecisionConfig,
    cache_identity: Mapping[str, str] | None,
    ignore_model: bool,
) -> dict[str, str]:
    """The non-text cache identity of a cluster-review verdict."""
    identity = dict(cache_identity) if cache_identity is not None else concept_cluster_cache_identity(decision, ignore_model=ignore_model)
    if "prompt" not in identity:
        identity["prompt"] = concept_cluster_prompt_identity()
    model = decision.resolved_model()
    if model and not ignore_model and MetadataField.MODEL.value not in identity:
        identity[MetadataField.MODEL.value] = model
    return identity


def concept_cluster_cache_identity(decision: DecisionConfig | None, *, ignore_model: bool) -> dict[str, str]:
    """The non-text half of a cluster-review verdict's cache key."""
    identity = {"prompt": concept_cluster_prompt_identity()}
    model = decision.resolved_model() if decision is not None else None
    if model and not ignore_model:
        identity[MetadataField.MODEL.value] = model
    return identity


def concept_cluster_prompt_identity() -> str:
    """A hash of the cluster-review templates and the typed question (cache key).

    The schema field description IS the question a decision model answers, so
    a reworded question invalidates the cached verdicts exactly like a changed
    template does.
    """
    loader = get_template_loader()
    parts: list[str] = []
    for template in _CONCEPT_CLUSTER_TEMPLATES:
        try:
            parts.append(loader.get_text(template))
        except FileNotFoundError:
            parts.append(template)
    question = ConceptClusterDecision.model_fields["one_page"].description or ""
    parts.append("question:one_page:" + question)
    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()[:16]


def _run_cluster_decision_pool(
    pending: list[tuple[int, list[int]]],
    features: list[_ConceptFeatures],
    definitions: list[str],
    decision: DecisionConfig,
    fallback_models: Sequence[str] | None,
) -> dict[int, ConceptMergeOutcome]:
    """Ask the decision model about pending clusters with bounded concurrency.

    The first unavailable answer stops new submissions; calls already in
    flight finish and their answered verdicts are kept.
    """
    outcomes: dict[int, ConceptMergeOutcome] = {}
    if not pending:
        return outcomes
    factory = _ThreadLocalConceptClusterAgents(decision)
    workers = min(_CONCEPT_MERGE_DECISION_CONCURRENCY, len(pending))
    failed = False
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="concept-cluster-decision") as pool:
        in_flight: dict[Future[ConceptMergeOutcome], int] = {}
        next_index = 0

        def submit_next() -> None:
            nonlocal next_index
            key, members = pending[next_index]
            future = pool.submit(
                decide_concept_cluster,
                decision,
                entries=tuple(ConceptClusterEntry(name=features[m].name, type_label=features[m].type_label, definition=definitions[m]) for m in members),
                fallback_models=fallback_models,
                agent_factory=factory,
            )
            in_flight[future] = key
            next_index += 1

        for _ in range(workers):
            submit_next()
        while in_flight and not failed:
            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in done:
                cluster_key = in_flight.pop(future)
                outcome = future.result()
                outcomes[cluster_key] = outcome
                if outcome.state is DecisionState.UNAVAILABLE:
                    failed = True
                    break
            while not failed and len(in_flight) < workers and next_index < len(pending):
                submit_next()
    return outcomes


def _cluster_record(
    features: list[_ConceptFeatures],
    members: list[int],
    outcome: ConceptMergeOutcome | None,
    *,
    cached: bool = False,
) -> ConceptClusterDecisionRecord:
    """One record from a cluster verdict, cache hit or unjudged outcome."""
    names = tuple(features[m].name for m in members)
    if cached or (outcome is not None and outcome.state is DecisionState.ANSWERED and outcome.same_concept is not None):
        verdict = None if outcome is None or outcome.same_concept is None else bool(outcome.same_concept)
        return ConceptClusterDecisionRecord(
            names=names,
            size=len(members),
            accepted=verdict is True,
            state=DecisionState.ANSWERED.value,
            cached=cached,
        )
    if outcome is None or outcome.state is DecisionState.UNAVAILABLE or outcome.same_concept is None:
        return ConceptClusterDecisionRecord(
            names=names,
            size=len(members),
            accepted=False,
            state=DecisionState.UNAVAILABLE.value,
            cached=False,
        )
    verdict = bool(outcome.same_concept)
    return ConceptClusterDecisionRecord(
        names=names,
        size=len(members),
        accepted=verdict,
        state=DecisionState.ANSWERED.value,
        cached=False,
    )


def _threshold_sensitivity(
    ordered: list[dict[str, Any]],
    features: list[_ConceptFeatures],
    name_vecs: list[list[float]] | None,
    full_vecs: list[list[float]] | None,
    embedding_scores: list[list[float]],
    *,
    embedding_available: bool,
    settings: ConceptMergeSettings,
    sweep_thresholds: Sequence[float] | None,
    ensure_string_merge: Callable[[], tuple[list[list[float]], dict[int, list[int]]]],
) -> tuple[ThresholdSensitivityEntry, ...]:
    """Sweep thresholds on the deterministic path (no decision calls, no logs)."""
    base = settings.threshold if embedding_available else settings.string_threshold
    raw_thresholds = list(sweep_thresholds) if sweep_thresholds is not None else [base + delta for delta in _DEFAULT_SWEEP_DELTAS]
    thresholds: list[float] = []
    for value in raw_thresholds:
        clamped = round(max(0.0, min(1.0, float(value))), 4)
        if clamped not in thresholds:
            thresholds.append(clamped)
    pool_size = len(ordered)
    entries: list[ThresholdSensitivityEntry] = []
    string_fallback_plan: tuple[int, int] | None = None
    for threshold in thresholds:
        if embedding_available:
            clusters = _similarity_clusters(pool_size, embedding_scores, threshold)
            largest = max((len(members) for members in clusters.values()), default=0)
            share = largest / pool_size if pool_size else 0.0
            dominant = _is_dominant(largest, pool_size, settings.dominant_share)
            if dominant:
                if string_fallback_plan is None:
                    string_matrix, string_clusters = ensure_string_merge()
                    fallback_result, fallback_outcomes = _plan_merge_groups(
                        ordered,
                        string_clusters,
                        max_sources=settings.max_sources,
                        max_cluster_size=settings.max_cluster_size,
                        similarity_margin=settings.similarity_margin,
                        pair_similarity=_matrix_group_similarity(string_matrix),
                        log=False,
                    )
                    refusals = sum(1 for outcome in fallback_outcomes if outcome.outcome == "refused")
                    string_fallback_plan = (len(fallback_result), refusals)
                merged_count, refusals = string_fallback_plan
                entries.append(
                    ThresholdSensitivityEntry(
                        threshold=threshold,
                        strategy=MergeStrategy.DOMINANT_FALLBACK.value,
                        cluster_count=len(clusters),
                        largest_cluster=largest,
                        largest_share=share,
                        dominant=True,
                        merged_concepts=merged_count,
                        removed=pool_size - merged_count,
                        guard_refusals=refusals,
                    )
                )
                continue
            plan_result, plan_outcomes = _plan_merge_groups(
                ordered,
                clusters,
                max_sources=settings.max_sources,
                max_cluster_size=settings.max_cluster_size,
                similarity_margin=settings.similarity_margin,
                pair_similarity=_matrix_group_similarity(embedding_scores),
                log=False,
            )
            refusals = sum(1 for outcome in plan_outcomes if outcome.outcome == "refused")
            entries.append(
                ThresholdSensitivityEntry(
                    threshold=threshold,
                    strategy=MergeStrategy.EMBEDDING.value,
                    cluster_count=len(clusters),
                    largest_cluster=largest,
                    largest_share=share,
                    dominant=False,
                    merged_concepts=len(plan_result),
                    removed=pool_size - len(plan_result),
                    guard_refusals=refusals,
                )
            )
        else:
            string_matrix, _ = ensure_string_merge()
            clusters = _similarity_clusters(pool_size, string_matrix, threshold)
            largest = max((len(members) for members in clusters.values()), default=0)
            share = largest / pool_size if pool_size else 0.0
            dominant = _is_dominant(largest, pool_size, settings.dominant_share)
            plan_result, plan_outcomes = _plan_merge_groups(
                ordered,
                clusters,
                max_sources=settings.max_sources,
                max_cluster_size=settings.max_cluster_size,
                similarity_margin=settings.similarity_margin,
                pair_similarity=_matrix_group_similarity(string_matrix),
                log=False,
            )
            refusals = sum(1 for outcome in plan_outcomes if outcome.outcome == "refused")
            entries.append(
                ThresholdSensitivityEntry(
                    threshold=threshold,
                    strategy=MergeStrategy.STRING.value,
                    cluster_count=len(clusters),
                    largest_cluster=largest,
                    largest_share=share,
                    dominant=dominant,
                    merged_concepts=len(plan_result),
                    removed=pool_size - len(plan_result),
                    guard_refusals=refusals,
                )
            )
    return tuple(entries)


def _is_dominant(largest: int, pool_size: int, dominant_share: float) -> bool:
    """Whether *largest* is a mis-calibrated majority cluster."""
    return pool_size >= _DOMINANT_MIN_POOL and largest > dominant_share * pool_size


def _potential_reduction(clusters: dict[int, list[int]]) -> int:
    """Sum of (cluster size - 1) over every multi-member cluster."""
    return sum(len(members) - 1 for members in clusters.values() if len(members) > 1)


def _similarity_clusters(n: int, scores: list[list[float]], threshold: float) -> dict[int, list[int]]:
    """Complete-linkage clusters: every pair of members clears *threshold*.

    Eligible edges are taken strongest first; two clusters merge only when
    every cross-member pair also clears the threshold, so a cluster is a
    clique in the threshold graph. Ties break on canonical indices, making the
    grouping a function of the sorted pool.
    """
    if n == 0:
        return {}
    clusters: dict[int, list[int]] = {index: [index] for index in range(n)}
    leader_of = list(range(n))
    edges = [(scores[i][j], i, j) for i in range(n) for j in range(i + 1, n) if scores[i][j] >= threshold]
    edges.sort(key=lambda edge: (-edge[0], edge[1], edge[2]))
    for _, i, j in edges:
        left_leader = leader_of[i]
        right_leader = leader_of[j]
        if left_leader == right_leader:
            continue
        left_members = clusters[left_leader]
        right_members = clusters[right_leader]
        if any(scores[a][b] < threshold for a in left_members for b in right_members):
            continue
        new_leader = min(left_leader, right_leader)
        old_leader = max(left_leader, right_leader)
        merged = sorted(left_members + right_members)
        clusters[new_leader] = merged
        del clusters[old_leader]
        for member in merged:
            leader_of[member] = new_leader
    return dict(sorted(clusters.items()))


def _matrix_group_similarity(scores: list[list[float]]) -> Callable[[list[int], list[int]], float]:
    """Score two groups by the weakest cross-member similarity (complete linkage)."""

    def _score(left: list[int], right: list[int]) -> float:
        return min(scores[a][b] for a in left for b in right)

    return _score


def _merge_groups(
    concepts: list[dict[str, Any]],
    groups: dict[int, list[int]],
    *,
    max_sources: int = 0,
    max_cluster_size: int = 0,
    similarity_margin: float = 1.0,
    pair_similarity: Callable[[list[int], list[int]], float] | None = None,
    vetoed: Collection[int] = (),
) -> list[dict[str, Any]]:
    """Merge concept groups and return only the concepts (compat wrapper)."""
    result, _ = _plan_merge_groups(
        concepts,
        groups,
        max_sources=max_sources,
        max_cluster_size=max_cluster_size,
        similarity_margin=similarity_margin,
        pair_similarity=pair_similarity,
        vetoed=vetoed,
    )
    return result


def _plan_merge_groups(
    concepts: list[dict[str, Any]],
    groups: dict[int, list[int]],
    *,
    max_sources: int = 0,
    max_cluster_size: int = 0,
    similarity_margin: float = 1.0,
    pair_similarity: Callable[[list[int], list[int]], float] | None = None,
    log: bool = True,
    vetoed: Collection[int] = (),
) -> tuple[list[dict[str, Any]], list[ConceptClusterOutcome]]:
    """Apply the local caps to clusters; returns merged concepts and per-cluster outcomes.

    A cluster that breaks *max_sources* or *max_cluster_size* is merged
    pairwise (_top_k_merge) with a cap derived only from the caps; a cluster
    the caps cannot merge at all stays separate. Keys in *vetoed* keep their
    members separate with guard "decision_model". Limited outcomes are
    reported as one summary per pass. With *log=False* (threshold sweeps) the
    same plan is computed silently.
    """
    total = len(concepts)
    vetoed_keys = set(vetoed)
    entries = [(key, members) for key, members in groups.items() if len(members) > 1]
    clusters = [members for _, members in entries]

    plan: dict[int, list[list[int]]] = {key: [members] for key, members in entries}
    outcome_by_key: dict[int, ConceptClusterOutcome] = {}

    for key, members in entries:
        sources = len(_group_sources(concepts, members))
        if key in vetoed_keys:
            plan[key] = [[member] for member in members]
            outcome_by_key[key] = ConceptClusterOutcome(
                names=_member_names(concepts, members),
                size=len(members),
                sources=sources,
                outcome="refused",
                merged_pairs=0,
                total_pairs=len(members) - 1,
                guard="decision_model",
                merged_groups=(),
            )
            continue
        guard = _guard_reason(members, concepts, max_sources, max_cluster_size)
        if not guard:
            outcome_by_key[key] = ConceptClusterOutcome(
                names=_member_names(concepts, members),
                size=len(members),
                sources=sources,
                outcome="merged_whole",
                merged_pairs=len(members) - 1,
                total_pairs=len(members) - 1,
                guard="",
                merged_groups=(_member_names(concepts, members),),
            )
            continue
        cap = _cluster_cap(members, concepts, max_sources, max_cluster_size)
        parts = _top_k_merge(
            concepts,
            members,
            cap,
            max_sources=max_sources,
            max_cluster_size=max_cluster_size,
            similarity_margin=similarity_margin,
            pair_similarity=pair_similarity,
        )
        plan[key] = parts
        merged_pairs = sum(len(part) - 1 for part in parts)
        if merged_pairs == len(members) - 1:
            outcome = "merged_pairwise"
        elif merged_pairs > 0:
            outcome = "partial"
        else:
            outcome = "refused"
        outcome_by_key[key] = ConceptClusterOutcome(
            names=_member_names(concepts, members),
            size=len(members),
            sources=sources,
            outcome=outcome,
            merged_pairs=merged_pairs,
            total_pairs=len(members) - 1,
            guard=guard,
            merged_groups=tuple(_member_names(concepts, part) for part in parts if len(part) > 1),
        )

    result: list[dict[str, Any]] = []
    for leader, members in groups.items():
        if len(members) == 1:
            result.append(concepts[members[0]])
            continue
        for part in plan[leader]:
            if len(part) == 1:
                result.append(concepts[part[0]])
            else:
                result.append(_merged_concept(concepts, part))
    outcomes = [outcome_by_key[key] for key, _members in entries if key in outcome_by_key]
    if log:
        _log_merge_pass_summary(outcomes, total, clusters, concepts)
    return result, outcomes


def _member_names(concepts: list[dict[str, Any]], members: list[int]) -> tuple[str, ...]:
    """Names of a cluster's members in canonical order."""
    return tuple(str(concepts[member].get("name", "")) for member in members)


def _guard_reason(
    members: list[int],
    concepts: list[dict[str, Any]],
    max_sources: int,
    max_cluster_size: int,
) -> str:
    """Which local cap refused a wholesale merge, or empty when none did."""
    if max_sources > 0 and len(_group_sources(concepts, members)) > max_sources:
        return "max_sources"
    if max_cluster_size > 0 and len(members) > max_cluster_size:
        return "max_cluster_size"
    return ""


def _cluster_cap(
    members: list[int],
    concepts: list[dict[str, Any]],
    max_sources: int,
    max_cluster_size: int,
) -> int:
    """How many pairs one oversized cluster may merge.

    The cap is derived only from the local caps: a merged concept holds at
    most *max_sources* sources and at most *max_cluster_size* concepts, so a
    cluster holding S sources cannot collapse below ceil(S / max_sources)
    concepts and a cluster of m members cannot collapse below
    ceil(m / max_cluster_size) concepts. A disabled cap (0) is ignored; when
    both are disabled the cluster may collapse to one concept.
    """
    share = len(members) - 1
    cap = share
    if max_sources > 0:
        sources = len(_group_sources(concepts, members))
        cap = min(cap, len(members) - math.ceil(sources / max_sources))
    if max_cluster_size > 0:
        cap = min(cap, len(members) - math.ceil(len(members) / max_cluster_size))
    return max(0, min(cap, share))


def _top_k_merge(
    concepts: list[dict[str, Any]],
    members: list[int],
    cap: int,
    *,
    max_sources: int,
    max_cluster_size: int,
    similarity_margin: float,
    pair_similarity: Callable[[list[int], list[int]], float] | None,
) -> list[list[int]]:
    """Merge the *cap* most-similar pairs inside one oversized cluster.

    The pairs are ranked by similarity and taken from the top, so the
    near-duplicates go first and the distinct sub-topics stay separate. A
    pair is admissible when its similarity is at least *similarity_margin*
    of the cluster's own best pair — a margin relative to the cluster, not
    an absolute similarity constant. The merged pairs of a round are
    disjoint, and a later round may merge the results again, so a cluster
    of revisions of one concept collapses into that concept.

    The rounds are bounded by the cluster's own size (a group at most
    doubles per round, so ceil(log2(m)) rounds suffice) and stop as soon as
    a round merges fewer than its share of the cap (ceil(cap / rounds)) —
    a round that no longer pays for itself ends the collapse.
    """
    groups = [[member] for member in members]
    if cap <= 0 or pair_similarity is None:
        return groups

    rounds = max(1, math.ceil(math.log2(len(members))))
    min_merges = math.ceil(cap / rounds)
    remaining_pairs = cap
    floor: float | None = None
    for _ in range(rounds):
        pairs = [(pair_similarity(groups[i], groups[j]), i, j) for i in range(len(groups)) for j in range(i + 1, len(groups))]
        if not pairs:
            break
        pairs.sort(key=lambda pair: (-pair[0], pair[1], pair[2]))
        if floor is None:
            floor = pairs[0][0] * similarity_margin
        partner: dict[int, int] = {}
        merged = 0
        for score, left, right in pairs:
            if score < floor:
                break
            if merged >= remaining_pairs:
                break
            if left in partner or right in partner:
                continue
            if not _may_merge(concepts, groups[left], groups[right], max_sources, max_cluster_size):
                continue
            partner[left] = right
            partner[right] = left
            merged += 1
        if merged == 0:
            break
        groups = _apply_pairs(groups, partner)
        remaining_pairs -= merged
        if merged < min_merges or remaining_pairs <= 0:
            break
    return groups


def _apply_pairs(groups: list[list[int]], partner: dict[int, int]) -> list[list[int]]:
    """Merge the paired groups, leaving the unpaired ones as they are."""
    merged: list[list[int]] = []
    consumed: set[int] = set()
    for index, group in enumerate(groups):
        if index in consumed:
            continue
        mate = partner.get(index)
        if mate is None:
            merged.append(group)
            continue
        consumed.add(index)
        consumed.add(mate)
        merged.append(group + groups[mate])
    return merged


def _may_merge(
    concepts: list[dict[str, Any]],
    left: list[int],
    right: list[int],
    max_sources: int,
    max_cluster_size: int = 0,
) -> bool:
    """Whether the merged concept may hold its sources and members within the caps."""
    if max_sources > 0:
        sources = set(_group_sources(concepts, left)) | set(_group_sources(concepts, right))
        if len(sources) > max_sources:
            return False
    return not (max_cluster_size > 0 and len(left) + len(right) > max_cluster_size)


def _merged_concept(concepts: list[dict[str, Any]], members: list[int]) -> dict[str, Any]:
    """One concept out of a group: longest name wins, sources and definitions unioned."""
    merged: dict[str, Any] = {
        "name": max((concepts[m]["name"] for m in members), key=len),
        "sources": [],
        "definitions": [],
    }
    seen_sources: set[str] = set()
    seen_defs: set[str] = set()
    for m in members:
        for s in concepts[m].get("sources", []):
            if s not in seen_sources:
                merged["sources"].append(s)
                seen_sources.add(s)
        for d in concepts[m].get("definitions", []):
            if d not in seen_defs:
                merged["definitions"].append(d)
                seen_defs.add(d)
    aspects: list[str] = []
    seen_aspects: set[str] = set()
    for m in members:
        for aspect in concepts[m].get("aspects", []):
            if aspect not in seen_aspects:
                aspects.append(aspect)
                seen_aspects.add(aspect)
    if aspects:
        merged["aspects"] = aspects
    for field_name in ("kind", "type"):
        for m in members:
            value = concepts[m].get(field_name)
            if value:
                merged[field_name] = value
                break
    return merged


def _log_merge_pass_summary(
    outcomes: list[ConceptClusterOutcome],
    pool_size: int,
    clusters: list[list[int]],
    concepts: list[dict[str, Any]],
) -> None:
    """One summary per merge pass when the local caps limit the merge.

    The WARNING states what the guards did and the shape of the redundancy
    once; per-cluster detail goes to DEBUG. Fully merged pairwise clusters
    need no warning - they appear at DEBUG only. The cluster sizes are the
    shape of the redundancy: a summary that names only the refused cluster
    leaves the next run without the picture of what the merge wanted to do.
    """
    refused = [outcome for outcome in outcomes if outcome.outcome == "refused"]
    partial = [outcome for outcome in outcomes if outcome.outcome == "partial"]
    if refused or partial:
        logger.warning(
            "Concept merge guard limited the merge: %d cluster(s) partially merged (%d of %d pairs), "
            "%d refused (%d concepts, %d sources stay separate) - pool %d concepts in %d clusters, largest: %s",
            len(partial),
            sum(outcome.merged_pairs for outcome in partial),
            sum(outcome.total_pairs for outcome in partial),
            len(refused),
            sum(outcome.size for outcome in refused),
            sum(outcome.sources for outcome in refused),
            pool_size,
            len(clusters),
            _cluster_distribution(clusters, concepts, pool_size),
        )
    for outcome in outcomes:
        if outcome.outcome in ("refused", "partial", "merged_pairwise"):
            logger.debug(
                "Concept merge detail: %s - %s (%d concepts, %d sources, %d/%d pairs merged, guard: %s)",
                ", ".join(outcome.names),
                outcome.outcome,
                outcome.size,
                outcome.sources,
                outcome.merged_pairs,
                outcome.total_pairs,
                outcome.guard or "none",
            )


def _cluster_distribution(clusters: list[list[int]], concepts: list[dict[str, Any]], pool_size: int) -> str:
    """The head of the cluster-size distribution: the clusters that hold most of the pool.

    The clusters are taken from the largest down until they hold more than
    half the pool, so the line shows the redundancy that explains the merge
    rather than every cluster of a large corpus.
    """
    ranked = sorted(clusters, key=len, reverse=True)
    head: list[str] = []
    covered = 0
    for members in ranked:
        head.append(f"{len(members)} concepts/{len(_group_sources(concepts, members))} sources")
        covered += len(members)
        if covered * 2 >= pool_size:
            break
    return ", ".join(head)


def _group_sources(concepts: list[dict[str, Any]], members: list[int]) -> list[str]:
    """The distinct sources the group's members contribute."""
    sources: list[str] = []
    seen: set[str] = set()
    for m in members:
        for s in concepts[m].get("sources", []):
            if s not in seen:
                seen.add(s)
                sources.append(s)
    return sources


# ── Tree text building ──────────────────────────────────────────────────


def build_tree_texts(
    tree: ChunkTree,
    *,
    asset_mode: str = "inline",
    asset_id_map: AssetIdMap | None = None,
) -> list[str]:
    """Build hierarchical text blocks from a ChunkTree.

    Leaf nodes produce their full text (prose, or structured content) under
    their heading path; internal nodes produce nothing. The result is a list
    of text blocks that preserve the document's heading hierarchy.

    Parameters
    ----------
    asset_mode:
        How to render structured leaves (tables/figures):

        - ``"inline"`` (default): full text via :func:`structured_to_text`
          — the legacy behavior, kept for parity / A-B testing.
        - ``"ref"``: emit ``¶ <asset-id> (summary: …)`` and elide full
          content, so extraction input is not polluted by large tables /
          figures. Requires ``asset_id_map`` to resolve node ids to asset ids.

        Equations are always inlined (Phase 1 defers them as assets).
    asset_id_map:
        Mapping from :class:`ChunkNode` id to asset id (the output of
        :func:`assign_asset_ids`). Required when ``asset_mode == "ref"``;
        ignored otherwise.
    """
    if asset_mode == "ref" and asset_id_map is None:
        asset_mode = "inline"
    texts: list[str] = []
    for node in tree.walk():
        if node.chunk is None and node.structured is None:
            continue
        heading_prefix = ""
        if node.heading_chain:
            heading_prefix = f"{'#' * min(node.depth + 1, 6)} {' / '.join(node.heading_chain)}\n\n"
        if node.structured is not None:
            # A structured leaf is checked before its flattened chunk: an image
            # chunk's text is only ``"[binary data: N bytes]"``, a placeholder
            # no compiler can extract a claim from. What the figure says is its
            # caption, and that is what belongs where the figure stood.
            if isinstance(node.structured, StructuredFigure):
                # Prefer the chunk text: the resolve stage replaces a figure's
                # byte placeholder with what the VLM saw, and that description
                # is richer than the document's own label. The structured
                # fields stay as the fallback for parser-captioned figures
                # when no VLM ran.
                caption = ""
                if node.chunk is not None:
                    chunk_text = node.chunk.text.strip()
                    if chunk_text and not chunk_text.startswith("[binary data:"):
                        caption = chunk_text
                if not caption:
                    caption = node.structured.caption or node.structured.description or node.structured.alt_text
                if caption:
                    texts.append(f"{heading_prefix}{caption}")
                # A figure with no annotation contributes nothing to prose -
                # the page still embeds it, but an extraction prompt gains
                # nothing from a byte count.
                continue
            # Leaf structured node — equation always inlined; table depends on
            # asset_mode.
            if (
                asset_mode == "ref"
                and asset_id_map is not None
                and not isinstance(node.structured, StructuredEquation)
                and asset_id_map.get(node.id) is not None
            ):
                asset_id = asset_id_map.get(node.id)
                if asset_id is None:
                    texts.append(f"{heading_prefix}{structured_to_text(node.structured)}")
                    continue
                summary = summarize_asset(node.structured)
                texts.append(f"{heading_prefix}¶ {asset_id} (summary: {summary})")
            else:
                texts.append(f"{heading_prefix}{structured_to_text(node.structured)}")
        elif node.chunk is not None:
            # Leaf prose node — full text.
            texts.append(f"{heading_prefix}{node.chunk.text}")
    return texts


# ── Tag attachment ──────────────────────────────────────────────────────


def attach_tags_to_nodes(nodes: list[WikiNode], chunks: list[ResolvedChunk]) -> None:
    """Attach tags from chunk metadata to wiki nodes."""
    all_tags: list[str] = []
    for rc in chunks:
        chunk_tags = rc.chunk.metadata.get(MetadataField.TAGS) if hasattr(rc, "chunk") else None
        if chunk_tags:
            all_tags.extend(chunk_tags)
    unique_tags = list(dict.fromkeys(all_tags))
    if unique_tags:
        for node in nodes:
            node.metadata[MetadataField.TAGS] = unique_tags


def attach_attributes_to_nodes(nodes: list[WikiNode], chunks: list[ResolvedChunk]) -> None:
    """Attach key=value attributes from source chunks to wiki nodes.

    Each node gets a dict mapping attribute key → list of distinct values
    seen across all chunks that contributed to that node. This preserves
    per-source semantics: if source A has ``version=1`` and source B has
    ``version=2``, a node built from both has ``{"version": ["1", "2"]}``.
    """
    chunk_by_id: dict[str, ResolvedChunk] = {}
    for rc in chunks:
        if hasattr(rc, "chunk") and rc.chunk and rc.chunk.id:
            chunk_by_id[rc.chunk.id] = rc

    for node in nodes:
        attr_values: dict[str, list[str]] = {}
        if not node.source_chunks:
            continue
        for cid in node.source_chunks:
            rc = chunk_by_id.get(cid)
            if rc is None:
                continue
            attrs = rc.chunk.metadata.get(MetadataField.ATTRIBUTES) if hasattr(rc, "chunk") else None
            if not attrs:
                continue
            for key, val in attrs.items():
                seen = attr_values.setdefault(key, [])
                if val not in seen:
                    seen.append(val)
        if attr_values:
            node.metadata[MetadataField.ATTRIBUTES] = attr_values


# ── Edge building ───────────────────────────────────────────────────────


def build_edges(
    nodes: list[WikiNode],
    extractions: ExtractionSet,
    *,
    min_title_len: int,
) -> list[GraphEdge]:
    """Build cross-source entity and explicit related edges."""
    edges: list[GraphEdge] = []
    entity_index = extractions.entity_index()
    entity_to_node: dict[str, set[str]] = defaultdict(set)
    for ent_name in entity_index:
        ent_lower = ent_name.lower()
        for node in nodes:
            # Scan FULL content — cropping to the first N chars (the old
            # [:200]) silently dropped every match past the cutoff, falsely
            # orphaning pages whose entity mentions appear later.
            match_text = (f"{node.title} {node.content or ''}").lower()
            if ent_lower in match_text:
                entity_to_node[ent_name].add(node.id)

    # Deduplicate edges — same pair may appear from both entity and related links
    seen_edges: set[tuple[str, str]] = set()
    for ent_name, node_ids in entity_to_node.items():
        sorted_ids = sorted(node_ids)
        for i in range(len(sorted_ids)):
            for j in range(i + 1, len(sorted_ids)):
                pair = (sorted_ids[i], sorted_ids[j])
                if pair in seen_edges:
                    continue
                seen_edges.add(pair)
                edges.append(
                    {
                        "source": sorted_ids[i],
                        "target": sorted_ids[j],
                        "type": EdgeType.ENTITY_REFERENCE,
                        "entity": ent_name,
                    }
                )

    # Also wire up explicit "related" links from the LLM response.
    title_to_id = {n.title: n.id for n in nodes}
    for node in nodes:
        for related_title in node.metadata.get(MetadataField.RELATED, []):
            target_id = title_to_id.get(related_title)
            if target_id and target_id != node.id:
                pair = (min(node.id, target_id), max(node.id, target_id))
                if pair in seen_edges:
                    continue
                seen_edges.add(pair)
                edges.append(
                    {"source": node.id, "target": target_id, "type": EdgeType.RELATED, "entity": related_title},
                )

    # Title-based edges: if a page's title appears as plaintext in another
    # page's content, that's an implicit cross-reference.
    for node in nodes:
        content_lower = (node.content or "").lower()
        for other in nodes:
            if other.id == node.id:
                continue
            other_title = other.title.lower().strip()
            if len(other_title) < min_title_len:  # skip very short generic titles
                continue
            if other_title in content_lower:
                pair = (min(node.id, other.id), max(node.id, other.id))
                if pair in seen_edges:
                    continue
                seen_edges.add(pair)
                edges.append(
                    {
                        "source": node.id,
                        "target": other.id,
                        "type": EdgeType.TITLE_REFERENCE,
                        "entity": other.title,
                    }
                )

    return edges

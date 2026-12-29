"""Compile section models (``[compile]`` and its nested sub-sections)."""

from __future__ import annotations

from typing import Annotated

from pydantic import Field, model_validator

from kompend.core.config.enums import ImageMode, Tier
from kompend.core.config.models._base import _KompendBaseModel
from kompend.core.config.models.llm import EmbeddingConfig, LLMConfig
from kompend.core.config.models.output import OutputConfig
from kompend.core.keys import MANDATORY_KINDS, EnvVar


class ConceptMergeProfile(_KompendBaseModel):
    """Per-embedding-model calibration overrides for concept merging.

    A profile is selected by the configured embedding model string (the exact
    string, or its model slug after the provider separator). Every field is
    optional: an unset field keeps the corresponding ``BudgetConfig`` value.
    Thresholds are model-specific because embedding spaces differ: a threshold
    calibrated on one model is not a property of the concept pool.
    """

    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    string_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    max_sources: int | None = Field(default=None, ge=0)
    max_cluster_size: int | None = Field(default=None, ge=0)
    similarity_margin: float | None = Field(default=None, gt=0.0, le=1.0)
    name_weight: float | None = Field(default=None, ge=0.0, le=1.0)
    name_min_similarity: float | None = Field(default=None, ge=0.0, le=1.0)
    dominant_share: float | None = Field(default=None, gt=0.0, le=1.0)
    collapse_share: float | None = Field(default=None, gt=0.0, le=1.0)
    stability_delta: float | None = Field(default=None, ge=0.0, le=0.2)
    borderline_band: float | None = Field(default=None, ge=0.0, le=0.5)
    decision_max_pairs: int | None = Field(default=None, ge=0)
    review_clusters: bool | None = None
    review_min_size: int | None = Field(default=None, ge=2)
    review_max_clusters: int | None = Field(default=None, ge=0)


class BudgetConfig(_KompendBaseModel):
    """Token budgets and structural limits for LLM operations.

    Sizing strategy:
    - Input chunks: ``clamp(context_window - reserve, chunk_size_min, chunk_size_max)``.
    - No output ceiling exists. ``max_tokens`` is never sent to a model: an
      answer is bounded by the context window minus its prompt, and the
      planners leave ``ContextWindow.answer_reserve`` free for it (see
      ``kompend.llm.context_window``).
    """

    #: Maximum refinement rounds of ``kompend refine`` (targeted refinement).
    #: The default of ``1`` keeps a refinement a single gated candidate:
    #: probe, evaluate, diagnose, regenerate the affected units, and accept
    #: only on strict improvement. Raising it lets an accepted candidate seed
    #: the next round.
    refine_max_iterations: int = Field(default=1, ge=1, validation_alias=EnvVar.BUDGET_REFINE_MAX_ITERATIONS)
    #: Wall-clock budget for one ``kompend refine`` run, in seconds. ``0``
    #: disables the limit. The clock covers the refinement only - loading the
    #: baseline and the parse/chunk/resolve caches are not charged to it.
    refine_max_seconds: int = Field(default=1800, ge=0, validation_alias=EnvVar.BUDGET_REFINE_MAX_SECONDS)
    #: Warning threshold for the body length of a group/node. Content below
    #: it is kept — the value never excludes anything.
    min_content_length: int = Field(default=50, validation_alias=EnvVar.BUDGET_MIN_CONTENT_LENGTH)
    #: Minimum distinct sources an entity must span before the two-phase
    #: compiler emits a standalone entity page. Entities below it stay folded
    #: into their source summary pages — the mention is not lost.
    entity_min_sources: int = Field(default=2, ge=1)
    #: Per entity-type overrides of :attr:`entity_min_sources`, e.g.
    #: ``{"Organization": 1}``. Types are matched case-insensitively; types
    #: not listed use the default.
    entity_min_sources_by_type: dict[str, Annotated[int, Field(ge=1)]] = Field(default_factory=dict)
    chunk_size_min: int = Field(default=2048, validation_alias=EnvVar.BUDGET_CHUNK_SIZE_MIN)
    chunk_size_max: int = Field(default=131072, validation_alias=EnvVar.BUDGET_CHUNK_SIZE_MAX)

    #: LLM requests budgeted per tag group in one agentic distill session.
    #: Raise for models that spend turns on prose or notebook tools before
    #: they reach ``save_page()`` - the session's retry budgets are added on
    #: top of this factor, never folded into it.
    distill_requests_per_group: int = Field(
        default=3,
        ge=1,
        validation_alias=EnvVar.BUDGET_DISTILL_REQUESTS_PER_GROUP,
    )
    #: How many concepts one agentic generation segment owns. Each pass of
    #: the segment loop re-sends the segment content, so a segment that owns
    #: a whole document's concept list costs one prefill per batch of pages.
    concepts_per_segment: int = Field(default=12, validation_alias=EnvVar.BUDGET_CONCEPTS_PER_SEGMENT)
    #: How many times a generation segment that overflows the context window
    #: is halved and re-queued (Loop-1 deterministic shrink) before it fails
    #: loudly. ``0`` disables the shrink — an oversized segment fails like
    #: it used to. Each split strictly reduces the unit, so the loop
    #: terminates by construction.
    segment_shrink_attempts: int = Field(default=2, ge=0, validation_alias=EnvVar.BUDGET_SEGMENT_SHRINK_ATTEMPTS)
    #: Share of one generation pass's request budget that its corpus-wide
    #: research may spend. Research is a model turn that calls
    #: ``search_sources`` or ``read_source_window``; reading the segment's
    #: own windows is not research. Once the share is spent those two tools
    #: answer with a redirect, and the pass writes from what it has instead
    #: of dying on its request budget with no page. The default leaves every
    #: measured productive pass untouched: none researched for more than two
    #: thirds of its budget, and every pass that reached three quarters wrote
    #: nothing (run bc53b419). ``0`` leaves research unbounded.
    generation_research_share: float = Field(default=0.7, ge=0.0, le=1.0, validation_alias=EnvVar.BUDGET_GENERATION_RESEARCH_SHARE)
    #: Research calls one model turn may make. A turn's returns arrive as ONE
    #: message, so a model that batches five windows in a turn creates a
    #: ~41k-token message the compaction clamp can never shrink below the
    #: window - the request then fails the input-fit guard (run 8b200b50).
    #: ``1`` keeps one turn at one window; a model that wants more spends more
    #: turns, which the research share already bounds.
    generation_research_calls_per_turn: int = Field(default=1, ge=1, validation_alias=EnvVar.BUDGET_GENERATION_RESEARCH_CALLS_PER_TURN)
    #: Write a partial ``progress`` wiki snapshot every N completed generation
    #: units so a crash leaves a loadable graph for inspection. ``0`` disables
    #: the unit trigger.
    progress_snapshot_units: int = Field(default=5, ge=0, validation_alias=EnvVar.BUDGET_PROGRESS_SNAPSHOT_UNITS)
    #: Write a partial ``progress`` wiki snapshot once N minutes have passed
    #: since the previous write, checked when a unit completes. ``0`` disables
    #: the time trigger; both triggers ``0`` disable periodic snapshots.
    progress_snapshot_minutes: int = Field(default=5, ge=0, validation_alias=EnvVar.BUDGET_PROGRESS_SNAPSHOT_MINUTES)

    #: Characters served per ``read_source()`` call in the write-page
    #: synthesis. A longer source is read in several windows (the agent
    #: pages through it) — it is never shortened.
    capture_source_char_max: int = Field(default=4000, validation_alias=EnvVar.BUDGET_CAPTURE_SOURCE_CHAR_MAX)
    concept_merge_threshold: float = Field(default=0.82, validation_alias=EnvVar.BUDGET_CONCEPT_MERGE_THRESHOLD)
    concept_string_merge_threshold: float = Field(default=0.70, validation_alias=EnvVar.BUDGET_CONCEPT_STRING_MERGE_THRESHOLD)
    #: Largest number of sources one merged concept may hold. A cluster that
    #: spans more sources than this is merged pairwise instead - one corpus
    #: absorbed 98 sources under one canonical name. ``0`` disables the guard.
    concept_merge_max_sources: int = Field(default=24, ge=0, validation_alias=EnvVar.BUDGET_CONCEPT_MERGE_MAX_SOURCES)
    #: Largest number of concepts one merged concept may hold. A cluster
    #: larger than this is merged pairwise instead, the pairwise merge staying
    #: within this cap. ``0`` disables the guard.
    concept_merge_max_cluster_size: int = Field(default=24, ge=0, validation_alias=EnvVar.BUDGET_CONCEPT_MERGE_MAX_CLUSTER_SIZE)
    #: Largest share of all potential reductions (the sum of ``|cluster| - 1``
    #: over every multi-member cluster) the three largest clusters may hold
    #: before the clustering is treated as a collapse: the embedding merge is
    #: skipped and the deterministic string/alias merge takes over. ``1.0``
    #: disables the guard.
    concept_merge_collapse_share: float = Field(default=0.5, gt=0.0, le=1.0, validation_alias=EnvVar.BUDGET_CONCEPT_MERGE_COLLAPSE_SHARE)
    #: Relative threshold delta for the stability check: the score matrix is
    #: re-clustered at ``threshold * (1 - delta)`` and ``threshold * (1 + delta)``;
    #: a reduction that changes by more than a factor of two either way falls
    #: back to the deterministic string/alias merge. ``0`` disables the check.
    concept_merge_stability_delta: float = Field(default=0.02, ge=0.0, le=0.2, validation_alias=EnvVar.BUDGET_CONCEPT_MERGE_STABILITY_DELTA)
    #: Relative margin for a merge inside an oversized cluster. A pair is
    #: merged only when its similarity is at least this fraction of the
    #: cluster's own best pair — a margin relative to the cluster, never an
    #: absolute similarity constant. ``1.0`` merges the best pairs only.
    concept_merge_similarity_margin: float = Field(default=0.95, gt=0.0, le=1.0, validation_alias=EnvVar.BUDGET_CONCEPT_MERGE_SIMILARITY_MARGIN)
    #: Weight of the name signal in the combined merge similarity; the rest is
    #: the name+definition embedding similarity. Separating the signals keeps a
    #: shared domain-template definition from clustering distinct concepts.
    concept_merge_name_weight: float = Field(default=0.5, ge=0.0, le=1.0, validation_alias=EnvVar.BUDGET_CONCEPT_MERGE_NAME_WEIGHT)
    #: Minimum name similarity a pair needs before its embedding similarity may
    #: merge it. A deterministic alias match bypasses this gate.
    concept_merge_name_min_similarity: float = Field(default=0.5, ge=0.0, le=1.0, validation_alias=EnvVar.BUDGET_CONCEPT_MERGE_NAME_MIN_SIMILARITY)
    #: Largest share of the pool one cluster may hold before the merge treats
    #: it as a dominant cluster: embedding merge is skipped and the deterministic
    #: string/alias merge takes over. ``1.0`` disables the fallback.
    concept_merge_dominant_share: float = Field(default=0.5, gt=0.0, le=1.0, validation_alias=EnvVar.BUDGET_CONCEPT_MERGE_DOMINANT_SHARE)
    #: Width of the borderline similarity band below the merge threshold. Pairs
    #: inside it may be adjudicated by the decision model; ``0`` disables it.
    concept_merge_borderline_band: float = Field(default=0.03, ge=0.0, le=0.5, validation_alias=EnvVar.BUDGET_CONCEPT_MERGE_BORDERLINE_BAND)
    #: Most borderline pairs one run may send to the decision model. Pairs are
    #: taken closest to the threshold first. ``0`` disables adjudication.
    concept_merge_decision_max_pairs: int = Field(default=32, ge=0, validation_alias=EnvVar.BUDGET_CONCEPT_MERGE_DECISION_MAX_PAIRS)
    #: Whether the decision model reviews large clusters before they merge: a
    #: cluster with at least ``concept_merge_review_min_size`` concepts is
    #: judged on whether its entries name one concept. An accepted cluster
    #: merges (the local caps may still split it); a rejected or unavailable
    #: cluster keeps its members separate (fail closed). ``false`` never
    #: judges clusters.
    concept_merge_review_clusters: bool = Field(default=True, validation_alias=EnvVar.BUDGET_CONCEPT_MERGE_REVIEW_CLUSTERS)
    #: Smallest cluster the decision model judges.
    concept_merge_review_min_size: int = Field(default=4, ge=2, validation_alias=EnvVar.BUDGET_CONCEPT_MERGE_REVIEW_MIN_SIZE)
    #: Most clusters one merge may send to the decision model, largest first.
    #: ``0`` disables cluster review.
    concept_merge_review_max_clusters: int = Field(default=64, ge=0, validation_alias=EnvVar.BUDGET_CONCEPT_MERGE_REVIEW_MAX_CLUSTERS)
    #: Per-embedding-model calibration profiles, keyed by embedding model
    #: string (or its slug). Each field overrides the scalar value above.
    concept_merge_profiles: dict[str, ConceptMergeProfile] = Field(default_factory=dict)
    jaccard_min_token_len: int = Field(default=1, validation_alias=EnvVar.BUDGET_JACCARD_MIN_TOKEN_LEN)
    edge_min_title_len: int = Field(default=4, validation_alias=EnvVar.BUDGET_EDGE_MIN_TITLE_LEN)


class ExtractionConfig(_KompendBaseModel):
    """Category extraction configuration.

    ``categories`` maps extra page-kind names to prompt instructions. The
    mandatory taxonomy (``concept``, ``entity``, ``summary``, ``comparison``)
    is always active and cannot be shadowed.
    """

    categories: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _no_reserved_kinds(self) -> ExtractionConfig:
        reserved = sorted(MANDATORY_KINDS & set(self.categories))
        if reserved:
            raise ValueError("compile.extraction.categories may not redefine mandatory kinds: " + ", ".join(reserved))
        for name, desc in self.categories.items():
            if not desc.strip():
                raise ValueError(f"compile.extraction.categories[{name!r}] needs a non-empty instruction")
        return self


class SkillConfig(_KompendBaseModel):
    """A named skill — user-defined instructions injected into the PydanticAI agent's system prompt.

    Skills are defined under ``[compile.skills.<name>]`` in config:

    .. code-block:: toml

        [compile.skills."domain-terms"]
        instructions = '''...'''  # free-form skill instructions
    """

    instructions: str


class CompileConfig(_KompendBaseModel):
    """Compile section: top-level flags and nested sub-configs."""

    # Hidden duplicates of paths.* (kept for backward compat, stripped from scaffold)
    sources_dir: str = "sources"
    output_dir: str = "wiki"

    image_mode: ImageMode = Field(default=ImageMode.FILE, validation_alias=EnvVar.IMAGE_MODE)
    vlm_min_image_bytes: int = 2048
    vlm_min_image_dimension: int = 64
    vlm_context_chars: int = 1200
    # Model-free pre-filter ahead of the caption call: a blank, uniform or
    # degenerate image is dropped without spending a VLM request. On by
    # default — a confident DROP is cheap and reversible (the file stays on
    # disk, the status says why), while captioning a blank image costs a model
    # call and a wasted page. Only a verdict at or above
    # ``vlm_heuristic_min_confidence`` drops; everything else reaches the VLM.
    vlm_heuristic_filter_enabled: bool = Field(default=True, validation_alias=EnvVar.VLM_HEURISTIC_FILTER_ENABLED)
    # A canvas this elongated, with a short edge this thin, is a line/border.
    vlm_heuristic_min_aspect_ratio: float = Field(default=20.0, validation_alias=EnvVar.VLM_HEURISTIC_MIN_ASPECT_RATIO)
    vlm_heuristic_max_thin_edge: int = Field(default=96, validation_alias=EnvVar.VLM_HEURISTIC_MAX_THIN_EDGE)
    # Bounded pixel sample: the long edge and the decoded pixel budget.
    vlm_heuristic_max_analysis_edge: int = Field(default=320, validation_alias=EnvVar.VLM_HEURISTIC_MAX_ANALYSIS_EDGE)
    vlm_heuristic_max_analysis_pixels: int = Field(default=2_000_000, validation_alias=EnvVar.VLM_HEURISTIC_MAX_ANALYSIS_PIXELS)
    # Grayscale standard deviation at or below this is a solid/near-solid fill.
    vlm_heuristic_uniform_stddev: float = Field(default=1.0, validation_alias=EnvVar.VLM_HEURISTIC_UNIFORM_STDDEV)
    # Near-blank: low variance and almost no edge pixels.
    vlm_heuristic_near_blank_stddev: float = Field(default=4.0, validation_alias=EnvVar.VLM_HEURISTIC_NEAR_BLANK_STDDEV)
    vlm_heuristic_near_blank_edge_density: float = Field(default=0.001, validation_alias=EnvVar.VLM_HEURISTIC_NEAR_BLANK_EDGE_DENSITY)
    # Transparency is only a hint; it never drops a figure on its own.
    vlm_heuristic_transparency_ratio: float = Field(default=0.995, validation_alias=EnvVar.VLM_HEURISTIC_TRANSPARENCY_RATIO)
    vlm_heuristic_min_confidence: float = Field(default=0.9, validation_alias=EnvVar.VLM_HEURISTIC_MIN_CONFIDENCE)
    workers: int = Field(default=1, validation_alias=EnvVar.WORKERS)
    no_cache: bool = Field(default=False, validation_alias=EnvVar.NO_CACHE)
    # Re-parse every source instead of reusing the cached parse: sources are
    # re-extracted and re-chunked, cached LLM results are kept.
    reparse: bool = Field(default=False, validation_alias=EnvVar.REPARSE)
    # Reuse cached extractions/summaries/pages across model switches: cache
    # keys drop the model component, so prior-model output is replayed as-is.
    # Pages keep the model tag they were generated with (metadata "model").
    cache_ignore_model: bool = Field(default=False, validation_alias=EnvVar.CACHE_IGNORE_MODEL)
    force: bool = Field(default=False, validation_alias=EnvVar.FORCE)
    in_place_sources: bool = Field(default=False)
    memory_enabled: bool = Field(default=True)
    memory_half_life_days: float = Field(default=90.0, validation_alias=EnvVar.MEMORY_HALF_LIFE_DAYS)
    memory_decay_threshold: float = Field(default=0.3, validation_alias=EnvVar.MEMORY_DECAY_THRESHOLD)
    review: bool = False
    bypass_review: bool = False
    provenance: bool = False
    private: bool = False
    verify: bool = True
    synthesize: bool = True
    index: bool = True
    #: Deterministic structural lint after compile (no LLM rules). The full
    #: pipeline (LLM rules + remediation) is ``lint_all`` - explicit opt-in.
    lint: bool = Field(default=True, validation_alias=EnvVar.COMPILE_LINT)
    #: Full lint pipeline after compile (structural + LLM rules + remediate).
    #: Off by default: the LLM pass costs minutes per compile and must be asked for.
    lint_all: bool = Field(default=False, validation_alias=EnvVar.COMPILE_LINT_ALL)
    #: Reference-extraction pre-pass before extraction (decision-model navigation
    #: plus one extraction call per located section). Off by default: the pass
    #: costs LLM calls per source; bibliography sections stay in source chunks
    #: when off, and ``references.md`` keeps whatever an enabled run last parsed.
    reference_extraction: bool = Field(default=False, validation_alias=EnvVar.COMPILE_REFERENCE_EXTRACTION)
    start_at_tier: Tier = Field(default=Tier.INDEX, validation_alias=EnvVar.START_AT_TIER)
    stop_at_tier: Tier = Field(default=Tier.OUTPUT, validation_alias=EnvVar.STOP_AT_TIER)
    respect_gitignore: bool = True
    source_tags: list[str] = Field(default_factory=list)
    tier_state_file: str | None = None

    # Nested sub-configs
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    extraction: ExtractionConfig = Field(default_factory=ExtractionConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    skills: dict[str, SkillConfig] = Field(default_factory=dict)

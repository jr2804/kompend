"""Generation flow — per-concept page generation and wiki assembly.

Extracted from :class:`TwoPhaseCompiler` — generation phase methods
that operate on compiler instance state.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections import deque
from typing import Any, Final

from pydantic import ValidationError
from pydantic_ai.exceptions import ModelQuotaExceededError
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai_harness.step_persistence import SqliteStepStore, StepStore

from kompend.agents.context import ContextCause, ContextOverflow, ContextPlan, ContextSizes, estimate_history_tokens
from kompend.agents.failure import AgentFailureKind, classify_agent_failure, record_unit_failure
from kompend.agents.generation import AgenticGenerationAgent, make_agentic_generation_agent
from kompend.agents.types import ResearchBudget, ToolGenerationDeps
from kompend.compilation.adaptation import ShrinkOutcome
from kompend.compilation.concept_broker import ConceptBroker
from kompend.compilation.concept_keys import normalize_concept_key
from kompend.compilation.flows.assembly import (
    merge_concepts_for_budget,
)
from kompend.compilation.flows.generation.budget import (
    _MAX_CONTEXT_CLAMPS,
    _agentic_budget,
    _known_titles_windows,
)
from kompend.compilation.flows.generation.context import plan_generation_request
from kompend.compilation.flows.generation.evidence import build_evidence_pack, evidence_windows
from kompend.compilation.flows.generation.prompt import _categories_block, build_known_titles
from kompend.compilation.flows.generation.segments import (
    _DEAD_REQUEST_KINDS,
    _PASS_CONTINUATION_KINDS,
    DecisionReport,
    _CoverageCredit,
    _failure_action,
    _format_uncovered_concepts,
    _retry_advised,
    _SegmentUnit,
    _shrink_and_requeue,
    prepare_source_segments,
)
from kompend.compilation.flows.generation.snapshots import ProgressSnapshotter
from kompend.compilation.flows.generation.writer import (
    _SOURCE_WIKILINK_RE,
    PlaceholderPageError,
    _resolve_page_kind,
    _sanitize_entity_type,
    assemble_wiki,
    drop_placeholder_pages,
    drop_unnameable_concepts,
)
from kompend.compilation.schema import GenerationOutput, GenerationPage
from kompend.compilation.source_search import SourceIndex
from kompend.compilation.step_recovery import (
    SegmentRecovery,
    extract_final_output,
    extract_saved_pages,
    generation_conversation,
    pass_run_id,
    scan_prefix,
    unit_run_prefix,
)
from kompend.compilation.two_phase import (
    ExtractionSet,
    TwoPhaseRuntime,
    extract_images_from_chunks,
    rate_suffix,
    slugify,
    upsert_node,
)
from kompend.core.models import ChunkTree, CompiledWiki, ImageRef, ResolvedChunk, WikiField, WikiNode, images_for_provenance
from kompend.core.models.enums import CacheDeps, ExtractionField, MetadataField, NodeType
from kompend.core.paths import safe_stem
from kompend.core.pipeline.entity_types import EntityTypeRegistry
from kompend.core.templates import get_template_loader
from kompend.core.utils.exceptions import (
    LLMContextOverflowError,
    LLMOutputError,
    LLMTransientError,
)
from kompend.llm.decision import DecisionState, ErrorAction
from kompend.llm.request_budget import RequestBudget, calibrated_density_for, chars_to_tokens, tokens_to_chars
from kompend.logging import LOG_SAMPLE_LIMIT, get_logger
from kompend.types import CacheValue

#: Passes one unit may spend on its own request budget when it has no batch
#: left to halve: a fresh budget on the same small batch is one honest
#: retry, and a second spent budget proves the session cannot finish it.
#: A unit whose batch can still be halved never reaches this bound - it is
#: replaced by two smaller units instead.
_MAX_SPENT_BUDGET_PASSES: Final[int] = 2

#: Usage-account stage prefix of the agentic generation stage: each segment
#: records under ``agenticgeneration:<seg_id>``, so ``per_stage`` yields
#: per-segment tokens and the pass loop can report its own deltas.
_GENERATION_STAGE: Final[str] = "agenticgeneration"


#: Tokens a concept's name shares with the segment text. Short and stop words
#: select nothing ("the", "mode", "audio" appear everywhere).
_CONCEPT_STOPWORDS: Final[frozenset[str]] = frozenset(
    {"and", "the", "for", "with", "from", "into", "based", "using", "method", "mode", "system", "process", "audio", "signal", "channel"}
)
_CONCEPT_TOKEN = re.compile(r"[a-z0-9]+")

#: Bounds for the evidence window attached to fetch_concepts(): large enough
#: to hold the matching passage, small enough that the tool result cannot
#: crowd out the generation request.
_EVIDENCE_WINDOW_MIN_CHARS: Final[int] = 600
_EVIDENCE_WINDOW_MAX_CHARS: Final[int] = 3600

#: Per-page generation cache: one validated page per (concept, its own source
#: text, model, pinned facts, prompt). Reuses finished pages when a unit's
#: concept pool or the corpus segmentation changes.
_PAGE_CACHE_LAYER: Final[str] = "generate_page"
_PAGE_CACHE_STAGE: Final[str] = "page_source_local"
_PAGE_CACHE_LEGACY_STAGE: Final[str] = "page"
_PAGE_PROMPT_TEMPLATES: Final[tuple[str, ...]] = (
    "compilation/generation_agentic_prompt.md.j2",
    "compilation/generation_agentic_system.md.j2",
    "compilation/generation_reminder.md.j2",
    "compilation/generation_resume.md.j2",
)

logger = get_logger(__name__)

_loader = get_template_loader()


def run_generation(
    compiler: TwoPhaseRuntime,
    extractions: ExtractionSet,
    chunks: list[ResolvedChunk],
    *,
    trees: list[ChunkTree] | None = None,
    pinned_facts: list[str] | None = None,
) -> CompiledWiki:
    """Phase 2: merge extractions and generate per-concept pages."""
    concepts = prepare_concepts(compiler, extractions)
    if not concepts:
        return CompiledWiki(
            nodes=[],
            edges=[],
            toc=[],
            metadata={
                WikiField.CHUNK_COUNT: len(chunks),
                MetadataField.TWO_PHASE: True,
                MetadataField.GENERATION_SKIPPED: True,
                MetadataField.CONCEPTS_AVAILABLE: 0,
                MetadataField.SKIP_REASON: "extraction returned no concepts",
                MetadataField.NODE_COUNT: 0,
            },
        )

    all_images = extract_images_from_chunks(chunks)
    pinned_clean = list(dict.fromkeys(f.strip() for f in (pinned_facts or []) if f and f.strip()))
    # Window the titles FIRST so the reservation and the prompt itself are
    # computed from the same head. The full list stays intact in deps and is
    # reachable through list_known_titles() — the head is a window, not a cut.
    known_titles = build_known_titles(compiler, concepts)
    titles_prompt, titles_page_chars = _known_titles_windows(compiler, known_titles)
    # Agentic-conversation fixed cost (everything that lands in the request
    # that is NOT the segment content): system template + rendered user
    # prompt (template + known_titles + pinned_facts) + tool-call framing
    # (read_segment + fetch_concepts round-trips) + the fetch result. The
    # planner adds the answer reserve and the safety margin, so the full
    # request (segment content + output budget) stays inside the context.
    budget = _agentic_budget(compiler, titles_prompt, titles_page_chars, pinned_clean)
    source_segments = prepare_source_segments(compiler, chunks, budget=budget)

    # The provider may enforce a smaller window than kompend planned against,
    # and it may name a still smaller one on a later attempt (a failover model
    # with a narrower context). Every rejection that names a lower limit lowers
    # the window, re-windows the titles, recomputes the segments and runs again -
    # the content is split across more segments, never cropped. The loop ends
    # when the provider repeats a limit kompend already plans against
    # (``_clamp_window`` refuses to move) or the cap is reached.
    clamps = 0
    while True:
        try:
            nodes, slug_to_idx, _caller_progress, decision_report = run_generation_resumable(
                compiler,
                concepts,
                source_segments,
                all_images,
                pinned_clean,
                known_titles=known_titles,
                known_titles_prompt=titles_prompt,
                known_titles_page_chars=titles_page_chars,
                budget=budget,
            )
            break
        except LLMContextOverflowError as exc:
            if (
                exc.stated_limit is None
                or clamps >= _MAX_CONTEXT_CLAMPS
                or not compiler._clamp_window(exc.stated_limit, reason=f"provider enforces {exc.stated_limit} tokens")
            ):
                raise
            clamps += 1
            # The titles windows are a fraction of the window; after the clamp
            # they must shrink with it, or the prompt keeps paying the old
            # window's share and the re-segmentation gains nothing. The full
            # list is untouched — only the window sizes move.
            titles_prompt, titles_page_chars = _known_titles_windows(compiler, known_titles)
            budget = _agentic_budget(compiler, titles_prompt, titles_page_chars, pinned_clean)
            try:
                source_segments = prepare_source_segments(compiler, chunks, budget=budget)
            except LLMOutputError as exc:
                # The clamped window cannot host the agentic turn: its fixed
                # overhead (system prompt, tool framing, titles window) no
                # longer leaves room for a segment. The generic handler would
                # point at the transcripts, but the run died in the planner.
                logger.error(
                    "TwoPhase: the clamped window (%d tokens) cannot host the agentic turn — %s",
                    compiler._context_window.max_input,
                    exc,
                )
                raise
        except ModelQuotaExceededError:
            # The model is circuit-broken for the rest of this run: every
            # remaining segment would be refused without a call. Stop here
            # instead of recording one refusal per segment.
            raise
        except LLMOutputError:
            # Generation produced no pages for at least one segment. The step
            # store keeps every segment transcript; a re-run recovers finished
            # segments and resumes the interrupted one mid-conversation.
            logger.warning(
                "TwoPhase: agentic generation raised — transcripts persisted. Re-run to retry the failed segment(s) only.",
            )
            raise

    wiki = assemble_wiki(compiler, nodes, slug_to_idx, chunks, extractions, concepts=concepts, pinned_clean=pinned_clean)
    if decision_report.budget_spent:
        # Holes, not run-ending errors: each unit spent its session budget
        # without a page, so nothing is left to retry here. Lint reads this
        # key and names the gap.
        wiki.metadata["budget_exhausted_segments"] = sorted(decision_report.budget_spent)
    if decision_report.engaged:
        # Provisional decision-tier facts for the compiler's metadata writer:
        # the tier ran, and these segments spent their budget unjudged.
        wiki.metadata["decision_unjudged_segments"] = sorted(decision_report.unjudged)
        wiki.metadata["decision_engaged"] = True
    return wiki


def prepare_concepts(compiler: TwoPhaseRuntime, extractions: ExtractionSet) -> list[dict[str, Any]]:
    """Merge and validate concepts and entities from extractions.

    Entities become mandatory pages (kind ``entity``); entity specs whose
    normalized key already exists as a concept are dropped so no page is
    duplicated. Returns empty list if neither yielded anything.
    """
    concepts = extractions.concept_pages()
    embed_model = compiler._config.embedding.model
    budget = compiler._config.budget
    concepts = merge_concepts_for_budget(
        concepts,
        embed_model,
        budget,
        decision=compiler._config.decision,
        fallback_models=compiler._config.llm.fallback_chain,
        cache=compiler._cache_store,
        ignore_model=compiler._config.cache_ignore_model,
    )
    concepts = _with_entity_pages(compiler, extractions, concepts)
    concepts, unnameable = drop_unnameable_concepts(concepts)
    if unnameable:
        logger.warning(
            "TwoPhase: dropped %d concept(s) whose name cannot carry a page title — %s",
            len(unnameable),
            ", ".join(repr(name) for name in unnameable[:LOG_SAMPLE_LIMIT]),
        )
    if concepts:
        sample_limit = compiler._config.display.concept_names
        logger.info(
            "TwoPhase: %d concept(s) ready for generation (sample: %s)",
            len(concepts),
            [c[ExtractionField.NAME] for c in concepts[:sample_limit]],
        )
    else:
        sample_keys: set[str] = set()
        for ext in extractions.extractions:
            for c in ext.concepts:
                sample_keys.update(c.model_fields)
        logger.warning(
            "TwoPhase: concept_pages() empty — extraction concept keys: %s",
            sorted(sample_keys) or "(no concepts returned)",
        )
    return concepts


def _with_entity_pages(
    compiler: TwoPhaseRuntime,
    extractions: ExtractionSet,
    concepts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Append entity pages that pass the per-type source gate.

    An entity spec reaches generation only when it spans at least
    ``compile.budget.entity_min_sources`` distinct sources, or the override
    for its ``type``. Entities below the gate stay folded into their source
    summary pages — their mentions are still part of the source content.
    """
    concept_keys = {normalize_concept_key(str(c.get(ExtractionField.NAME, ""))) for c in concepts}
    budget = compiler._config.budget
    thresholds = {str(kind).strip().casefold(): minimum for kind, minimum in budget.entity_min_sources_by_type.items()}
    entities: list[dict[str, Any]] = []
    folded = 0
    for entity in extractions.entity_pages():
        if normalize_concept_key(str(entity.get(ExtractionField.NAME, ""))) in concept_keys:
            continue
        entity_type = str(entity.get(ExtractionField.TYPE, "")).strip().casefold()
        required = thresholds.get(entity_type, budget.entity_min_sources)
        if len(entity.get("sources", [])) < required:
            folded += 1
            continue
        entities.append(entity)
    if folded:
        logger.info("TwoPhase: %d entity page(s) below the source gate folded into source summaries", folded)
    if entities:
        logger.info("TwoPhase: %d entity page(s) queued for generation", len(entities))
        concepts.extend(entities)
    return concepts


def run_generation_resumable(
    compiler: TwoPhaseRuntime,
    concepts: list[dict[str, Any]],
    source_segments: list[list[tuple[str, str]]],
    all_images: list[ImageRef],
    pinned_clean: list[str],
    *,
    known_titles: list[str] | None = None,
    known_titles_prompt: list[str] | None = None,
    known_titles_page_chars: int = 0,
    budget: RequestBudget | None = None,
) -> tuple[list[WikiNode], dict[str, int], dict[str, list[str]], DecisionReport]:
    """Run agentic generation with transcript-level resume.

    Every segment agent run is persisted to the step store
    (``.kompend/steps.db``) by the harness ``StepPersistence`` capability.
    On entry, finished segments are recovered from the store without a
    single LLM call, an interrupted segment continues its own conversation
    where the process died, and only segments without any persisted
    conversation start fresh. The store is keyed by the generation deps
    (extraction set, model, sizes, pinned facts): changed inputs open a
    new conversation instead of mixing old results into a new wiki.
    """
    store = SqliteStepStore(database=compiler._config.paths.step_db_file)
    if not compiler._active_gen_deps:
        logger.warning("TwoPhase: no generation deps set — step-store resume disabled for this run.")
    return generate_all_pages_agentic(
        compiler,
        concepts,
        source_segments,
        all_images,
        pinned_facts=pinned_clean,
        known_titles=known_titles,
        known_titles_prompt=known_titles_prompt,
        known_titles_page_chars=known_titles_page_chars,
        budget=budget,
        step_store=store,
    )


def generate_all_pages_agentic(
    compiler: TwoPhaseRuntime,
    concepts: list[dict[str, Any]],
    source_segments: list[list[tuple[str, str]]],
    all_images: list[ImageRef],
    *,
    pinned_facts: list[str],
    known_titles: list[str] | None = None,
    known_titles_prompt: list[str] | None = None,
    known_titles_page_chars: int = 0,
    budget: RequestBudget | None = None,
    step_store: StepStore | None = None,
) -> tuple[list[WikiNode], dict[str, int], dict[str, list[str]], DecisionReport]:
    """Run the segment loop, and release the search index on the way out.

    The index owns the judge pool — ``JUDGE_CONCURRENCY`` worker threads that
    each build one judge agent. It serves this run only, so it is closed here:
    after the last segment, and on the failing path too, because an exception
    must not leave a compile's threads behind in a long-lived process (an MCP
    server, repeated compiles). Closing is idempotent and the index stays
    readable — the pool is rebuilt if a later search needs it.

    The loop itself lives in :func:`_generate_pages_agentic`, which documents
    the segment, recovery, and shrink behaviour.
    """
    source_index = SourceIndex.from_segments(
        source_segments,
        embedding_model=compiler._config.embedding.model,
        decision=compiler._config.decision,
        usage_tracker=compiler._usage_tracker,
    )
    try:
        return _generate_pages_agentic(
            compiler,
            concepts,
            source_segments,
            all_images,
            pinned_facts=pinned_facts,
            known_titles=known_titles,
            known_titles_prompt=known_titles_prompt,
            known_titles_page_chars=known_titles_page_chars,
            budget=budget,
            step_store=step_store,
            source_index=source_index,
        )
    finally:
        source_index.close()


def _generate_pages_agentic(  # noqa: PLR0915 — per-segment loop + recovery; long by design
    compiler: TwoPhaseRuntime,
    concepts: list[dict[str, Any]],
    source_segments: list[list[tuple[str, str]]],
    all_images: list[ImageRef],
    *,
    pinned_facts: list[str],
    known_titles: list[str] | None = None,
    known_titles_prompt: list[str] | None = None,
    known_titles_page_chars: int = 0,
    budget: RequestBudget | None = None,
    step_store: StepStore | None = None,
    source_index: SourceIndex,
) -> tuple[list[WikiNode], dict[str, int], dict[str, list[str]], DecisionReport]:
    """Generate wiki pages using per-segment agentic tool loop.

    Replaces the nested ``for batch × for segment`` loop with per-segment
    agent runs.  Each agent discovers concepts via ``fetch_concepts()`` and
    loads source content via ``read_segment()`` tools, deciding batch size
    and coverage strategy itself.

    Uses :class:`ConceptBroker` for server-side concept assignment and the
    base context stack plus ``Memory`` and conversation search as agent
    capabilities for cross-segment judgment.

    When *step_store* is set, every pass is persisted
    (``StepPersistence``) under the generation deps as the conversation id
    and a deterministic per-pass run id: finished segments are recovered
    from the store, an interrupted segment resumes its conversation, and
    each pass gets ``search_conversation_history`` over its own transcript
    (``ConversationSearch``) so compaction cannot erase what the model
    already produced.

    Returns ``(nodes, slug_to_idx, caller_progress)``.
    """
    nodes: list[WikiNode] = []
    slug_to_idx: dict[str, int] = {}
    caller_progress: dict[str, list[str]] = {}
    len(source_segments)
    num_concepts = len(concepts)
    # One segment owns at most ``budget.concepts_per_segment`` concepts: every
    # pass of the agent loop below re-sends the segment content as context, so
    # a segment that owns a whole document's concept list pays one full prefill
    # per batch of pages. Extra segments reuse the source content round-robin -
    # content is read through the read_segment() tool, never cropped.
    per_segment = max(0, int(compiler._config.budget.concepts_per_segment))
    source_text_hashes = _source_text_hashes(source_segments)
    page_base_deps = None if compiler._config.no_cache else _page_cache_base_deps(compiler, pinned_facts)
    effective_budget = budget or _agentic_budget(
        compiler,
        known_titles_prompt or [],
        known_titles_page_chars,
        list(pinned_facts),
    )
    window_cpt = calibrated_density_for(compiler._config.llm, compiler._usage_tracker, compiler._model or "")
    # One tool result is a third of the request's content budget: three
    # windows cover a segment sized by the same budget, and the fixed
    # prompt, answer reserve and one more tool round still fit.
    source_window_chars = tokens_to_chars(max(1, effective_budget.content_tokens // 3), chars_per_token=window_cpt)
    content_budget_chars = tokens_to_chars(max(1, effective_budget.content_tokens), chars_per_token=window_cpt)
    evidence_window_chars = min(
        _EVIDENCE_WINDOW_MAX_CHARS,
        max(_EVIDENCE_WINDOW_MIN_CHARS, source_window_chars or _EVIDENCE_WINDOW_MAX_CHARS),
    )

    # Transcript identity: the *unit scope* (model, chunk sizes, pinned facts),
    # not the extraction set - a re-run that extracts a few new texts would
    # otherwise discard every finished unit. A unit's own key is its text plus
    # its concepts (``unit_run_prefix``), so changed material re-runs and
    # everything else replays.
    active_deps = getattr(compiler, "_active_gen_deps", None) if step_store is not None else None
    # Drop the extraction hash by name, not by value: the deps key is the
    # uppercase literal in the SDK round-trip and ``extractions`` in the enum.
    unit_scope = {key: value for key, value in (active_deps or {}).items() if str(key).upper() != CacheDeps.EXTRACTIONS.name}
    step_conversation = generation_conversation(unit_scope) if unit_scope else None
    resume_enabled = step_conversation is not None and not compiler._config.no_cache
    if step_store is not None and step_conversation is None:
        logger.warning("TwoPhase: step store present but no generation deps — transcripts will not be persisted.")
    categories = _categories_block(compiler._config.extraction_categories)

    entity_types_registry = EntityTypeRegistry(compiler._config.paths.entity_types_file)
    entity_types: dict[str, str] = {}
    overrides_applied = 0
    for c in concepts:
        if c.get("kind") != NodeType.ENTITY.value:
            continue
        name = str(c.get(ExtractionField.NAME, ""))
        key = normalize_concept_key(name)
        if not key:
            continue
        sanitized_model_choice = _sanitize_entity_type(str(c.get("type", "")))
        registered = entity_types_registry.get(key)
        if registered is not None:
            # Registry wins — surface the override count for diagnostics.
            entity_types[key] = registered
            if registered != sanitized_model_choice:
                overrides_applied += 1
        else:
            entity_types[key] = sanitized_model_choice
    if overrides_applied:
        logger.info(
            "Entity-type registry overrode model choice for %d concept(s)",
            overrides_applied,
        )

    # Deterministic kind for pre-assigned concept entries (mandatory entity
    # pages). A model that drops or alters the kind must not misfile these;
    # pages the model invents keep their own kind.
    preassigned_kinds: dict[str, str] = {normalize_concept_key(str(c.get(ExtractionField.NAME, ""))): str(c["kind"]) for c in concepts if c.get("kind")}
    # Coverage credit: rapidfuzz T2 + embedding T3 (single instances shared
    # across segments so title/concept embeddings are cached compile-wide).
    coverage = _CoverageCredit(compiler._config.embedding.model)
    # The source index is the caller's (it owns the judge pool and releases
    # it) — see generate_all_pages_agentic.

    def _absorb_pages(gen_output: GenerationOutput, seg_idx: int) -> set[str]:
        """Upsert a segment's produced pages into ``nodes``; return their titles."""
        titles: set[str] = set()
        for idx, page in enumerate(gen_output.pages):
            if not (page.content or "").strip():
                continue
            titles.add(normalize_concept_key(page.title or ""))
            node_id = slugify(page.title or f"concept-{seg_idx}-{idx}", max_length=compiler._config.llm.slug_max_length)
            kind = _resolve_page_kind(page.kind, page.title or "", preassigned_kinds, compiler._config.extraction_categories)
            page_content = _SOURCE_WIKILINK_RE.sub(r"[\1]", page.content)
            node_metadata: dict[str, Any] = {
                MetadataField.PROVENANCE: page.provenance,
                MetadataField.RELATED: page.related,
                MetadataField.TWO_PHASE: True,
                # The model that wrote THIS page - survives cache hits, so a
                # mixed-model wiki stays attributable per page (and a page
                # can be traced back to (and recompiled by) a better model).
                MetadataField.MODEL: compiler._model or "",
                # Only this page's sources' figures - see images_for_provenance.
                MetadataField.IMAGES: images_for_provenance(all_images, page.provenance),
                MetadataField.FRONTMATTER: {
                    "title": page.title or f"Concept {idx}",
                },
            }
            if kind is NodeType.ENTITY:
                node_metadata[MetadataField.ENTITY_TYPE] = entity_types.get(normalize_concept_key(page.title or ""), "entity")
            upsert_node(
                WikiNode(
                    id=node_id,
                    title=page.title or f"Concept {idx}",
                    content=page_content,
                    node_type=kind,
                    metadata=node_metadata,
                ),
                nodes,
                slug_to_idx,
            )
        return titles

    # Resolve the page cache BEFORE planning units: cached concepts must not
    # create generation sessions or keep partially-cached source segments
    # alive. Their pages are absorbed now; only the remaining concepts are
    # planned and handed to the broker.
    cached_pages: list[GenerationPage] = []
    remaining_concepts: list[dict[str, Any]] = []
    if page_base_deps is not None:
        for concept in concepts:
            cached_page = _cached_page_for_concept(compiler, concept, page_base_deps, source_text_hashes)
            if cached_page is not None:
                cached_pages.append(cached_page)
            else:
                remaining_concepts.append(concept)
    else:
        remaining_concepts = list(concepts)
    cached_titles: set[str] = set()
    if cached_pages:
        cached_titles = _absorb_pages(GenerationOutput(pages=cached_pages), -1)
        logger.info(
            "TwoPhase: reused %d of %d page(s) from the page cache (%d concept(s) remaining)",
            len(cached_titles),
            num_concepts,
            len(remaining_concepts),
        )

    natural_segments, natural_pools = _plan_units(remaining_concepts, source_segments, per_segment)
    natural_units = list(zip(natural_segments, natural_pools, strict=True))
    recovery_prefixes: list[str | None] = []
    for natural_segment, natural_pool in natural_units:
        prefix = (
            unit_run_prefix(step_conversation, natural_segment, [str(c.get(ExtractionField.NAME, "")) for c in natural_pool]) if step_conversation else None
        )
        if prefix is not None and step_store is not None and resume_enabled:
            recovery = scan_prefix(step_store, step_conversation, prefix)
            if recovery.snapshot is None:
                prefix = None
        elif not resume_enabled:
            prefix = None
        recovery_prefixes.append(prefix)
    planned_units = _coalesce_units(
        natural_units,
        recovery_prefixes,
        per_segment=per_segment,
        window_chars=evidence_window_chars,
        content_budget_chars=content_budget_chars,
    )
    num_segments = len(planned_units)
    broker = ConceptBroker.from_pools([pool for _segment, pool, _prefix in planned_units])
    if len(planned_units) != len(natural_units):
        logger.info(
            "TwoPhase: coalesced %d remaining unit(s) into %d generation session(s)",
            len(natural_units),
            num_segments,
        )
    logger.info(
        "TwoPhase: agentic generation - %d concept(s) remaining, %d segment(s)",
        len(remaining_concepts),
        num_segments,
    )
    gen_progress_total = num_concepts
    pages_done = min(len(cached_titles), gen_progress_total)
    if num_segments > 0:
        compiler._report(
            pages_done,
            gen_progress_total,
            f"generating wiki ({len(remaining_concepts)} concepts, {num_segments} segments, {len(cached_titles)} cached)",
        )

    # Loop-1 work queue: a unit that overflows the window is halved and its
    # halves re-queued in its place, so the loop below processes strictly
    # smaller units until every concept is paged or the adaptation budget
    # (``budget.segment_shrink_attempts``) is spent.
    max_splits = max(0, int(compiler._config.budget.segment_shrink_attempts))
    pending: deque[_SegmentUnit] = deque(
        _SegmentUnit(
            label=f"segment {i + 1}/{num_segments}",
            seg_id=ConceptBroker.caller_id(i),
            segment=segment,
            run_prefix=fixed_prefix
            if fixed_prefix is not None
            else (unit_run_prefix(step_conversation, segment, [str(c.get(ExtractionField.NAME, "")) for c in pool]) if step_conversation else None),
            seg_idx=i,
            depth=0,
        )
        for i, (segment, pool, fixed_prefix) in enumerate(planned_units)
    )
    snapshotter = ProgressSnapshotter(
        compiler._config.paths.base_dir,
        every_units=compiler._config.budget.progress_snapshot_units,
        every_minutes=compiler._config.budget.progress_snapshot_minutes,
    )
    snapshotter.log_cadence()

    def _snapshot_progress() -> None:
        snapshotter.record_unit(nodes, len(pending))

    # Segments the decision model skipped: they contribute no page, and the
    # run says so once, at the end, instead of leaving a silent hole.
    skipped_segments: list[str] = []
    # Segments that spent their pass budget without the decision tier ever
    # answering. They become recorded holes, not run-ending errors.
    unjudged_segments: list[str] = []
    # Segments whose concept batch could not be halved further and still
    # spent the session's request budget without a page. A recorded hole: the
    # concepts stay named as uncovered and the run continues with the others.
    budget_spent_segments: list[str] = []
    # Every FailureVerdict state the run produced: the compiler derives the
    # decision_model_state wiki metadata from these.
    decision_states: list[DecisionState] = []
    while pending:
        unit = pending.popleft()
        seg_label, seg_id, segment, seg_prefix, seg_idx, depth = unit
        # Transcript recovery: a finished unit replays its pages without an
        # LLM call; an interrupted one resumes its own conversation.
        # Sub-units carry derived run prefixes and recover like their parent.
        recovery = (
            scan_prefix(step_store, step_conversation, seg_prefix)
            if step_store is not None and resume_enabled and seg_prefix is not None
            else SegmentRecovery(snapshot=None, interrupted=False, attempts=0)
        )
        if recovery.snapshot is not None and not recovery.interrupted:
            recovered = extract_final_output(recovery.snapshot.messages, GenerationOutput)
            recovery_pages = _combine_pages(
                extract_saved_pages(recovery.snapshot.messages),
                recovered.pages if recovered is not None else [],
            )
            seg_titles = set()
            rejected_recovery = False
            if recovery_pages:
                try:
                    gated = drop_placeholder_pages(GenerationOutput(pages=recovery_pages), unit=seg_label)
                except PlaceholderPageError as exc:
                    rejected_recovery = True
                    record_unit_failure(
                        stage="agentic-generation-recovery",
                        unit=seg_id,
                        exc=exc,
                        attempts=recovery.attempts,
                    )
                else:
                    seg_titles = _absorb_pages(gated, seg_idx)
            if seg_titles:
                broker.mark_caller_consumed(seg_id, seg_titles)
                caller_progress[seg_id] = sorted(seg_titles)
                pages_done = min(pages_done + len(seg_titles), gen_progress_total)
                logger.info(
                    "TwoPhase: agentic %s recovered from the step store - skipping (%d page(s), attempt %d).",
                    seg_label,
                    len(seg_titles),
                    recovery.attempts,
                )
                compiler._report(
                    pages_done,
                    gen_progress_total,
                    generation_detail(
                        pages_done,
                        gen_progress_total,
                        note="(recovered)",
                        rate=rate_suffix(compiler._usage_tracker),
                    ),
                )
                _snapshot_progress()
                continue
            if rejected_recovery:
                logger.info(
                    "TwoPhase: agentic %s replayed a saved page set carrying rejected placeholder page(s) - re-running fresh.",
                    seg_label,
                )
            else:
                logger.info(
                    "TwoPhase: agentic %s has a finished transcript without a readable result - re-running fresh.",
                    seg_label,
                )
            recovery = SegmentRecovery(snapshot=None, interrupted=False, attempts=recovery.attempts)
        resume_history = recovery.history if recovery.snapshot is not None else None
        if resume_history is not None:
            logger.info(
                "TwoPhase: agentic %s resuming interrupted conversation (attempt %d).",
                seg_label,
                recovery.attempts,
            )
        compiler._report(pages_done, gen_progress_total, generation_detail(pages_done, gen_progress_total))
        logger.info("TwoPhase: agentic %s", seg_label)

        content_block = "\n\n".join(f"### {label}\n{content}" for label, content in segment)

        agent = make_agentic_generation_agent(
            model_string=compiler._model or "",
            timeout=compiler._timeout,
            skills=compiler._config.skills,
            delta_retry_enabled=compiler._config.llm.delta_retry_enabled,
            context_manager=compiler._config.llm.context_manager,
            context_window=compiler._context_window.max_input,
            usage_tracker=compiler._usage_tracker,
            llm=compiler._config.llm,
            step_store=step_store,
        )
        agent.stage_override = f"{_GENERATION_STAGE}:{seg_id}"

        unit_concepts = broker.remaining_concepts(seg_id)
        evidence_pack = build_evidence_pack(
            unit_concepts,
            segment,
            window_chars=evidence_window_chars,
        )
        deps = ToolGenerationDeps(
            source_content=content_block,
            source_window_chars=source_window_chars,
            source_id=seg_id,
            pinned_facts=pinned_facts,
            categories=categories,
            known_titles=known_titles or [],
            known_titles_prompt=known_titles_prompt or [],
            known_titles_page_chars=known_titles_page_chars,
            concept_broker=broker,
            source_index=source_index,
            evidence_by_concept=evidence_pack,
        )
        if resume_history is not None:
            deps.saved_pages = extract_saved_pages(resume_history)

        # Force full concept coverage: small models often stop after the first
        # fetch_concepts batch instead of looping until the broker is drained.
        # Re-run the segment agent until its assigned concepts are exhausted,
        # bounded by a hard cap (one pass per concept maximum).
        start_remaining = broker.remaining(seg_id)
        cap = start_remaining + 1
        passes = 0
        budget_spent_passes = 0
        gen_output = None
        last_error: str | None = None
        # The verdict that consumed the segment's last pass, and whether the
        # decision model asked for it. The tail decides the run outcome from
        # these two facts, so a reader never has to reconstruct them.
        last_verdict = "none"
        last_kind: AgentFailureKind | None = None
        model_skip = False
        # Whether the segment's last pass ended without a judgment (the
        # decision tier was unavailable). The tail turns a spent unjudged
        # budget into a recorded hole instead of failing the compile.
        unjudged = False
        seg_start_nodes = len(nodes)
        seg_titles: set[str] = set()  # normalized page titles produced for this segment
        seg_consumed_names: list[str] = list(caller_progress.get(seg_id, []))  # recovered from the transcript store
        # Request-fit guard: the segment content is placed in the conversation
        # by read_segment (a tool result), and the model still needs room for
        # its answer (context_window.answer_reserve) on top. If even ONE call
        # would exceed the window,
        # fail loudly now instead of letting Ollama stall/time out mid-stream.
        # The no-crop rule is honored: we never silently clamp max_tokens;
        # content is preserved by splitting into smaller segments at the
        # sizing stage.
        # A resumed transcript threads on every pass of this segment, so its
        # tokens are priced with the same density the segment was sized with:
        # the payload shrinks so payload + history stays inside usable, and a
        # segment that cannot shrink keeps the loud failure the error carries.
        _sizing_cpt = calibrated_density_for(compiler._config.llm, compiler._usage_tracker, compiler._model or "")
        prepass = plan_generation_request(
            unit_id=seg_id,
            payload=content_block,
            history=resume_history,
            max_adaptations=max_splits,
            budget=effective_budget,
            chars_per_token=_sizing_cpt,
        )
        if prepass.history_tokens:
            logger.info(
                "TwoPhase: agentic %s prices %d resumed history tokens against the segment budget",
                seg_label,
                prepass.history_tokens,
            )
        if prepass.cause is not None:
            # Pre-pass split: a resumed transcript can push an otherwise
            # fittable segment over the window, and no pass ran yet to
            # overflow into the Loop-1 path. Split the segment the same way
            # a mid-pass overflow would — the halves carry fresh transcript
            # prefixes, so they run without the oversized thread. A segment
            # that cannot split keeps the loud failure the error carries.
            overflow = _prepass_overflow(seg_label, seg_id, prepass, resume_history)
            record_unit_failure(stage=f"Agentic generation for {seg_label}", unit=seg_id, exc=overflow)
            outcome = _shrink_and_requeue(
                broker,
                coverage,
                compiler,
                pending,
                unit,
                start_remaining=start_remaining,
                seg_titles=seg_titles,
                max_splits=max_splits,
                kind=AgentFailureKind.CONTEXT_OVERFLOW,
                err=str(overflow),
                cause=prepass.cause,
                sizes=overflow.sizes,
                budget=effective_budget,
                chars_per_token=_sizing_cpt,
                prepass=True,
            )
            if outcome in (ShrinkOutcome.SPLIT, ShrinkOutcome.RESET):
                _snapshot_progress()
                continue
            raise overflow
        # The debug hint of the pass that ended the segment. A reset or split
        # breaks out before the assignment below, so it must exist up front.
        debug_file = None
        while broker.remaining(seg_id) > 0 and passes < cap:
            # One pass = one agent run. The agent base owns the whole-request
            # retry policy (``compile.llm.transient_retries``), so a transient
            # failure only reaches this loop after those retries are spent.
            passes += 1
            last_error = None
            action = ErrorAction.SKIP
            retry_pass = False
            # The verdict that consumed this pass. The tail reports it, so a
            # reader can tell a spent budget from an abandoned segment.
            last_verdict = "none"
            last_kind = None
            model_skip = False
            # Whether this pass ended without a judgment (the decision tier
            # was unavailable). Reset every pass; the tail turns a spent
            # unjudged budget into a recorded hole instead of failing.
            unjudged = False
            # A fresh research allowance per pass: one pass is one agent run, so
            # the share of its request budget starts whole every time.
            deps.research_budget = _research_budget(compiler, agent, deps)
            # Per-pass attribution snapshots: the INFO line below reports their
            # deltas, so attribution is one line per pass, never per call.
            pass_started = time.monotonic()
            saved_before = len(deps.saved_pages)
            stage_key = agent.stage
            stage_before = dict(compiler._usage_tracker.per_stage.get(stage_key, {}))
            pass_turns: int | None = None
            try:
                gen_output, pass_messages = agent.run_with_messages(
                    deps,
                    message_history=resume_history,
                    user_prompt=None if resume_history is None else _loader.render("compilation/generation_resume.md.j2"),
                    conversation_id=step_conversation,
                    run_id=pass_run_id(seg_prefix, recovery.attempts + 1, passes) if seg_prefix else None,
                )
                resume_history = None  # only the first pass continues the old conversation
                pass_turns = sum(isinstance(message, ModelResponse) for message in pass_messages)
                # Merge page-level save_page() submissions with any pages in
                # the final result; each page was validated at save time and
                # survives sibling failures/retries.
                gen_output = GenerationOutput(
                    pages=_combine_pages(
                        list(deps.saved_pages),
                        list(gen_output.pages) if gen_output is not None else [],
                    )
                )
                gen_output = drop_placeholder_pages(gen_output, unit=seg_label)
            except LLMContextOverflowError as exc:
                # The unit did not fit the provider's window. Loop 1 earns
                # it a smaller re-plan; only a unit that cannot shrink keeps
                # the loud failure the error carries.
                last_kind = AgentFailureKind.CONTEXT_OVERFLOW
                outcome = _shrink_and_requeue(
                    broker,
                    coverage,
                    compiler,
                    pending,
                    unit,
                    start_remaining=start_remaining,
                    seg_titles=seg_titles,
                    max_splits=max_splits,
                    kind=AgentFailureKind.CONTEXT_OVERFLOW,
                    err=str(exc),
                    cause=getattr(exc, "cause", None),
                    sizes=getattr(exc, "sizes", None),
                    budget=effective_budget,
                    chars_per_token=_sizing_cpt,
                )
                if outcome in (ShrinkOutcome.SPLIT, ShrinkOutcome.RESET):
                    last_verdict = "reset" if outcome is ShrinkOutcome.RESET else "split"
                    gen_output = None
                    break
                if outcome is ShrinkOutcome.ABORT:
                    raise LLMOutputError(f"Agentic generation aborted for '{seg_id}': {exc}") from exc
                if outcome is ShrinkOutcome.SKIP:
                    last_verdict = "skip"
                    model_skip = True
                    gen_output = None
                    last_error = str(exc)
                    break
                raise
            except ModelQuotaExceededError:
                # Run-wide refusal: the next segment would be refused too.
                raise
            except (LLMTransientError, LLMOutputError) as exc:
                kind = classify_agent_failure(exc)
                last_kind = kind
                verdict = _failure_action(
                    compiler,
                    exc,
                    stage=f"agentic-generation:{seg_id}",
                    attempt=passes,
                    max_attempts=cap,
                    transient=kind is AgentFailureKind.TRANSIENT,
                )
                action = verdict.action
                decision_states.append(verdict.decision_state)
                record_unit_failure(stage="agentic-generation", unit=seg_id, exc=exc, attempts=passes)
                if action is ErrorAction.ABORT:
                    raise LLMOutputError(f"Agentic generation aborted for '{seg_id}': {exc}") from exc
                gen_output = None
                last_error = str(exc)
                outcome = _shrink_and_requeue(
                    broker,
                    coverage,
                    compiler,
                    pending,
                    unit,
                    start_remaining=start_remaining,
                    seg_titles=seg_titles,
                    max_splits=max_splits,
                    kind=kind,
                    err=str(exc),
                    cause=getattr(exc, "cause", None),
                    sizes=getattr(exc, "sizes", None),
                    budget=effective_budget,
                    chars_per_token=_sizing_cpt,
                )
                if outcome in (ShrinkOutcome.SPLIT, ShrinkOutcome.RESET):
                    last_verdict = "reset" if outcome is ShrinkOutcome.RESET else "split"
                    break
                if outcome is ShrinkOutcome.ABORT:
                    raise LLMOutputError(f"Agentic generation aborted for '{seg_id}': {exc}") from exc
                retry_pass = kind in _PASS_CONTINUATION_KINDS or _retry_advised(kind, verdict)
                # A skip ends the ATTEMPT, not the segment: the next pass
                # carries different material (the concepts the broker still
                # holds and a fresh prompt), so the segment keeps asking
                # within its budget. A request that died has nothing new to
                # offer - there the skip ends the segment as well.
                model_skip = (verdict.from_model and action is ErrorAction.SKIP) or outcome is ShrinkOutcome.SKIP
                if model_skip:
                    last_verdict = "skip"
                    retry_pass = kind in _PASS_CONTINUATION_KINDS
                else:
                    last_verdict = "retry" if retry_pass else "gave-up"
                if verdict.decision_state is DecisionState.UNAVAILABLE:
                    # The tier never answered: spend the remaining passes on
                    # the deterministic fallback instead of ending here. A
                    # spent unjudged budget becomes a recorded hole at the tail.
                    unjudged = True
                    last_verdict = "unjudged"
                    retry_pass = passes < cap
            except Exception as exc:  # PydanticAI raises many subclassed errors; treat uniformly
                kind = classify_agent_failure(exc)
                last_kind = kind
                record_unit_failure(stage="agentic-generation", unit=seg_id, exc=exc, attempts=passes)
                gen_output = None
                last_error = str(exc)
                verdict = _failure_action(
                    compiler,
                    exc,
                    stage=f"agentic-generation:{seg_id}",
                    attempt=passes,
                    max_attempts=cap,
                    transient=kind is AgentFailureKind.TRANSIENT,
                )
                action = verdict.action
                if action is ErrorAction.ABORT:
                    raise LLMOutputError(f"Agentic generation aborted for '{seg_id}': {exc}") from exc
                retry_pass = kind in _PASS_CONTINUATION_KINDS or _retry_advised(kind, verdict)
                outcome = _shrink_and_requeue(
                    broker,
                    coverage,
                    compiler,
                    pending,
                    unit,
                    start_remaining=start_remaining,
                    seg_titles=seg_titles,
                    max_splits=max_splits,
                    kind=kind,
                    err=str(exc),
                    cause=getattr(exc, "cause", None),
                    sizes=getattr(exc, "sizes", None),
                    budget=effective_budget,
                    chars_per_token=_sizing_cpt,
                )
                if outcome in (ShrinkOutcome.SPLIT, ShrinkOutcome.RESET):
                    last_verdict = "reset" if outcome is ShrinkOutcome.RESET else "split"
                    break
                if outcome is ShrinkOutcome.ABORT:
                    raise LLMOutputError(f"Agentic generation aborted for '{seg_id}': {exc}") from exc
                model_skip = (verdict.from_model and action is ErrorAction.SKIP) or outcome is ShrinkOutcome.SKIP
                if model_skip:
                    last_verdict = "skip"
                    retry_pass = kind in _PASS_CONTINUATION_KINDS
                else:
                    last_verdict = "retry" if retry_pass else "gave-up"
                decision_states.append(verdict.decision_state)
                if verdict.decision_state is DecisionState.UNAVAILABLE:
                    # Same unjudged rule as above: keep spending the budget.
                    unjudged = True
                    last_verdict = "unjudged"
                    retry_pass = passes < cap
            debug_file = getattr(agent, "_last_debug_file", None)

            if gen_output is None and deps.saved_pages:
                try:
                    gen_output = drop_placeholder_pages(
                        GenerationOutput(pages=_combine_pages(list(deps.saved_pages), [])),
                        unit=seg_label,
                    )
                except PlaceholderPageError:
                    gen_output = None

            # One INFO per pass: this pass's usage deltas under its segment
            # stage key, the pages it added, its turns and research share.
            stage_after = compiler._usage_tracker.per_stage.get(stage_key, {})
            calls = int(stage_after.get("calls", 0.0) - stage_before.get("calls", 0.0))
            pages_added = max(0, len(gen_output.pages) - saved_before) if gen_output is not None else 0
            logger.info(
                "TwoPhase: agentic pass %s pass=%d/%d calls=%d prompt=%d completion=%d cache_read=%d "
                "pages_added=%d pages_per_call=%.2f turns=%s research=%s refused=%d wall_s=%.1f",
                seg_label,
                passes,
                cap,
                calls,
                int(stage_after.get("prompt", 0.0) - stage_before.get("prompt", 0.0)),
                int(stage_after.get("completion", 0.0) - stage_before.get("completion", 0.0)),
                int(stage_after.get("cache_read", 0.0) - stage_before.get("cache_read", 0.0)),
                pages_added,
                pages_added / calls if calls else 0.0,
                pass_turns if pass_turns is not None else "n/a",
                "unbounded" if deps.research_budget is None else f"{deps.research_budget.spent}/{deps.research_budget.limit}",
                deps.research_budget.refused_turns if deps.research_budget is not None else 0,
                time.monotonic() - pass_started,
            )

            if gen_output is None:
                if last_kind is AgentFailureKind.REQUEST_BUDGET:
                    # Reaching here means the batch could not be halved (a
                    # splittable one was re-queued as two smaller units). The
                    # decision model may have skipped it outright; otherwise
                    # the first spent budget earns one pass with a fresh
                    # budget, and a second proves the session cannot finish
                    # this batch. Either way the tail records a hole.
                    budget_spent_passes += 1
                    if model_skip:
                        retry_pass = False
                        last_verdict = "budget-skipped"
                    elif budget_spent_passes >= _MAX_SPENT_BUDGET_PASSES:
                        retry_pass = False
                        last_verdict = "budget-exhausted"
                logger.warning(
                    "TwoPhase: agentic %s (caller_id=%s, pass=%d/%d, remaining=%d) failed — %s (debug: %s)",
                    seg_label,
                    seg_id,
                    passes,
                    cap,
                    broker.remaining(seg_id),
                    "retrying" if retry_pass else "skipping",
                    debug_file or "(none)",
                )
                # Stranded work check: fetched-but-unpaged concepts sit in
                # the consumed region past the cursor — put them back at the
                # front so the next pass (or the tail below) accounts for
                # every assigned concept instead of reporting an empty pool
                # for a unit that did work.
                stranded = [c for c in broker.consumed(seg_id) if not coverage.covered(str(c.get(ExtractionField.NAME, "")), seg_titles)]
                if stranded:
                    broker.requeue(seg_id, stranded)
                if retry_pass:
                    continue
                break

            empty_pages = [p for p in gen_output.pages if not (p.content or "").strip()]
            if empty_pages:
                names = ", ".join(p.title or "(untitled)" for p in empty_pages)
                debug_hint = f" (debug: {debug_file})" if debug_file else ""
                logger.warning(
                    "TwoPhase: agentic %s: %d/%d pages have empty content — filtered out ([%s]).%s",
                    seg_label,
                    len(empty_pages),
                    len(gen_output.pages),
                    names,
                    debug_hint,
                )

            for title_key in _absorb_pages(gen_output, seg_idx):
                seg_titles.add(title_key)
            _cache_generated_pages(compiler, list(gen_output.pages), unit_concepts, page_base_deps, source_text_hashes)

            # Requeue fetched-but-uncovered concepts: the model may fetch a
            # batch and only produce pages for part of it. Coverage credit
            # routes through _CoverageCredit (rapidfuzz T2 + embedding T3)
            # so titles like "P.10 G.100 Recommendation" credit concept
            # "ITU-T P.10/G.100" instead of burning requeue passes.
            uncovered_fetched = [c for c in broker.consumed(seg_id) if not coverage.covered(str(c.get(ExtractionField.NAME, "")), seg_titles)]
            if uncovered_fetched:
                broker.requeue(seg_id, uncovered_fetched)

            # Report page-based progress: pages produced for this segment,
            # bounded by its broker share (prior segments count fully).
            # pages_done itself must NEVER exceed gen_progress_total, so
            # we cap the running value to avoid the bar overflowing
            # ``[N/338]`` when the model under-produces for a segment.
            # The bar carries two numbers and no labels: the pages done
            # overall, and the pages done inside the current segment.
            seg_progress = min(len(seg_titles), start_remaining)
            running = min(pages_done + seg_progress, gen_progress_total)
            rate_s = rate_suffix(compiler._usage_tracker)
            compiler._report(
                running,
                gen_progress_total,
                generation_detail(running, gen_progress_total, seg_progress, start_remaining, rate=rate_s),
            )

        # A reset or a split replaced this unit in `pending`: the replacement
        # owns the segment content and the concept pool. Falling through here
        # would read the parent's still-uncovered concepts as a hole - or,
        # with no page at all, fail the run - before the replacement ever
        # runs. Pages the parent produced before the replacement keep their
        # record (the tail's merge folds the sub-units in).
        if last_verdict in ("reset", "split"):
            if seg_titles:
                caller_progress[seg_id] = sorted(set(caller_progress.get(seg_id, [])) | seg_titles)
            _snapshot_progress()
            continue

        # Credit the segment with the pages actually produced, not the
        # broker share (which assumes full coverage and would over-credit
        # when the model fails to page every fetched concept).
        pages_done = min(pages_done + len(seg_titles), gen_progress_total)

        # caller_progress records the consumed concept names for this run's
        # return value (the transcripts in the step store are the durable
        # resume record).
        produced_names = sorted(seg_titles)
        seg_consumed_names.extend(produced_names)
        caller_progress[seg_id] = list(dict.fromkeys(seg_consumed_names))  # dedupe, preserve order
        _snapshot_progress()

        uncovered = broker.remaining(seg_id)
        # One batch outcome per unit, not per pass: a failed attempt whose
        # retry succeeds is not a failed batch, and must neither block the
        # generation cache nor trip the model failure-rate stop. Only a unit
        # that finished with uncovered concepts is recorded as failed.
        compiler._batch_tracker.record(failed=uncovered > 0)
        if uncovered > 0:
            len(nodes) - seg_start_nodes
            sample = _format_uncovered_concepts(broker, seg_id, limit=10)
            debug_hint = f" (debug: {debug_file})" if debug_file else ""
            if not seg_titles:
                if model_skip and last_kind not in _DEAD_REQUEST_KINDS:
                    # The decision model told us to stop spending passes on
                    # this segment, and the request did not die — it answered
                    # and the session was wasted. A deliberate verdict, not a
                    # hole in the run: the segment has no page, the reason is
                    # recorded, and the run continues (run ca5ed259 ended the
                    # compile on exactly this because the kind was not an
                    # empty answer).
                    logger.warning(
                        "TwoPhase: agentic %s (caller_id=%s) produced no page(s) for any of its %d assigned "
                        "concept(s) (passes=%d, cap=%d, verdict=%s) - the decision model skipped it: %s. "
                        "The segment contributes no page and the run continues. Uncovered: [%s].%s",
                        seg_label,
                        seg_id,
                        start_remaining,
                        passes,
                        cap,
                        last_verdict,
                        last_error or "no error text",
                        sample,
                        debug_hint,
                    )
                    skipped_segments.append(seg_label)
                elif last_verdict in ("budget-exhausted", "budget-skipped"):
                    # The model never reached its pages and the batch could
                    # not be halved further: the session, not the request,
                    # ran out. The hole is recorded and the run continues.
                    # The concepts stay named so lint reports the gap and a
                    # re-run resumes just this unit.
                    logger.warning(
                        "TwoPhase: agentic %s (caller_id=%s) spent its session request budget without a page "
                        "(%s, %s) — the segment contributes no page and the run continues. Uncovered: [%s].%s",
                        seg_label,
                        seg_id,
                        last_verdict,
                        last_error or "no error text",
                        sample,
                        debug_hint,
                    )
                    budget_spent_segments.append(seg_label)
                elif unjudged:
                    # The decision tier never answered, so the segment could
                    # not be judged — but the request itself did not die
                    # (a dead request raises below). The budget is spent, the
                    # hole is recorded, and the run continues degraded.
                    logger.warning(
                        "TwoPhase: agentic %s (caller_id=%s) spent its %d pass(es) without a decision-model judgment "
                        "(%s) — the segment contributes no page and the run continues. Uncovered: [%s].%s",
                        seg_label,
                        seg_id,
                        passes,
                        last_error or "no error text",
                        sample,
                        debug_hint,
                    )
                    unjudged_segments.append(seg_label)
                else:
                    # Hard fail: no pages at all. The transcript is already in
                    # the step store, so re-running retries only this segment.
                    # Distinguish a model that never called the tool (tool-call
                    # support problem) from one that fetched and then the request
                    # died (timeout/overflow - a sizing or provider problem).
                    fetched = broker.consumed(seg_id)
                    if fetched:
                        cause = f"it called fetch_concepts {len(fetched)}× but the request failed: {last_error}"
                        hint = "This is not a tool-calling problem — check the request size vs the model's context window."
                    elif last_error:
                        cause = f"the request failed before it called fetch_concepts: {last_error}"
                        hint = (
                            "The tool was never reached — check the request size vs the model's context window "
                            "(a failed context compaction surfaces here) before suspecting tool-calling support."
                        )
                    else:
                        cause = "it never called the fetch_concepts tool"
                        hint = "The model is not using the fetch_concepts tool; check its tool-calling support."
                    raise LLMOutputError(
                        f"Agentic generation for {seg_label} (caller_id={seg_id}) produced no page(s) for any of its "
                        f"{start_remaining} assigned concept(s) (passes={passes}, cap={cap}, verdict={last_verdict}): {cause}. "
                        f"caller_progress={caller_progress.get(seg_id, [])}. "
                        f"Uncovered: [{sample}].{debug_hint} {hint}"
                    )
            else:
                logger.warning(
                    "TwoPhase: agentic %s (caller_id=%s) ended with %d/%d concept(s) still uncovered "
                    "(passes=%d, cap=%d) — these will have no page. "
                    "produced_for_this_seg=%d. Uncovered: [%s].%s",
                    seg_label,
                    seg_id,
                    uncovered,
                    start_remaining,
                    passes,
                    cap,
                    len(seg_titles),
                    sample,
                    debug_hint,
                )

    # Merge Loop-1 sub-unit progress back into the parent segment keys, so
    # the run's return value keeps one entry per segment. The transcripts
    # stay per-unit in the step store — that is the durable resume record.
    for i in range(num_segments):
        parent = ConceptBroker.caller_id(i)
        subs = sorted(k for k in caller_progress if k.startswith(parent + "/"))
        if subs:
            merged = list(dict.fromkeys(caller_progress.get(parent, []) + [n for k in subs for n in caller_progress[k]]))
            caller_progress[parent] = merged
            for k in subs:
                del caller_progress[k]

    if skipped_segments:
        logger.warning(
            "TwoPhase: %d segment(s) were skipped by the decision model and contribute no page: %s",
            len(skipped_segments),
            ", ".join(skipped_segments),
        )
    if unjudged_segments:
        logger.warning(
            "TwoPhase: %d segment(s) spent their pass budget without a decision-model judgment and contribute no page: %s",
            len(unjudged_segments),
            ", ".join(unjudged_segments),
        )
    if budget_spent_segments:
        logger.warning(
            "TwoPhase: %d segment(s) spent their request budget without a page and could not shrink further: %s",
            len(budget_spent_segments),
            ", ".join(budget_spent_segments),
        )

    compiler._report(gen_progress_total, gen_progress_total, "generating complete")
    return (
        nodes,
        slug_to_idx,
        caller_progress,
        DecisionReport(
            engaged=bool(decision_states),
            unjudged=tuple(unjudged_segments),
            budget_spent=tuple(budget_spent_segments),
        ),
    )


def _page_cache_base_deps(
    compiler: TwoPhaseRuntime,
    pinned_facts: list[str],
) -> dict[str, str]:
    """Run-level identity shared by every cached page."""
    pin_text = "\n".join(sorted(str(f).strip() for f in pinned_facts if str(f).strip()))
    skills_text = json.dumps(compiler._config.skills, sort_keys=True, ensure_ascii=False)
    prompt_text = "\n".join(
        (
            _generation_templates_identity(),
            _categories_block(compiler._config.extraction_categories),
            str(compiler._config.llm.data_format),
            skills_text,
        )
    )
    deps = {
        CacheDeps.PINNED_FACTS: hashlib.sha256(pin_text.encode("utf-8")).hexdigest(),
        CacheDeps.PROMPT: hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
        CacheDeps.STAGE: _PAGE_CACHE_STAGE,
    }
    if not compiler._config.cache_ignore_model:
        deps[CacheDeps.MODEL] = compiler._model or ""
    return deps


def _source_text_hashes(source_segments: list[list[tuple[str, str]]]) -> dict[str, str]:
    """Content hash per source label, independent of segment packing.

    Page cache keys must survive source-set growth: when a new source changes
    how sources are grouped into segments, an unchanged source's pages still
    have the same material. Joining all pieces of one label recovers the
    source's text regardless of where segment boundaries fell.
    """
    bodies: dict[str, str] = {}
    for segment in source_segments:
        for label, content in segment:
            key = safe_stem(label)
            bodies[key] = bodies.get(key, "") + content
    return {label: hashlib.sha256(body.encode("utf-8")).hexdigest() for label, body in bodies.items()}


def _cached_page_for_concept(
    compiler: TwoPhaseRuntime,
    concept: dict[str, Any],
    base_deps: dict[str, str],
    source_text_hashes: dict[str, str],
) -> GenerationPage | None:
    """Return a validated cached page for *concept*, or None."""
    if compiler._config.no_cache:
        return None
    cached = compiler._cache_store.get_dict(_PAGE_CACHE_LAYER, _page_cache_deps(concept, base_deps, source_text_hashes))
    page = _page_from_cached(cached, concept)
    if page is not None:
        return page
    # Raw-hash entries from the first source-local cache release: migrate them
    # to the order-independent identity on first hit.
    raw = _page_from_cached(
        compiler._cache_store.get_dict(_PAGE_CACHE_LAYER, _page_cache_deps(concept, base_deps, source_text_hashes, canonical=False)),
        concept,
    )
    if raw is not None:
        _store_cached_page(compiler, concept, raw, base_deps, source_text_hashes)
        return raw
    legacy = compiler._cache_store.find_by_deps(
        _PAGE_CACHE_LAYER,
        _legacy_page_cache_deps(concept, base_deps),
        ignore=frozenset({CacheDeps.SOURCE_TEXT}),
    )
    page = _page_from_cached(legacy, concept)
    if page is not None:
        _store_cached_page(compiler, concept, page, base_deps, source_text_hashes)
    return page


def _legacy_page_cache_deps(concept: dict[str, Any], base_deps: dict[str, str]) -> dict[str, str]:
    """Pre-source-local key shape: a whole-segment source hash and stage 'page'."""
    deps = dict(base_deps)
    deps[CacheDeps.STAGE] = _PAGE_CACHE_LEGACY_STAGE
    deps[CacheDeps.CONCEPT] = _concept_hash(concept)
    return deps


def _page_from_cached(cached: CacheValue | None, concept: dict[str, Any]) -> GenerationPage | None:
    if not isinstance(cached, dict):
        return None
    raw = cached.get("page")
    if not isinstance(raw, dict):
        return None
    try:
        page = GenerationPage.model_validate(raw)
        gated = drop_placeholder_pages(GenerationOutput(pages=[page]), unit=str(concept.get(ExtractionField.NAME, "")))
    except (ValidationError, ValueError, TypeError, PlaceholderPageError):
        return None
    return gated.pages[0] if gated.pages else None


def _cache_generated_pages(
    compiler: TwoPhaseRuntime,
    pages: list[GenerationPage],
    concepts: list[dict[str, Any]],
    base_deps: dict[str, str] | None,
    source_text_hashes: dict[str, str],
) -> None:
    """Store each generated page whose title matches one of *concepts*."""
    if base_deps is None:
        return
    by_key = {
        normalize_concept_key(str(concept.get(ExtractionField.NAME, ""))): concept for concept in concepts if str(concept.get(ExtractionField.NAME, "")).strip()
    }
    for page in pages:
        concept = by_key.get(normalize_concept_key(page.title or ""))
        if concept is not None:
            _store_cached_page(compiler, concept, page, base_deps, source_text_hashes)


def _store_cached_page(
    compiler: TwoPhaseRuntime,
    concept: dict[str, Any],
    page: GenerationPage,
    base_deps: dict[str, str] | None,
    source_text_hashes: dict[str, str],
) -> None:
    """Store one validated page for reuse when the corpus changes."""
    if base_deps is None or compiler._config.no_cache or not (page.content or "").strip():
        return
    compiler._cache_store.set(
        _PAGE_CACHE_LAYER,
        _page_cache_deps(concept, base_deps, source_text_hashes),
        {"page": page.model_dump(mode="json")},
    )


def _page_cache_deps(
    concept: dict[str, Any],
    base_deps: dict[str, str],
    source_text_hashes: dict[str, str],
    *,
    canonical: bool = True,
) -> dict[str, str]:
    """Identity of one generated page: concept + its own source text + run config."""
    deps = dict(base_deps)
    deps[CacheDeps.CONCEPT] = _concept_identity_hash(concept) if canonical else _concept_hash(concept)
    deps[CacheDeps.SOURCE_TEXT] = _concept_source_hash(concept, source_text_hashes)
    return deps


def _concept_source_hash(concept: dict[str, Any], source_text_hashes: dict[str, str]) -> str:
    """Hash the concept's own sources' text, never every source in its segment."""
    labels = sorted({safe_stem(str(source)) for source in (concept.get("sources") or []) if str(source).strip()})
    payload = [[label, source_text_hashes.get(label, "")] for label in labels]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _concept_identity_hash(concept: dict[str, Any]) -> str:
    """Order-independent concept identity for the page cache.

    Extraction and merge order can present the same concept with its sources,
    definitions or aspects in a different list order without changing page
    content; hash those list fields as sorted sets so reordering does not
    invalidate the cached page.
    """
    normalized = dict(concept)
    for field in ("sources", "definitions", "aspects"):
        value = normalized.get(field)
        if isinstance(value, list):
            normalized[field] = sorted({str(item) for item in value})
    return _concept_hash(normalized)


def _concept_hash(concept: dict[str, Any]) -> str:
    concept_text = json.dumps(concept, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(concept_text.encode("utf-8")).hexdigest()


def _generation_templates_identity() -> str:
    """Hash the generation prompt templates so edits invalidate cached pages."""
    parts: list[str] = []
    for template in _PAGE_PROMPT_TEMPLATES:
        try:
            parts.append(_loader.get_text(template))
        except FileNotFoundError:
            parts.append(f"missing:{template}")
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def _combine_pages(saved: list[GenerationPage], final: list[GenerationPage]) -> list[GenerationPage]:
    """Merge page-level saves and any final-result pages, deduped by title."""
    by_key: dict[str, GenerationPage] = {}
    order: list[str] = []
    for page in [*saved, *final]:
        if not (page.content or "").strip():
            continue
        key = normalize_concept_key(page.title or "")
        if key not in by_key:
            order.append(key)
        by_key[key] = page
    return [by_key[k] for k in order]


def _plan_units(
    concepts: list[dict[str, Any]],
    source_segments: list[list[tuple[str, str]]],
    per_segment: int,
) -> tuple[list[list[tuple[str, str]]], list[list[dict[str, Any]]]]:
    """Split the concept pool into units that own the segment containing them.

    A round-robin slice hands a concept to whichever unit happens to own its
    index, so ~40% of concepts sat in a segment that never mentions them and
    their pages were written from definitions without the passage (measured
    across 24 units: 62% present for successful units, 59% for burned ones).
    Concepts are assigned by content instead: the segment whose text holds the
    most of the concept's name wins, a concept whose source is a segment's own
    source breaks the tie, and only a concept nothing matches falls back to
    the least-loaded segment. Each unit still owns at most
    ``budget.concepts_per_segment`` concepts, so a source segment holding more
    is served by several units over the same text.
    """
    if not source_segments:
        return [], []
    if per_segment <= 0:
        return list(source_segments), _contiguous_pools(concepts, len(source_segments))
    vocabularies = [_segment_vocabulary(segment) for segment in source_segments]
    labels = [{label for label, _ in segment} for segment in source_segments]
    buckets: list[list[dict[str, Any]]] = [[] for _ in source_segments]
    loads = [0] * len(source_segments)
    for concept in concepts:
        index = _concept_segment(concept, vocabularies, labels, loads)
        buckets[index].append(concept)
        loads[index] += 1
    segment_plan: list[list[tuple[str, str]]] = []
    pools: list[list[dict[str, Any]]] = []
    for index, bucket in enumerate(buckets):
        for start in range(0, len(bucket), per_segment):
            segment_plan.append(source_segments[index])
            pools.append(bucket[start : start + per_segment])
    return segment_plan, pools


def _coalesce_units(
    natural_units: list[tuple[list[tuple[str, str]], list[dict[str, Any]]]],
    recovery_prefixes: list[str | None],
    *,
    per_segment: int,
    window_chars: int,
    content_budget_chars: int,
) -> list[tuple[list[tuple[str, str]], list[dict[str, Any]], str | None]]:
    """Pack uncached concepts across source segments into as few sessions as possible.

    Natural units that own an existing step-store transcript keep their own
    session so transcript recovery still replays them. All other units are
    flattened and re-chunked at per_segment; a chunk spanning one source
    segment keeps its full text, while a mixed-source chunk gets a compact
    evidence-window segment (full sources remain reachable via the run's
    SourceIndex tools).
    """
    if per_segment <= 0:
        return [(segment, pool, prefix) for (segment, pool), prefix in zip(natural_units, recovery_prefixes, strict=True)]
    planned: list[tuple[list[tuple[str, str]], list[dict[str, Any]], str | None]] = []
    fresh: list[tuple[list[tuple[str, str]], dict[str, Any]]] = []

    def flush() -> None:
        if not fresh:
            return
        for start in range(0, len(fresh), per_segment):
            chunk = fresh[start : start + per_segment]
            planned.append(
                (
                    _coalesced_segment(chunk, window_chars=window_chars, content_budget_chars=content_budget_chars),
                    [concept for _segment, concept in chunk],
                    None,
                )
            )
        fresh.clear()

    for (segment, pool), prefix in zip(natural_units, recovery_prefixes, strict=True):
        if prefix is not None:
            flush()
            planned.append((segment, pool, prefix))
        else:
            fresh.extend((segment, concept) for concept in pool)
    flush()
    return planned


def _coalesced_segment(
    chunk: list[tuple[list[tuple[str, str]], dict[str, Any]]],
    *,
    window_chars: int,
    content_budget_chars: int,
) -> list[tuple[str, str]]:
    """The segment content for a coalesced chunk.

    One source segment keeps its full text. A mixed chunk whose complete
    material fits the content budget keeps all pairs; otherwise it gets one
    relevant evidence window per concept, with full sources still reachable via
    the run's SourceIndex tools (a windowed view, never a crop of the corpus).
    """
    if not chunk:
        return []
    if len({id(segment) for segment, _concept in chunk}) == 1:
        return chunk[0][0]
    material: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for segment, _concept in chunk:
        for pair in segment:
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                material.append(pair)
    rendered_chars = sum(len(label) + 5 + len(content) for label, content in material) + 2 * max(0, len(material) - 1)
    if rendered_chars <= content_budget_chars:
        return material
    windows: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for segment, concept in chunk:
        for label, text in evidence_windows([concept], segment, window_chars=window_chars, max_passages=1):
            key = (label, text)
            if key not in seen:
                seen.add(key)
                windows.append((label, text))
    return windows or material


def _contiguous_pools(concepts: list[dict[str, Any]], count: int) -> list[list[dict[str, Any]]]:
    """The old even split: contiguous slices, one per source segment."""
    total = len(concepts)
    return [concepts[i * total // count : (i + 1) * total // count] for i in range(count)]


def _segment_vocabulary(segment: list[tuple[str, str]]) -> set[str]:
    """The distinctive tokens one source segment's text holds."""
    text = "\n".join(content for _, content in segment).lower()
    return {token for token in _CONCEPT_TOKEN.findall(text) if len(token) >= 4}


def _concept_segment(
    concept: dict[str, Any],
    vocabularies: list[set[str]],
    labels: list[set[str]],
    loads: list[int],
) -> int:
    """Index of the source segment a concept belongs to.

    Score is the number of the concept's distinctive name tokens the segment
    holds; a concept whose own source is that segment's source adds a point,
    because the name may be spelled differently in the text than in the
    extraction. Ties go to the least-loaded segment, so one heavily repeated
    term cannot pull the whole pool into a single unit.
    """
    terms = _concept_terms(concept)
    sources = concept.get("sources") or []
    source_stems = {str(source).replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0] for source in sources}
    best_index = 0
    best_score = -1.0
    for index, vocabulary in enumerate(vocabularies):
        hits = sum(1 for term in terms if term in vocabulary)
        score = float(hits) + (1.0 if source_stems & labels[index] else 0.0)
        tie = loads[index] < loads[best_index]
        if score > best_score or (score == best_score and tie):
            best_index, best_score = index, score
    return best_index


def _concept_terms(concept: dict[str, Any]) -> list[str]:
    """Distinctive tokens of one concept's name."""
    name = str(concept.get(ExtractionField.NAME, ""))
    terms = [t for t in _CONCEPT_TOKEN.findall(name.lower()) if len(t) >= 4 and t not in _CONCEPT_STOPWORDS]
    return terms or _CONCEPT_TOKEN.findall(name.lower())


def _research_budget(compiler: TwoPhaseRuntime, agent: AgenticGenerationAgent, deps: ToolGenerationDeps) -> ResearchBudget | None:
    """A fresh research allowance for one pass: a share of the pass's request budget.

    Corpus-wide research (``search_sources``, ``read_source_window``) is how
    a page finds material outside its segment — and how a pass dies with no
    page: of 34 passes in run bc53b419, every one that researched past three
    quarters of its request budget wrote nothing, and none that wrote pages
    needed more than two thirds. The share is
    ``compile.budget.generation_research_share`` and the budget it is taken
    from is the agent's own plan for the pass, so the allowance scales with
    the batch instead of being a number of its own. ``None`` leaves research
    unbounded: the share is ``0``, or the pass has no request budget.
    """
    budget_config = compiler._config.budget
    share = budget_config.generation_research_share
    request_limit = agent.request_budget_for(deps)
    if share <= 0 or not isinstance(request_limit, int):
        return None
    return ResearchBudget(
        limit=max(1, math.floor(request_limit * share)),
        calls_per_turn=budget_config.generation_research_calls_per_turn,
    )


def _prepass_overflow(
    seg_label: str,
    unit_id: str,
    plan: ContextPlan,
    history: list[ModelMessage] | None,
) -> ContextOverflow:
    """Turn a refused pre-pass plan into the typed overflow the agent raises."""
    sizes = ContextSizes(
        window=plan.budget.window.max_input,
        total=plan.priced_tokens,
        pinned=plan.pinned_tokens,
        history=max(0, plan.history_tokens - plan.pinned_tokens),
        payload=plan.payload_tokens,
        largest=max(plan.largest_message, plan.payload_tokens),
        message_count=len(history or []),
    )
    reserved = ", ".join(f"{name}={value}" for name, value in sorted(plan.budget.reserved.items()))
    message = (
        f"Agentic generation for {seg_label}: request of {plan.priced_tokens} tokens "
        f"(content {plan.payload_tokens}, history {plan.history_tokens}) does not fit the "
        f"{plan.budget.window.max_input}-token context window "
        f"(answer reserve {plan.budget.answer_reserve}, safety margin {plan.budget.safety}, "
        f"usable {plan.budget.available_tokens} tokens"
        + (f", reserved {reserved}" if reserved else "")
        + f", content budget {plan.content_tokens} tokens). Content is never cropped: "
        "shrink the reserved payloads or raise compile.llm.context_window."
    )
    return ContextOverflow(
        message,
        cause=plan.cause or ContextCause.PAYLOAD,
        sizes=sizes,
        agent_name="AgenticGenerationAgent",
        unit_id=unit_id,
    )


def _priced_request_tokens(
    content_block: str,
    history: list[ModelMessage] | None,
    *,
    chars_per_token: float,
) -> tuple[int, int]:
    """Request tokens for the fit guard: new content plus the resumed thread.

    A resumed transcript threads on every pass of the segment, so its tokens
    are priced with the same density the segment was sized with — the shared
    history estimator, never a second one. Returns the priced total and the
    history share, so the caller can name the priced thread in the log.
    """
    history_tokens = estimate_history_tokens(history or [], chars_per_token=chars_per_token)
    return chars_to_tokens(len(content_block), chars_per_token=chars_per_token) + history_tokens, history_tokens


def generation_detail(
    pages_done: int,
    pages_total: int,
    segment_done: int | None = None,
    segment_total: int | None = None,
    note: str = "",
    rate: str = "",
) -> str:
    """The generation status line for the progress bar.

    Two counters, no labels: the pages done over all, and — while a
    segment runs — the pages of that segment::

        generating [57/338] (4/12) · 12.3 tok/s

    A counter without its denominator ("segment 2") and a second unit
    ("4/12 concepts covered") next to a page counter are noise; the
    numbers speak for themselves. A *note* names a state, not a count
    ("recovered"), and stands on its own.
    """
    detail = f"generating [{pages_done}/{pages_total}]"
    if segment_done is not None and segment_total is not None:
        detail += f" ({segment_done}/{segment_total})"
    if note:
        detail += f" {note}"
    return f"{detail}{rate}"


def gen_cache_deps(
    compiler: TwoPhaseRuntime,
    extractions: ExtractionSet,
    *,
    pinned_facts: list[str] | None = None,
) -> dict[str, str]:
    """Compute dependency hashes for generation cache."""
    blob = "|".join(json.dumps(e.to_dict(), sort_keys=True) for e in extractions.extractions)
    ext_hash = hashlib.sha256(blob.encode()).hexdigest()
    pin_blob = "\n".join(sorted(f.strip() for f in (pinned_facts or []) if f and f.strip()))
    pin_hash = hashlib.sha256(pin_blob.encode()).hexdigest()
    budget = compiler._budget
    deps: dict[str, str] = {}
    deps[CacheDeps.EXTRACTIONS] = ext_hash or ""
    if not compiler._config.cache_ignore_model:
        deps[CacheDeps.MODEL] = compiler._model or ""
    deps[CacheDeps.CHUNK_SIZE_MIN] = str(budget.chunk_size_min or "")
    deps[CacheDeps.CHUNK_SIZE_MAX] = str(budget.chunk_size_max or "")
    deps[CacheDeps.PINNED_FACTS] = pin_hash or ""
    return deps

"""N3 two-phase compiler — extract first, then generate with cross-source merging.

Phase 1 (extract): for each source, run the LLM once in extraction mode
and collect a structured payload of {summary, entities, concepts, tags}.

Phase 2 (generate): merge same-named entities/concepts across sources,
then ask the LLM to generate one page per unique entity/concept. Each
page carries ``[source.pdf:42-58]`` provenance citations per N4.

Implementation split into :mod:`kompend.compilation.flows` submodules:
- :mod:`flows.extraction` — extraction phase
- :mod:`flows.generation` — generation phase + wiki assembly
- :mod:`flows.assembly` — pure helpers (edges, tags, tree texts, concept merge)
"""

from __future__ import annotations

import time
from typing import NamedTuple

from pydantic_ai.exceptions import ModelQuotaExceededError

from kompend.compilation.asset_registry import AssetIdMap, assign_asset_ids
from kompend.compilation.base import BaseCompiler
from kompend.compilation.flows.assembly import (
    merge_similar_concepts,
)
from kompend.compilation.flows.extraction import (
    batch_texts,
    combine_extractions,
    reduce_extractions,
    run_extraction,
)
from kompend.compilation.flows.generation import (
    gen_cache_deps,
    run_generation,
)
from kompend.compilation.flows.references import run_reference_extraction
from kompend.compilation.two_phase.core import chars_to_tokens, segment_sources, tokens_to_chars
from kompend.compilation.two_phase.state import BatchFailureTracker, Extraction, ExtractionSet
from kompend.core.cache.store import CacheStore
from kompend.core.models import ChunkTree, CompiledWiki, ExtractionStats, MetadataField, ResolvedChunk, WikiField
from kompend.core.paths import rel_to_vault
from kompend.core.pipeline.assets import AssetStore
from kompend.core.pipeline.config import PipelineConfig
from kompend.core.pipeline.references import ReferenceStore
from kompend.core.templates import get_template_loader
from kompend.core.text.density import conservative_tokens
from kompend.core.text.matching import cosine as cosine_similarity
from kompend.core.utils.exceptions import LLMOutputError
from kompend.llm.context_window import ContextWindow, discover_context_window
from kompend.llm.request_budget import EffectiveWindow
from kompend.llm.usage import UsageTracker
from kompend.logging import get_logger

logger = get_logger(__name__)

_loader = get_template_loader()


class _UsageCounts(NamedTuple):
    """Calls and token totals read from the shared :class:`UsageTracker`."""

    calls: int
    prompt_tokens: int
    completion_tokens: int

    def since(self, earlier: _UsageCounts) -> _UsageCounts:
        """The counts recorded after *earlier* - one phase of the run."""
        return _UsageCounts(
            self.calls - earlier.calls,
            self.prompt_tokens - earlier.prompt_tokens,
            self.completion_tokens - earlier.completion_tokens,
        )


class TwoPhaseCompiler(BaseCompiler):
    """N3 two-phase compiler with cross-source merging and adaptive budgets.

    Parameters
    ----------
    config:
        Pipeline configuration including budget and context window settings.
    context_window:
        Pre-discovered context window. When ``None``, discovered independently
        from Ollama or models.dev as a fallback.
    """

    def __init__(
        self,
        config: PipelineConfig,
        *,
        context_window: ContextWindow | None = None,
    ) -> None:
        self._model = config.llm.default_model or ""
        self._budget = config.budget
        self._config = config
        self._timeout = config.llm.request_ceiling_s
        self._cache_store = CacheStore(config.paths.cache_dir)
        self._usage_tracker = UsageTracker(throughput_window_tokens=config.llm.throughput_window_tokens)
        self._extraction_stats: list[ExtractionStats] = []
        self._asset_store: AssetStore | None = None
        self._asset_id_maps: dict[str, AssetIdMap] = {}
        self._batch_tracker = BatchFailureTracker(
            ratio=self._config.llm.batch_failure_threshold_ratio,
            min_batches=self._config.llm.batch_failure_threshold_min,
        )

        if context_window is not None:
            cw = context_window
        else:
            if not self._model:
                msg = "LLM model required for TwoPhaseCompiler"
                raise ValueError(msg)
            cw = discover_context_window(
                self._model,
                llm_config=config.llm,
            )
        self._window = EffectiveWindow(cw)

        extraction_system = _loader.get_body("compilation/extraction_system.md.j2")
        # Counted at the density floor, not at an assumed 4 chars/token: the
        # system prompt is subtracted from the window, so an optimistic count
        # hands the content budget tokens the prompt itself needs.
        self._extract_system_tokens = conservative_tokens(extraction_system)
        #: Per-batch extraction content cap in characters. ``None`` means the
        #: window budget applies; the extraction flow lowers it when a request
        #: proves bigger than the model can answer inside ``compile.llm.request_ceiling_s``.
        self._extract_char_cap: int | None = None

        logger.info(
            "TwoPhase: context_window=%d in, %d out (source=%s)",
            cw.max_input,
            cw.max_output,
            cw.source,
        )

    def compile(  # noqa: PLR0915
        self,
        chunks: list[ResolvedChunk],
        *,
        trees: list[ChunkTree] | None = None,
        pinned_facts: list[str] | None = None,
    ) -> CompiledWiki:
        """Run the two-phase compile with generation cache.

        When *pinned_facts* is non-empty, each fact is injected into the
        generation prompt as a hard preservation constraint (WiCER /
        CEGAR-style refinement).
        """
        compile_start = time.monotonic()

        if not chunks:
            return CompiledWiki(
                nodes=[],
                edges=[],
                toc=[],
                metadata={WikiField.CHUNK_COUNT: 0, MetadataField.TWO_PHASE: True, "llm_calls": 0},
            )

        num_sources = len({str(rc.chunk.source_file or "unknown") for rc in chunks})
        self._report(0, num_sources, "Compiling wiki…")

        # ── Reference extraction (pre-extraction pass) ─────────────────
        # Detect and parse bibliographic references before the main
        # extraction phase so the LLM sees content, not bibliographies.
        ref_store = ReferenceStore(self._config.paths.references_file)
        if self._config.reference_extraction:
            ref_start = time.monotonic()
            try:
                run_reference_extraction(self, chunks, ref_store)
            except ModelQuotaExceededError:
                # A tripped model cannot serve the main pass either. Stop with the
                # breaker's cause instead of logging "non-fatal" and failing every
                # extraction batch behind it.
                raise
            except Exception as exc:  # reference extraction is non-fatal: the main pass still runs
                logger.warning("TwoPhase: reference extraction failed (non-fatal): %s", exc)
            ref_elapsed = time.monotonic() - ref_start
            if ref_store.total_count() > 0:
                logger.info(
                    "TwoPhase: references parsed in %.1fs - %d from %d source(s)",
                    ref_elapsed,
                    ref_store.total_count(),
                    ref_store.source_count(),
                )
        else:
            logger.info(
                "TwoPhase: reference extraction is off (compile.reference_extraction) - skipping the pre-pass; "
                "bibliography sections stay in source chunks and references.md keeps its last parsed state"
            )

        # ── Asset separation (pre-extraction pass) ───────────────────
        # Register tables/figures under content-addressed ids so the
        # extraction input references them by id + summary instead of
        # inlining full (potentially huge) content. See
        # ``.agents/plans/structured-asset-separation.md``.
        self._asset_store = AssetStore(self._config.paths.assets_file)
        self._asset_id_maps = {}
        if trees:
            for t in trees:
                if t.source_file is not None:
                    src_key = rel_to_vault(t.source_file, self._config.paths.base_dir)
                    id_map = assign_asset_ids(t, self._asset_store, source=src_key)
                    if len(id_map) > 0:
                        self._asset_id_maps[src_key] = id_map
            self._asset_store.save()
            if self._asset_store.total_count() > 0:
                logger.info(
                    "TwoPhase: %d structured asset(s) separated across %d source(s)",
                    self._asset_store.total_count(),
                    len(self._asset_id_maps),
                )

        extract_start = time.monotonic()
        usage_before_extract = self._usage_counts()
        extractions = self.extract(chunks, trees=trees)
        extract_elapsed = time.monotonic() - extract_start

        if self._extraction_stats:
            src_times = [s.duration_s for s in self._extraction_stats]
            avg_src = sum(src_times) / len(src_times) if src_times else 0.0
            extract_usage = self._usage_counts().since(usage_before_extract)
            logger.info(
                "TwoPhase: extract phase done — %d source(s) in %.1fs (avg %.1fs), %d LLM call(s), %d prompt + %d completion tokens",
                len(src_times),
                extract_elapsed,
                avg_src,
                extract_usage.calls,
                extract_usage.prompt_tokens,
                extract_usage.completion_tokens,
            )

        # An extraction that produced no concepts cannot yield a wiki: every
        # page is concept-driven, so generation would write an empty corpus
        # and the run would still report success. Fail here, after the
        # extraction numbers are logged, instead of caching an empty result
        # the next run would happily reuse.
        if not extractions.concept_pages():
            detail = f" ({self._batch_tracker.failed}/{self._batch_tracker.total} batch(es) failed)" if self._batch_tracker.total else ""
            raise LLMOutputError(
                f"extraction produced no concepts for {num_sources} source(s){detail}; the wiki would be empty — fix the model stage and re-run"
            )

        gen_deps = gen_cache_deps(self, extractions, pinned_facts=pinned_facts)
        if not self._config.no_cache:
            cached = self._cache_store.get("generate", gen_deps)
            if cached is not None:
                if not isinstance(cached, CompiledWiki):
                    raise ValueError("Corrupt generation cache entry: payload is not a compiled wiki")
                logger.info(
                    "TwoPhase: generation cache hit (%d nodes, %d edges) — took %.1fs total",
                    len(cached.nodes),
                    len(cached.edges),
                    time.monotonic() - compile_start,
                )
                if self._extraction_stats:
                    cached.metadata["extraction_stats"] = [
                        {
                            "source": s.source,
                            "summary": s.summary,
                            "duration_s": s.duration_s,
                            "summary_chars": s.summary_chars,
                            "summary_words": s.summary_words,
                            "entity_count": s.entity_count,
                            "concept_count": s.concept_count,
                            "tag_count": s.tag_count,
                            "batches": s.batches,
                        }
                        for s in self._extraction_stats
                    ]
                cached_usage = self._usage_counts()
                cached.metadata["llm_calls"] = cached_usage.calls
                cached.metadata["llm_prompt_tokens"] = cached_usage.prompt_tokens
                cached.metadata["llm_completion_tokens"] = cached_usage.completion_tokens
                return cached

        self._active_gen_deps = gen_deps
        gen_start = time.monotonic()
        usage_before_generate = self._usage_counts()
        wiki = self.generate(extractions, chunks, trees=trees, pinned_facts=pinned_facts)
        gen_elapsed = time.monotonic() - gen_start
        generate_usage = self._usage_counts().since(usage_before_generate)
        logger.info(
            "TwoPhase: generate phase done — %d page(s) in %.1fs, %d LLM call(s), %d prompt + %d completion tokens",
            len(wiki.nodes),
            gen_elapsed,
            generate_usage.calls,
            generate_usage.prompt_tokens,
            generate_usage.completion_tokens,
        )

        has_failures = self._batch_tracker.failed > 0
        # When batches failed, keep the transcripts (they live in the step
        # store regardless) and skip caching the incomplete wiki — a re-run
        # retries only the failed segments.
        if has_failures:
            logger.info(
                "TwoPhase: %d/%d batch(es) failed — transcripts persisted, wiki not cached. Re-run to retry failed segments only.",
                self._batch_tracker.failed,
                self._batch_tracker.total,
            )

        if self._extraction_stats:
            wiki.metadata["extraction_stats"] = [
                {
                    "source": s.source,
                    "summary": s.summary,
                    "duration_s": s.duration_s,
                    "summary_chars": s.summary_chars,
                    "summary_words": s.summary_words,
                    "entity_count": s.entity_count,
                    "concept_count": s.concept_count,
                    "tag_count": s.tag_count,
                    "batches": s.batches,
                }
                for s in self._extraction_stats
            ]

        run_usage = self._usage_counts()
        wiki.metadata["llm_calls"] = run_usage.calls
        wiki.metadata["llm_prompt_tokens"] = run_usage.prompt_tokens
        wiki.metadata["llm_completion_tokens"] = run_usage.completion_tokens
        # The metadata store is heterogeneous — copy the snapshot into a plain
        # dict at this boundary; the JSON shape is unchanged.
        stored = self._usage_tracker.to_snapshot().model_dump(mode="json")
        wiki.metadata[str(WikiField.LLM_USAGE)] = stored
        wiki.metadata[str(WikiField.LLM_MODEL)] = self._model
        _write_decision_metadata(
            wiki,
            decision_enabled=self._config.decision.enabled,
            engaged=bool(wiki.metadata.pop("decision_engaged", False)),
            unjudged=wiki.metadata.pop("decision_unjudged_segments", []),
        )
        wiki.metadata["compile_duration_s"] = round(time.monotonic() - compile_start, 1)

        if self._batch_tracker.should_stop() or self._batch_tracker.failed > 0:
            wiki.metadata["compile_incomplete"] = self._batch_tracker.should_stop()
            wiki.metadata["batch_failures"] = self._batch_tracker.failed
            wiki.metadata["batch_total"] = self._batch_tracker.total

        if self._usage_tracker.per_stage:
            stage_summary = ", ".join(
                f"{stage}: {int(v['calls'])} call(s) {int(v['prompt'])}p/{int(v['completion'])}c"
                + (f" reasoning={int(v['reasoning'])}" if v.get("reasoning") else "")
                + (f" cache_read={int(v['cache_read'])}" if v.get("cache_read") else "")
                for stage, v in sorted(self._usage_tracker.per_stage.items())
            )
            logger.info("TwoPhase: LLM usage by stage - %s", stage_summary)
        total_elapsed = time.monotonic() - compile_start
        overall_rate = self._usage_tracker.overall_rate()
        recent_rate = self._usage_tracker.recent_rate()
        node_count = len(wiki.nodes)
        logger.info(
            "TwoPhase: compile done — %d source(s) → %d concept(s) in %.1fs (extract %.1fs, generate %.1fs), %d LLM call(s), "
            "%d prompt + %d completion tokens (%s; %.1f tok/s avg, %.1f tok/s recent)",
            num_sources,
            node_count,
            total_elapsed,
            extract_elapsed,
            gen_elapsed,
            run_usage.calls,
            run_usage.prompt_tokens,
            run_usage.completion_tokens,
            self._model or "unknown",
            overall_rate,
            recent_rate,
        )

        if not self._config.no_cache and not has_failures:
            self._cache_store.set("generate", gen_deps, wiki)
        return wiki

    def extract(self, chunks: list[ResolvedChunk], *, trees: list[ChunkTree] | None = None) -> ExtractionSet:
        """Phase 1: run the LLM in extraction mode for each source."""
        return run_extraction(
            self,
            chunks,
            trees=trees,
            asset_id_maps=self._asset_id_maps,
        )

    def generate(
        self,
        extractions: ExtractionSet,
        chunks: list[ResolvedChunk],
        *,
        trees: list[ChunkTree] | None = None,
        pinned_facts: list[str] | None = None,
    ) -> CompiledWiki:
        """Phase 2: merge extractions and generate per-concept pages."""
        return run_generation(self, extractions, chunks, trees=trees, pinned_facts=pinned_facts)

    def _usage_counts(self) -> _UsageCounts:
        """The shared tracker's live totals - the run's only account.

        Every agent of the run records into this tracker, so the phase lines
        and the compile summary read the same numbers the provider reported.
        """
        tracker = self._usage_tracker
        return _UsageCounts(
            calls=tracker.call_count,
            prompt_tokens=tracker.prompt_tokens,
            completion_tokens=tracker.completion_tokens,
        )

    @property
    def _context_window(self) -> ContextWindow:
        """The window every stage sizes its requests against.

        A property, not an attribute: a provider that rejects an oversized
        request lowers the effective window for the rest of the run, and every
        stage must see the lowered value without being handed it.
        """
        return self._window.current

    @_context_window.setter
    def _context_window(self, window: ContextWindow) -> None:
        """Replace the effective window (setup and tests)."""
        self._window = EffectiveWindow(window)

    def _clamp_window(self, max_input: int, *, reason: str) -> bool:
        """Lower the effective window after the provider rejected a request.

        Returns whether the window changed. The new value is logged once, so
        the run's log explains why later requests are smaller.
        """
        changed = self._window.clamp(max_input, reason=reason)
        if changed:
            logger.warning(
                "TwoPhase: context window lowered to %d tokens (%s) - the provider enforces a smaller "
                "limit than the %d-token window kompend planned against; requests are re-planned",
                self._window.current.max_input,
                reason,
                self._window.discovered.max_input if self._window.discovered else max_input,
            )
        return changed

    def _combine_extractions(self, source: str, parts: list[Extraction]) -> Extraction:
        """Combine per-batch extractions into one document-level Extraction."""
        return combine_extractions(self, source, parts)

    def _reduce_extractions(self, source: str, parts: list[Extraction]) -> Extraction:
        """LLM-powered reduce: merge partial extractions into a coherent whole."""
        return reduce_extractions(self, source, parts)

    @staticmethod
    def _batch_texts(texts: list[str], char_budget: int) -> list[str]:
        """Group texts into batches that fit within *char_budget* (chars)."""
        return batch_texts(texts, char_budget)


def _write_decision_metadata(
    wiki: CompiledWiki,
    *,
    decision_enabled: bool,
    engaged: bool,
    unjudged: object,
) -> None:
    """Stamp the decision-tier outcome the summary and lint read.

    The generation flow reports provisional facts (``decision_engaged`` /
    ``decision_unjudged_segments`` wiki metadata, popped here); this writer
    owns the canonical keys. ``decision_model_state`` is ``unavailable``
    when any segment spent its budget unjudged, ``answered`` when the tier
    ran clean, ``not_configured`` when the sidecar is off — and absent when
    the sidecar is on but was never needed, so a clean run prints no
    decision line. ``decision_degraded_segments`` is the hole count;
    ``decision_unjudged_segments`` names the holes for lint.
    """
    holes = sorted({str(label) for label in unjudged}) if isinstance(unjudged, list) else []
    if holes:
        state: str | None = "unavailable"
    elif engaged:
        state = "answered"
    elif not decision_enabled:
        state = "not_configured"
    else:
        state = None
    if state is not None:
        wiki.metadata["decision_model_state"] = state
    wiki.metadata["decision_degraded_segments"] = len(holes)
    if holes:
        wiki.metadata["decision_unjudged_segments"] = holes


# Re-export for backward compatibility.
__all__ = [
    "Extraction",
    "ExtractionSet",
    "TwoPhaseCompiler",
    "chars_to_tokens",
    "cosine_similarity",
    "merge_similar_concepts",
    "segment_sources",
    "tokens_to_chars",
]

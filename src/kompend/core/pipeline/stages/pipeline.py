"""Pipeline orchestrator — WikiPipeline class.

This module exports :class:`WikiPipeline` and legacy re-exports.
Tier-specific implementation lives in sibling ``_index``, ``_parse``,
``_resolve``, and ``_compile`` modules.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from pathlib import Path

from kompend.chunking.contextual import ContextualEnricher
from kompend.chunking.hierarchical import HierarchicalChunker
from kompend.chunking.summarizer import NodeSummarizer
from kompend.compilation.base import BaseCompiler
from kompend.core.cache.store import CacheStore
from kompend.core.cancel import CancelState, KompendCancelled
from kompend.core.models import (
    ChunkTree,
    CompiledWiki,
    MetadataField,
    ResolvedChunk,
    WikiField,
    WikiNode,
)
from kompend.core.paths import VaultPaths, rel_to_vault
from kompend.core.pipeline.config import PipelineConfig, Tier
from kompend.core.pipeline.events import PipelineEvent, PipelineEventBus, PipelineEventSink, ProgressDetail
from kompend.core.pipeline.otel_sink import OtelEventSink
from kompend.core.pipeline.parse_cache import clear_documents
from kompend.core.pipeline.stages.compile import load_compiled_wiki, run_compile_tier, run_output_tier
from kompend.core.pipeline.stages.index import detect_resume_tier, iter_sources, run_index_tier
from kompend.core.pipeline.stages.parse import parse_and_chunk
from kompend.core.pipeline.stages.resolve import apply_tags_to_tree, resolve_chunks
from kompend.core.pipeline.state import TierState, TierStateStore
from kompend.core.resolution.xref_checker import CrossReferenceResult
from kompend.core.store import vault_db_path
from kompend.core.templates import get_template_loader
from kompend.core.verbosity import is_verbose
from kompend.llm.providers import set_provider_configs
from kompend.llm.usage import UsageTracker
from kompend.logging import get_logger
from kompend.memory.lifecycle import update_memory_for_compile
from kompend.output.base import BaseOutputWriter
from kompend.preprocessing.downloaders.base import BaseDownloader
from kompend.preprocessing.parsers.base import DocumentParser
from kompend.preprocessing.splitting import SourceSplitter
from kompend.resolution.base import BaseResolver
from kompend.trust import filter_wiki
from kompend.types import MetadataValue

# Legacy string-constant re-exports (kept for backward compatibility).
TIER_INDEX: Tier = Tier.INDEX
TIER_CHUNK: Tier = Tier.CHUNK
TIER_RESOLVE: Tier = Tier.RESOLVE
TIER_COMPILE: Tier = Tier.COMPILE
TIER_OUTPUT: Tier = Tier.OUTPUT

_TIER_DESCRIPTIONS: dict[Tier, str] = {ti.tier: ti.description for ti in Tier.all_tiers()}

logger = get_logger(__name__)

# Type for progress event callbacks. Parameters:
#   phase   — pipeline phase ("index", "parse", "resolve", "compile", "output")
#   current — current item (0 = phase starting, >0 = progress)
#   total   — total items in this phase
#   detail  — human detail (filename, status, etc.)
ProgressCallback = Callable[[str, int, int, str], None]


class WikiPipeline:
    """Orchestrates the 5-tier kompend pipeline."""

    def __init__(
        self,
        config: PipelineConfig,
        downloader: BaseDownloader | None = None,
        parser: DocumentParser | None = None,
        chunker: HierarchicalChunker | None = None,
        resolver: BaseResolver | None = None,
        compiler: BaseCompiler | None = None,
        output_writer: BaseOutputWriter | None = None,
        state_store: TierStateStore | None = None,
        summarizer: NodeSummarizer | None = None,
        enricher: ContextualEnricher | None = None,
        cancel: CancelState | None = None,
        splitter: SourceSplitter | None = None,
    ) -> None:
        self.config = config
        set_provider_configs(config.providers)
        self.downloader = downloader
        self.parser = parser
        self.chunker = chunker
        self.resolver = resolver
        self.compiler = compiler
        self.output_writer = output_writer
        self.summarizer = summarizer
        self.enricher = enricher
        self.cancel = cancel
        # Page-range splitting is off unless a splitter is handed in; the parse
        # stage then behaves exactly as it did before the seam existed.
        self.splitter = splitter
        self.base_directory = config.resolved_base_dir()
        self.state_store = state_store or TierStateStore(self._default_state_file(), self.base_directory)
        self._progress_callback: ProgressCallback | None = None
        self.event_bus = PipelineEventBus()
        self._otel_sink = OtelEventSink()
        if self._otel_sink.enabled:
            self.event_bus.subscribe(self._otel_sink)
        self.cache_store = CacheStore(self.cache_directory(), self.base_directory)
        self._tier_timings: dict[str, float] = {}
        self.last_chunk_count: int = 0
        self.xref_result: CrossReferenceResult | None = None
        self.attachment_stubs: list[WikiNode] = []

    @property
    def state(self) -> TierState:
        """Lazy-loaded persistent state — call sites should treat as read-only."""
        if not hasattr(self, "_state"):
            self._state = self.state_store.load()
        return self._state

    def save_state(self) -> None:
        """Persist any in-memory state mutations."""
        if hasattr(self, "_state"):
            self.state_store.save(self._state)

    def start_level(self) -> int:
        """Numeric level of the first tier to run."""
        return Tier.level_of(self.config.start_at_tier)

    def stop_level(self) -> int:
        """Numeric level of the last tier to run."""
        return Tier.level_of(self.config.stop_at_tier)

    # ── Public API ──────────────────────────────────────────────

    @property
    def usage_tracker(self) -> UsageTracker | None:
        """The compiler's active usage tracker (live tok/s source for progress)."""
        if self.compiler is None:
            return None
        tracker = getattr(self.compiler, "usage_tracker", None)
        if isinstance(tracker, UsageTracker):
            return tracker
        fallback = getattr(self.compiler, "_usage_tracker", None)
        return fallback if isinstance(fallback, UsageTracker) else None

    def run(self, progress_callback: ProgressCallback | None = None) -> CompiledWiki:
        """Execute the full pipeline from sources to compiled wiki.

        Raises :class:`~kompend.core.cancel.KompendCancelled` when a graceful
        cancel was requested mid-run (double-ESC). Tier state is saved before
        the raise so a rerun resumes instead of starting over.
        """
        try:
            return self._run_impl(progress_callback)
        except KompendCancelled:
            # Graceful user abort: caches and tier records for completed
            # units are already persisted per unit; flush the tier-state
            # file so a rerun resumes from where this run stopped.
            self._progress_callback = None
            self.save_state()
            get_template_loader().clear_global_context()
            logger.info("Pipeline cancelled — tier state saved; rerun to resume.")
            raise
        finally:
            self.close_event_spans()

    def run_tier(self, tier: str) -> None:
        """Run a single tier by name.

        Valid names: ``index``, ``chunk``, ``resolve``, ``compile``, ``output``.
        """
        valid_tiers = {ti.tier.value for ti in Tier.all_tiers()}
        if tier not in valid_tiers:
            msg = f"Unknown tier {tier!r}. Valid: {sorted(valid_tiers)}"
            raise ValueError(msg)

        target_level = Tier.level_of(Tier(tier))

        try:
            if target_level >= Tier.level_of(Tier.INDEX):
                run_index_tier(self)
            if target_level >= Tier.level_of(Tier.CHUNK):
                parse_and_chunk(self, splitting=self.splitter)
            if target_level >= Tier.level_of(Tier.COMPILE):
                run_compile_tier(self)
            if target_level >= Tier.level_of(Tier.OUTPUT):
                run_output_tier(self)
        except KompendCancelled:
            self.save_state()
            logger.info("Tier run cancelled — tier state saved; rerun to resume.")
            raise
        finally:
            self.close_event_spans()

        self.save_state()

    def iter_sources(self) -> list:
        """Yield source files to process."""
        return iter_sources(self)

    def list_tiers(self) -> list[dict[str, str | int]]:
        """Return the available tiers with their current persisted state."""
        state = self.state
        distribution = state.tier_distribution()
        sample_limit = self.config.display.tier_sample_size
        sample = list(state.entries.values())[:sample_limit]
        return [
            {
                "tier": tier.value,
                "level": Tier.level_of(tier),
                "sources_at_or_above": sum(1 for e in state.entries.values() if e.current_tier >= Tier.level_of(tier)),
                "description": _TIER_DESCRIPTIONS[tier],  # nocheck: progress-report payload
            }
            for tier in [ti.tier for ti in Tier.all_tiers()]
        ] + [
            {
                "tier": "_distribution",
                "level": -1,
                "sources_at_or_above": 0,
                "description": f"tier distribution: {distribution}",  # nocheck: progress-report payload
            },
            {
                "tier": "_sample",
                "level": -2,
                "sources_at_or_above": 0,
                "description": f"sample sources: {[e.stem for e in sample]}",  # nocheck: progress-report payload
            },
        ]

    # ── Internal helpers ────────────────────────────────────────

    def rel_file(self, file: Path) -> str:
        """Convert absolute path to relative POSIX string for serialization.

        Thin wrapper over :func:`kompend.core.paths.rel_to_vault` — the
        canonical relativization helper (single source of truth).
        """
        return rel_to_vault(file, self.base_directory)

    def abs_file(self, file_str: str) -> Path:
        """Reconstruct absolute path from potentially relative string."""
        resolved_path = Path(file_str) if file_str else Path()
        if resolved_path != Path() and not resolved_path.is_absolute():
            return self.base_directory / resolved_path
        return resolved_path

    def normalize_metadata_paths(self, metadata: dict[str, MetadataValue]) -> dict[str, MetadataValue]:
        """Convert known absolute path values in metadata to relative."""
        if MetadataField.SOURCE_FILE in metadata:
            meta = dict(metadata)
            source_file = meta[MetadataField.SOURCE_FILE]
            if isinstance(source_file, str):
                meta[MetadataField.SOURCE_FILE] = self.rel_file(Path(source_file))
            return meta
        return metadata

    def subscribe_events(self, sink: PipelineEventSink) -> Callable[[], None]:
        """Register a sink for typed pipeline events; returns an unsubscribe callable."""
        return self.event_bus.subscribe(sink)

    def emit_item_start(self, phase: str, current: int, total: int, source: str) -> None:
        """Publish an item-start event without touching the progress bar.

        Item starts are the one part of the phase lifecycle the bar never
        needed: it learns about a source when that source finishes. The event
        bus does need the start, because a span opened at completion has no
        duration. ``OtelEventSink`` uses it to open the per-source child span;
        ``JsonlSink`` records it like any other event. No progress callback is
        invoked, so the bar's output is byte-for-byte unchanged.
        """
        self.event_bus.publish(PipelineEvent.item_started(phase, current, total, source))

    def close_event_spans(self) -> None:
        """End spans still open at the run boundary (stall, cancel, early error)."""
        self._otel_sink.close()

    def emit(self, phase: str, current: int, total: int, detail: str = "") -> None:
        """Publish a typed event, then feed the legacy progress callback.

        The event bus sees every call first (``PipelineEvent.from_emit``), so
        a JSONL recorder, a test collector or an OTel bridge observes exactly
        the sequence the bar sees. Sinks subscribe through
        :meth:`subscribe_events` or ``event_bus.subscribe``; no emit call
        site changes when a consumer is added.

        Cancellation takes priority over dispatch: when a cancel was
        requested (double-ESC watcher), this raises
        :class:`~kompend.core.cancel.KompendCancelled` so the calling loop
        stops at its next unit boundary. That is the one deliberate
        exception to the "a consumer must not abort the pipeline" contract
        below — a user-requested stop is not a callback bug.

        A progress callback is arbitrary user code; it may raise anything. Per
        src/kompend/AGENTS.md this is a best-effort enrichment site: a buggy
        callback must NOT abort the pipeline, so the broad catch is intentional.
        The failure is logged at WARNING (not swallowed) so it stays visible.
        """
        if self.cancel is not None and self.cancel.requested():
            raise KompendCancelled(self.cancel.reason)
        self.event_bus.publish(PipelineEvent.from_emit(phase, current, total, detail))
        if self._progress_callback is not None:
            try:
                self._progress_callback(phase, current, total, detail)
            except Exception as exc:  # best-effort: callback is user code, must not abort pipeline
                logger.warning("Progress callback raised in phase %s — continuing: %s", phase, exc, exc_info=is_verbose())

    def dedup_store_file(self) -> Path:
        """Resolve the dedup fingerprint store path.

        Returns the vault DB handle (``kompend.db``) — the dedup fingerprints now
        live in the ``dedup_fingerprints`` table; ``DedupStore`` resolves the
        vault DB from any path under it, so the legacy ``fingerprints.json``
        path stays valid as a handle but names a file that is no longer
        written.
        """
        base_dir = self.config.resolved_base_dir()
        return VaultPaths(base_dir).kompend_db_file

    def cache_directory(self) -> Path:
        """Resolve the cache directory."""
        if self.config.cache_dir:
            return self.config.cache_dir
        return self.config.paths.cache_dir

    def apply_tags_to_tree(self, tree: ChunkTree, source_file: Path) -> None:
        """Attach directory-based tags and CLI-provided tags to every leaf chunk in *tree*."""
        apply_tags_to_tree(tree, source_file, self.config.source_dir, self.config.source_tags)

    def _run_impl(self, progress_callback: ProgressCallback | None) -> CompiledWiki:  # noqa: PLR0915
        self._progress_callback = progress_callback

        if self.config.notes_file and self.config.notes_file.exists():
            notes_content = self.config.notes_file.read_text(encoding="utf-8")
            get_template_loader().set_global_context(user_notes=notes_content)
            logger.info("Loaded user notes from %s", self.config.notes_file)
        else:
            get_template_loader().clear_global_context()

        logger.info(
            "Starting kompend pipeline (tiers %s→%s): %s",
            self.config.start_at_tier.value,
            self.config.stop_at_tier.value,
            self.config.source_dir,
        )

        # Auto-resume.
        if self.config.start_at_tier == Tier.INDEX and not self.config.force:
            auto_tier = detect_resume_tier(self)
            if auto_tier is not None:
                logger.info(
                    "Auto-resume: previous run detected. Resuming at tier '%s'. Use --start-at-tier index or --force for full re-run.",
                    auto_tier,
                )
                self.config.start_at_tier = Tier(auto_tier)

        self._validate_prerequisites()

        # --force: invalidate all caches.
        if self.config.force:
            logger.info("Force mode enabled — invalidating all caches")
            self.cache_store.invalidate()
            clear_documents(vault_db_path(self.base_directory))

        all_trees: list[ChunkTree] = []
        resolved: list[ResolvedChunk] = []
        wiki = CompiledWiki(nodes=[], edges=[], toc=[], metadata={})
        self._tier_timings.clear()

        if self._should_run(Tier.INDEX):
            self.emit("index", 0, 1, ProgressDetail.STARTING)
            _t0 = time.monotonic()
            self.run_tier(Tier.INDEX)
            self._tier_timings["index"] = time.monotonic() - _t0
            self.emit("index", 1, 1, ProgressDetail.DONE)
        if self._should_run(Tier.CHUNK):
            _t0 = time.monotonic()
            all_trees = parse_and_chunk(self, splitting=self.splitter)
            self.last_chunk_count = sum(1 for t in all_trees for _ in t.leaves())
            self._tier_timings["chunk"] = time.monotonic() - _t0
            self._record_tier_state(1)
        if self._should_run(Tier.RESOLVE):
            if not all_trees:
                all_trees = parse_and_chunk(self, splitting=self.splitter)
            leaf_count = sum(1 for t in all_trees for _ in t.leaves())
            self.emit("resolve", 0, leaf_count, ProgressDetail.STARTING)
            _t0 = time.monotonic()
            resolved = resolve_chunks(self, all_trees)
            self._tier_timings["resolve"] = time.monotonic() - _t0
            self._record_tier_state(2)
            self.emit("resolve", len(resolved), len(resolved), ProgressDetail.DONE)
        if self._should_run(Tier.COMPILE):
            if not resolved:
                all_trees = parse_and_chunk(self, splitting=self.splitter)
                resolved = resolve_chunks(self, all_trees)
            self.emit("compile", 0, 1, ProgressDetail.STARTING)
            _t0 = time.monotonic()
            if self.compiler:
                self.compiler.on_progress = lambda c, t, d: self.emit("compile", c, t, d)
                try:
                    wiki = self.compiler.compile(resolved, trees=all_trees)
                finally:
                    self.compiler.on_progress = None
            if self.config.privacy_filter:
                wiki, _ = filter_wiki(wiki)
            self._tier_timings["compile"] = time.monotonic() - _t0
            self._record_tier_state(3)
            self.emit("compile", 1, 1, ProgressDetail.DONE)
        else:
            wiki = load_compiled_wiki(self) or wiki
        if self._should_run(Tier.OUTPUT) and self.output_writer:
            self.emit("output", 0, 1, ProgressDetail.STARTING)
            if self.config.privacy_filter:
                wiki, _ = filter_wiki(wiki)
            _t0 = time.monotonic()
            self.output_writer.write(wiki, self.config.output_dir)
            self._tier_timings["output"] = time.monotonic() - _t0
            self._record_tier_state(4)
            self.emit("output", 1, 1, ProgressDetail.DONE)

        wiki.metadata[str(WikiField.TIER_TIMINGS)] = {k: round(v, 2) for k, v in self._tier_timings.items()}
        wiki.metadata[str(WikiField.LLM_MODEL)] = self.config.llm.default_model

        self.save_state()
        self._progress_callback = None
        get_template_loader().clear_global_context()

        if self.config.memory_enabled and wiki.nodes:
            base_dir = self.config.resolved_base_dir()
            update_memory_for_compile(
                wiki,
                base_dir,
                half_life_days=self.config.memory_half_life_days,
                decay_threshold=self.config.memory_decay_threshold,
            )

        logger.info(
            "kompend pipeline complete: %s -> %s (%d nodes)",
            self.config.source_dir,
            self.config.output_dir,
            len(wiki.nodes),
        )
        return wiki

    def _should_run(self, tier: Tier) -> bool:
        """Check whether *tier* falls within [start, stop]."""
        level = Tier.level_of(tier)
        return self.start_level() <= level <= self.stop_level()

    def _validate_prerequisites(self) -> None:
        """Ensure previous tiers are cached when starting at a later one."""
        start = self.start_level()
        if start == 0:
            return

        state = self.state
        required_level = start - 1
        if not state.entries:
            msg = f"Cannot start at tier '{self.config.start_at_tier.value}' — no previous run found. Run 'kompend ingest' or 'kompend compile' first."
            raise ValueError(msg)

        ready = [e for e in state.entries.values() if e.current_tier >= required_level]
        if not ready:
            msg = (
                f"Cannot start at tier '{self.config.start_at_tier.value}' "
                f"— no sources have completed tier {required_level}. "
                f"Run 'kompend ingest' or 'kompend compile' first."
            )
            raise ValueError(msg)

    def _default_state_file(self) -> Path:
        """Resolve the persistent state file path."""
        if self.config.tier_state_file is not None:
            return self.config.tier_state_file
        return self.config.paths.compile_state_file

    def _record_tier_state(self, tier: int) -> None:
        """Update current_tier for every known source file, and drop vanished ones.

        The state store is keyed by ``<stem>-<hash8>`` and only ever gained
        entries, so a source that left ``sources/`` (deleted, moved out, or
        newly excluded by ``[ignore] patterns``) kept its row forever - tier
        totals and ``kompend status`` then counted files no run would ever
        process again. Every save is now a full projection of the discovery
        set: entries for files this run did not see are gone.
        """
        state = self.state
        seen: set[str] = set()
        for source_file in self.iter_sources():
            stem = source_file.stem
            try:
                content_hash = hashlib.sha256(source_file.read_bytes()).hexdigest()
            except OSError as exc:
                logger.warning("Could not read %s for tier-state hashing — skipping: %s", source_file, exc, exc_info=is_verbose())
                continue
            entry = self.state_store.record(state, stem, Path(self.rel_file(source_file)), content_hash, tier=tier)
            seen.add(entry.key)
        stale = set(state.entries) - seen
        for key in stale:
            del state.entries[key]
        if stale:
            logger.info("Dropped %d tier-state entr(ies) for sources that are no longer discovered", len(stale))
        self.state_store.save(state)

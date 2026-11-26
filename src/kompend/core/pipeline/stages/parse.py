"""Tier 1 (parse + chunk) orchestration: dispatch, dedup gating, attachments.

One :class:`HeavyParseGuard` per run, one worker pool, one ledger; the
per-source unit lives in :mod:`kompend.core.pipeline.stages.parse_sources` and
the cache halves in :mod:`kompend.core.pipeline.stages.parse_store`.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from contextvars import copy_context
from pathlib import Path
from typing import Any

from kompend.agents.decision import FigureRelevanceAgent
from kompend.agents.failure import UnitFailureLog
from kompend.agents.vlm import VlmAgent
from kompend.chunking.errors import ChunkingError
from kompend.core.config import AttachmentMode
from kompend.core.models import (
    ChunkTree,
    MetadataField,
    NodeType,
    WikiNode,
)
from kompend.core.models.attachments import AttachmentManifest, AttachmentStatus, adopt_orphan_attachments
from kompend.core.models.elements import element_text
from kompend.core.paths import VaultPaths
from kompend.core.pipeline.attachments import (
    ingest_attachment,
    iter_ingestible_attachments,
)
from kompend.core.pipeline.config import PipelineConfig
from kompend.core.pipeline.events import ProgressDetail
from kompend.core.pipeline.parallelism import describe_parallelism
from kompend.core.pipeline.reasons import reason_code_for
from kompend.core.pipeline.runtime import PipelineRuntime
from kompend.core.pipeline.stages.parse_sources import _dispatch_single_source
from kompend.core.pipeline.stall_watch import DEFAULT_STALL_WARN_S, StallWatchdog
from kompend.core.reporting.ledger import StageLedger, stage_ledger
from kompend.core.reporting.parse_quality import measure_parse_quality
from kompend.core.store import vault_db_path
from kompend.core.text.slug import slugify
from kompend.core.types import ReasonCode, StageOutcome
from kompend.core.verbosity import is_verbose
from kompend.llm.decision import FigureRelevanceVerdict, decision_model_string
from kompend.llm.models import resolve_vlm_model
from kompend.llm.user_providers import effective_workers
from kompend.logging import get_logger
from kompend.preprocessing.dedup import DedupStore
from kompend.preprocessing.host_memory import HeavyParseGuard
from kompend.preprocessing.splitting import SourceSplitter
from kompend.resolution import HeuristicConfig, VLMEnricher
from kompend.resolution.base import BaseResolver
from kompend.resolution.chain import ResolverChain

logger = get_logger(__name__)


def parse_and_chunk(
    pipeline: PipelineRuntime,
    *,
    stall_warn_s: float | None = None,
    splitting: SourceSplitter | None = None,
) -> list[ChunkTree]:
    """Parse documents and chunk them, with optional caching and parallelism.

    When tier state is available, sources that already match the
    persisted hash and tier are skipped to keep the per-tier
    execution incremental.

    When content-level duplicate detection has run during a prior ingest,
    the DedupStore is checked. Sources flagged as ``identical`` are
    silently skipped. Sources flagged as ``similar`` get a duplication
    warning attached to their metadata.

    One stall watchdog per run warns once per file whose parse/chunk/enrich
    heartbeat has been silent for ``stall_warn_s`` seconds (default 30 s,
    ``0`` disables) — a hung backend is distinguishable from a slow one
    (knox-ty8f.8).

    *splitting* is the page-range splitter for this run (see
    :mod:`kompend.preprocessing.splitting`), built from ``[splitting]`` by
    :func:`kompend.preprocessing.splitting.build_splitter`. The default,
    ``None``, is the pre-split behaviour: one tree per source, no split ledger
    row.
    """
    source_files = list(pipeline.iter_sources())
    if not source_files:
        return []

    pipeline.emit("parse", 0, len(source_files), ProgressDetail.STARTING)

    # Auto-adopt orphaned attachments (files under attachments/<slug>/ with
    # no manifest entry — recovery after manifest loss, or files dropped in
    # manually). Flags derive from extension classes + global embed config.
    try:
        adopted = adopt_orphan_attachments(
            Path(pipeline.base_directory),
            ingest_adopted=pipeline.config.attachments_ingest_adopted,
        )
        if adopted:
            logger.info("Adopted %d orphaned attachment(s): %s", len(adopted), [a.path for a in adopted])
    except OSError as exc:
        logger.warning("Attachment adoption failed — continuing: %s", exc)

    dedup_skip, dedup_similar = _load_dedup_state(pipeline)
    if dedup_skip:
        logger.info("Dedup: %d source(s) flagged as identical — will skip", len(dedup_skip))
        with stage_ledger(vault_db_path(pipeline.cache_directory())) as ledger:
            for f in source_files:
                if f.stem in dedup_skip:
                    ledger.record(
                        pipeline.rel_file(f),
                        "parse",
                        outcome=StageOutcome.SKIPPED,
                        detail="dedup: identical to another source",
                    )
        source_files = [f for f in source_files if f.stem not in dedup_skip]
        if not source_files:
            pipeline.emit("parse", 0, 0, "all skipped by dedup")
            return []

    workers = max(1, pipeline.config.workers)
    # Clip against the LLM provider's client-side connection budget
    # ([providers.<name>].max_connections — overridable for integrated
    # providers like ollama). Silent throttling is impossible: a clip logs
    # a warning naming both values.
    workers = effective_workers(pipeline.config.llm.default_model or "", workers)

    # One guard per run: serializes heavy parses (a PDF/office conversion
    # costs several GB of commit charge — N workers cost N times that). The
    # memory admission check is not here: it needs the routing plan, which only
    # the parser has, so ``ParserOptions.parse_min_free_commit_mb`` carries the
    # budget into the parser. A refused source fails loudly per-file; the run
    # continues with the rest.
    heavy_guard = HeavyParseGuard(
        max_concurrent=pipeline.config.max_concurrent_heavy_parses,
    )

    # One stall watchdog per run (knox-ty8f.8): while the pool grinds, a
    # wedged backend looks identical to a slow one — the progress bar pins
    # on one file with no hint why. Every dispatch beats the watchdog at
    # phase transitions; a silent file warns exactly once, naming the file
    # and the stage it died in. ``stall_warn_s=0`` disables. Never kills —
    # enforcement stays with the parse budget (``ingest.parse_timeout_s``).
    watchdog = StallWatchdog(DEFAULT_STALL_WARN_S if stall_warn_s is None else stall_warn_s)
    watchdog.start()

    trees: list[ChunkTree] = []
    # The ledger records one row per (source, stage, attempt) for this run;
    # rows correlate with the CLI run via the handle context. Opened here,
    # closed when the stage function returns — per-row commits keep rows
    # even if the run dies inside.
    with stage_ledger(vault_db_path(pipeline.cache_directory())) as ledger:
        parser_identity = pipeline.parser.backend_identity() if pipeline.parser is not None else None
        try:
            if workers > 1 and len(source_files) > 1:
                # Say which kind of interpreter this is: a thread pool only runs
                # Python code in parallel on a free-threaded build.
                logger.info("%s", describe_parallelism(workers))
                completed = 0
                # Explicit executor (not a ``with`` block): on a graceful cancel the
                # emit below raises KompendCancelled, and shutdown(cancel_futures=True)
                # then drops queued futures instead of parsing the whole corpus.
                # In-flight workers still finish (bounded by ``workers``) so caches
                # stay consistent.
                executor = ThreadPoolExecutor(max_workers=workers)
                # Each submission carries a copy of the caller's context: the verbosity
                # switch lives in a ContextVar, and a fresh thread would read its
                # default (False) and lose ``--verbose`` for every worker-thread
                # traceback. ``copy_context()`` per iteration keeps each Context
                # single-use, which ``Context.run`` requires. The ledger (lock-guarded)
                # and the run-id context travel with it — and so does the watchdog
                # reference (lock-guarded the same way).
                futures: dict[Future[list[ChunkTree]], Path] = {}
                for index, sf in enumerate(source_files):
                    pipeline.emit_item_start("parse", index, len(source_files), sf.name)
                    futures[
                        executor.submit(
                            _context_bound_call(
                                _dispatch_single_source,
                                pipeline,
                                sf,
                                dedup_similar,
                                heavy_guard,
                                ledger,
                                parser_identity,
                                watchdog,
                                splitting,
                            )
                        )
                    ] = sf
                try:
                    for future in as_completed(futures):
                        sf = futures[future]
                        try:
                            trees.extend(future.result())
                        except Exception as exc:
                            logger.error(
                                "Worker failed for %s: %s",
                                sf,
                                exc,
                                exc_info=is_verbose(),
                                extra={"reason_code": reason_code_for(exc)},
                            )
                        finally:
                            completed += 1
                            pipeline.emit("parse", completed, len(source_files), sf.name)
                finally:
                    executor.shutdown(wait=True, cancel_futures=True)
            else:
                for idx, sf in enumerate(source_files):
                    pipeline.emit_item_start("parse", idx, len(source_files), sf.name)
                    trees.extend(_dispatch_single_source(pipeline, sf, dedup_similar, heavy_guard, ledger, parser_identity, watchdog, splitting))
                    pipeline.emit("parse", idx + 1, len(source_files), sf.name)
        finally:
            watchdog.close()

        pipeline.emit("parse", len(source_files), len(source_files), ProgressDetail.DONE)

        # ── Process ingestible attachments ──────────────────────────────
        mode = pipeline.config.attachments_mode
        if mode is AttachmentMode.FULL_INGEST:
            att_trees = _process_attachments(pipeline, ledger)
            if att_trees:
                trees.extend(att_trees)
        elif mode is AttachmentMode.INDEX_ONLY:
            pipeline.attachment_stubs = _attachment_stub_nodes(pipeline, ledger)

    _summarize_trees(pipeline, trees)

    return trees


def _summarize_trees(pipeline: PipelineRuntime, trees: list[ChunkTree]) -> None:
    """Summarize trees while reporting progress in meaningful node units."""
    summarizer = pipeline.summarizer
    if summarizer is None:
        return
    work = [summarizer.progress_units(tree) for tree in trees]
    total = sum(work)
    pipeline.emit("summary", 0, total, ProgressDetail.STARTING)
    completed = 0
    try:
        for tree, units in zip(trees, work, strict=True):
            base = completed

            def report(current: int, tree_total: int, detail: str, *, offset: int = base) -> None:
                pipeline.emit("summary", offset + min(current, tree_total), total, detail)

            summarizer.on_progress = report
            summarizer.summarize(tree)
            completed += units
            pipeline.emit("summary", completed, total, tree_label(tree))
    finally:
        summarizer.on_progress = None
    pipeline.emit("summary", total, total, ProgressDetail.DONE)


def tree_label(tree: ChunkTree) -> str:
    """Short label identifying a tree in progress output."""
    source = tree.source_file
    return source.name if source is not None else tree.root_id


def _context_bound_call(fn: Callable[..., list[ChunkTree]], *args: Any) -> Callable[[], list[ChunkTree]]:
    """Bind *fn* to a copy of the caller's context, for pool submission.

    Called in the submitting thread on purpose: ``copy_context()`` inside the
    worker would copy the worker's own (empty) context. ``Context.run`` accepts
    one context object per call, so each submission gets its own copy.
    """
    context = copy_context()
    return lambda: context.run(fn, *args)


def _load_dedup_state(pipeline: PipelineRuntime) -> tuple[set[str], dict[str, dict[str, object]]]:
    """Best-effort load of dedup store.

    Returns ``(dedup_skip, dedup_similar)``.
    """
    dedup_skip: set[str] = set()
    dedup_similar: dict[str, dict[str, object]] = {}
    try:
        ds = DedupStore(pipeline.dedup_store_file())
        ds.load()
        if ds.is_fresh():
            for slug in ds.slugs:
                entry = ds.get(slug, {})
                if entry.get("verdict") == "identical":
                    dedup_skip.add(slug)
                elif entry.get("verdict") == "similar":
                    dedup_similar[slug] = entry
    except Exception as exc:
        logger.debug("Dedup store not available — skipping dedup check: %s", exc, exc_info=is_verbose())
    return dedup_skip, dedup_similar


def _attachment_stub_nodes(pipeline: PipelineRuntime, ledger: StageLedger) -> list[WikiNode]:
    """Index-only attachments: parse and caption, but never compile.

    Each ingestible attachment becomes one raw stub page — title, the
    parsed text (or the VLM caption for an image), and the same
    ``source_asset`` metadata the full path stamps. No chunker, no
    summarizer, no resolver: the stub travels straight to the compile
    tier, which appends it to the wiki so the existing embed gate and
    staleness rules treat it like any other node.
    """
    vp = VaultPaths(pipeline.base_directory)
    manifest = AttachmentManifest(vp.attachments_manifest_file)
    if not manifest.exists():
        return []

    mode = pipeline.config.attachments_mode
    if mode is not AttachmentMode.INDEX_ONLY:
        return []

    ingestible = iter_ingestible_attachments(vp)
    if not ingestible:
        return []

    parser = pipeline.parser
    if parser is None:
        logger.warning("No parser available — skipping attachment indexing", extra={"reason_code": ReasonCode.NO_PARSER})
        return []
    vlm_captioner = None
    vlm_model = resolve_vlm_model(pipeline.config.llm.default_model, pipeline.config.llm.vlm_model)
    if vlm_model:
        try:
            vlm_captioner = VlmAgent(
                vlm_model,
                timeout=pipeline.config.llm.request_ceiling_s,
                llm=pipeline.config.llm,
            )
        except Exception as exc:
            logger.debug("VLM captioner not available for attachments: %s", exc, exc_info=is_verbose())
    figure_gate = build_figure_gate(pipeline.config)

    # The cascade runs cheap-to-expensive: heuristics, then the caption model,
    # then the relevance gate. Every terminal outcome lands in one tally so the
    # pass reports a single line instead of one log line per image.
    heuristics = HeuristicConfig.from_pipeline(pipeline.config)
    outcomes: dict[str, int] = {}
    stubs: list[WikiNode] = []
    pipeline.emit("parse", 0, len(ingestible), ProgressDetail.STARTING)
    for idx, att in enumerate(ingestible):
        pipeline.emit("parse", idx + 1, len(ingestible), f"asset: {att.filename}")

        try:
            doc = ingest_attachment(
                vp,
                att,
                parser,
                vlm_captioner=vlm_captioner,
                vlm_model=vlm_model,
                figure_gate=figure_gate,
                ledger=ledger,
                cache=pipeline.cache_store,
                ignore_model=pipeline.config.cache_ignore_model,
                heuristics=heuristics,
                outcomes=outcomes,
            )
            if doc is None:
                continue

            ledger.record_parse_quality(measure_parse_quality(doc, source=att.path))

            # A figure the relevance gate called ``marginal`` is captioned and
            # kept in its parent's prose but does not deserve an entry of its
            # own: the gate already answered the "worth a corpus page" question,
            # so do not spend a page asking it again.
            verdict = doc.metadata.get(MetadataField.FIGURE_VERDICT) if doc.metadata else None
            if verdict == FigureRelevanceVerdict.MARGINAL.value:
                ledger.record(
                    att.path,
                    "attachment",
                    outcome=StageOutcome.SKIPPED,
                    reason_code=ReasonCode.VLM_RELEVANCE_SKIPPED,
                    detail="Figure judged marginal: captioned in its parent, no page of its own",
                )
                # Counted as IGNORED_DECISION_MODEL by the ingestor; the pass
                # reports totals once at the end.
                continue

            content = "\n\n".join(element_text(el.content) for el in doc.elements if element_text(el.content))
            if not content.strip():
                logger.debug("Attachment %s parsed to no text — storing stub without content", att.filename)
            stubs.append(
                WikiNode(
                    id=slugify(f"asset-{att.path}"),
                    title=att.filename,
                    content=content,
                    node_type=NodeType.PAGE,
                    metadata={
                        "source_asset": True,
                        "parent_source": att.source,
                        "asset_file": att.path,
                        MetadataField.ASSET_STUB: True,
                        MetadataField.ATTACHMENT_STATUS: doc.metadata.get(MetadataField.ATTACHMENT_STATUS) if doc.metadata else AttachmentStatus.OK.value,
                    },
                )
            )
            ledger.record(
                att.path,
                "attachment",
                outcome=StageOutcome.OK,
            )

        except Exception as exc:
            logger.debug("Failed to process attachment %s: %s", att.filename, exc, exc_info=is_verbose())
            ledger.record(
                att.path,
                "attachment",
                outcome=StageOutcome.FAILED,
                reason_code=reason_code_for(exc),
                detail=str(exc),
            )

    _report_attachment_outcomes(len(stubs), outcomes)

    return stubs


def _process_attachments(pipeline: PipelineRuntime, ledger: StageLedger) -> list[ChunkTree]:
    """Process ingestible attachments and return their ChunkTrees (full-ingest mode).

    Attachments are parsed via the same parser as sources.
    Image attachments (PNG/JPG) are captioned via VLM if configured.
    Each resulting tree carries ``source_asset=True`` and ``parent_source``
    metadata so the rest of the pipeline can distinguish them.
    """
    vp = VaultPaths(pipeline.base_directory)
    manifest = AttachmentManifest(vp.attachments_manifest_file)
    if not manifest.exists():
        return []

    mode = pipeline.config.attachments_mode
    if mode is not AttachmentMode.FULL_INGEST:
        logger.info("Attachment compilation disabled (attachments.mode=%s) — skipping %d manifest entry(s)", mode.value, len(manifest.read_all()))
        return []

    ingestible = iter_ingestible_attachments(vp)
    if not ingestible:
        return []

    parser = pipeline.parser
    if parser is None:
        logger.warning("No parser available — skipping attachment ingestion", extra={"reason_code": ReasonCode.NO_PARSER})
        return []
    vlm_captioner = None
    vlm_model = resolve_vlm_model(pipeline.config.llm.default_model, pipeline.config.llm.vlm_model)
    if vlm_model:
        try:
            vlm_captioner = VlmAgent(
                vlm_model,
                timeout=pipeline.config.llm.request_ceiling_s,
                llm=pipeline.config.llm,
            )
        except Exception as exc:
            logger.debug("VLM captioner not available for attachments: %s", exc, exc_info=is_verbose())
    figure_gate = build_figure_gate(pipeline.config)

    heuristics = HeuristicConfig.from_pipeline(pipeline.config)
    outcomes: dict[str, int] = {}
    trees: list[ChunkTree] = []
    pipeline.emit("parse", 0, len(ingestible), ProgressDetail.STARTING)
    for idx, att in enumerate(ingestible):
        pipeline.emit("parse", idx + 1, len(ingestible), f"asset: {att.filename}")

        try:
            doc = ingest_attachment(
                vp,
                att,
                parser,
                vlm_captioner=vlm_captioner,
                vlm_model=vlm_model,
                figure_gate=figure_gate,
                ledger=ledger,
                cache=pipeline.cache_store,
                ignore_model=pipeline.config.cache_ignore_model,
                heuristics=heuristics,
                outcomes=outcomes,
            )
            if doc is None:
                continue

            ledger.record_parse_quality(measure_parse_quality(doc, source=att.path))

            if not pipeline.chunker:
                continue

            chunk_start = time.perf_counter()
            try:
                tree = pipeline.chunker.chunk(doc)
            except ChunkingError as exc:
                # The attachment keeps its turn: the failure is recorded against
                # the chunk stage and the run moves on (bead knox-sfqg).
                logger.warning(
                    "Failed to chunk attachment %s: %s",
                    att.filename,
                    exc,
                    extra={"reason_code": reason_code_for(exc)},
                )
                ledger.record(
                    att.path,
                    "chunk",
                    outcome=StageOutcome.FAILED,
                    duration_ms=(time.perf_counter() - chunk_start) * 1000.0,
                    reason_code=reason_code_for(exc),
                    detail=str(exc),
                )
                continue
            ledger.record(
                att.path,
                "chunk",
                outcome=StageOutcome.OK,
                duration_ms=(time.perf_counter() - chunk_start) * 1000.0,
            )

            # Stamp source-asset metadata on all leaves so downstream
            # resolve/index stages can distinguish attachment content.
            for node in tree.leaves():
                if node.chunk is None:
                    continue
                node.chunk.metadata["source_asset"] = True
                node.chunk.metadata["parent_source"] = att.source
                node.chunk.metadata["asset_file"] = att.path

            if pipeline.enricher is not None:
                enrich_start = time.perf_counter()
                tree = pipeline.enricher.enrich_tree(tree, doc)
                ledger.record(
                    att.path,
                    "enrich",
                    outcome=StageOutcome.OK,
                    duration_ms=(time.perf_counter() - enrich_start) * 1000.0,
                )

            trees.append(tree)

        except Exception as exc:
            logger.debug("Failed to process attachment %s: %s", att.filename, exc, exc_info=is_verbose())
            ledger.record(
                att.path,
                "attachment",
                outcome=StageOutcome.FAILED,
                reason_code=reason_code_for(exc),
                detail=str(exc),
            )

    _report_attachment_outcomes(len(trees), outcomes)

    return trees


def _report_attachment_outcomes(kept: int, outcomes: dict[str, int]) -> None:
    """One line for the whole attachment pass, however many images it had.

    The per-image log lines this replaces were unreadable in a 386-image vault:
    the same fact ("empty caption") repeated 218 times. The tally also makes a
    cache replay report the same numbers without a single model call.
    """
    ignored = {status: count for status, count in outcomes.items() if status != AttachmentStatus.OK.value and count}
    if not kept and not ignored:
        return
    if not ignored:
        logger.info("Attachments: %d kept", kept)
        return
    detail = ", ".join(f"{count} {status.removeprefix('ignored_').replace('_', ' ')}" for status, count in sorted(ignored.items()))
    logger.info("Attachments: %d kept, %d ignored (%s)", kept, sum(ignored.values()), detail)


def build_resolver_chain(config: PipelineConfig) -> BaseResolver:
    """Construct the resolver chain.

    When a VLM model is configured, a :class:`VLMEnricher` enriches
    image chunks with generated captions.
    """
    resolvers: list[BaseResolver] = []

    vlm_model = resolve_vlm_model(config.llm.default_model, config.llm.vlm_model)
    if vlm_model:
        try:
            vlm_agent = VlmAgent(
                vlm_model,
                timeout=config.llm.request_ceiling_s,
                llm=config.llm,
            )
            relevance_agent = build_figure_gate(config)
            resolvers.append(
                VLMEnricher(
                    agent=vlm_agent,
                    min_image_bytes=config.vlm_min_image_bytes,
                    min_image_dimension=config.vlm_min_image_dimension,
                    failures=UnitFailureLog(
                        stage="vlm",
                        ratio=config.llm.batch_failure_threshold_ratio,
                        min_units=config.llm.batch_failure_threshold_min,
                    ),
                    relevance_agent=relevance_agent,
                    relevance_failures=UnitFailureLog(
                        stage="vlm:relevance",
                        ratio=config.llm.batch_failure_threshold_ratio,
                        min_units=config.llm.batch_failure_threshold_min,
                    ),
                    heuristics=HeuristicConfig.from_pipeline(config),
                )
            )
            logger.info("VLM image captioning enabled (model=%s)", vlm_model)
        except Exception as exc:
            logger.debug("VLMEnricher not available: %s", exc, exc_info=is_verbose())

    if not resolvers:
        logger.info("No resolvers configured — chunks will pass through without resolution")

    return ResolverChain(resolvers)


def build_figure_gate(config: PipelineConfig) -> FigureRelevanceAgent | None:
    """The shared relevance gate: one construction for every figure path.

    Resolver chunks and standalone attachments ask the same question ("is this
    figure worth a caption, and worth a corpus entry of its own?"), so they must
    ask the same model the same way. ``None`` when the decision sidecar is off:
    no gate means every figure is treated as informative.
    """
    relevance_model = decision_model_string(config.decision)
    if relevance_model is None:
        return None
    try:
        agent = FigureRelevanceAgent(
            relevance_model,
            timeout=config.decision.timeout,
            retries=0,
        )
    except Exception as exc:
        logger.debug("Figure relevance gate not available: %s", exc, exc_info=is_verbose())
        return None
    logger.info("VLM relevance gate enabled (model=%s)", relevance_model)
    return agent

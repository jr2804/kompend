"""``kompend refine`` — targeted refinement of selected wiki pages.

The supported successor of whole-corpus WiCER: probes, evaluation, diagnosis
and regeneration run on the selected pages/concepts/sources only, and the
candidate replaces the baseline only when it strictly improves the gate
metrics. The refinement never recompiles the corpus — units outside the
target scope keep their baseline pages, transcripts and cache hits.
"""

from __future__ import annotations

import json
import time

from kompend.cli.args import (
    CliSet,
    JsonOutput,
    RefineConcept,
    RefinePage,
    RefineSource,
    WikiDir,
)
from kompend.cli.errors import usage_error
from kompend.cli.settings import (
    build_cli_overrides,
    config_file_from_ctx,
    parse_cli_set,
    vault_paths_from_ctx,
)
from kompend.cli.workflow.pipeline import check_llm_availability
from kompend.compilation import RefinementTargets, TargetedRefiner
from kompend.compilation.two_phase import TwoPhaseCompiler
from kompend.core.cache.wiki import write_wiki_cache
from kompend.core.config import ResolvedConfig, resolve_config
from kompend.core.models import CompiledWiki, WikiField, load_cached_wiki
from kompend.core.paths import VaultPaths, vault_paths
from kompend.core.pipeline.config import PipelineConfig
from kompend.core.pipeline.orchestrator import build_pipeline
from kompend.core.pipeline.stages.compile import save_compiled_wiki
from kompend.core.pipeline.stages.factory import build_two_phase_compiler
from kompend.core.pipeline.stages.parse import parse_and_chunk
from kompend.core.pipeline.stages.resolve import resolve_chunks
from kompend.logging import get_console, get_err_console
from kompend.rag import build_vector_index
from kompend.trust import filter_wiki


def refine_cmd(
    *,
    page: RefinePage = None,
    concept: RefineConcept = None,
    source: RefineSource = None,
    wiki_dir: WikiDir = None,
    json_output: JsonOutput = False,
    cli_set: CliSet = None,
) -> None:
    """Refine selected wiki pages behind an improvement gate.

    Targets are wiki pages (node id or title), concepts (by name) and/or
    sources (by stem). The run loads the compiled baseline, generates probes
    from the targets' source material only, evaluates and diagnoses the
    failures, regenerates just the affected units with the diagnosed facts
    pinned, and accepts the candidate only when the same probe set scores it
    strictly better than the baseline. A regression or a tie discards the
    candidate and keeps the baseline.

    Iterations and the refinement budget are config keys
    (``compile.budget.refine_max_iterations``, ``compile.budget.refine_max_seconds``).
    """
    vp = vault_paths_from_ctx()
    if wiki_dir:
        vp = vault_paths(wiki_dir)
    cfg = resolve_config(
        base_dir=vp.base_dir,
        cli_overrides=build_cli_overrides(cli_set=parse_cli_set(cli_set)),
        config_file=config_file_from_ctx(),
    )

    targets = RefinementTargets(
        pages=tuple(page or ()),
        concepts=tuple(concept or ()),
        sources=tuple(source or ()),
    )
    if targets.is_empty:
        usage_error("kompend refine needs at least one --page, --concept or --source target.")

    baseline = load_cached_wiki(vp.base_dir)
    if baseline is None:
        get_err_console().print("No compiled wiki found. Run 'kompend compile' first.")
        raise SystemExit(1)

    pipeline_config = PipelineConfig.from_resolved(
        cfg,
        source_dir=vp.sources_dir,
        output_dir=vp.output_dir,
        input_files=None,
    )
    pipeline = build_pipeline(pipeline_config)
    check_llm_availability(pipeline)

    # Refinement always regenerates through the two-phase flow, whatever
    # backend the vault config selects (the experimental WiCER backend wraps
    # the same compiler).
    compiler = pipeline.compiler
    if not isinstance(compiler, TwoPhaseCompiler):
        compiler = build_two_phase_compiler(pipeline_config)

    console = get_console()
    console.print(f"Refining {len(targets.pages)} page(s), {len(targets.concepts)} concept(s), {len(targets.sources)} source(s)...")

    start = time.monotonic()
    trees = parse_and_chunk(pipeline, splitting=pipeline.splitter)
    resolved = resolve_chunks(pipeline, trees)

    refiner = TargetedRefiner(pipeline_config, compiler=compiler)
    wiki, report = refiner.refine(baseline, resolved, trees=trees, targets=targets)
    elapsed = time.monotonic() - start

    if pipeline_config.privacy_filter:
        wiki, _ = filter_wiki(wiki)

    write_wiki_cache(wiki, vp.base_dir)
    save_compiled_wiki(pipeline, wiki)
    if pipeline.output_writer is not None:
        pipeline.output_writer.write(wiki, vp.output_dir)

    _reindex_best_effort(cfg, wiki, vp)

    if json_output:
        payload = {
            "accepted": report.accepted,
            "stop_reason": report.stop_reason,
            "duration_s": round(elapsed, 1),
            "scope_pages": report.scope_pages,
            "scope_concepts": report.scope_concepts,
            "pinned_facts": report.pinned_facts,
            "iterations": [
                {
                    WikiField.ITERATION: item.iteration,
                    "probes": item.probes,
                    "accepted": item.accepted,
                    "reason": item.reason,
                    "adjudication": item.adjudication,
                    "unevaluated": item.unevaluated,
                    "baseline": item.baseline.as_dict(),
                    "candidate": item.candidate.as_dict() if item.candidate is not None else None,
                }
                for item in report.iterations
            ],
        }
        get_err_console().print(json.dumps(payload))
        return

    verdict = "accepted" if report.accepted else "baseline kept"
    console.print(f"Refinement {verdict} — stopped: {report.stop_reason} ({elapsed:.1f}s)")
    for item in report.iterations:
        candidate = item.candidate
        candidate_line = (
            f"passed {candidate.probes_passed}/{candidate.probes}, catastrophic {candidate.catastrophic}, mean {candidate.mean_score:.2f}"
            if candidate is not None
            else "unevaluated"
        )
        console.print(f"  iteration {item.iteration}: {item.probes} probe(s), gate {item.reason} ({item.adjudication}) — candidate: {candidate_line}")
    if not report.iterations:
        console.print("  no iteration ran — the targets produced no work")


def _reindex_best_effort(cfg: ResolvedConfig, wiki: CompiledWiki, vp: VaultPaths) -> None:
    """Rebuild the vector index after a refinement; a failure warns, never fails the run."""
    embed_model = cfg.kompend.compile.embedding.model
    if not embed_model:
        return
    try:
        count = build_vector_index(
            wiki=wiki,
            output_dir=vp.output_dir,
            embed_model=embed_model,
            base_dir=vp.base_dir,
            embed_attachments=cfg.kompend.attachments.embed,
        )
    except Exception as exc:  # ponytail: the refined pages are saved; a stale index warns
        get_err_console().print(f"Warning: vector index rebuild failed (pages are saved): {exc}")
        return
    if count > 0:
        get_console().print(f"Re-indexed {count} node(s) in the vector store.")

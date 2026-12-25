"""Post-compilation actions — review, provenance, lint, vector index, overview.

Extracted from :mod:`kompend.cli.workflow.pipeline` to reduce module size.
"""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path
from typing import Any

from kompend import __version__ as _KOMP_VERSION
from kompend.agents.verification import VerificationAgent, make_verification_agent
from kompend.agents.wiki_index import make_agentic_overview_agent
from kompend.cli.runtime.progress import PipelineProgress
from kompend.compilation.two_phase import tokens_to_chars
from kompend.core.cache.wiki import write_wiki_cache
from kompend.core.config import resolve_config
from kompend.core.config._configs import LintConfig, LintOutput
from kompend.core.models import CompiledWiki, MetadataField, WikiField, load_wiki_from_files
from kompend.core.models.metadata import meta_int, meta_list_dict
from kompend.core.paths import LINT_HISTORY_FILE, VaultPaths
from kompend.core.pipeline.config import PipelineConfig
from kompend.core.utils.time import iso_local
from kompend.lint.flow import run_full_lint_flow, run_runner_with_progress
from kompend.lint.history import LintRunOptions, entry_from_report, save_lint_entry
from kompend.lint.log import render_report, write_lint_log
from kompend.lint.runner import LintReportPayload, LintRunner
from kompend.llm.context_window import discover_context_window
from kompend.logging import get_console, get_err_console, get_logger
from kompend.output.wiki_index import write_index, write_overview
from kompend.provenance import annotate_wiki_with_provenance
from kompend.rag import build_vector_index
from kompend.review import ReviewQueue
from kompend.trust import mark_wiki_private
from kompend.verification import verify_wiki

# OKF v0.2 (§5.2/§7) trust actor identifying the producer of a verification pass.
_VERIFIED_BY = f"kompend/{_KOMP_VERSION or '0.0.0'}"

logger = get_logger(__name__)


@dataclasses.dataclass
class PostCompileOptions:
    """Options for post-compilation actions, grouped to reduce parameter count."""

    wiki: CompiledWiki
    pipeline_config: PipelineConfig
    output_dir: Path
    sources_dir: Path
    review: bool | None = None
    bypass_review: bool | None = None
    provenance: bool | None = None
    private: bool | None = None
    verify: bool | None = None
    synthesize: bool | None = None
    index_store: bool | None = None
    compile_lint: bool | None = None
    compile_lint_all: bool | None = None
    embed_model: str | None = None
    show_progress: bool | None = None
    lint_config: LintConfig | None = None
    embed_attachments: bool = False
    lint_output: LintOutput = LintOutput.QUIET


def post_compile_actions(opts: PostCompileOptions) -> None:
    """Run all post-compilation steps (review, provenance, index, lint, etc.)."""
    base_dir = opts.pipeline_config.resolved_base_dir()
    write_wiki_cache(opts.wiki, base_dir)
    print_compile_summary(opts.wiki)

    if opts.review and not opts.bypass_review:
        send_to_review_queue(opts.wiki, base_dir)
        get_console().print(f"Pages pending review in {VaultPaths(base_dir).review_dir}")
    elif opts.bypass_review and opts.review:
        get_console().print("--bypass-review overrides --review; writing pages directly.")

    if opts.provenance:
        annotate_provenance(opts.wiki, base_dir)

    if opts.private:
        mark_private(opts.wiki, base_dir)

    if opts.verify:
        model = opts.pipeline_config.llm.default_model
        if not model:
            get_err_console().print("Warning: --verify requires an LLM model — skipping verification")
        else:
            verify_claims(
                opts.wiki,
                base_dir,
                agent=make_verification_agent(
                    model_string=model,
                    timeout=opts.pipeline_config.llm.request_ceiling_s,
                    llm=opts.pipeline_config.llm,
                    memory_dir=opts.pipeline_config.paths.agent_memory_dir,
                ),
            )

    generated = write_index(
        opts.wiki,
        opts.output_dir,
        base_dir=base_dir,
        description_max_chars=opts.pipeline_config.display.description_max_chars,
    )
    get_console().print(f"Index: {generated['index']}")

    if opts.synthesize:
        run_overview_synthesis(
            wiki=opts.wiki,
            pipeline_config=opts.pipeline_config,
            base_dir=base_dir,
            show_progress=opts.show_progress,
        )

    # Build vector index unless explicitly disabled (--no-index) or no
    # embedding model is configured (embedding is opt-in, no default model).
    #
    # Index the markdown bundle that was just written, not the in-memory graph:
    # ``kompend query`` judges staleness against ``load_wiki_from_files``, so the
    # graph and the bundle must be the same node set or the first query after
    # every compile rebuilds the whole index (the bundle also carries pages the
    # graph has no node for — e.g. per-source summaries).
    embed_model = opts.embed_model or opts.pipeline_config.embedding.model
    if opts.index_store is not False and embed_model:
        opts.wiki.metadata[str(MetadataField.EMBEDDING_MODEL)] = embed_model
        index_wiki = load_wiki_from_files(opts.output_dir) or opts.wiki
        try:
            cli_build_vector_index(
                index_wiki,
                opts.output_dir,
                embed_model,
                base_dir=base_dir,
                embed_attachments=opts.embed_attachments,
            )
        except Exception as exc:
            logger.warning("Vector index build failed (wiki is already compiled). Run 'kompend index' to retry: %s", exc)

    # ``--lint-all`` is the explicit opt-in for the LLM pipeline; the default
    # path (``--lint`` / ``compile.lint``) is deterministic structural rules only.
    if opts.compile_lint_all:
        run_post_compile_lint_all(
            opts.wiki,
            base_dir,
            pipeline_config=opts.pipeline_config,
            show_progress=opts.show_progress,
            lint_output=opts.lint_output,
        )
    elif opts.compile_lint:
        run_post_compile_lint(
            opts.wiki,
            opts.sources_dir,
            base_dir=base_dir,
            lint_config=opts.lint_config,
            show_progress=opts.show_progress,
            lint_output=opts.lint_output,
        )

    write_wiki_cache(opts.wiki, base_dir)


def send_to_review_queue(wiki: CompiledWiki, base_dir: Path) -> None:
    """Send compiled wiki nodes to the review queue."""
    queue = ReviewQueue(review_dir=VaultPaths(base_dir).review_dir)
    for node in wiki.nodes:
        queue.enqueue(node)


def annotate_provenance(wiki: CompiledWiki, base_dir: Path) -> None:
    """Annotate compiled wiki with claim-level provenance citations."""
    annotated = annotate_wiki_with_provenance(wiki, base_dir)
    get_console().print(f"Annotated {len(annotated.nodes)} nodes with provenance")


def mark_private(wiki: CompiledWiki, base_dir: Path) -> None:
    """Mark all wiki pages as private via frontmatter."""
    mark_wiki_private(wiki, base_dir)


def verify_claims(
    wiki: CompiledWiki,
    base_dir: Path,
    *,
    agent: VerificationAgent,
) -> None:
    """Run grounding verification over wiki claims.

    Records the verification pass as an OKF v0.2 ``verified`` trust event
    (§5.2) on ``wiki.metadata`` so output writers can surface it. The actor
    follows the §7 convention (``<producer>/<version>``).
    """
    result = verify_wiki(wiki, base_dir, agent=agent)
    get_console().print(f"Verified {result.verified}/{result.total} claims (avg confidence {result.average_confidence:.2f})")

    # Stamp the OKF v0.2 ``verified`` trust event (§5.2).
    verified_events = meta_list_dict(wiki.metadata.get("verified"))
    verified_events.append({"by": _VERIFIED_BY, "at": iso_local()})  # TrustEvent (output.models)
    wiki.metadata["verified"] = verified_events


def run_post_compile_lint_all(
    wiki: CompiledWiki,
    base_dir: Path,
    *,
    pipeline_config: PipelineConfig,
    show_progress: bool | None = None,
    lint_output: LintOutput = LintOutput.QUIET,
) -> LintReportPayload:

    paths = VaultPaths(base_dir)
    cfg = resolve_config(base_dir=base_dir)
    return run_full_lint_flow(
        paths,
        cfg,
        fix=True,
        json_output=False,
        show_progress=show_progress if show_progress is not None else True,
        lint_output=lint_output,
    )


def run_post_compile_lint(
    wiki: CompiledWiki,
    sources_dir: Path,
    *,
    base_dir: Path,
    json_output: bool = False,
    lint_config: LintConfig | None = None,
    show_progress: bool | None = None,
    lint_output: LintOutput = LintOutput.QUIET,
) -> None:
    """Run deterministic structural lint after compilation; persist and summarize.

    No LLM rules run here (`enable_llm=False`): the post-compile default is
    the cheap deterministic pass. The LLM pipeline (semantic rules + gaps +
    remediation) only runs under ``--lint-all`` / ``run_post_compile_lint_all``.
    """
    runner = LintRunner(
        sources_dir=str(sources_dir) if sources_dir.exists() else None,
        enable_llm=False,
        lint_config=lint_config,
    )
    lint_start = time.monotonic()
    report = run_runner_with_progress(runner, wiki, show_progress=show_progress)
    lint_elapsed = time.monotonic() - lint_start

    state_dir = VaultPaths(base_dir).kompend_dir
    entry = entry_from_report(
        report,
        duration_seconds=lint_elapsed,
        options=LintRunOptions(context="pipeline", fix=False),
        config=dict[str, Any](),
        node_count=len(wiki.nodes),
    )
    save_lint_entry(entry, state_dir / LINT_HISTORY_FILE)

    paths = write_lint_log(entry, base_dir)
    render_report(report, lint_output, paths)
    if report.failures > 0:
        get_console().print(
            f"  Details: `kompend lint show` (latest report) or `kompend lint gaps` (source recommendations)\n"
            f"  History: `kompend lint history` — saved to .kompend/{LINT_HISTORY_FILE}"
        )


def cli_build_vector_index(
    wiki: CompiledWiki,
    output_dir: Path,
    embed_model: str | None,
    *,
    base_dir: Path | None = None,
    embed_attachments: bool = False,
) -> None:
    """Thin CLI wrapper — delegates to kompend.rag and prints status."""
    if not embed_model:
        get_err_console().print("Error: --embed-model must be provided when --index is used.")
        raise SystemExit(1)

    count = build_vector_index(
        wiki,
        output_dir,
        embed_model=embed_model,
        base_dir=base_dir,
        embed_attachments=embed_attachments,
    )
    if count > 0:
        get_console().print(f"Indexed {count} nodes in the vector store for semantic search")
    else:
        get_err_console().print("Warning: no nodes indexed — vector index skipped")


def print_compile_summary(wiki: CompiledWiki) -> None:
    """Print a one-line compilation summary with timing and LLM usage."""
    meta = wiki.metadata
    parts = [f"{len(wiki.nodes)} page(s)"]

    chunk_count = meta.get(WikiField.CHUNK_COUNT, 0)
    if chunk_count:
        parts.append(f"{chunk_count} chunk(s)")

    dur_s = meta.get("compile_duration_s")
    if dur_s is not None:
        parts.append(f"{dur_s:.0f}s")

    src_stats = meta.get("extraction_stats")
    if src_stats:
        parts.append(f"{len(meta_list_dict(src_stats))} source(s)")

    llm_calls = meta.get("llm_calls")
    if llm_calls:
        pt = meta_int(meta.get("llm_prompt_tokens"))
        ct = meta_int(meta.get("llm_completion_tokens"))
        parts.append(f"{llm_calls} LLM call(s) ({pt}+{ct}={pt + ct} token(s))")

    wicer_iters = meta.get("wicer_iterations")
    if wicer_iters:
        wicer_refs = meta.get("wicer_refinements", 0)
        parts.append(f"WiCER {wicer_iters} iter(s), {wicer_refs} refinement(s)")
        wc = meta.get("wicer_llm_calls")
        if wc:
            parts.append(f"+{wc} probe/eval call(s)")
        if meta.get("wicer_evaluation_unavailable"):
            unevaluated = meta_int(meta.get("wicer_probes_unevaluated"))
            parts.append(f"evaluation unavailable ({unevaluated} probe(s) unevaluated, no recompile)")

    decision_state = meta.get("decision_model_state")
    if decision_state in ("answered", "not_configured", "unavailable"):
        # The compile summary names the sidecar's contribution instead of
        # committing to "the model decided" or silently falling back: a
        # reader can tell a clean deterministic run (not configured) from
        # an outage (unavailable). The figure-gate count is not printed here:
        # unjudged figures are counted by the parse-stage ledger under
        # DECISION_FALLBACK and rendered by the run report, so the summary
        # must not print a number it does not know.
        parts.append(f"decision model {decision_state}")

    get_console().print(f"Compiled: {', '.join(parts)}")

    if meta.get(MetadataField.GENERATION_SKIPPED):
        reason = meta.get(MetadataField.SKIP_REASON, "unknown")
        concepts = meta.get(MetadataField.CONCEPTS_AVAILABLE, 0)
        get_err_console().print(
            f"Warning: generation skipped — 0 pages written ({reason}). "
            f"{concepts} concept(s) were extracted but could not be synthesized. "
            f"Check LLM backend and re-run."
        )

    if decision_state == "unavailable":
        degraded = meta_int(meta.get("decision_degraded_segments"))
        if degraded:
            get_err_console().print(
                f"Warning: decision model unavailable — {degraded} segment(s) kept the deterministic path. "
                f"Check the decision backend and re-run for full adaptation."
            )


def run_overview_synthesis(
    *,
    wiki: CompiledWiki,
    pipeline_config: PipelineConfig,
    base_dir: Path,
    show_progress: bool | None,
) -> None:
    """Generate overview.md via LLM synthesis."""
    synthesize_tracker = PipelineProgress.create(total_files=1, force_progress=show_progress)
    synthesize_tracker.start()

    def _synth_cb(current: int, total: int) -> None:
        if current == 0:
            synthesize_tracker.reset_for_phase(total, "Synthesizing overview…")
        else:
            synthesize_tracker.update_progress(current, "Synthesizing overview…")

    try:
        overview_file = write_overview(
            wiki,
            base_dir,
            agent=make_agentic_overview_agent(
                model_string=pipeline_config.llm.default_model or "",
                timeout=pipeline_config.llm.request_ceiling_s,
                llm=pipeline_config.llm,
            ),
            overview_budget=_input_char_budget(pipeline_config),
            progress_callback=_synth_cb if synthesize_tracker.enabled else None,
        )
    except Exception as exc:
        synthesize_tracker.finish()
        get_err_console().print(f"Overview generation failed: {exc}")
        return
    synthesize_tracker.finish()
    if overview_file:
        get_console().print("Overview: {overview_file}")
    else:
        get_err_console().print("Overview generation skipped (no content to summarise).")


def _input_char_budget(config: PipelineConfig) -> int:
    """Characters of source text one request can carry for the default model.

    Derived from the model's window minus the answer reserve
    (``ContextWindow.input_budget``) — no configured output ceiling decides
    how much source a request may read.
    """
    model = config.llm.default_model or ""
    cw = discover_context_window(model, llm_config=config.llm)
    return tokens_to_chars(cw.input_budget(), chars_per_token=config.llm.default_chars_per_token)

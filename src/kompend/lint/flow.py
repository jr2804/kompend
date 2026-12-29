"""Full lint pipeline shared by `kompend lint all` and `kompend compile --lint-all`.

One weighted progress bar (deterministic steps weight 1/item, LLM steps
weight 100/item), one merged history entry. LLM steps are skipped
gracefully with a note when no model is configured (compile.lint.model
override, then compile.llm.default_model).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from rich.progress import BarColumn, Progress, SpinnerColumn, TaskID, TextColumn, TimeElapsedColumn

from kompend.agents.lint import LintRuleAgent
from kompend.agents.remediate import make_remediation_agent
from kompend.cli.runtime.progress import EtaColumn, PercentageColumn, TokenRateColumn, _should_show_progress
from kompend.core.cache.wiki import write_wiki_cache
from kompend.core.config._configs import DisplayConfig, LintConfig, LintOutput, OutputConfig
from kompend.core.config.rumdl import resolve_rumdl_config
from kompend.core.models import CompiledWiki, MetadataField, load_cached_wiki
from kompend.core.paths import INDEX_FILE, LINT_HISTORY_FILE, OVERVIEW_MD, VaultPaths
from kompend.lint.base import LintReport, LintResult
from kompend.lint.details import details_for_storage
from kompend.lint.gap_analysis import analyze_gaps, load_degree_map
from kompend.lint.history import LintLlmMeta, LintRunOptions, entry_from_report, save_lint_entry
from kompend.lint.log import render_report, write_lint_log
from kompend.lint.remediation import RemediationStatus, remediate
from kompend.lint.runner import LintReportPayload, LintRunner, _build_report
from kompend.lint.structural import STRUCTURAL_RULES
from kompend.logging import get_console, get_err_console, get_logger
from kompend.output import make_markdown_writer, node_bundle_path
from kompend.output.renderer import format_output

LLM_STEP_WEIGHT = 100
DETERMINISTIC_STEP_WEIGHT = 1


#: The deterministic rules of the ``check`` step: everything structural except
#: rumdl (which is the separate ``format`` step).
CHECK_STEP_RULES: list[str] = [rule.name for rule in STRUCTURAL_RULES] + ["duplicate-references"]

logger = get_logger(__name__)


class LintStep(StrEnum):
    """The steps :func:`run_full_lint_flow` plans, in their fixed order.

    Two of them record their own history row, so the value is also the
    ``LintRunOptions.context`` a run is filed under: ``kompend lint all``
    writes ``all``, and each single-step command writes its own name. A step
    value is what the progress bar shows (``lint [check]``) and what a history
    row records it ran, so the values are a contract: add, never rename.
    """

    CHECK = "check"
    FORMAT = "format"
    SEMANTIC = "semantic"
    GAPS = "gaps"
    REMEDIATE = "remediate"
    ALL = "all"


@dataclass(slots=True)
class LintPlanStep:
    """One planned step of :func:`run_full_lint_flow`, with its progress weight.

    The weight is what makes the single progress bar honest: a deterministic
    step costs one unit per item, an LLM step a hundred, so the bar moves at the
    pace of the work rather than the number of steps. ``items`` is mutable
    because the remediate step only learns its item count once it has run.
    """

    name: LintStep
    weight: int
    items: int


def run_full_lint_flow(  # noqa: PLR0917, PLR0915 — pipeline orchestration takes many params
    # noqa: PLR0915 — pipeline orchestration; the length is intrinsic
    vp: VaultPaths,
    cfg: Any,
    *,
    fix: bool = True,
    fix_destructive: bool = False,
    json_output: bool = False,
    show_progress: bool = True,
    lint_output: LintOutput = LintOutput.QUIET,
) -> LintReportPayload:
    """Run every lint phase; return the merged report payload.

    Called by `kompend lint all` and `kompend compile --lint-all`. One merged
    history entry per call.
    """
    wiki = load_cached_wiki(vp.base_dir)
    if wiki is None:
        raise FileNotFoundError(f"No compiled wiki found in {vp.output_dir}. Run 'kompend compile' first.")

    node_count = len(wiki.nodes)
    lint_agent, lint_model = _make_lint_agent(cfg)
    steps = _plan(vp, cfg, lint_agent, node_count=node_count)
    grand_total = sum(step.weight * step.items for step in steps)

    progress = _build_progress() if show_progress else None
    task_id = progress.add_task("lint", total=grand_total) if progress is not None else None
    if progress is not None:
        progress.start()
    completed = 0.0
    check_report: LintReport | None = None
    semantic_report: LintReport | None = None
    flow_start = time.monotonic()

    try:
        for step in steps:
            name = step.name
            weight = step.weight
            items = step.items
            _tick(progress, task_id, description=f"lint [{name}]", tok_s=_lint_tok_s(lint_agent))
            if name == LintStep.CHECK:
                check_report, _ = _run_pass(wiki, vp, cfg, rules=None, enable_llm=False, lint_agent=None, fix=fix, fix_destructive=fix_destructive)
            elif name == LintStep.FORMAT:
                _format_output_phase(vp, cfg, fix=fix)
            elif name == LintStep.SEMANTIC:
                # A semantic pass over hundreds of pages is one long step: tick
                # the bar per LLM rule and per page/batch inside it, so a run
                # that takes tens of minutes still shows it is moving.
                step_base = completed
                step_span = float(weight * items)
                rule_state = {"current": 1, "total": 1}

                def _on_semantic_rule(
                    rule_name: str,
                    current: int,
                    total: int,
                    _base: float = step_base,
                    _span: float = step_span,
                    _state: dict[str, int] = rule_state,
                ) -> None:
                    _state["current"] = current
                    _state["total"] = max(total, 1)
                    fraction = (current - 1) / _state["total"]
                    _tick(
                        progress,
                        task_id,
                        completed=_base + _span * fraction,
                        description=f"lint [semantic: {rule_name}] ({current}/{total})",
                        tok_s=_lint_tok_s(lint_agent),
                    )

                def _on_semantic_item(
                    rule_name: str,
                    current: int,
                    total: int,
                    _base: float = step_base,
                    _span: float = step_span,
                    _state: dict[str, int] = rule_state,
                ) -> None:
                    item_fraction = current / total if total else 0.0
                    fraction = (_state["current"] - 1 + item_fraction) / _state["total"]
                    _tick(
                        progress,
                        task_id,
                        completed=_base + _span * min(fraction, 1.0),
                        description=f"lint [semantic: {rule_name}] {current}/{total}",
                        tok_s=_lint_tok_s(lint_agent),
                    )

                semantic_report, _ = _run_pass(
                    wiki,
                    vp,
                    cfg,
                    rules=None,
                    enable_llm=True,
                    lint_agent=lint_agent,
                    fix=False,
                    on_rule=_on_semantic_rule if lint_agent is not None else None,
                    on_item=_on_semantic_item if lint_agent is not None else None,
                )
            elif name == LintStep.GAPS:
                merged_results, _ = _merge_results(check_report, semantic_report)
                analyze_gaps(LintReport(results=merged_results), load_degree_map(vp.base_dir), cfg.kompend.display)
            elif name == LintStep.REMEDIATE:
                merged_results, _ = _merge_results(check_report, semantic_report)
                actions = _remediate_phase(wiki, vp, cfg, merged_results, fix)
                step.items = max(len(actions), 1)
                _tick(progress, task_id, total=sum(step.weight * step.items for step in steps))
            completed += weight * items
            _tick(progress, task_id, completed=completed, description=f"lint [{name}] done", tok_s=_lint_tok_s(lint_agent))
    finally:
        if progress is not None and task_id is not None:
            _tick(progress, task_id, completed=progress.tasks[task_id].total or completed, description="lint complete")
            progress.stop()

    if fix and check_report and any(r.fix_applied for r in check_report.results):
        fixed_ids = {r.page_id for r in check_report.results if r.fix_applied and r.page_id}
        persist_lint_fixes(
            wiki,
            vp,
            page_ids=fixed_ids,
            output=cfg.kompend.compile.output,
            display=cfg.kompend.display,
        )

    merged_results, raw_total = _merge_results(check_report, semantic_report)
    merged_report = _rich_report(merged_results, raw_total)

    llm_meta: LintLlmMeta | None = None
    if lint_agent is not None:
        usage = lint_agent.usage
        llm_meta = LintLlmMeta(model=lint_model or "", usage=usage.to_snapshot() if usage is not None else None)

    entry = entry_from_report(
        merged_report,
        duration_seconds=time.monotonic() - flow_start,
        options=LintRunOptions(context=LintStep.ALL, fix=fix),
        config=cfg.raw,
        node_count=node_count,
        llm=llm_meta,
    )
    save_lint_entry(entry, vp.kompend_dir / LINT_HISTORY_FILE)

    merged_payload = entry.report
    paths = write_lint_log(entry, vp.base_dir)
    if json_output:
        get_console().print_json(data=merged_payload.model_dump(mode="json"))
    else:
        render_report(merged_report, lint_output, paths)
    return merged_payload


def _make_lint_agent(cfg: Any) -> tuple[LintRuleAgent | None, str | None]:
    """Lint agent from the lint model override (None when no model configured)."""
    model = _lint_model(cfg)
    if not model:
        return None, None
    return (
        LintRuleAgent(
            model,
            timeout=float(cfg.kompend.lint.llm_timeout),
            llm=cfg.kompend.compile.llm,
        ),
        model,
    )


def _run_pass(
    wiki: CompiledWiki,
    vp: VaultPaths,
    cfg: Any,
    *,
    rules: list[str] | None,
    enable_llm: bool,
    lint_agent: LintRuleAgent | None,
    fix: bool,
    fix_destructive: bool = False,
    on_rule: Callable[[str, int, int], None] | None = None,
    on_item: Callable[[str, int, int], None] | None = None,
) -> tuple[LintReport, float]:
    """Run one LintRunner pass and return (report, elapsed)."""
    runner = LintRunner(
        rules=rules,
        enable_llm=enable_llm,
        lint_agent=lint_agent,
        fix=fix,
        fix_destructive=fix_destructive,
        sources_dir=str(vp.sources_dir) if vp.sources_dir.exists() else None,
        lint_config=LintConfig(
            fuzzy_threshold=float(cfg.kompend.lint.fuzzy_threshold),
            llm_timeout=float(cfg.kompend.lint.llm_timeout),
        ),
        rumdl_config=resolve_rumdl_config(vp.base_dir, cfg.kompend.compile.output.rumdl_config),
        data_format=cfg.kompend.compile.llm.data_format,
        failure_ratio=cfg.kompend.compile.llm.batch_failure_threshold_ratio,
        failure_min=cfg.kompend.compile.llm.batch_failure_threshold_min,
    )
    start = time.monotonic()
    report = runner.run(wiki, on_rule=on_rule, on_item=on_item)
    return report, time.monotonic() - start


def run_runner_with_progress(
    runner: LintRunner,
    wiki: CompiledWiki,
    *,
    show_progress: bool | None = None,
) -> LintReport:
    """Run a :class:`LintRunner` with a per-rule progress bar (ETA included).

    Shared by ``kompend lint check`` and the post-compile ``--lint`` pass so
    both surfaces get the same progress experience. The bar is skipped when
    *show_progress* is False or stdout is not a TTY (auto mode).
    """
    if not _should_show_progress(show_progress):
        return runner.run(wiki)
    progress = _build_progress()
    task_id = progress.add_task("lint", total=None)  # total set on first on_rule
    with progress:

        def _on_rule(name: str, current: int, total: int) -> None:
            _tick(progress, task_id, total=total, completed=current, description=f"lint [{name}]")

        def _on_item(name: str, current: int, total: int) -> None:
            _tick(progress, task_id, description=f"lint [{name}] {current}/{total}")

        return runner.run(wiki, on_rule=_on_rule, on_item=_on_item)


def _merge_results(
    check_report: LintReport | None,
    semantic_report: LintReport | None,
) -> tuple[list[LintResult], int]:
    """Merge both passes' results into ``(unique, raw_total)``.

    Pass scoping keeps the two passes disjoint, and this merge is the
    defensive second line: a finding that is exactly equal in rule, outcome,
    severity, message, page id and canonicalized details is kept once, first
    occurrence winning. Only exact equality merges - two findings that merely
    look alike are both kept. ``raw_total`` is the pre-merge count, so the
    report can say how much was merged away.
    """
    raw = (check_report.results if check_report else []) + (semantic_report.results if semantic_report else [])
    seen: set[str] = set()
    unique: list[LintResult] = []
    for result in raw:
        key = json.dumps(
            [
                result.rule,
                result.outcome.value,
                result.severity.value,
                result.message,
                result.page_id,
                details_for_storage(result.details),
            ],
            sort_keys=True,
            default=str,
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(result)
    return unique, len(raw)


def _rich_report(results: list[LintResult], raw_findings: int | None = None) -> LintReport:
    """Populate summary fields from a flat result list.

    Delegates to :func:`kompend.lint.runner._build_report` so ``lint all`` and
    ``lint check`` score the same results the same way: recomputing the score as
    a plain pass ratio lets a rule that produced no result at all raise it.

    *results* is the unique finding set and the score is computed over it;
    *raw_findings* is the pre-merge count, recorded so the report can say how
    many exact duplicates the merge dropped (``None`` keeps the default).

    Returns:
        The aggregated report over every merged result.
    """
    report = _build_report(results)
    if raw_findings is not None:
        report.raw_findings = raw_findings
    return report


def _format_output_phase(vp: VaultPaths, cfg: Any, *, fix: bool = True) -> None:
    """Step: run rumdl format pass on the output dir (check-only with --no-fix)."""
    rumdl_cfg = resolve_rumdl_config(vp.base_dir, cfg.kompend.compile.output.rumdl_config)
    extra_files = [p for fname in (INDEX_FILE, OVERVIEW_MD) if (p := vp.base_dir / fname).exists()]
    format_output(
        vp.output_dir,
        flavor=cfg.kompend.compile.output.flavor,
        rumdl_config=rumdl_cfg,
        extra_files=extra_files or None,
        check_only=not fix,
    )


def _remediate_phase(
    wiki: CompiledWiki,
    vp: VaultPaths,
    cfg: Any,
    merged_results: list[LintResult],
    fix: bool,
) -> list[Any]:
    """Step: generate pages for source-covered missing topics; return actions.

    Page generation needs a :class:`~kompend.agents.remediate.RemediationAgent`
    (a free-text page writer). The lint-rule agent cannot stand in for it: its
    output type is ``BaseModel | str``, so a whole Markdown page fails
    validation and, before this was fixed, took the entire ``lint all`` run
    down with ``Exceeded maximum output retries``.
    """
    model = _lint_model(cfg)
    if not model:
        logger.info("Lint remediation skipped - no lint.model or compile.llm.default_model configured")
        return []
    agent = make_remediation_agent(
        model_string=model,
        timeout=float(cfg.kompend.lint.llm_timeout),
        llm=cfg.kompend.compile.llm,
        memory_dir=vp.agent_memory_dir,
    )
    actions = remediate(
        wiki,
        LintReport(results=merged_results),
        base_dir=vp.base_dir,
        output_dir=vp.output_dir,
        agent=agent,
        dry_run=not fix,
        output=cfg.kompend.compile.output,
        display=cfg.kompend.display,
    )
    if fix and any(a.status == RemediationStatus.APPLIED for a in actions):
        write_wiki_cache(wiki, vp.base_dir)
    return actions


def _lint_model(cfg: Any) -> str | None:
    """LLM model for lint steps: compile.lint.model override, else default_model."""
    return cfg.kompend.lint.model or cfg.kompend.compile.llm.default_model


def persist_lint_fixes(
    wiki: CompiledWiki,
    vp: VaultPaths,
    *,
    page_ids: Iterable[str] | None = None,
    output: OutputConfig | None = None,
    display: DisplayConfig | None = None,
) -> int:
    """Re-render lint-fixed pages to their bundle files and refresh the wiki cache.

    *page_ids* limits the pass to pages that carry applied fixes; when omitted,
    every node with frontmatter is written (the direct-caller default). The
    bundle path comes from the writer's own node-to-path mapping; a missing
    page file is a bug and logs a warning naming the node. Returns the number
    of files updated.
    """
    if page_ids is None:
        targets: set[str] = set()
        for node in wiki.nodes:
            fm = node.metadata.get(MetadataField.FRONTMATTER)
            if isinstance(fm, dict) and "title" in fm:
                targets.add(node.id)
    else:
        targets = set(page_ids)

    updated = 0
    if targets:
        by_id = {node.id: node for node in wiki.nodes}
        existing: set[str] = set()
        for node_id in sorted(targets):
            node = by_id.get(node_id)
            if node is None:
                logger.warning("Lint fix persistence: node %s not found in wiki", node_id)
                continue
            md_file = vp.output_dir / node_bundle_path(node)
            if not md_file.exists():
                logger.warning("Lint fix persistence: page file missing for node %s (%s)", node.id, md_file)
                continue
            existing.add(node_id)
        if existing:
            writer = make_markdown_writer(
                vp,
                output=output or OutputConfig(),
                display=display or DisplayConfig(),
            )
            updated = len(writer.write_pages(wiki, vp.output_dir, existing))
    write_wiki_cache(wiki, vp.base_dir)
    return updated


def _lint_tok_s(lint_agent: Any) -> float | None:
    """Live tok/s from the lint agent's tracker, or ``None`` (renders ``n/a``)."""
    tracker = getattr(lint_agent, "usage_tracker", None)
    if tracker is None:
        return None
    try:
        rate = tracker.recent_rate()
    except Exception:
        return None
    return rate if isinstance(rate, (int, float)) and rate > 0 else None


def _build_progress() -> Progress:
    """Transition-driven progress bar: renders happen on explicit refreshes only.

    ``auto_refresh=False`` stops rich's timer thread, so a long step cannot
    emit a frame per tick into a captured log; every render is tied to a
    step/rule transition (``_tick``) (knox-6ut8).
    """
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=None),
        PercentageColumn(),
        EtaColumn(),
        TimeElapsedColumn(),
        TokenRateColumn(),
        console=get_err_console(),
        transient=False,
        refresh_per_second=2,
        auto_refresh=False,
    )


def _tick(progress: Progress | None, task_id: TaskID | None, **fields: Any) -> None:
    """One progress render tied to a step/rule transition - never a timer.

    Update and refresh stay paired in one call, so rapid callbacks cannot
    emit frame spam and no render happens without a transition (knox-6ut8).
    """
    if progress is None or task_id is None:
        return
    progress.update(task_id, **fields)
    progress.refresh()


def _plan(vp: VaultPaths, cfg: Any, lint_agent: Any, *, node_count: int = 0) -> list[LintPlanStep]:
    del cfg
    pages = max(node_count, 1)
    fmt_files = sum(1 for _ in vp.output_dir.rglob("*.md"))
    steps: list[LintPlanStep] = [
        LintPlanStep(name=LintStep.CHECK, weight=DETERMINISTIC_STEP_WEIGHT, items=pages),
        LintPlanStep(name=LintStep.FORMAT, weight=DETERMINISTIC_STEP_WEIGHT, items=max(fmt_files, 1)),
        LintPlanStep(name=LintStep.GAPS, weight=DETERMINISTIC_STEP_WEIGHT, items=1),
    ]
    if lint_agent is not None:
        steps.insert(2, LintPlanStep(name=LintStep.SEMANTIC, weight=LLM_STEP_WEIGHT, items=pages))
        steps.append(LintPlanStep(name=LintStep.REMEDIATE, weight=LLM_STEP_WEIGHT, items=0))
    else:
        get_err_console().print(
            "Note: no LLM configured (compile.lint.model / compile.llm.default_model) - skipping semantic and remediate steps.\n",
        )
    return steps

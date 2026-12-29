"""Lint runner — orchestrates rule execution and reporting."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, JsonValue

from kompend.core.config._configs import LintConfig, LlmDataFormat
from kompend.core.models import CompiledWiki
from kompend.lint.base import BaseLintRule, LintReport, LintResult, LintRuleOutcome, Severity
from kompend.lint.details import details_for_storage
from kompend.lint.llm_rules import LLM_RULE_BY_NAME, LlmRuleOptions
from kompend.lint.structural import RULE_BY_NAME, STRUCTURAL_RULES, DuplicateReferencesRule, RumdlRule
from kompend.logging import get_logger

logger = get_logger(__name__)


class LintResultPayload(BaseModel):
    """Wire shape of one serialized :class:`LintResult` — the ``lint_runs`` payload.

    ``details`` stays open: each rule records its own structured payload
    (broken targets, counts, nested findings), so no finite shape covers it.
    """

    rule: str
    outcome: str
    severity: str
    message: str
    page_id: str
    fix_applied: bool
    details: dict[str, JsonValue] = Field(default_factory=dict)


class LintReportPayload(BaseModel):
    """Wire shape of :func:`report_to_payload` - the report half of a history entry.

    ``raw_findings`` defaults to 0: a history row written before the field
    existed parses as "raw count unrecorded", never as a fabricated number.
    """

    health_score: float
    total_checks: int
    failures: int
    fixed: int = 0
    passes: int
    skips: int
    raw_findings: int = 0
    results: list[LintResultPayload]


class LintRunner:
    """Run enabled lint rules against a :class:`CompiledWiki`.

    Parameters
    ----------
    rules:
        Explicit list of rule names to run. ``None`` means all structural.
    enable_llm:
        Run the LLM-powered rules (requires an LLM client). With no explicit
        ``rules`` this runs ONLY the LLM rules - a semantic pass whose job is
        not to repeat the deterministic one; with explicit ``rules`` the LLM
        rules are appended to them.
    llm_client:
        An :class:`LLMClient` instance for LLM-powered rules.
    fix:
        Attempt auto-fix for supported rules.
    sources_dir:
        Path to sources directory (for file-based checks).
    """

    def __init__(
        self,
        *,
        rules: list[str] | None = None,
        enable_llm: bool = False,
        # An injected kompend.agents.lint.LintRuleAgent. Annotated ``Any``
        # because the agents import is runtime-only (TYPE_CHECKING blocks are
        # banned) and this module must stay import-light.
        lint_agent: Any = None,
        lint_page_budget: int | None = None,
        fix: bool = False,
        fix_destructive: bool = False,
        sources_dir: str | None = None,
        lint_config: LintConfig | None = None,
        rumdl_config: Path | None = None,
        data_format: LlmDataFormat = LlmDataFormat.JSON,
        failure_ratio: float | None = None,
        failure_min: int | None = None,
    ) -> None:
        self.requested_rules = rules
        self.enable_llm = enable_llm
        self._lint_agent = lint_agent
        self.lint_page_budget = lint_page_budget or 100000
        #: Batch failure thresholds handed to every LLM rule. ``None`` keeps
        #: the rule's own default; the CLI passes ``compile.llm
        #: .batch_failure_threshold_*`` so lint and compilation agree on when
        #: a broken model stops a batch.
        self.failure_ratio = failure_ratio
        self.failure_min = failure_min
        self.fix = fix
        #: Destructive fixes (file deletion) require explicit opt-in — the
        #: post-compile lint and default ``kompend lint check`` pass ``fix=True``
        #: but NOT this flag, so rules marked ``destructive`` only report.
        #: See the orphan-attachments rule: ``fix=True`` once auto-ran its
        #: deletion and removed 248 valid files.
        self.fix_destructive = fix_destructive
        self.sources_dir = sources_dir
        self._lint_config = lint_config
        self.rumdl_config = rumdl_config
        #: Format for the structured payloads the LLM rules inject into
        #: their prompts (``compile.llm.data_format``).
        self.data_format = data_format

    def run(
        self,
        wiki: CompiledWiki,
        *,
        on_rule: Callable[[str, int, int], None] | None = None,
        on_item: Callable[[str, int, int], None] | None = None,
    ) -> LintReport:
        """Execute all enabled rules and return an aggregated report.

        Parameters
        ----------
        on_rule:
            Optional callback ``(rule_name, current, total)`` called before each
            rule starts. Used by the CLI to drive a progress bar.
        on_item:
            Optional callback ``(rule_name, current, total)`` handed to a rule
            through :meth:`BaseLintRule.set_progress`; a rule with many units
            (pages, batches) calls it as it walks them, so one long rule still
            ticks the bar.
        """
        active_rules = self._resolve_rules()
        all_results: list[LintResult] = []
        total = len(active_rules)

        for idx, rule in enumerate(active_rules):
            if on_rule is not None:
                on_rule(rule.name, idx + 1, total)
            rule.set_progress(on_item)
            try:
                results = rule.check(wiki, sources_dir=self.sources_dir)
            except Exception as exc:
                logger.warning("Lint rule '%s' raised: %s", rule.name, exc, exc_info=True)
                results = [
                    LintResult(
                        rule=rule.name,
                        outcome=LintRuleOutcome.SKIP,
                        message=f"Rule error: {exc}",
                    )
                ]

            if self.fix:
                fixable = [r for r in results if r.outcome == LintRuleOutcome.FAIL]
                if fixable:
                    # Destructive rules (file deletion) only run when the
                    # caller explicitly opts in via ``fix_destructive``.
                    if rule.destructive and not self.fix_destructive:
                        logger.info(
                            "Rule '%s' is destructive — skipping auto-fix (pass fix_destructive to enable)",
                            rule.name,
                        )
                    else:
                        try:
                            fixed = rule.fix(
                                wiki,
                                fixable,
                                sources_dir=self.sources_dir,
                            )
                        except Exception as exc:
                            logger.warning("Fix for '%s' raised: %s", rule.name, exc, exc_info=True)
                        else:
                            results = _merge_fixed_results(results, fixable, fixed, rule_name=rule.name)

            all_results.extend(results)

        return _build_report(all_results)

    def _resolve_rules(self) -> list[BaseLintRule]:
        """Build the list of rule instances to run."""
        rules: list[BaseLintRule] = []

        llm_options = LlmRuleOptions(
            agent=self._lint_agent,
            lint_page_budget=self.lint_page_budget,
            data_format=self.data_format,
        )
        if self.failure_ratio is not None:
            llm_options["failure_ratio"] = self.failure_ratio
        if self.failure_min is not None:
            llm_options["failure_min"] = self.failure_min

        def _resolve_entry(name: str) -> BaseLintRule | None:
            """Resolve a rule name to an instance, handling class-vs-singleton."""
            if name == "duplicate-references":
                return self._references_rule()
            if name == "rumdl":
                return RumdlRule(rumdl_config=self.rumdl_config)
            entry = RULE_BY_NAME.get(name)
            if entry is None:
                return None
            if isinstance(entry, type):
                return entry()
            return entry

        if self.requested_rules:
            for name in self.requested_rules:
                if name in LLM_RULE_BY_NAME:
                    rules.append(LLM_RULE_BY_NAME[name](**llm_options))
                else:
                    rule = _resolve_entry(name)
                    if rule is not None:
                        rules.append(rule)
                    else:
                        logger.warning("Unknown lint rule: %s", name)
            if self.enable_llm:
                existing_names = {r.name for r in rules}
                for name, cls in LLM_RULE_BY_NAME.items():
                    if name not in existing_names:
                        rules.append(cls(**llm_options))
        elif self.enable_llm:
            # A semantic pass with no explicit rules runs ONLY the LLM rules.
            # The structural rules already ran in the deterministic pass: the
            # old shape extended STRUCTURAL_RULES first and appended the LLM
            # rules, so every structural rule ran twice and every finding was
            # reported twice (knox-a8lo).
            for cls in LLM_RULE_BY_NAME.values():
                rules.append(cls(**llm_options))
        else:
            rules.extend(STRUCTURAL_RULES)
            # Non-singletons - instantiate with config values
            rules.append(self._references_rule())
            rules.append(RumdlRule(rumdl_config=self.rumdl_config))

        return rules

    def _references_rule(self) -> BaseLintRule:
        """The duplicate-reference rule, configured or on its own default."""
        if self._lint_config is None:
            return DuplicateReferencesRule()
        return DuplicateReferencesRule(fuzzy_threshold=self._lint_config.fuzzy_threshold)


def _merge_fixed_results(
    results: list[LintResult],
    fixable: list[LintResult],
    fixed: list[LintResult],
    *,
    rule_name: str,
) -> list[LintResult]:
    """Splice a rule's fixed findings back into its full result list.

    A rule's ``fix`` receives only the failing findings and returns one updated
    finding per input, in the same order. The findings that passed (or were
    skipped) are not part of that call, so the runner has to put them back:
    dropping them empties the pass count, shrinks the check total and computes
    the health score over the wrong denominator.

    A rule that returns fewer findings than it was given lost one. That is a
    bug in the rule, so it is logged as an error and the lost finding stays in
    the report — a silent drop would read as "there was nothing to fix".
    """
    if len(fixed) != len(fixable):
        logger.error(
            "Lint rule '%s' returned %d finding(s) for %d fixable finding(s) — the report keeps every finding",
            rule_name,
            len(fixed),
            len(fixable),
        )
        merged = list(fixed[: len(fixable)])
        merged.extend(fixable[len(merged) :])
    else:
        merged = list(fixed)
    replacement = {id(original): updated for original, updated in zip(fixable, merged, strict=False)}
    return [replacement.get(id(result), result) for result in results]


def _build_report(results: list[LintResult]) -> LintReport:
    """Compute aggregate stats from a flat list of results.

    A FAIL result with ``fix_applied`` is resolved: it counts in ``fixed``,
    not in ``failures``, and costs no health penalty. Open failures are
    severity-weighted:
      - ERROR failures cost 3 penalty points
      - WARNING failures cost 2 penalty points
      - INFO failures cost 1 penalty point
      - PASS, SKIP and fixed results cost nothing

    ``health_score = 100 * max(0, 1 - penalty / max_possible)``
    where ``max_possible = total_checks * 3`` (worst case: all errors).
    """
    fixed = sum(1 for r in results if r.outcome == LintRuleOutcome.FAIL and r.fix_applied)
    failures = sum(1 for r in results if r.outcome == LintRuleOutcome.FAIL and not r.fix_applied)
    passes = sum(1 for r in results if r.outcome == LintRuleOutcome.PASS)
    skips = sum(1 for r in results if r.outcome == LintRuleOutcome.SKIP)
    total = failures + fixed + passes + skips

    # Empty result set → zero score (nothing to measure)
    if total == 0:
        return LintReport(
            results=results,
            total_checks=0,
            failures=0,
            fixed=0,
            passes=0,
            skips=0,
            health_score=0.0,
        )

    # Weighted penalty over open failures only: ERROR=3, WARNING=2, INFO=1.
    penalty = 0
    for r in results:
        if r.outcome != LintRuleOutcome.FAIL or r.fix_applied:
            continue
        if r.severity == Severity.ERROR:
            penalty += 3
        elif r.severity == Severity.WARNING:
            penalty += 2
        else:
            penalty += 1

    max_possible = total * 3
    health_score = 100.0 * max(0.0, 1.0 - penalty / max_possible)

    return LintReport(
        results=results,
        total_checks=total,
        failures=failures,
        fixed=fixed,
        passes=passes,
        skips=skips,
        health_score=round(health_score, 1),
        raw_findings=len(results),
    )


def report_to_json(report: LintReport) -> str:
    """Serialize a lint report to a JSON string."""
    return json.dumps(report_to_payload(report).model_dump(mode="json"), indent=2, default=str)


def report_to_payload(report: LintReport) -> LintReportPayload:
    """Serialize a lint report to the validated ``lint_history`` payload."""
    return LintReportPayload(
        health_score=report.health_score,
        total_checks=report.total_checks,
        failures=report.failures,
        fixed=report.fixed,
        passes=report.passes,
        skips=report.skips,
        raw_findings=report.raw_findings,
        results=[
            LintResultPayload(
                rule=r.rule,
                outcome=r.outcome.value,
                severity=r.severity.value,
                message=r.message,
                page_id=r.page_id,
                fix_applied=r.fix_applied,
                details=details_for_storage(r.details),
            )
            for r in report.results
        ],
    )


def report_to_compact(report: LintReport, *, max_rules: int = 6, max_examples: int = 1) -> str:
    """Bounded report: the verdict plus one line per failing rule.

    A vault with a few hundred findings produces one line per *rule* here, so
    the health score stays on screen. The full list lives in the per-run
    report under ``.kompend/lint-log/``.
    """
    lines = [report_to_summary(report)]
    grouped = _group_failures(report)
    for rule, severity, results in grouped[:max_rules]:
        pages = {r.page_id for r in results if r.page_id}
        where = f" in {len(pages)} page(s)" if pages else ""
        examples = "; ".join(r.message for r in results[:max_examples])
        lines.append(f"  {severity.value.upper():7} {rule}: {len(results)} finding(s){where} - e.g. {examples}")
    hidden = len(grouped) - max_rules
    if hidden > 0:
        lines.append(f"  ... {hidden} more rule(s) failing")
    return "\n".join(lines)


def report_to_summary(report: LintReport) -> str:
    """Compact one-line summary for pipeline/CLI status output."""
    return f"Lint: {report.health_score:.0f}% health ({report.passes} pass / {report.failures} fail / {report.fixed} fixed / {report.skips} skip)"


def _group_failures(report: LintReport) -> list[tuple[str, Severity, list[LintResult]]]:
    """Open failures grouped by rule, first-seen order preserved.

    Fixed findings are resolved, so they are not grouped - the compact report
    shows what is left to do, not what the run already repaired.
    """
    grouped: dict[str, list[LintResult]] = {}
    for result in report.results:
        if result.outcome == LintRuleOutcome.FAIL and not result.fix_applied:
            grouped.setdefault(result.rule, []).append(result)
    return [(rule, results[0].severity, results) for rule, results in grouped.items()]


def report_to_text(report: LintReport) -> str:
    """Format a lint report as a human-readable table."""
    lines: list[str] = []
    lines.append(f"Lint Report - Health Score: {report.health_score:.0f}%")
    lines.append(f"  Checks: {report.total_checks}  |  Pass: {report.passes}  |  Fixed: {report.fixed}  |  Fail: {report.failures}  |  Skip: {report.skips}")
    lines.append("")

    failures = [r for r in report.results if r.outcome == LintRuleOutcome.FAIL]
    if failures:
        lines.append("Failures:")
        for r in failures:
            fix_tag = " [FIXED]" if r.fix_applied else ""
            page = f" (page: {r.page_id})" if r.page_id else ""
            lines.append(f"  [{r.severity.value.upper()}] {r.rule}: {r.message}{page}{fix_tag}")
        lines.append("")

    passes = [r for r in report.results if r.outcome == LintRuleOutcome.PASS]
    if passes:
        lines.append("Passed:")
        for r in passes:
            lines.append(f"  ✓ {r.rule}: {r.message}")

    return "\n".join(lines)

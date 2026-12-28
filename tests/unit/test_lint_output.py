"""Tests for the lint output levels and the per-run lint artefacts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kompend.cli.settings import resolve_lint_output
from kompend.core.config._configs import LintConfig, LintOutput
from kompend.lint.base import LintResult, LintRuleOutcome, Severity
from kompend.lint.flow import _merge_results, _rich_report
from kompend.lint.history import LintEntry, LintRunOptions, entry_from_report
from kompend.lint.log import (
    LINT_LOG_DIR,
    latest_lint_log,
    lint_log_dir,
    read_lint_log,
    render_report,
    write_lint_log,
)
from kompend.lint.runner import LintReport, LintReportPayload, report_to_compact, report_to_summary


class TestCompactReport:
    def test_keeps_the_verdict_first(self) -> None:
        report = _report(_fail("rumdl", "MD024: duplicate heading", "log.md"), LintResult(rule="x", outcome=LintRuleOutcome.PASS))

        lines = report_to_compact(report).splitlines()

        assert lines[0] == report_to_summary(report)
        assert "50% health" in lines[0]

    def test_one_line_per_failing_rule(self) -> None:
        report = _report(
            _fail("rumdl", "MD024: duplicate heading", "log.md"),
            _fail("rumdl", "MD013: line too long", "a.md"),
            _fail("coverage-gap", "ABLE model missing", "able.md"),
        )

        text = report_to_compact(report)

        assert text.count("rumdl:") == 1
        assert "rumdl: 2 finding(s) in 2 page(s)" in text
        assert "coverage-gap: 1 finding(s)" in text
        assert "e.g. MD024: duplicate heading" in text

    def test_caps_the_rule_list(self) -> None:
        report = _report(*(_fail(f"rule-{i}", f"message {i}") for i in range(9)))

        text = report_to_compact(report, max_rules=3)

        assert "... 6 more rule(s) failing" in text
        assert "rule-3" not in text

    def test_passes_are_only_counted(self) -> None:
        report = _report(LintResult(rule="broken-wikilinks", outcome=LintRuleOutcome.PASS, message="ok"))

        text = report_to_compact(report)

        assert "broken-wikilinks" not in text
        assert "1 pass" in text


class TestLintLogArtefact:
    def test_writes_markdown_and_json(self, tmp_path: Path) -> None:
        entry = self._entry(_report(_fail("rumdl", "MD024", "log.md")))

        paths = write_lint_log(entry, tmp_path)

        assert paths.markdown.parent == tmp_path / ".kompend" / LINT_LOG_DIR
        assert paths.markdown.exists()
        assert paths.payload.exists()
        body = paths.markdown.read_text(encoding="utf-8")
        assert "# Lint report" in body
        assert "- Run:" in body
        assert "MD024" in body

    def test_json_mirrors_the_history_entry(self, tmp_path: Path) -> None:
        entry = self._entry(_report(_fail("rumdl", "MD024", "log.md")))

        paths = write_lint_log(entry, tmp_path)

        payload = read_lint_log(paths.payload)
        assert isinstance(payload, dict)
        assert payload["timestamp"] == entry.timestamp
        report = payload["report"]
        assert isinstance(report, dict)
        assert report["health_score"] == 0.0

    def test_header_counts_the_pages_the_report_covers(self, tmp_path: Path) -> None:
        """The header counts linted pages, not the wiki graph's node count.

        ``entry_from_report`` stores the graph's ``node_count`` (12 below) in
        ``wiki_meta``; a degraded compile can cache an empty graph while the
        on-disk pages still lint — the header must say what the report covers,
        not quote the graph (run 5861db13 printed "over 0 page(s)" under 1189
        checks). A wiki-level finding carries no page id and counts as none.
        """
        entry = self._entry(
            _report(
                _fail("rumdl", "MD024", "a.md"),
                _fail("rumdl", "MD013", "a.md"),
                _fail("coverage-gap", "ABLE model missing", "b.md"),
                LintResult(rule="broken-wikilinks", outcome=LintRuleOutcome.PASS),
            )
        )

        paths = write_lint_log(entry, tmp_path)

        body = paths.markdown.read_text(encoding="utf-8")
        assert "- Duration: 1.5s over 2 page(s)" in body
        assert "12 page(s)" not in body

    def test_header_shows_unique_and_raw_counts_for_double_reported_orphans(self, tmp_path: Path) -> None:
        """knox-a8lo fixture: both passes reported the same orphan finding.

        The header says what the report holds (1 unique) and what the run saw
        (2 raw), so the merged duplicates stay visible instead of silently
        inflating the counts - and the raw count survives into the payload.
        """
        msg = "attachments/foo/foo.pdf belongs to no live source"
        unique, raw = _merge_results(
            LintReport(results=[_fail("orphan-attachments", msg, "p863/index.md")]),
            LintReport(results=[_fail("orphan-attachments", msg, "p863/index.md")]),
        )
        entry = self._entry(_rich_report(unique, raw))

        paths = write_lint_log(entry, tmp_path)

        body = paths.markdown.read_text(encoding="utf-8")
        assert "- Findings: 1 unique of 2 raw (1 duplicate(s) merged)" in body
        payload = read_lint_log(paths.payload)
        assert isinstance(payload, dict)
        wire = LintReportPayload.model_validate(payload["report"])
        assert wire.raw_findings == 2
        assert len(wire.results) == 1

    def test_header_omits_the_findings_line_when_nothing_merged(self, tmp_path: Path) -> None:
        """A clean run (raw == unique) adds no duplicate line to the header."""
        entry = self._entry(_report(_fail("rumdl", "MD024", "log.md")))

        paths = write_lint_log(entry, tmp_path)

        assert "- Findings:" not in paths.markdown.read_text(encoding="utf-8")

    def test_latest_returns_the_newest_report(self, tmp_path: Path) -> None:
        first = self._entry(_report(_fail("a", "one")))
        first.timestamp = "2026-10-24T01:00:00+02:00"
        second = self._entry(_report(_fail("b", "two")))
        second.timestamp = "2026-10-24T02:00:00+02:00"

        write_lint_log(first, tmp_path)
        write_lint_log(second, tmp_path)

        latest = latest_lint_log(tmp_path)
        assert latest is not None
        assert latest.name == "2026-10-24T02-00-00.md"

    def test_no_report_yet(self, tmp_path: Path) -> None:
        assert latest_lint_log(tmp_path) is None
        assert lint_log_dir(tmp_path) == tmp_path / ".kompend" / LINT_LOG_DIR

    def test_payload_json_is_one_line(self, tmp_path: Path) -> None:
        """knox-6ut8: the report lives in lint_runs; the log's JSON copy is
        compact - an indented copy doubles the file size for no consumer.
        """
        entry = self._entry(_report(_fail("rumdl", "MD024", "log.md")))

        paths = write_lint_log(entry, tmp_path)

        text = paths.payload.read_text(encoding="utf-8")
        assert len(text.splitlines()) == 1
        assert json.loads(text) == entry.model_dump(mode="json", by_alias=True)

    def _entry(self, report: LintReport) -> LintEntry:
        return entry_from_report(
            report,
            duration_seconds=1.5,
            options=LintRunOptions(context="pipeline", fix=False),
            config={},
            node_count=12,
        )


class TestRenderReport:
    @pytest.mark.parametrize("level", [LintOutput.QUIET, LintOutput.SUMMARY, LintOutput.FULL])
    def test_every_level_points_at_the_report(self, tmp_path: Path, capsys: pytest.CaptureFixture[str], level: LintOutput) -> None:
        entry = entry_from_report(
            _report(_fail("rumdl", "MD024", "log.md")),
            duration_seconds=1.0,
            options=LintRunOptions(context="pipeline", fix=False),
            config={},
            node_count=3,
        )
        paths = write_lint_log(entry, tmp_path)
        report = _report(_fail("rumdl", "MD024", "log.md"))

        render_report(report, level, paths)

        out = capsys.readouterr().out.replace("\n", "")
        assert "Full report:" in out
        assert paths.markdown.name in out
        if level is LintOutput.QUIET:
            assert "MD024" not in out
        else:
            assert "MD024" in out


class TestResolveLintOutput:
    def test_config_wins_without_flags(self) -> None:
        assert resolve_lint_output(LintOutput.SUMMARY, verbose=False, quiet=False) is LintOutput.SUMMARY

    def test_verbose_overrides(self) -> None:
        assert resolve_lint_output(LintOutput.QUIET, verbose=True, quiet=False) is LintOutput.FULL

    def test_quiet_overrides(self) -> None:
        assert resolve_lint_output(LintOutput.FULL, verbose=False, quiet=True) is LintOutput.QUIET

    def test_both_flags_is_an_error(self) -> None:
        with pytest.raises(SystemExit) as excinfo:
            resolve_lint_output(LintOutput.SUMMARY, verbose=True, quiet=True)
        assert excinfo.value.code == 2


class TestLintOutputConfig:
    def test_quiet_is_the_default(self) -> None:
        assert LintConfig().output is LintOutput.QUIET

    def test_levels_are_strenums(self) -> None:
        assert [level.value for level in LintOutput] == ["quiet", "summary", "full"]


def _report(*results: LintResult) -> LintReport:
    failures = sum(1 for r in results if r.outcome == LintRuleOutcome.FAIL)
    passes = sum(1 for r in results if r.outcome == LintRuleOutcome.PASS)
    skips = sum(1 for r in results if r.outcome == LintRuleOutcome.SKIP)
    total = len(results)
    return LintReport(
        results=list(results),
        total_checks=total,
        failures=failures,
        passes=passes,
        skips=skips,
        health_score=round(100.0 * passes / total, 1) if total else 0.0,
    )


def _fail(rule: str, message: str, page: str = "") -> LintResult:
    return LintResult(rule=rule, outcome=LintRuleOutcome.FAIL, severity=Severity.WARNING, message=message, page_id=page)

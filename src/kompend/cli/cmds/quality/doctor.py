"""``kompend doctor`` output - the text and JSON rendering of the checks.

The checks themselves live in :mod:`kompend.diagnostics`; this module only
decides how their results reach the user and what exit code they imply.

The text output streams: :class:`DoctorRenderer` receives a section title
before each group of checks and each :class:`CheckResult` as it lands, so the
first lines appear immediately and a slow model probe never makes the screen
look dead. The JSON output cannot stream - it is one document - so it is
buffered and written at the end.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from time import monotonic

from rich.console import Console
from rich.text import Text

from kompend.core.reporting.last_run import LastRunReport, render_last_run
from kompend.core.reporting.progress import format_duration
from kompend.diagnostics.base import CheckResult
from kompend.logging import get_console

#: The name column of the result line. Long enough for the longest shipped
#: check (``structured-output-prompted-llm``) without wrapping mid-word.
_NAME_WIDTH = 32

#: Below this the duration column stays blank: a check that costs nothing is
#: noise, and the column still lines up because it is always eight characters.
_MIN_DURATION_S = 0.1


class DoctorRenderer:
    """Renders a doctor run as it happens."""

    def __init__(self, console: Console | None = None, *, verbose: bool = False) -> None:
        self._console = console or get_console()
        self._verbose = verbose
        self._started = monotonic()

    def header(
        self,
        *,
        last_run: LastRunReport | None = None,
        vault: Path | None = None,
    ) -> None:
        """Print the title and the last-run block, before any check runs."""
        title = Text("kompend doctor", style="bold")
        if vault is not None:
            title.append("  ")
            title.append(str(vault), style="dim")
        self._console.print(title)
        if last_run is not None:
            self.section("Last run")
            for line in render_last_run(last_run, compact=not self._verbose):
                self._console.print(line, markup=False)

    def section(self, title: str) -> None:
        """Start a group of checks."""
        self._console.print()
        self._console.print(Text(title, style="bold"))

    def result(self, result: CheckResult) -> None:
        """Print one completed check."""
        self._console.print(render_result(result))

    def finish(self, results: list[CheckResult]) -> int:
        """Print the summary and return the exit code (0 = no failures)."""
        failed = [result for result in results if not result.passed]
        warnings = [result for result in results if result.passed and result.warning]
        passed = len(results) - len(failed) - len(warnings)

        summary = Text("  ")
        summary.append(f"{len(results)} checks", style="bold")
        summary.append(f" · {passed} passed")
        if warnings:
            summary.append(f" · {len(warnings)} warning(s)", style="yellow")
        if failed:
            summary.append(f" · {len(failed)} failed", style="bold red")
        summary.append(f" · {format_duration(monotonic() - self._started)}", style="dim")
        self._console.print()
        self._console.print(summary)
        if failed:
            names = ", ".join(result.name for result in failed)
            self._console.print(Text(f"  failed: {names}", style="red"))
        return 1 if failed else 0


def render_result(result: CheckResult) -> Text:
    """One check as a line: status, duration, name, message."""
    status, style = _status(result)
    text = Text("  ")
    text.append(f"{status:<5}", style=style)
    if result.duration_s is not None and result.duration_s >= _MIN_DURATION_S:
        text.append(f"{result.duration_s:>6.1f}s  ", style="dim")
    else:
        text.append(" " * 8)
    text.append(f"{result.name:<{_NAME_WIDTH}}", style="bold")
    if result.message:
        text.append(f"  {result.message}")
    return text


def _status(result: CheckResult) -> tuple[str, str]:
    """The status word and its style."""
    if not result.passed:
        return "fail", "bold red"
    if result.warning:
        return "warn", "yellow"
    return "ok", "green"


def print_doctor_results(
    results: list[CheckResult],
    json_output: bool = False,
    *,
    last_run: LastRunReport | None = None,
    verbose: bool = False,
) -> int:
    """Print a finished run. Returns exit code (0 = no failures)."""
    failed_count = sum(1 for result in results if not result.passed)
    warn_count = sum(1 for result in results if result.passed and result.warning)

    if json_output:
        ok_count = len(results) - failed_count - warn_count
        data = {
            "passed": ok_count,
            "warning": warn_count,
            "failed": failed_count,
            "total": len(results),
            "checks": [result.to_dict() for result in results],
            "last_run": last_run.to_dict() if last_run is not None else None,
        }
        json.dump(data, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 1 if failed_count else 0

    renderer = DoctorRenderer(verbose=verbose)
    renderer.header(last_run=last_run)
    for result in results:
        renderer.result(result)
    return renderer.finish(results)

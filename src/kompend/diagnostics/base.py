"""The result type every doctor check returns.

A check answers one question about the host or the configuration and never
raises: an unreachable provider, a missing wheel or a stale catalogue entry is
a fact the doctor prints, not an exception that aborts the run.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Outcome of a single doctor check.

    Attributes:
        name: Stable kebab-case identifier — the JSON output and the MCP tool
            expose it, so it is part of the contract.
        passed: Whether the check found the state acceptable.
        message: Human-readable detail, shown verbatim.
        warning: A passing check whose state is worth reading anyway (a
            degraded fallback, a skipped capability).
    """

    name: str
    passed: bool = True
    message: str = ""
    warning: bool = False
    #: Wall-clock time the check took, measured by the runner. Not part of the
    #: JSON contract: it is presentation, and a re-run never matches it.
    duration_s: float | None = None

    def to_dict(self) -> dict[str, str | bool]:
        """Return the JSON shape ``kompend doctor --json`` and the MCP tool emit."""
        return {"name": self.name, "passed": self.passed, "message": self.message, "warning": self.warning}


def count_results(results: Iterable[CheckResult]) -> tuple[int, int, int]:
    """Return ``(passed, warnings, failed)`` - the one count every renderer reports.

    A warning is a passing check worth reading; it never changes the exit code.
    The CLI summary, the MCP text summary and the JSON consumer all read this,
    so the three cannot disagree about how many checks passed.
    """
    passed = warnings = failed = 0
    for result in results:
        if not result.passed:
            failed += 1
        elif result.warning:
            warnings += 1
        else:
            passed += 1
    return passed, warnings, failed


def plain_lines(results: Iterable[CheckResult]) -> list[str]:
    """Render results as ``ok 1.2s name: message`` lines for consumers without a console.

    The MCP tool returns text, not a rich console: this is the same verdict,
    duration and message the CLI prints, minus colour. Durations below one
    tenth of a second are omitted so a fast check stays one short line.
    """
    lines: list[str] = []
    for result in results:
        state = "ok" if result.passed else "fail"
        duration = f" {result.duration_s:5.1f}s" if result.duration_s and result.duration_s >= 0.1 else ""
        lines.append(f"{state}{duration} {result.name}: {result.message}")
    return lines

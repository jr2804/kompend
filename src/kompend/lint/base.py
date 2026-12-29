"""Base types for kompend lint rules."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import ClassVar

from kompend.core.models import CompiledWiki
from kompend.lint.details import LintDetails


class LintRuleOutcome(StrEnum):
    """Result of applying a single lint rule to a page."""

    PASS = "pass"  # noqa: S105
    FAIL = "fail"  # noqa: S105
    SKIP = "skip"  # noqa: S105


class RemediationStatus(StrEnum):
    APPLIED = "applied"
    SKIPPED = "skipped"
    RECOMMENDED = "recommended"


class Severity(StrEnum):
    """Lint finding severity."""

    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


@dataclass
class LintResult:
    """A single finding from a lint rule.

    Attributes:
    ----------
    rule:
        Machine-readable rule name (e.g. ``"broken-wikilinks"``).
    outcome:
        Whether the check passed, failed, or was skipped.
    severity:
        How serious a failure is.
    message:
        Human-readable description of the finding.
    page_id:
        Wiki node ``id`` that the finding applies to (empty for wiki-level).
    fix_applied:
        Whether ``--fix`` resolved this finding automatically.
    details:
        Extra structured data, shaped by :class:`LintDetails` (e.g. the
        broken link targets).
    """

    rule: str
    outcome: LintRuleOutcome
    severity: Severity = Severity.WARNING
    message: str = ""
    page_id: str = ""
    fix_applied: bool = False
    details: LintDetails = field(default_factory=LintDetails)


@dataclass
class LintReport:
    """Typed wrapper around a lint report's ``results`` list.

    Single source of truth for the lint-report shape: a consumer that imports a
    narrower copy crashes in ``runner.report_to_payload``. Summary fields default to
    0/0.0; callers that can compute them (runner, flow) fill them in.

    ``raw_findings`` is the pre-merge total: the summary counts and
    ``health_score`` always describe ``results`` (the unique findings), while
    ``raw_findings`` keeps the count the run actually saw. 0 means unrecorded
    (a report built directly, or a history row older than the field).

    ``results`` holds :class:`LintResult` - the same finding type the rules
    return. History entries are parsed back into ``LintResult`` by
    :func:`kompend.lint.history.report_from_dict`; there is no second, narrower
    result type, so a reader never has to guess which of the two it holds.

    ``failures`` counts the open failures; a FAIL result with ``fix_applied``
    is resolved - counted in ``fixed`` and costing no health penalty.
    ``total_checks == failures + fixed + passes + skips``.
    """

    results: list[LintResult]
    total_checks: int = 0
    failures: int = 0
    fixed: int = 0
    passes: int = 0
    skips: int = 0
    health_score: float = 0.0
    raw_findings: int = 0


@dataclass
class RemediationAction:
    """A single remediation action applied, skipped, or recommended."""

    category: str
    description: str
    status: RemediationStatus
    details: LintDetails = field(default_factory=LintDetails)


class BaseLintRule(ABC):
    """Abstract base class that every lint rule must implement.

    Subclasses must set :attr:`name`, :attr:`description` (class attributes)
    and implement :meth:`check`. The :meth:`fix` method is optional — the
    default implementation returns results unchanged (no auto-fix).
    """

    name: ClassVar[str]
    description: ClassVar[str]

    #: When True, :meth:`fix` deletes or irreversibly modifies files. The
    #: lint runner skips destructive fixes unless the caller explicitly
    #: passes ``fix_destructive=True`` — the post-compile lint and default
    #: ``kompend lint check`` do NOT, so destructive rules only report there.
    destructive: ClassVar[bool] = False

    #: Set by the runner while the rule runs: reports item-level progress
    #: (``rule_name, current, total``) so a rule with many units can tick the bar.
    _progress_cb: Callable[[str, int, int], None] | None = None

    def set_progress(self, callback: Callable[[str, int, int], None] | None) -> None:
        """Receive the runner's item-progress callback (``None`` clears it)."""
        self._progress_cb = callback

    def report_progress(self, current: int, total: int) -> None:
        """Report progress through one unit of this rule's work."""
        if self._progress_cb is not None:
            self._progress_cb(self.name, current, total)

    @abstractmethod
    def check(self, wiki: CompiledWiki, *, sources_dir: str | None = None) -> list[LintResult]: ...

    def fix(  # noqa: PLR6301 — the base method every rule overrides
        self,
        wiki: CompiledWiki,
        results: list[LintResult],
        *,
        sources_dir: str | None = None,
    ) -> list[LintResult]:
        """Attempt auto-fix and return updated results.

        The runner passes only the failing findings and expects one updated
        finding per input, in the same order; it splices them back into the
        rule's full result list. Returning fewer findings than you were given
        loses a finding — the runner logs that as an error and keeps it.

        *sources_dir* is the directory the scan looked at, as the runner
        received it. A rule that acts on files takes it from here, never from a
        directory remembered by an earlier call.

        Default implementation returns results unchanged.
        """
        return list(results)

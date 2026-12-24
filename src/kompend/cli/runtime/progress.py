"""Rich progress bars for kompend CLI operations.

Provides a single overall bar that is reset per pipeline phase (parse →
resolve → compile → output).  No per-file sub-tasks are created, keeping
the display clean and avoiding accumulation of stale tasks.

Auto-suppresses when neither stdout nor stderr is a TTY and respects ``--quiet`` / ``--no-progress``.
"""

from __future__ import annotations

import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    ProgressColumn,
    SpinnerColumn,
    Task,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Column
from rich.text import Text

from kompend.cli.runtime.esc_watch import EscDoublePressWatcher
from kompend.core.cancel import CancelState
from kompend.logging import get_err_console

_COUNT_RE = re.compile(r"\s*\[\d+/\d+\]\s*")
_RATE_SUFFIX_RE = re.compile(r"\s*\u00b7\s*(?:avg\s+)?\d+(?:\.\d+)?\s*tok/s\s*$")


@dataclass
class FileProgressTracker:
    """Manages across-file progress display.

    Usage::

        tracker = FileProgressTracker(total=10)
        tracker.start()
        for file in files:
            tracker.advance(file.name)
            # ... process file ...
            tracker.finish_file(file.name, "OK", elapsed)
        tracker.stop()
    """

    total: int
    console: Console = field(default_factory=get_err_console)
    _progress: Progress | None = None
    _overall_task: TaskID | None = None
    _start_time: float = 0.0
    _started: bool = False

    def start(self) -> None:
        """Create and start the progress display (idempotent)."""
        if self._started:
            return
        self._started = True
        self._start_time = time.time()
        self._progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}", table_column=Column(no_wrap=True)),
            BarColumn(bar_width=None),
            PercentageColumn(),
            EtaColumn(),
            TimeElapsedColumn(),
            TokenRateColumn(),
            console=self.console,
            transient=False,
            refresh_per_second=2,
            # Live redirects sys.stdout/stderr into proxies by default and
            # restores them unconditionally on stop. With kompend's own stderr
            # console plus docling/transformers writing concurrently, that
            # restore races the refresh thread into "OSError(9): The handle is
            # invalid" on Windows — and kompend never prints through the swapped
            # streams, so don't swap them at all.
            redirect_stdout=False,
            redirect_stderr=False,
        )
        self._progress.start()
        self._overall_task = self._progress.add_task(
            f"Processing files ({self.total} total)",
            total=self.total,
        )

    def advance(self, n: int = 1) -> None:
        """Advance the overall progress bar by *n* steps."""
        if self._progress and self._overall_task is not None:
            self._progress.update(self._overall_task, advance=n)

    def complete(self) -> None:
        """Mark the overall progress as complete (100%)."""
        if self._progress and self._overall_task is not None:
            self._progress.update(self._overall_task, completed=self.total)

    def stop(self) -> None:
        """Stop and clear the progress display."""
        if self._progress:
            self._progress.stop()
            self._progress = None


# ── Combined tracker ────────────────────────────────────────────────────


@dataclass
class PipelineProgress:
    """Single-bar progress display that resets per pipeline phase.

    The overall bar tracks file count during *parse*, chunk count during
    *resolve*, and switches to indeterminate mode for *compile* / *output*.
    """

    enabled: bool = True
    _file_tracker: FileProgressTracker | None = None
    cancel: CancelState | None = None
    _phase_label: str = field(default="", repr=False)
    _rate_provider: Callable[[], float | None] | None = field(default=None, repr=False)
    _esc_watcher: EscDoublePressWatcher | None = None

    def start(self) -> None:
        """Start the overall progress display.

        When a :class:`~kompend.core.cancel.CancelState` is attached and the
        display is enabled, this also starts the double-ESC cancel watcher
        (best-effort: silently off when stdin is not an interactive TTY).
        """
        if self._file_tracker:
            self._file_tracker.start()
            self._phase_label = "Processing files"
        self._start_cancel_watcher()

    def set_token_rate_provider(self, provider: Callable[[], float | None] | None) -> None:
        """Set the live tok/s source (``None`` renders as ``n/a``)."""
        self._rate_provider = provider

    def update_progress(self, current: int, description: str) -> None:
        """Set the bar's completed count and normalized description."""
        ft = self._file_tracker
        if ft and ft._progress and ft._overall_task is not None:
            ft._progress.update(
                ft._overall_task,
                completed=current,
                description=self._normalize_description(description),
                tok_s=self._current_rate(),
            )
            ft._progress.refresh()

    def reset_for_phase(self, total: int | None, description: str) -> None:
        """Reset the bar for a new pipeline phase.

        *total* sets the new bar total; ``None`` makes it indeterminate.

        Rich's ``Progress.update(total=None)`` treats ``None`` as a
        no-op sentinel ("don't change"), so it can *never* switch a task
        to indeterminate. To actually change the total we recreate the
        task via the proper ``add_task`` API.

        The old task is removed and the region repainted *before* the new
        one is added, so the finished phase's rows are erased rather than
        left under the new bar. Both bars sharing rows made a phase change
        look like two different displays fighting for the same line.
        """
        ft = self._file_tracker
        if ft and ft._progress and ft._overall_task is not None:
            ft._progress.remove_task(ft._overall_task)
            ft._overall_task = None
            ft._progress.refresh()
            self._phase_label = _phase_label_from(description)
            ft._overall_task = ft._progress.add_task(self._phase_label or description, total=total, tok_s=self._current_rate())
            ft._progress.refresh()

    def message(self, msg: str) -> None:
        """Update the bar description without changing progress."""
        ft = self._file_tracker
        if ft and ft._progress and ft._overall_task is not None:
            ft._progress.update(ft._overall_task, description=self._normalize_description(msg), tok_s=self._current_rate())
            ft._progress.refresh()

    def finish(self) -> None:
        """Mark progress complete and stop the display."""
        self._stop_cancel_watcher()
        if self._file_tracker:
            self._file_tracker.complete()
            self._file_tracker.stop()

    def stop(self) -> None:
        """Stop the progress display."""
        self._stop_cancel_watcher()
        if self._file_tracker:
            self._file_tracker.stop()

    @classmethod
    def create(
        cls,
        total_files: int,
        force_progress: bool | None = None,
        cancel: CancelState | None = None,
    ) -> PipelineProgress:
        """Create a PipelineProgress, auto-detecting TTY.

        When progress is forced (``--progress``), the bar console is created
        with ``force_terminal=True`` so Rich's live refresh thread runs even
        when TTY auto-detection fails (e.g. some Windows/PowerShell hosts).
        Without this, Rich renders the bar once and never refreshes — the bar
        freezes mid-phase while events keep firing underneath.
        """
        show = _should_show_progress(force_progress)
        if not show:
            # No bar → no ESC watcher either; Ctrl+C stays the only interrupt
            # for non-interactive/machine consumers (e.g. --json-progress).
            return cls(enabled=False)

        console = _make_progress_console(force=bool(force_progress))
        file_tracker = FileProgressTracker(total=total_files, console=console)
        return cls(enabled=True, _file_tracker=file_tracker, cancel=cancel)

    def _current_rate(self) -> float | None:
        """Current tok/s from the provider, or ``None`` when unmeasurable."""
        if self._rate_provider is None:
            return None
        try:
            rate = self._rate_provider()
        except Exception:
            return None
        return rate if rate and rate > 0 else None

    def _normalize_description(self, description: str) -> str:
        """Uniform ``<phase> \u00b7 <detail>`` text without bracket counts or rates.

        The bar already shows the count, percentage, ETA and tok/s column, so
        bracket counters and the old trailing rate suffix are stripped from
        the detail text wherever they appear.
        """
        detail = _RATE_SUFFIX_RE.sub("", _COUNT_RE.sub(" ", description.strip()))
        detail = re.sub(r"\s+", " ", detail).strip()
        if self._phase_label and detail and not detail.lower().startswith(self._phase_label.lower()):
            return f"{self._phase_label} \u00b7 {detail}"
        return detail or self._phase_label

    def _start_cancel_watcher(self) -> None:
        if self.cancel is None or not self.enabled or self._esc_watcher is not None:
            return
        watcher = EscDoublePressWatcher(
            self.cancel,
            on_cancel=lambda reason: get_err_console().print(f"[yellow]ESC ESC ({reason}) — finishing the current step, then exiting…[/yellow]"),
        )
        if watcher.start():
            self._esc_watcher = watcher

    def _stop_cancel_watcher(self) -> None:
        if self._esc_watcher is not None:
            self._esc_watcher.stop()
            self._esc_watcher = None


# ── Rich progress tracker ───────────────────────────────────────────────


class EtaColumn(ProgressColumn):
    """ETA column using direct elapsed/completed math instead of Rich's speed estimation.

    Rich's built-in ``TimeRemainingColumn`` relies on an internal ``_progress``
    deque that can fall back to ``-:--:--`` when speed samples are sparse or
    the task is recreated between phases.  This column calculates remaining
    time directly from ``completed / time_elapsed``, which is always
    well-defined once at least one item is done.
    """

    def render(self, task: Task) -> Text:  # noqa: PLR6301  # mandatory Rich ProgressColumn API
        if task.total is None or task.completed <= 0:
            return Text("-:--:--", style="progress.remaining")
        elapsed = task.elapsed
        if not elapsed or elapsed <= 0:
            return Text("-:--:--", style="progress.remaining")
        speed = task.completed / elapsed
        remaining = (task.total - task.completed) / speed
        if remaining <= 0:
            return Text("-:--:--", style="progress.remaining")
        hours = int(remaining // 3600)
        minutes = int((remaining % 3600) // 60)
        seconds = int(remaining % 60)
        if hours:
            return Text(f"{hours}:{minutes:02d}:{seconds:02d}", style="progress.remaining")
        return Text(f"{minutes}:{seconds:02d}", style="progress.remaining")


class PercentageColumn(ProgressColumn):
    """Percentage column that hides for indeterminate (total=None) tasks.

    Rich renders ``0%`` for indeterminate tasks, which reads as "stuck".
    Return an empty cell instead — the spinner + elapsed time + sub-step
    description convey activity for indeterminate phases (compile/output).
    """

    def render(self, task: Task) -> Text:  # noqa: PLR6301  # mandatory Rich ProgressColumn API
        if task.total is None:
            return Text("")
        pct = task.percentage or 0.0
        return Text(f"{pct:>3.0f}%", style="progress.percentage")


# ── Helpers ─────────────────────────────────────────────────────────────


class TokenRateColumn(ProgressColumn):
    """Tok/s column: live generation rate, or ``n/a`` when not measurable.

    Every phase renders the column so the layout never shifts between LLM
    and non-LLM stages; the rate comes from the task field ``tok_s`` set by
    ``PipelineProgress`` (or the lint flow), never guessed here.
    """

    def render(self, task: Task) -> Text:  # noqa: PLR6301  # mandatory Rich ProgressColumn API
        rate = task.fields.get("tok_s") if task.fields else None
        if not isinstance(rate, (int, float)) or rate <= 0:
            return Text("n/a", style="progress.percentage")
        return Text(f"{rate:.0f} tok/s", style="progress.percentage")


def _phase_label_from(description: str) -> str:
    """Phase label from a reset description: text before details/parens/ellipsis."""
    return re.split(r"[\u2026.(]", description, maxsplit=1)[0].strip()


def _should_show_progress(force: bool | None = None) -> bool:
    """Determine if progress display should be enabled.

    Returns True if:
    - ``force`` is True
    - ``force`` is None and either stderr or stdout is a TTY

    The bar is rendered by the *stderr* console (see
    :func:`_make_progress_console`), but ``sys.stderr.isatty()`` is
    unreliable on some Windows/PowerShell hosts — it reports "not a
    terminal" while the console is plainly visible. A TTY stdout means an
    operator is watching, so that counts as interactive too; only when
    *neither* stream is a TTY (piped output, CI) is the bar suppressed.
    """
    if force is True:
        return True
    if force is False:
        return False
    return sys.stderr.isatty() or sys.stdout.isatty()


def _make_progress_console(force: bool) -> Console:
    """Build the stderr console that owns the progress bar.

    When *force* is set (``--progress`` passed explicitly) — or when stderr
    itself is not a TTY while auto-detection still said interactive (stdout
    is a TTY: the Windows/PowerShell case) — the console is forced into
    terminal mode so Rich's live refresh thread runs. Without this, Rich
    renders the bar once and never updates: the bar freezes mid-phase
    while events keep firing underneath.

    When stderr genuinely is a TTY the shared cached err console is reused
    so log output via RichHandler stays Live-aware (prints above the bar)
    instead of clobbering it.
    """
    if force or not sys.stderr.isatty():
        return Console(
            stderr=True,
            force_terminal=True,
            no_color=not sys.stderr.isatty(),
        )
    return get_err_console()

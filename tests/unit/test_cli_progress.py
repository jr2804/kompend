"""Tests for CLI progress bars (_progress.py) and progress callbacks."""

from __future__ import annotations

import io
import sys
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any, cast

import pytest

from kompend.cli.runtime.progress import PipelineProgress, TokenRateColumn, _make_progress_console, _should_show_progress
from kompend.cli.workflow.pipeline import make_progress_callback
from kompend.logging import get_err_console


class _Tty(io.StringIO):
    """StringIO that reports itself as a terminal."""

    def isatty(self) -> bool:
        return True


class TestShowProgress:
    def test_force_true(self) -> None:
        assert _should_show_progress(force=True) is True

    def test_force_false(self) -> None:
        assert _should_show_progress(force=False) is False

    def test_auto_non_tty(self) -> None:
        # In tests, stdout is not a TTY
        assert _should_show_progress(force=None) is False

    @pytest.mark.usefixtures("_fresh_err_console_cache")
    def test_auto_either_stream_tty(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The bar keys on the console's own stream, with a TTY stdout as backup.

        Windows/PowerShell case: stdout is a TTY but stderr is not reported
        as one, yet the console is visible — that host is interactive.
        """
        monkeypatch.setattr(sys, "stdout", _Tty())
        assert _should_show_progress(force=None) is True

        monkeypatch.setattr(sys, "stderr", _Tty())
        assert _should_show_progress(force=None) is True


class TestMakeProgressConsole:
    @pytest.mark.usefixtures("_fresh_err_console_cache")
    def test_stdout_tty_stderr_not_forces_terminal(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Regression (knox-hoga): stdout TTY + stderr not a TTY in auto mode.

        The forced console makes Rich's live refresh thread run, so the
        elapsed timer and phase label keep moving instead of freezing the
        first frame — a frozen bar is indistinguishable from a hang.
        """
        monkeypatch.setattr(sys, "stdout", _Tty())
        # stderr stays the pytest-captured (non-TTY) stream.
        assert sys.stderr.isatty() is False

        pp = PipelineProgress.create(total_files=2, force_progress=None)
        assert pp.enabled is True
        assert pp._file_tracker is not None
        assert pp._file_tracker.console.is_terminal is True

    @pytest.mark.usefixtures("_fresh_err_console_cache")
    def test_stderr_tty_reuses_cached_console(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Genuinely TTY stderr keeps the shared console (RichHandler interleaving unchanged)."""
        monkeypatch.setattr(sys, "stderr", _Tty())

        assert _make_progress_console(force=False) is get_err_console()

    @pytest.mark.usefixtures("_fresh_err_console_cache")
    def test_stderr_redirected_no_bar(self) -> None:
        """Piped/CI output (neither stream a TTY) stays bar-free."""
        assert _should_show_progress(force=None) is False
        pp = PipelineProgress.create(total_files=2, force_progress=None)
        assert pp.enabled is False


class TestPipelineProgress:
    def test_create_disabled(self) -> None:
        pp = PipelineProgress.create(total_files=5, force_progress=False)
        assert pp.enabled is False

    def test_create_enabled(self) -> None:
        pp = PipelineProgress.create(total_files=5, force_progress=True)
        assert pp.enabled is True

    def test_lifecycle(self) -> None:
        """Parse phase: start → update_progress → finish."""
        pp = PipelineProgress.create(total_files=2, force_progress=True)
        assert pp.enabled is True
        pp.start()
        pp.update_progress(1, "[1/2] doc1.pdf")
        pp.update_progress(2, "[2/2] doc2.pdf")
        pp.reset_for_phase(120, "Resolving chunks (120 total)…")
        pp.update_progress(60, "Resolving [60/120]")
        pp.update_progress(120, "Resolve complete")
        pp.reset_for_phase(None, "Compiling wiki…")
        pp.message("Compile complete")
        pp.finish()
        pp.stop()

    def test_reset_replaces_the_task_instead_of_stacking_bars(self) -> None:
        """A phase change erases the old bar before drawing the new one."""
        pp = PipelineProgress.create(total_files=2, force_progress=True)
        pp.start()
        ft = pp._file_tracker
        assert ft is not None
        previous = ft._overall_task
        assert previous is not None

        pp.reset_for_phase(5, "Compiling wiki…")

        assert ft._overall_task != previous
        assert ft._progress is not None
        assert previous not in ft._progress.task_ids
        assert len(ft._progress.task_ids) == 1
        assert ft._progress.tasks[0].total == 5
        pp.stop()


class _RecordingTracker(PipelineProgress):
    """Test double that records handler calls (Rich internals unused)."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, object, object]] = []

    def start(self) -> None:
        self.calls.append(("start", None, None))

    def update_progress(self, current: int, description: str) -> None:
        self.calls.append(("update", current, description))

    def reset_for_phase(self, total: int | None, description: str) -> None:
        self.calls.append(("reset", total, description))

    def message(self, msg: str) -> None:
        self.calls.append(("message", None, msg))


class TestMakeProgressCallbackSummary:
    """The summary sub-phase: per-tree bar during LLM summarization.

    Events emitted by ``parse_and_chunk`` (core/pipeline/stages/parse.py):
    sentinel (0, N, "starting") → per-unit (i, N, label) → (N, N, "done").
    """

    def test_sentinel_resets_bar_with_total(self) -> None:
        tracker = _RecordingTracker()
        cb = make_progress_callback(tracker)
        cb("summary", 0, 233, "starting")
        assert tracker.calls == [("reset", 233, "Summarizing sections (233 node(s) to summarize)…")]

    def test_per_unit_updates_bar(self) -> None:
        tracker = _RecordingTracker()
        cb = make_progress_callback(tracker)
        cb("summary", 17, 233, "doc17.pdf")
        assert tracker.calls == [("update", 17, "doc17.pdf")]

    def test_done_finishes_phase(self) -> None:
        tracker = _RecordingTracker()
        cb = make_progress_callback(tracker)
        cb("summary", 233, 233, "done")
        assert tracker.calls == [("update", 233, "Summarized 233 node(s)")]

    def test_empty_done_is_message_not_bar(self) -> None:
        tracker = _RecordingTracker()
        cb = make_progress_callback(tracker)
        cb("summary", 0, 0, "starting")
        cb("summary", 0, 0, "done")
        assert tracker.calls == [
            ("reset", 0, "Summarizing sections (0 node(s) to summarize)…"),
            ("message", None, "No nodes to summarize"),
        ]


class TestMakeProgressCallbackCompile:
    """The compile phase: determinate as soon as a total is known.

    The compiler announces its unit count before the first unit lands, so a
    STARTING event that carries one must switch the bar right away — a phase
    that stays indeterminate for an hour is the failure this guards.
    """

    def test_starting_with_a_total_resets_determinate(self) -> None:
        tracker = _RecordingTracker()
        cb = make_progress_callback(tracker)
        cb("compile", 0, 5, "starting")
        assert tracker.calls == [("reset", 5, "Compiling wiki…")]

    def test_starting_without_a_total_stays_indeterminate(self) -> None:
        tracker = _RecordingTracker()
        cb = make_progress_callback(tracker)
        cb("compile", 0, 0, "starting")
        assert tracker.calls == [("reset", None, "Compiling wiki…")]

    def test_a_new_total_resets_the_bar(self) -> None:
        tracker = _RecordingTracker()
        cb = make_progress_callback(tracker)
        cb("compile", 0, 5, "starting")
        cb("compile", 3, 5, "extract")
        tracker.calls.clear()
        cb("compile", 1, 120, "generate")
        assert tracker.calls == [("reset", 120, "Compiling wiki…"), ("update", 1, "generate")]


class TestTokenRateColumn:
    """The tok/s column always renders: a rate, or n/a."""

    def test_missing_rate_renders_na(self) -> None:

        task = SimpleNamespace(fields=None)
        assert TokenRateColumn().render(cast("Any", task)).plain == "n/a"

    def test_rate_renders_tok_s(self) -> None:

        task = SimpleNamespace(fields={"tok_s": 42.6})
        assert TokenRateColumn().render(cast("Any", task)).plain == "43 tok/s"


class TestUnifiedDescription:
    """Descriptions normalize to phase-prefixed text without bracket counts."""

    def test_update_prefixes_phase_and_strips_counts(self) -> None:
        pp = PipelineProgress.create(total_files=2, force_progress=True)
        pp.start()
        try:
            pp.reset_for_phase(2, "Parsing\u2026")
            pp.update_progress(1, "[1/2] doc1.pdf")
            ft = pp._file_tracker
            assert ft is not None
            assert ft._progress is not None
            tasks = ft._progress.tasks
            assert len(tasks) == 1
            assert tasks[0].description == "Parsing \u00b7 doc1.pdf"
        finally:
            pp.stop()

    def test_embedded_counts_and_rate_suffix_are_stripped(self) -> None:
        pp = PipelineProgress.create(total_files=2, force_progress=True)
        pp.start()
        try:
            pp.reset_for_phase(229, "Compiling wiki\u2026")
            pp.update_progress(57, "generating [57/338] (4/12) \u00b7 12.3 tok/s")
            ft = pp._file_tracker
            assert ft is not None
            assert ft._progress is not None
            description = ft._progress.tasks[0].description
            assert "[" not in description
            assert "tok/s" not in description
            assert description.startswith("Compiling wiki \u00b7")
        finally:
            pp.stop()

    def test_rate_provider_flows_into_task_fields(self) -> None:
        pp = PipelineProgress.create(total_files=2, force_progress=True)
        pp.set_token_rate_provider(lambda: 12.5)
        pp.start()
        try:
            pp.reset_for_phase(2, "Compiling wiki\u2026")
            pp.update_progress(1, "batch 1")
            ft = pp._file_tracker
            assert ft is not None
            assert ft._progress is not None
            assert ft._progress.tasks[0].fields.get("tok_s") == 12.5
        finally:
            pp.stop()


@pytest.fixture
def _fresh_err_console_cache() -> Iterator[None]:
    """Clear the cached err console around tests that build consoles.

    :func:`get_err_console` is ``functools.cache``d and binds ``sys.stderr``
    at construction; tests that fake the streams must not leak a fake-bound
    (or stale real-bound) console into other tests.
    """
    get_err_console.cache_clear()
    yield
    get_err_console.cache_clear()

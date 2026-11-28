"""Unit tests for the rate-limited progress log."""

from __future__ import annotations

import logging

import pytest

from kompend.core.reporting.progress import ProgressLog, format_duration


def test_format_duration_scales() -> None:
    """Seconds, minutes and hours each get a compact shape."""
    assert format_duration(12) == "12s"
    assert format_duration(220) == "3m 40s"
    assert format_duration(3720) == "1h 02m"
    assert format_duration(float("nan")) == "?"


def test_one_line_per_interval(caplog: pytest.LogCaptureFixture) -> None:
    """The limiter, not each caller, decides when a line is written."""
    now = [0.0]
    log = ProgressLog("summary", interval_s=60.0, clock=lambda: now[0])

    with caplog.at_level(logging.INFO, logger="kompend.core.reporting.progress"):
        log.report(0, 100)
        log.report(10, 100)
        now[0] = 30.0
        log.report(20, 100)
        now[0] = 61.0
        log.report(30, 100)

    lines = [record.getMessage() for record in caplog.records if record.name == "kompend.core.reporting.progress"]
    assert len(lines) == 2
    assert "10%" in lines[0]
    assert "30%" in lines[1]
    assert "ETA" in lines[1]


def test_an_unknown_total_still_reports(caplog: pytest.LogCaptureFixture) -> None:
    """No total yet: say how much is done instead of inventing a percentage."""
    now = [0.0]
    log = ProgressLog("compile", interval_s=60.0, clock=lambda: now[0])

    with caplog.at_level(logging.INFO, logger="kompend.core.reporting.progress"):
        log.report(5, 0)
        now[0] = 120.0
        log.report(50, 100)

    text = "\n".join(record.getMessage() for record in caplog.records if record.name == "kompend.core.reporting.progress")
    assert "5 done" in text
    assert "50%" in text


def test_eta_is_remaining_percent_over_the_percentage_rate(caplog: pytest.LogCaptureFixture) -> None:
    """The ETA mixes no units: remaining percent / percent-per-minute, in seconds.

    Run da2070aa printed ``ETA 1m 15s`` for a tree at 60 % that needed hours,
    because the numerator was left as a fraction and the quotient as minutes.
    """
    now = [0.0]
    log = ProgressLog("summary", interval_s=60.0, clock=lambda: now[0])

    with caplog.at_level(logging.INFO, logger="kompend.core.reporting.progress"):
        now[0] = 11_400.0
        log.report(570, 942)

    text = caplog.records[-1].getMessage()
    # 60.5 % in 190 min is ~0.32 %/min; the remaining 39.5 % needs ~124 min.
    assert "ETA 2h 04m" in text

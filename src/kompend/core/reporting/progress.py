"""Rate-limited progress lines for phases that can run for hours.

The progress bar is the user's live view; this is the run log's. A slow
local model finishes one unit per minute or worse, so a bar that redraws
only when a unit completes looks frozen, and the log says nothing at all.
One INFO line per interval keeps the rate visible and the remaining time
computable — for the phases (summary, extract, generate) whose bar updates
are minutes apart.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Final

from kompend.logging import get_logger

#: Long enough to stay out of the way, short enough that a run log shows
#: movement to someone watching it.
DEFAULT_PROGRESS_LOG_INTERVAL_S: Final[float] = 60.0

logger = get_logger(__name__)


class ProgressLog:
    """At most one INFO line per ``interval_s``, with the rate and an ETA.

    One instance per phase; every caller that knows how far the phase got
    reports into it, so the limiter lives in exactly one place. ``done`` and
    ``total`` are whatever counter the caller works in (nodes, batches,
    characters) — the line prints the percentage, the percentage rate and
    the ETA, which stay meaningful without a unit word.
    """

    def __init__(
        self,
        label: str,
        *,
        interval_s: float = DEFAULT_PROGRESS_LOG_INTERVAL_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._label = label
        self._interval = interval_s
        self._clock = clock
        self._started = clock()
        self._last_logged: float | None = None

    def report(self, done: int, total: int) -> None:
        """Log one line when the interval has passed since the last one.

        Nothing is written before the first completed unit: a "0 %" line
        tells a reader nothing the phase announcement did not already say,
        and the bar is the thing that shows the wait.
        """
        if done <= 0:
            return
        now = self._clock()
        if self._last_logged is not None and now - self._last_logged < self._interval:
            return
        self._last_logged = now
        elapsed = max(now - self._started, 1e-9)
        if total <= 0:
            logger.info("%s: %d done in %s", self._label, done, format_duration(elapsed))
            return
        fraction = min(max(done / total, 0.0), 1.0)
        percent_per_min = fraction * 100.0 / (elapsed / 60.0)
        if percent_per_min <= 0.0:
            eta = "?"
        else:
            remaining_minutes = (1.0 - fraction) * 100.0 / percent_per_min
            eta = format_duration(remaining_minutes * 60.0)
        logger.info(
            "%s: %.0f%% (%d/%d) in %s — %.1f%%/min, ETA %s",
            self._label,
            fraction * 100.0,
            done,
            total,
            format_duration(elapsed),
            percent_per_min,
            eta,
        )


def format_duration(seconds: float) -> str:
    """Compact human duration: ``1h 02m``, ``3m 40s``, ``12s``."""
    if math.isnan(seconds) or seconds < 0:
        return "?"
    total = int(round(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"

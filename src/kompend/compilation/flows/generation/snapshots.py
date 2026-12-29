"""Periodic progress snapshots of the in-memory wiki during generation.

A ``progress`` snapshot is a partial graph written while pages are still being
generated, so a crash or kill leaves a loadable wiki for inspection. It is
never a resume source: resume stays on the step store transcripts, and the
``compiled`` snapshot remains the single complete tier-handoff artifact.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from kompend.core.models import WIKI_SNAPSHOT_PROGRESS, WikiNode, write_wiki_snapshot_payload
from kompend.core.models.enums import MetadataField
from kompend.core.utils.time import iso_local
from kompend.logging import get_logger
from kompend.types import MetadataValue

logger = get_logger(__name__)


class ProgressSnapshotter:
    """Write periodic partial ``progress`` wiki snapshots during generation.

    A snapshot is written synchronously from the generation loop when either
    the completed-unit threshold or the elapsed-minute threshold is met. A
    write failure logs one warning and disables further snapshots for the run,
    so a snapshot problem never fails generation.
    """

    def __init__(
        self,
        base_dir: Path,
        *,
        every_units: int,
        every_minutes: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._base_dir = base_dir
        self._every_units = max(0, every_units)
        self._every_minutes = max(0, every_minutes)
        self._clock = clock
        self._units_completed = 0
        self._units_since_write = 0
        self._last_write_at = clock()
        self._disabled = self._every_units == 0 and self._every_minutes == 0

    def log_cadence(self) -> None:
        """Log the configured snapshot cadence and serialization cost once."""
        if self._every_units == 0 and self._every_minutes == 0:
            logger.info(
                "Progress wiki snapshot: disabled (progress_snapshot_units=0, progress_snapshot_minutes=0); "
                "cost when enabled: O(pages) JSON serialization per write"
            )
            return
        logger.info(
            "Progress wiki snapshot cadence: every %d completed unit(s) or %d minute(s) since the last write "
            "(checked at unit completion); cost: O(pages) JSON serialization per write",
            self._every_units,
            self._every_minutes,
        )

    def record_unit(self, nodes: Sequence[WikiNode], pending_units: int) -> None:
        """Count one resolved generation unit and snapshot when a trigger fires."""
        self._units_completed += 1
        if self._disabled:
            return
        self._units_since_write += 1
        units_due = self._every_units > 0 and self._units_since_write >= self._every_units
        elapsed = self._clock() - self._last_write_at
        minutes_due = self._every_minutes > 0 and elapsed >= self._every_minutes * 60
        if not (units_due or minutes_due):
            return
        self._write(nodes, pending_units)

    def _write(self, nodes: Sequence[WikiNode], pending_units: int) -> None:
        payload_nodes = [
            {
                "id": node.id,
                "title": node.title,
                "content": node.content,
                "node_type": node.node_type,
                "source_chunks": node.source_chunks or [],
                "metadata": dict(node.metadata),
            }
            for node in nodes
        ]
        metadata: dict[str, MetadataValue] = {
            MetadataField.SNAPSHOT_PARTIAL.value: True,
            MetadataField.SNAPSHOT_UNITS_COMPLETED.value: self._units_completed,
            MetadataField.SNAPSHOT_UNITS_TOTAL.value: self._units_completed + pending_units,
            MetadataField.SNAPSHOT_PAGES_DONE.value: len(nodes),
            MetadataField.SNAPSHOT_WRITTEN_AT.value: iso_local(),
        }
        try:
            write_wiki_snapshot_payload(
                self._base_dir,
                WIKI_SNAPSHOT_PROGRESS,
                nodes=payload_nodes,
                edges=[],
                toc=[],
                quality_score=0.0,
                iteration=0,
                metadata=metadata,
            )
        except (OSError, sqlite3.Error) as exc:
            self._disabled = True
            logger.warning(
                "Progress wiki snapshot failed (%s: %s); periodic progress snapshots disabled for this run.",
                type(exc).__name__,
                exc,
            )
            return
        self._units_since_write = 0
        self._last_write_at = self._clock()

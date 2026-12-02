"""What a purge target removes, planned before anything is deleted.

One plan is the single description of a target's blast radius: the store
tables it empties, the vault paths it removes, the wiki pages it sweeps and
the losses the user has to see before agreeing to it. The dry run and the real
run share that plan, so a dry run shows exactly what a real run would do.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final

from kompend.core.models import KIND_FOLDERS, KindFolder
from kompend.core.paths import EXPORTED_DIR_NAME, OVERVIEW_MD, SUMMARIES_SUBDIR, VaultPaths
from kompend.core.reporting.handle import current_run_id
from kompend.core.store.schema import (
    ASSETS_TABLE,
    CHUNKS_TABLE,
    DEDUP_FINGERPRINTS_TABLE,
    DOCUMENTS_TABLE,
    DOWNLOADED_TABLE,
    ENTITY_TYPES_TABLE,
    EXTRACTIONS_TABLE,
    LINT_RUNS_TABLE,
    MEMORY_LOG_TABLE,
    MEMORY_STATES_TABLE,
    ORGANIZE_REPORTS_TABLE,
    PARSE_QUALITY_TABLE,
    PRIVATE_PAGES_TABLE,
    PROVENANCE_TABLE,
    REFERENCES_TABLE,
    REVIEW_STATE_TABLE,
    RUNS_TABLE,
    STAGES_TABLE,
    TIER_STATE_TABLE,
    VECTOR_MANIFEST_TABLE,
    VERIFICATION_TABLE,
    WIKI_SNAPSHOT_TABLE,
)


class PurgeTarget(StrEnum):
    """The kinds of derived state a purge can remove.

    A target names one layer of what a compile produced. The layers are
    independent on purpose: dropping the compiled pages does not force the
    model to answer the same questions again, and dropping the cached answers
    does not throw the pages away.
    """

    SOURCES = "sources"
    """Parsed-document layer: parse cache, extracted figures, references, tier state."""

    CACHE = "cache"
    """Cached model answers and chunks — the expensive layer to recompute."""

    PAGES = "pages"
    """Compiled wiki: pages, snapshot, provenance, review drafts."""

    EMBEDDINGS = "embeddings"
    """The vector index over the compiled wiki."""

    MEMORY = "memory"
    """Query memory: the log and its semantic index."""

    LOGS = "logs"
    """Run history, the stage ledger and lint history."""

    ALL = "all"
    """Every target above."""


#: The targets ``ALL`` expands to, in the order they are applied.
ALL_TARGETS: Final[tuple[PurgeTarget, ...]] = (
    PurgeTarget.SOURCES,
    PurgeTarget.CACHE,
    PurgeTarget.PAGES,
    PurgeTarget.EMBEDDINGS,
    PurgeTarget.MEMORY,
    PurgeTarget.LOGS,
)

#: Store tables per target. Every derived table has one home; the one table
#: two targets need (``tier_state`` — it is both the parse progress and the
#: compile progress) is listed by both.
_TABLES: Final[dict[PurgeTarget, tuple[str, ...]]] = {
    PurgeTarget.SOURCES: (
        DOCUMENTS_TABLE,
        PARSE_QUALITY_TABLE,
        ASSETS_TABLE,
        REFERENCES_TABLE,
        DEDUP_FINGERPRINTS_TABLE,
        DOWNLOADED_TABLE,
        TIER_STATE_TABLE,
    ),
    PurgeTarget.CACHE: (CHUNKS_TABLE, EXTRACTIONS_TABLE),
    PurgeTarget.PAGES: (
        WIKI_SNAPSHOT_TABLE,
        PROVENANCE_TABLE,
        VERIFICATION_TABLE,
        PRIVATE_PAGES_TABLE,
        ENTITY_TYPES_TABLE,
        REVIEW_STATE_TABLE,
        ORGANIZE_REPORTS_TABLE,
        TIER_STATE_TABLE,
    ),
    PurgeTarget.EMBEDDINGS: (VECTOR_MANIFEST_TABLE,),
    PurgeTarget.MEMORY: (MEMORY_LOG_TABLE, MEMORY_STATES_TABLE),
    PurgeTarget.LOGS: (RUNS_TABLE, STAGES_TABLE, LINT_RUNS_TABLE),
}

#: What a target costs the user, stated before anything is deleted.
_NOTES: Final[dict[PurgeTarget, tuple[str, ...]]] = {
    PurgeTarget.SOURCES: ("Tags and attributes stored with the parsed documents are discarded.",),
    PurgeTarget.CACHE: ("Cached model answers are discarded — the next compile asks the model again.",),
    PurgeTarget.PAGES: ("Review drafts and decisions are discarded.",),
    PurgeTarget.EMBEDDINGS: ("The vector index is discarded — 'kompend index' rebuilds it.",),
    PurgeTarget.MEMORY: ("The semantic memory index is discarded — it has no rebuild path.",),
    PurgeTarget.LOGS: ("Run history, the stage ledger and lint history are discarded.",),
}


@dataclass(frozen=True)
class PurgePlan:
    """The blast radius of a purge: tables, paths, pages and the losses."""

    base_dir: Path
    targets: tuple[PurgeTarget, ...]
    tables: tuple[str, ...]
    files: tuple[Path, ...]
    dirs: tuple[Path, ...]
    wiki_output: Path | None
    notes: tuple[str, ...]
    keep: tuple[Path, ...]
    """The paths the purge holds back — the running command's own run log."""


def build_plan(base_dir: Path, targets: Iterable[PurgeTarget], *, keep_paths: Iterable[Path] = ()) -> PurgePlan:
    """Describe what purging *targets* removes from the vault at *base_dir*.

    The plan never touches the vault: it only names what would go. The paths
    in *keep_paths*, and the running command's own run log, are held back and
    listed in the plan so the user sees what stays.
    """
    selected = _selected(targets)
    vault = VaultPaths(base_dir)
    keep = _unique([*keep_paths, *_held_back(vault)])
    tables: list[str] = []
    files: list[Path] = []
    dirs: list[Path] = []
    notes: list[str] = []
    wiki_output: Path | None = None
    for target in selected:
        tables.extend(_TABLES.get(target, ()))
        notes.extend(_NOTES.get(target, ()))
        if target is PurgeTarget.SOURCES:
            dirs.extend((vault.cache_dir, vault.dedup_dir, vault.base_dir / EXPORTED_DIR_NAME))
        elif target is PurgeTarget.PAGES:
            files.append(vault.base_dir / OVERVIEW_MD)
            dirs.extend((vault.review_dir, vault.provenance_dir))
            wiki_output = vault.output_dir
        elif target is PurgeTarget.EMBEDDINGS:
            files.extend(_with_sidecars(vault.vectors_db_file))
            files.append(vault.vectors_manifest_file)
        elif target is PurgeTarget.MEMORY:
            files.extend(_with_sidecars(vault.memory_db_file))
        elif target is PurgeTarget.LOGS:
            files.extend(_log_files(vault))
            files.extend((vault.log_file, vault.step_db_file))
            dirs.append(vault.failure_bundles_dir)
    return PurgePlan(
        base_dir=vault.base_dir,
        targets=selected,
        tables=_unique(tables),
        files=_unique([path for path in files if path not in keep]),
        dirs=_unique([path for path in dirs if path not in keep]),
        wiki_output=wiki_output,
        notes=_unique(notes),
        keep=keep,
    )


def resolve_targets(names: Iterable[str]) -> tuple[PurgeTarget, ...]:
    """The targets *names* name, in the order they were given.

    Raises ``ValueError`` for a name that is not a target — the caller turns
    that into a usage error.
    """
    chosen: list[PurgeTarget] = []
    for name in names:
        try:
            target = PurgeTarget(str(name).strip().lower())
        except ValueError as exc:
            raise ValueError(f"unknown purge target: {name!r}") from exc
        if target not in chosen:
            chosen.append(target)
    return tuple(chosen)


def page_folders() -> tuple[str, ...]:
    """The generated page folders inside the wiki output directory."""
    return (*sorted(set(KIND_FOLDERS.values())), KindFolder.ASSETS.value, SUMMARIES_SUBDIR)


def _selected(targets: Iterable[PurgeTarget]) -> tuple[PurgeTarget, ...]:
    """The targets to apply: ``ALL`` expands, the rest keep a stable order."""
    chosen = set(targets)
    if PurgeTarget.ALL in chosen:
        return ALL_TARGETS
    return tuple(target for target in ALL_TARGETS if target in chosen)


def _log_files(vault: VaultPaths) -> tuple[Path, ...]:
    """The run logs in the vault's log directory.

    The files go one by one instead of the directory as a whole: the running
    command holds its own log open, and that file has to survive the purge.
    """
    if not vault.logs_dir.is_dir():
        return ()
    return tuple(sorted(path for path in vault.logs_dir.iterdir() if path.is_file()))


def _held_back(vault: VaultPaths) -> tuple[Path, ...]:
    """The run log of the command that is running right now, if there is one."""
    run_id = current_run_id()
    if run_id is None:
        return ()
    return (vault.run_log_file(run_id),)


def _with_sidecars(db_file: Path) -> tuple[Path, ...]:
    """A SQLite file and the write-ahead sidecars that belong to it."""
    return (db_file, db_file.with_name(f"{db_file.name}-wal"), db_file.with_name(f"{db_file.name}-shm"))


def _unique[T](items: Iterable[T]) -> tuple[T, ...]:
    """The items in order, without repeats."""
    seen: dict[T, None] = {}
    for item in items:
        seen.setdefault(item, None)
    return tuple(seen)

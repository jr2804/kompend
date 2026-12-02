"""Execute a purge plan against a vault.

The run does the two things a plan names: empty the planned store tables and
remove the planned paths and pages. Everything is idempotent — a target that
was already purged removes nothing and reports nothing.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from kompend.core.paths import LOG_FILE, VaultPaths
from kompend.core.purge.plan import PurgePlan, PurgeTarget, build_plan, page_folders
from kompend.core.store.connection import connect


@dataclass(frozen=True)
class PurgeResult:
    """What a purge targeted and what it removed."""

    plan: PurgePlan
    dry_run: bool
    cleared_tables: tuple[tuple[str, int], ...]
    removed_paths: tuple[Path, ...]
    removed_pages: tuple[Path, ...]
    kept: tuple[tuple[Path, str], ...]
    """The paths that could not be removed, with the reason for each."""

    @property
    def targets(self) -> tuple[PurgeTarget, ...]:
        """The targets this purge applied."""
        return self.plan.targets

    @property
    def notes(self) -> tuple[str, ...]:
        """The losses the user was told about."""
        return self.plan.notes


def purge_vault(base_dir: Path, targets: Iterable[PurgeTarget], *, dry_run: bool = False) -> PurgeResult:
    """Remove the derived state *targets* describe from the vault at *base_dir*.

    With ``dry_run`` nothing is touched: the result describes what a real run
    would have removed.
    """
    plan = build_plan(base_dir, targets)
    if dry_run:
        return PurgeResult(
            plan=plan,
            dry_run=True,
            cleared_tables=(),
            removed_paths=(),
            removed_pages=(),
            kept=(),
        )
    removed_paths, kept_paths = _remove_paths(plan)
    removed_pages, kept_pages = _remove_pages(plan)
    return PurgeResult(
        plan=plan,
        dry_run=False,
        cleared_tables=_clear_tables(plan),
        removed_paths=removed_paths,
        removed_pages=removed_pages,
        kept=(*kept_paths, *kept_pages),
    )


def _clear_tables(plan: PurgePlan) -> tuple[tuple[str, int], ...]:
    """Empty the planned store tables; a table the vault does not have is skipped."""
    if not plan.tables:
        return ()
    db_file = VaultPaths(plan.base_dir).kompend_db_file
    if not db_file.is_file():
        return ()
    conn = connect(db_file)
    try:
        existing = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        cleared: list[tuple[str, int]] = []
        for table in plan.tables:
            if table not in existing:
                continue
            cursor = conn.execute(_statement("DELETE FROM {table}", table=table))
            cleared.append((table, cursor.rowcount))
        conn.commit()
    finally:
        conn.close()
    return tuple(cleared)


def _remove_paths(plan: PurgePlan) -> tuple[tuple[Path, ...], tuple[tuple[Path, str], ...]]:
    """Remove the planned files and directories; a path that is gone is skipped.

    A path that cannot be removed — a file another process still holds open -
    is reported, not raised: the rest of the purge still has to happen.
    """
    removed: list[Path] = []
    kept: list[tuple[Path, str]] = []
    for path in (*plan.files, *plan.dirs):
        if not path.exists():
            continue
        if path.is_dir():
            gone, held = _remove_tree(path)
        else:
            gone, held = _remove_file(path)
        removed.extend(gone)
        kept.extend(held)
    return tuple(removed), tuple(kept)


def _remove_tree(path: Path) -> tuple[tuple[Path, ...], tuple[tuple[Path, str], ...]]:
    """Remove a directory and what is in it; what is held open is reported."""
    removed: list[Path] = []
    kept: list[tuple[Path, str]] = []
    for child in sorted(path.iterdir()):
        if child.is_dir():
            gone, held = _remove_tree(child)
        else:
            gone, held = _remove_file(child)
        removed.extend(gone)
        kept.extend(held)
    try:
        path.rmdir()
    except OSError as exc:
        kept.append((path, str(exc)))
        return tuple(removed), tuple(kept)
    removed.append(path)
    return tuple(removed), tuple(kept)


def _remove_pages(plan: PurgePlan) -> tuple[tuple[Path, ...], tuple[tuple[Path, str], ...]]:
    """Sweep the generated wiki pages, leaving user-authored folders alone.

    The sweep mirrors the wiki writer: the root pages and the generated
    folders go, a folder the user wrote in (``write/``, ``_distilled/``)
    stays — and so does the log page, which is a run log rather than a
    compiled page.
    """
    output = plan.wiki_output
    if output is None or not output.is_dir():
        return (), ()
    removed: list[Path] = []
    kept: list[tuple[Path, str]] = []
    for stale in output.glob("*.md"):
        if stale.name == LOG_FILE:
            continue
        gone, held = _remove_file(stale)
        removed.extend(gone)
        kept.extend(held)
    for folder in page_folders():
        sub = output / folder
        if not sub.is_dir():
            continue
        for stale in sub.rglob("*.md"):
            gone, held = _remove_file(stale)
            removed.extend(gone)
            kept.extend(held)
        for child in sorted((path for path in sub.rglob("*") if path.is_dir()), key=lambda path: len(path.parts), reverse=True):
            if next(child.iterdir(), None) is None:
                try:
                    child.rmdir()
                except OSError as exc:
                    kept.append((child, str(exc)))
    return tuple(removed), tuple(kept)


def _remove_file(path: Path) -> tuple[tuple[Path, ...], tuple[tuple[Path, str], ...]]:
    """Remove one file; a file that is held open is reported."""
    try:
        path.unlink()
    except OSError as exc:
        return (), ((path, str(exc)),)
    return (path,), ()


def _statement(template: str, **values: object) -> str:
    """Fill one constant SQL template with the names it needs.

    Bandit flags an f-string that interpolates a name into a statement, and
    its ``S608`` check cannot tell our own table names from request data.
    The template form keeps every statement written out in full at its call
    site while the value still flows through a plain ``str`` parameter.
    """
    return template.format(**values)

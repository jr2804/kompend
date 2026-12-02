"""``kompend purge`` — remove the derived state a compile produced."""

from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console

from kompend.cli.args import (
    JsonOutput,
    PurgeAll,
    PurgeCache,
    PurgeDryRun,
    PurgeEmbeddings,
    PurgeLogs,
    PurgeMemory,
    PurgePages,
    PurgeSources,
    PurgeYes,
)
from kompend.cli.errors import usage_error
from kompend.cli.settings import vault_paths_from_ctx
from kompend.core.purge import PurgeResult, PurgeTarget, purge_vault
from kompend.logging import get_console, get_err_console


def purge_cmd(
    *,
    sources: PurgeSources = False,
    cache: PurgeCache = False,
    pages: PurgePages = False,
    embeddings: PurgeEmbeddings = False,
    memory: PurgeMemory = False,
    logs: PurgeLogs = False,
    all_: PurgeAll = False,
    dry_run: PurgeDryRun = False,
    yes: PurgeYes = False,
    json_output: JsonOutput = False,
) -> None:
    """Remove derived vault state so the vault can be rebuilt from its sources.

    Sources, attachments, configuration and the agent notebook are never
    touched. A removal needs ``--yes``; without it the command prints its
    plan and changes nothing.
    """
    targets = _targets(
        sources=sources,
        cache=cache,
        pages=pages,
        embeddings=embeddings,
        memory=memory,
        logs=logs,
        every=all_,
    )
    if not targets:
        usage_error("nothing selected — pass one of --sources, --cache, --pages, --embeddings, --memory, --logs or --all")
    if not dry_run and not yes:
        usage_error("refusing to purge without --yes — run with --dry-run first to see the plan")
    vault = vault_paths_from_ctx()
    result = purge_vault(vault.base_dir, targets, dry_run=dry_run)
    _report(result, json_output)
    if result.kept:
        get_err_console().print(f"error: {len(result.kept)} path(s) could not be removed — see the report above")
        raise SystemExit(1)


def _targets(
    *,
    sources: bool,
    cache: bool,
    pages: bool,
    embeddings: bool,
    memory: bool,
    logs: bool,
    every: bool,
) -> tuple[PurgeTarget, ...]:
    """The targets the flags select."""
    if every:
        return (PurgeTarget.ALL,)
    selected = tuple(
        target
        for target, chosen in (
            (PurgeTarget.SOURCES, sources),
            (PurgeTarget.CACHE, cache),
            (PurgeTarget.PAGES, pages),
            (PurgeTarget.EMBEDDINGS, embeddings),
            (PurgeTarget.MEMORY, memory),
            (PurgeTarget.LOGS, logs),
        )
        if chosen
    )
    return selected


def _report(result: PurgeResult, json_output: bool) -> None:
    """Print what was removed, or what a removal would remove."""
    console = get_console()
    if json_output:
        console.print(json.dumps(_payload(result), indent=2))
        return
    names = ", ".join(target.value for target in result.targets)
    console.print(f"{'Purge plan (dry run)' if result.dry_run else 'Purged'}: {names}")
    if result.dry_run:
        _print_plan(result, console)
    else:
        _print_removals(result, console)
    for note in result.notes:
        console.print(f"  note: {note}")


def _print_plan(result: PurgeResult, console: Console) -> None:
    """Print the tables and paths a real run would remove."""
    plan = result.plan
    if plan.tables:
        console.print(f"  store tables: {', '.join(plan.tables)}")
    paths = [*plan.files, *plan.dirs]
    if paths:
        console.print("  paths:")
        for path in paths:
            console.print(f"    {_relative(result.plan.base_dir, path)}")
    if plan.wiki_output is not None:
        console.print(f"  generated pages under: {_relative(plan.base_dir, plan.wiki_output)}")
    for path in plan.keep:
        console.print(f"  kept: {_relative(plan.base_dir, path)}")


def _print_removals(result: PurgeResult, console: Console) -> None:
    """Print what the run actually removed."""
    if result.cleared_tables:
        detail = ", ".join(f"{rows} row(s) from {table}" for table, rows in result.cleared_tables)
        console.print(f"  cleared tables: {detail}")
    for path in result.removed_paths:
        console.print(f"  removed: {_relative(result.plan.base_dir, path)}")
    if result.removed_pages:
        console.print(f"  removed {len(result.removed_pages)} generated wiki page(s)")
    for path, reason in result.kept:
        console.print(f"  kept (in use): {_relative(result.plan.base_dir, path)} — {reason}")


def _payload(result: PurgeResult) -> dict[str, object]:
    """The machine-readable report of a purge."""
    return {
        "targets": [target.value for target in result.targets],
        "dry_run": result.dry_run,
        "tables": list(result.plan.tables),
        "cleared_tables": dict(result.cleared_tables),
        "removed_paths": [str(path) for path in result.removed_paths],
        "removed_pages": [str(path) for path in result.removed_pages],
        "kept": [f"{path}: {reason}" for path, reason in result.kept],
        "notes": list(result.notes),
    }


def _relative(base_dir: Path, path: Path) -> str:
    """The path as the user sees it — relative to the vault root when it is inside it."""
    try:
        return path.relative_to(base_dir).as_posix()
    except ValueError:
        return path.as_posix()

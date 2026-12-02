"""MCP tool for removing derived vault state."""

from __future__ import annotations

from typing import Any

from kompend.core.paths import vault_paths
from kompend.core.purge import purge_vault, resolve_targets
from kompend.mcp.tools._helpers import ToolStatus


def wiki_purge(
    targets: list[str],
    wiki_dir: str | None = None,
    dry_run: bool = False,
    confirm: bool = False,
) -> dict[str, Any]:
    """Remove the derived vault state the named targets describe.

    Args:
        targets: The layers to remove — "sources", "cache", "pages", "embeddings", "memory", "logs" or "all".
        wiki_dir: The vault directory. Defaults to the configured vault.
        dry_run: Report the plan without removing anything.
        confirm: Confirm the removal. Without it a purge only reports its plan.

    Returns:
        The plan and what was removed. Sources, attachments, configuration and
        the agent notebook are never touched.
    """
    try:
        selected = resolve_targets(targets)
    except ValueError as exc:
        return {"status": ToolStatus.ERROR, "message": str(exc)}
    if not selected:
        return {"status": ToolStatus.ERROR, "message": "no purge target selected"}
    if not dry_run and not confirm:
        return {
            "status": ToolStatus.ERROR,
            "message": "refusing to purge without confirm=True — call with dry_run=True first to see the plan",
        }
    try:
        vault = vault_paths(wiki_dir)
        result = purge_vault(vault.base_dir, selected, dry_run=dry_run)
    except Exception as exc:
        return {"status": ToolStatus.ERROR, "message": str(exc)}
    names = ", ".join(target.value for target in result.targets)
    kept = [f"{path}: {reason}" for path, reason in result.kept]
    return {
        "status": ToolStatus.ERROR if kept else ToolStatus.OK,
        "message": (
            f"{'Purge plan (dry run)' if result.dry_run else 'Purged'}: {names}" if not kept else f"Purged: {names} — {len(kept)} path(s) could not be removed"
        ),
        "targets": [target.value for target in result.targets],
        "dry_run": result.dry_run,
        "tables": list(result.plan.tables),
        "cleared_tables": dict(result.cleared_tables),
        "removed_paths": [str(path) for path in result.removed_paths],
        "removed_pages": [str(path) for path in result.removed_pages],
        "kept": kept,
        "notes": list(result.notes),
    }

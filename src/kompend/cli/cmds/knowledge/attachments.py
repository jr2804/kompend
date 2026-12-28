"""The ``kompend attachments`` command group.

Sub-commands
------------

* ``kompend attachments add``    — register an attachment for a source.
* ``kompend attachments remove`` — remove (tombstone) a registered attachment.
* ``kompend attachments list``   — list registered attachments.
* ``kompend attachments verify`` — read-only check (orphan dirs, missing files); no compile needed.
* ``kompend attachments adopt``  — register orphaned files on disk (compile-hook adoption).
* ``kompend attachments migrate`` — merge/rename a legacy slug directory and rewrite its references.

``att`` is a registered alias for ``attachments`` (e.g. ``kompend att add``).
Cyclopts requires a sub-app's name to equal the command it is registered
under, so the group is built twice by :func:`build_attachments_app`.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from binaryornot.check import is_binary
from cyclopts import App

from kompend.cli.args import (
    AttachmentAll,
    AttachmentEmbed,
    AttachmentFile,
    AttachmentForce,
    AttachmentIngestible,
    AttachmentLegacySlug,
    AttachmentListAll,
    AttachmentListSource,
    AttachmentLiveSlug,
    AttachmentPath,
    AttachmentPathOptional,
    AttachmentSource,
)
from kompend.cli.settings import (
    build_cli_overrides,
    vault_paths_from_ctx,
)
from kompend.core.config import resolve_config
from kompend.core.models.attachments import (
    IMAGE_EXTENSIONS,
    Attachment,
    AttachmentManifest,
    adopt_orphan_attachments,
    compute_content_digest,
)
from kompend.core.paths import attachment_slug
from kompend.core.pipeline.attachment_migrate import migrate_attachment_slug
from kompend.lint.structural import orphan_attachment_dirs
from kompend.logging import get_console

_HELP = "Manage source attachments (supplementary files)."


def build_attachments_app(name: str) -> App:
    """Build the ``attachments`` group under ``name`` (``attachments`` or ``att``)."""
    group = App(name=name, help=_HELP)
    group.command(add_attachment, name="add")
    group.command(remove_attachment, name="remove")
    group.command(ingest_attachment, name="ingest")
    group.command(no_ingest_attachment, name="no-ingest")
    group.command(list_attachments, name="list")
    group.command(verify_attachments, name="verify")
    group.command(adopt_attachments, name="adopt")
    group.command(migrate_attachments, name="migrate")
    return group


def add_attachment(
    source: AttachmentSource,
    attachment_file: AttachmentFile,
    *,
    ingest: AttachmentIngestible = False,
    embed: AttachmentEmbed = None,
) -> None:
    """Register an attachment for a source.

    The attachment file is copied to ``attachments/<source-slug>/`` and
    recorded in the ``attachment_manifest`` table of ``.kompend/kompend.db``.
    """
    vp = vault_paths_from_ctx()
    console = get_console()

    # ── Validate source ────────────────────────────────────────────────
    source_file = Path(source)
    source_stem = source_file.stem  # e.g., "report" from "papers/report.pdf"
    slug = attachment_slug(source)

    # ── Validate attachment file ───────────────────────────────────────
    if not attachment_file.exists():
        console.print(f"[red]Error:[/red] Attachment file not found: {attachment_file}")
        raise SystemExit(1)

    if attachment_file.is_dir():
        console.print(f"[red]Error:[/red] Attachment must be a file, not a directory: {attachment_file}")
        raise SystemExit(1)

    ext = attachment_file.suffix.lower()

    # ── If --ingest, require a text file (or VLM-captionable image) ────
    if ingest and ext not in IMAGE_EXTENSIONS and is_binary(str(attachment_file)):
        console.print(
            f"[red]Error:[/red] Cannot ingest '{attachment_file.name}': binary files are not ingestible. "
            "Only text files (any extension) and images (via VLM) can be ingested."
        )
        raise SystemExit(1)

    # ── Warn about VLM requirement for images ──────────────────────────
    if ingest and ext in IMAGE_EXTENSIONS:
        console.print(f"[yellow]Note:[/yellow] '{ext}' files require VLM for captioning. Will be skipped at compile if VLM is not configured.")

    # ── Create attachment directory and copy file ──────────────────────
    attachment_dir = vp.source_attachments_dir(slug)
    attachment_dir.mkdir(parents=True, exist_ok=True)
    dest = attachment_dir / attachment_file.name

    if dest.exists():
        console.print(f"[yellow]Warning:[/yellow] Attachment already exists at {dest}, overwriting.")

    shutil.copy2(attachment_file, dest)

    # ── Record in manifest ─────────────────────────────────────────────
    manifest = AttachmentManifest(vp.attachments_manifest_file)
    relative_file = f"{slug}/{attachment_file.name}"
    att = Attachment(
        path=relative_file,
        source=source_stem,
        ingestible=ingest,
        embed=embed,
        content_digest=compute_content_digest(dest.read_bytes()),
    )
    manifest.append(att)

    console.print(f"[green]Registered attachment:[/green] {relative_file}")
    if ingest:
        console.print("  → ingestible (will be processed during compile)")
    if embed is not None:
        label = "embed" if embed else "no-embed"
        console.print(f"  → {label} (overrides global config)")


def remove_attachment(attachment_file: AttachmentPath) -> None:
    """Remove (tombstone) a registered attachment.

    The manifest entry is marked as deleted. The file on disk is NOT
    removed — use ``rm`` manually if needed.
    """
    vp = vault_paths_from_ctx()
    console = get_console()

    manifest = AttachmentManifest(vp.attachments_manifest_file)
    existing = manifest.read_all()

    # ── Resolve path (support bare filename) ───────────────────────────
    resolved_file = attachment_file
    if "/" not in attachment_file and "\\" not in attachment_file:
        # Bare filename — find matching entry
        matches = [p for p in existing if Path(p).name == attachment_file]
        if len(matches) == 1:
            resolved_file = matches[0]
        elif len(matches) > 1:
            console.print(f"[yellow]Multiple matches for '{attachment_file}':[/yellow]")
            for m in matches:
                console.print(f"  {m}")
            console.print("Use the full path (e.g., 'slug/filename') to disambiguate.")
            raise SystemExit(1)

    if resolved_file not in existing:
        console.print(f"[red]Error:[/red] Attachment not found: {resolved_file}")
        raise SystemExit(1)

    if manifest.remove(resolved_file):
        console.print(f"[green]Removed attachment:[/green] {resolved_file}")
    else:
        console.print(f"[red]Error:[/red] Failed to remove attachment: {resolved_file}")
        raise SystemExit(1)


def ingest_attachment(
    attachment_file: AttachmentPathOptional = None,
    *,
    all_attachments: AttachmentAll = False,
) -> None:
    """Mark attachment(s) as ingestible (processed during compile).

    Independent of the global ``attachments.ingest_adopted`` gate: this
    sets the per-attachment manifest flag. Compile ingests only when the
    manifest flag AND the global gate are both true.

    Examples:
        kompend attachments ingest report/photo.jpg
        kompend attachments ingest --all
    """
    _set_ingestible(attachment_file, all_attachments, ingestible=True)


def no_ingest_attachment(
    attachment_file: AttachmentPathOptional = None,
    *,
    all_attachments: AttachmentAll = False,
) -> None:
    """Mark attachment(s) as NOT ingestible (skipped during compile).

    Independent of the global ``attachments.ingest_adopted`` gate: this
    sets the per-attachment manifest flag. Compile ingests only when the
    manifest flag AND the global gate are both true.

    Examples:
        kompend attachments no-ingest report/photo.jpg
        kompend attachments no-ingest --all
    """
    _set_ingestible(attachment_file, all_attachments, ingestible=False)


def list_attachments(*, source: AttachmentListSource = None, show_all: AttachmentListAll = False) -> None:
    """List registered attachments."""
    vp = vault_paths_from_ctx()
    console = get_console()

    manifest = AttachmentManifest(vp.attachments_manifest_file)

    if not manifest.exists():
        console.print("No attachments registered.")
        return

    entries = list(manifest.read_all(include_deleted=show_all).values())

    if source:
        entries = [e for e in entries if e.source == source]

    if not entries:
        label = f" for source '{source}'" if source else ""
        console.print(f"No attachments{label}.")
        return

    # ── Display table ──────────────────────────────────────────────────
    console.print(f"[bold]Attachments ({len(entries)}):[/bold]")
    for att in entries:
        status_parts = []
        if att.deleted:
            status_parts.append("[red]deleted[/red]")
        else:
            if att.ingestible:
                status_parts.append("[green]ingestible[/green]")
            if att.embed is True:
                status_parts.append("[blue]embed[/blue]")
            elif att.embed is False:
                status_parts.append("[dim]no-embed[/dim]")
            else:
                status_parts.append("[dim]embed=inherit[/dim]")
        status = " | ".join(status_parts)
        console.print(f"  {att.path:<40} [{att.source}] {status}")


def verify_attachments() -> None:
    """Check attachments against sources and disk (read-only; no compile needed).

    Reports two findings separately: attachment directories whose slug matches
    no source in ``sources/``, and manifest rows whose file is absent on disk.
    Exits 1 when anything is found, 0 when clean.
    """
    vp = vault_paths_from_ctx()
    console = get_console()

    orphans = orphan_attachment_dirs(vp.base_dir, vp.sources_dir)
    manifest = AttachmentManifest(vp.attachments_manifest_file)
    missing = [att.path for att in manifest.read_all().values() if not (vp.attachments_dir / att.path).is_file()]

    if not orphans and not missing:
        console.print("[green]Attachments OK.[/green]")
        return

    if orphans:
        console.print(f"[yellow]Orphan attachment(s) ({len(orphans)})[/yellow] — slug matches no source:")
        for rel in orphans:
            console.print(f"  {rel}")
    if missing:
        console.print(f"[yellow]Missing file(s) ({len(missing)})[/yellow] — manifest row has no file on disk:")
        for rel in missing:
            console.print(f"  {rel}")
    console.print(f"\n{len(orphans)} orphan attachment(s), {len(missing)} missing file(s)")
    raise SystemExit(1)


def adopt_attachments() -> None:
    """Register orphaned attachment files on disk (same adoption the compile hook runs).

    Idempotent: a second run adopts nothing. Whether adopted files become
    ingestible follows ``attachments.ingest_adopted`` from config.
    """
    vp = vault_paths_from_ctx()
    console = get_console()
    cfg = resolve_config(base_dir=vp.base_dir, cli_overrides=build_cli_overrides())

    adopted = adopt_orphan_attachments(vp.base_dir, ingest_adopted=bool(cfg.kompend.attachments.ingest_adopted))
    if not adopted:
        console.print("Nothing to adopt.")
        return

    console.print(f"[green]Adopted {len(adopted)} attachment(s):[/green]")
    for att in adopted:
        flag = " [ingestible]" if att.ingestible else ""
        console.print(f"  {att.path}{flag}")


def migrate_attachments(
    legacy_slug: AttachmentLegacySlug,
    live_slug: AttachmentLiveSlug,
    *,
    force: AttachmentForce = False,
) -> None:
    """Merge or rename a legacy attachment slug directory and rewrite its links.

    Rewrites bundle references, cached node metadata and manifest rows. Refuses
    a live or existing target slug unless --force is passed.
    """
    vp = vault_paths_from_ctx()
    console = get_console()
    try:
        result = migrate_attachment_slug(vp.base_dir, legacy_slug, live_slug, force=force)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise SystemExit(1) from exc
    console.print(f"[green]Migrated attachments/{result.legacy_slug} -> attachments/{result.live_slug}:[/green]")
    console.print(f"  {len(result.moved_files)} file(s), {result.bytes_moved} bytes moved; {result.duplicate_files} duplicate(s) removed")
    console.print(
        f"  rewrote {result.rewritten_bundle_files} bundle file(s), {result.rewritten_nodes} cached node(s), {result.rewritten_manifest_rows} manifest row(s)"
    )


def _set_ingestible(attachment_file: str | None, all_attachments: bool, *, ingestible: bool) -> None:
    """Shared implementation for ``ingest`` / ``no-ingest``."""
    vp = vault_paths_from_ctx()
    console = get_console()

    manifest = AttachmentManifest(vp.attachments_manifest_file)
    existing = manifest.read_all()
    if not existing:
        console.print("No attachments registered.")
        raise SystemExit(1)

    if all_attachments:
        targets = list(existing)
    else:
        if not attachment_file:
            console.print("[red]Error:[/red] Provide an attachment path or use --all.")
            raise SystemExit(1)
        resolved = attachment_file
        if "/" not in attachment_file and "\\" not in attachment_file:
            matches = [p for p in existing if Path(p).name == attachment_file]
            if len(matches) == 1:
                resolved = matches[0]
            elif len(matches) > 1:
                console.print(f"[yellow]Multiple matches for '{attachment_file}':[/yellow]")
                for m in matches:
                    console.print(f"  {m}")
                console.print("Use the full path (e.g., 'slug/filename') to disambiguate.")
                raise SystemExit(1)
        if resolved not in existing:
            console.print(f"[red]Error:[/red] Attachment not found: {resolved}")
            raise SystemExit(1)
        targets = [resolved]

    verb = "ingestible" if ingestible else "not ingestible"
    for path in targets:
        manifest.set_ingestible(path, ingestible)
        console.print(f"  {path:<40} -> {verb}")
    console.print(f"[green]Marked {len(targets)} attachment(s) {verb}.[/green]")


attachments_app = build_attachments_app("attachments")
att_app = build_attachments_app("att")

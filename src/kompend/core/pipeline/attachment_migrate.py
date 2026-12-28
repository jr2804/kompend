"""Migrate an attachment slug directory into a target slug directory.

The repair unit for legacy attachment slugs: merge ``attachments/<legacy>/``
into ``attachments/<live>/`` (or rename to a new slug), move the files without
losing a collision, rewrite every bundle reference and attachment metadata
path, and re-key the attachment manifest rows. Refuses a live/existing target
unless *force* is set.
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from kompend.core.cache.wiki import write_wiki_cache
from kompend.core.models import load_cached_wiki
from kompend.core.models.attachments import (
    Attachment,
    AttachmentManifest,
    LiveSlugOutcome,
    live_attachment_slugs,
)
from kompend.core.paths import (
    ATTACHMENTS_DIR_NAME,
    VaultPaths,
    attachment_slugs_for_source,
    is_protected_source,
    safe_stem,
)
from kompend.logging import get_logger

_EMBED_RE = re.compile(r"(!\[\[)([^\]|]+)(?:\|([^\]]+))?(\]\])")

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class AttachmentMigration:
    """What one slug migration changed."""

    legacy_slug: str
    live_slug: str
    moved_files: tuple[str, ...]
    duplicate_files: int
    bytes_moved: int
    rewritten_bundle_files: int
    rewritten_nodes: int
    rewritten_manifest_rows: int


def migrate_attachment_slug(
    base_dir: Path,
    legacy_slug: str,
    live_slug: str,
    *,
    force: bool = False,
) -> AttachmentMigration:
    """Merge/rename ``attachments/<legacy_slug>`` into ``attachments/<live_slug>``.

    A live source slug or an existing target directory requires *force*; a
    differing same-named file is preserved under a unique name rather than
    overwritten, while a byte-identical duplicate is removed.
    """
    _validate_slug(legacy_slug, "legacy")
    _validate_slug(live_slug, "live")
    if legacy_slug == live_slug:
        raise ValueError("legacy and live attachment slugs are identical")

    vp = VaultPaths(base_dir)
    legacy_dir = vp.attachments_dir / legacy_slug
    target_dir = vp.attachments_dir / live_slug
    if not legacy_dir.is_dir():
        raise FileNotFoundError(f"Attachment directory '{legacy_slug}' does not exist")

    liveness = live_attachment_slugs(vp.sources_dir)
    if not force and (liveness.outcome(live_slug) is not LiveSlugOutcome.DEAD or target_dir.exists()):
        raise FileExistsError(f"Target slug '{live_slug}' is live or its directory already exists; pass --force to merge into it")
    if target_dir.exists() and not target_dir.is_dir():
        raise FileExistsError(f"Target attachment path '{live_slug}' is not a directory")

    file_map, duplicate_files, bytes_moved = _move_files(legacy_dir, target_dir)
    _remove_empty_tree(legacy_dir)

    att_map = {f"{legacy_slug}/{old}": f"{live_slug}/{new}" for old, new in file_map.items()}
    replacements = _build_replacements(legacy_slug, live_slug, att_map)
    rewritten_bundle = _rewrite_bundle(vp.output_dir, replacements, att_map, legacy_slug, live_slug)
    rewritten_nodes = _rewrite_wiki_nodes(base_dir, replacements, att_map, legacy_slug, live_slug)
    rewritten_manifest = _rewrite_manifest(vp, legacy_slug, live_slug, file_map)

    return AttachmentMigration(
        legacy_slug=legacy_slug,
        live_slug=live_slug,
        moved_files=tuple(f"{live_slug}/{new}" for new in sorted(file_map.values())),
        duplicate_files=duplicate_files,
        bytes_moved=bytes_moved,
        rewritten_bundle_files=rewritten_bundle,
        rewritten_nodes=rewritten_nodes,
        rewritten_manifest_rows=rewritten_manifest,
    )


def _validate_slug(slug: str, label: str) -> None:
    """Reject an empty slug or one that escapes the attachments directory."""
    if not slug or slug in {".", ".."} or "/" in slug or "\\" in slug:
        raise ValueError(f"Invalid {label} attachment slug: {slug!r}")


def _move_files(legacy_dir: Path, target_dir: Path) -> tuple[dict[str, str], int, int]:
    """Move every file into *target_dir*; return (rel map, duplicates, bytes moved)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    file_map: dict[str, str] = {}
    duplicates = 0
    bytes_moved = 0
    for src in sorted(legacy_dir.rglob("*")):
        if not src.is_file():
            continue
        rel = src.relative_to(legacy_dir).as_posix()
        dest = target_dir / rel
        if dest.exists():
            if dest.is_file() and dest.read_bytes() == src.read_bytes():
                src.unlink()
                file_map[rel] = rel
                duplicates += 1
                continue
            dest = _unique_file(target_dir, rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        bytes_moved += src.stat().st_size
        shutil.move(str(src), str(dest))
        file_map[rel] = dest.relative_to(target_dir).as_posix()
    return file_map, duplicates, bytes_moved


def _unique_file(target_dir: Path, rel: str) -> Path:
    """A free target path preserving *rel*'s parent, stem and suffix."""
    parsed = PurePosixPath(rel)
    parent = target_dir / parsed.parent
    for index in range(2, 10_000):
        candidate = parent / f"{parsed.stem}-{index}{parsed.suffix}"
        if not candidate.exists():
            return candidate
    raise FileExistsError(f"Could not find a unique name for attachments/{rel}")


def _remove_empty_tree(root: Path) -> None:
    """Remove *root* and its empty subdirectories deepest first."""
    if not root.is_dir():
        return
    for child in sorted((p for p in root.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
        if next(child.iterdir(), None) is None:
            child.rmdir()
    if next(root.iterdir(), None) is None:
        root.rmdir()


def _build_replacements(
    legacy_slug: str,
    live_slug: str,
    att_map: dict[str, str],
) -> list[tuple[str, str]]:
    """Longest-first path replacements for bundle text and node metadata."""
    replacements: list[tuple[str, str]] = []
    for old_att, new_att in sorted(att_map.items(), key=lambda item: len(item[0]), reverse=True):
        replacements.append((f"{ATTACHMENTS_DIR_NAME}/{old_att}", f"{ATTACHMENTS_DIR_NAME}/{new_att}"))
        replacements.append((old_att, new_att))
    replacements.append((f"{ATTACHMENTS_DIR_NAME}/{legacy_slug}/", f"{ATTACHMENTS_DIR_NAME}/{live_slug}/"))
    replacements.append((f"{legacy_slug}/", f"{live_slug}/"))
    return replacements


def _rewrite_bundle(
    output_dir: Path,
    replacements: list[tuple[str, str]],
    att_map: dict[str, str],
    legacy_slug: str,
    live_slug: str,
) -> int:
    """Rewrite every markdown file in the output bundle; return changed count."""
    if not output_dir.is_dir():
        return 0
    changed = 0
    for path in sorted(output_dir.rglob("*.md")):
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning("Cannot read bundle page %s while migrating attachments: %s", path, exc)
            continue
        updated = _rewrite_text(text, replacements, att_map, legacy_slug, live_slug)
        if updated != text:
            path.write_text(updated, encoding="utf-8")
            changed += 1
    return changed


def _rewrite_wiki_nodes(
    base_dir: Path,
    replacements: list[tuple[str, str]],
    att_map: dict[str, str],
    legacy_slug: str,
    live_slug: str,
) -> int:
    """Rewrite wiki-cache node content and attachment metadata paths."""
    wiki = load_cached_wiki(base_dir)
    if wiki is None:
        return 0
    changed = 0
    for node in wiki.nodes:
        content = node.content or ""
        updated_content = _rewrite_text(content, replacements, att_map, legacy_slug, live_slug)
        updated_metadata = _rewrite_metadata(node.metadata, replacements, att_map, legacy_slug, live_slug)
        if updated_content != content or updated_metadata != node.metadata:
            node.content = updated_content
            node.metadata = updated_metadata
            changed += 1
    if changed:
        write_wiki_cache(wiki, base_dir)
    return changed


def _rewrite_metadata(
    value: Any,
    replacements: list[tuple[str, str]],
    att_map: dict[str, str],
    legacy_slug: str,
    live_slug: str,
) -> Any:
    """Rewrite attachment paths inside nested node metadata."""
    if isinstance(value, str):
        return _rewrite_text(value, replacements, att_map, legacy_slug, live_slug)
    if isinstance(value, list):
        return [_rewrite_metadata(item, replacements, att_map, legacy_slug, live_slug) for item in value]
    if isinstance(value, dict):
        return {key: _rewrite_metadata(item, replacements, att_map, legacy_slug, live_slug) for key, item in value.items()}
    return value


def _rewrite_text(
    text: str,
    replacements: list[tuple[str, str]],
    att_map: dict[str, str],
    legacy_slug: str,
    live_slug: str,
) -> str:
    """Rewrite embeds and attachment paths in one markdown/metadata string."""

    def _embed(match: re.Match[str]) -> str:
        raw = match.group(2).strip()
        prefix = f"{ATTACHMENTS_DIR_NAME}/"
        has_prefix = raw.startswith(prefix)
        body = raw[len(prefix) :] if has_prefix else raw
        new_body = att_map.get(body)
        if new_body is None and body.startswith(f"{legacy_slug}/"):
            new_body = f"{live_slug}/{body[len(legacy_slug) + 1 :]}"
        if new_body is None:
            new_body = body
        alias = f"|{match.group(3)}" if match.group(3) is not None else ""
        return f"{match.group(1)}{prefix if has_prefix else ''}{new_body}{alias}{match.group(4)}"

    updated = _EMBED_RE.sub(_embed, text)
    for old, new in replacements:
        if old in updated:
            updated = updated.replace(old, new)
    return updated


def _rewrite_manifest(
    vp: VaultPaths,
    legacy_slug: str,
    live_slug: str,
    file_map: dict[str, str],
) -> int:
    """Re-key active manifest rows under the new slug, tombstoning old paths."""
    manifest = AttachmentManifest(vp.attachments_manifest_file)
    entries = manifest.read_all()
    source_stem = _source_stem_for_slug(vp.sources_dir, live_slug)
    changed = 0
    for old_path, att in entries.items():
        if not old_path.startswith(f"{legacy_slug}/"):
            continue
        rel = old_path[len(legacy_slug) + 1 :]
        new_rel = file_map.get(rel, rel)
        manifest.append(
            Attachment(
                path=f"{live_slug}/{new_rel}",
                source=source_stem or att.source,
                ingestible=att.ingestible,
                embed=att.embed,
                content_digest=att.content_digest,
                registered_at=att.registered_at,
            )
        )
        manifest.remove(old_path)
        changed += 1
    return changed


def _source_stem_for_slug(sources_dir: Path, slug: str) -> str | None:
    """The source stem whose attachment slugs include *slug*, if any."""
    if not sources_dir.is_dir():
        return None
    for path in sorted(sources_dir.rglob("*")):
        if not path.is_file() or is_protected_source(path, sources_dir):
            continue
        rel = path.relative_to(sources_dir)
        if slug in attachment_slugs_for_source(rel):
            return safe_stem(rel)
    return None

"""Structural lint family: the attachments tree.

Owns the two rules that inspect ``attachments/`` on disk — files nobody
links to (``unreferenced-attachments``) and files whose slug matches no
live source (``orphan-attachments``) — plus the two public helpers that
answer the same questions outside the lint run (``kompend attachments
verify`` shares :func:`orphan_attachment_dirs`, so the slug logic has one
implementation).

Both rules are destructive: their ``fix()`` deletes files and tombstones
the manifest row, and the lint runner gates them behind its
``--fix-destructive`` opt-in.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import ClassVar, Final, cast

from markdown_it import MarkdownIt

from kompend.core.models import CompiledWiki
from kompend.core.models.attachments import AttachmentManifest, LiveSlugOutcome, live_attachment_slugs
from kompend.core.paths import ATTACHMENTS_DIR_NAME, DEFAULT_SOURCES_DIR_NAME, KOMP_DIR, VaultPaths, rel_to_vault
from kompend.core.pipeline.state import TierStateStore
from kompend.lint.base import BaseLintRule, LintDetails, LintResult, LintRuleOutcome, Severity
from kompend.lint.details import LintField
from kompend.logging import get_logger

#: The markdown reader behind :func:`_link_targets`. ``commonmark`` resolves
#: inline destinations (with titles and balanced parentheses), angle-bracket
#: destinations and reference definitions; ``html`` keeps raw HTML as its own
#: tokens so ``<img src>`` / ``<a href>`` stay readable. Fenced and inline code
#: never produce a link token, so a documentation example cannot protect a
#: file the wiki no longer shows.
_MARKDOWN = MarkdownIt("commonmark", {"html": True})

#: Vault-root directory names the page scan never descends into: tool state,
#: the sources tree (its ``.md`` files are inputs, not pages) and the
#: attachments tree itself.
_UNSCANNED_ROOT_DIRS: Final[frozenset[str]] = frozenset({KOMP_DIR, DEFAULT_SOURCES_DIR_NAME, ATTACHMENTS_DIR_NAME})

#: ``src``/``href`` inside a raw HTML tag, double-, single- or unquoted.
_HTML_TARGET_RE = re.compile(
    r"""\b(?:src|href)\s*=\s*(?:"(?P<double>[^"]*)"|'(?P<single>[^']*)'|(?P<bare>[^\s"'=<>`]+))""",
    re.IGNORECASE,
)

logger = get_logger(__name__)


class _CacheMatch(StrEnum):
    """What comparing an attachment with its cached extraction proved."""

    COPY = "copy"
    NOT_A_COPY = "not-a-copy"
    #: The comparison itself failed; nothing is known about the file.
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class OrphanDirStats:
    """One dead-slug attachment directory with its reclaimable bytes."""

    directory: str
    files: tuple[str, ...]
    file_count: int
    size_bytes: int
    dead_since: str | None


@dataclass(frozen=True, slots=True)
class _PageLinks:
    """What one pass over the written pages found.

    ``unreadable`` holds the vault-relative paths of pages that could not be
    decoded. Their links are unknown, not absent: a page nobody can read may
    link any attachment, so no destructive decision may rest on this scan
    while the tuple is non-empty.
    """

    referenced: frozenset[str]
    unreadable: tuple[str, ...]


class UnreferencedAttachmentsRule(BaseLintRule):
    """Detect published media in a live source directory that no page references.

    The vault writer copies every referenced figure out of ``.kompend/`` into
    ``attachments/<source-slug>/`` (markdown-only invariant). Nothing removes
    those copies when a page is rewritten to reference fewer images or when a
    page that referenced them is gone, so a live source directory keeps copies
    the wiki no longer shows. (A directory whose slug maps to no source at all
    is :class:`OrphanAttachmentsRule`'s territory — this rule skips those, so
    the two never report the same file.)

    A file is prunable only when it is byte-identical to an extracted image in
    ``.kompend/cache/images/``, the copy source. That keeps the rule lossless: it
    deletes only what a later compile can recreate, and never a file a user
    placed there (whose bytes came from somewhere else — hand-added, or written
    by an earlier run whose cache entry is gone). Auto-adoption registers writer
    copies in the manifest too, so the manifest row is consulted only for
    tombstoning what gets deleted, never for the decision.
    """

    name = "unreferenced-attachments"
    description = "Published media in a live source directory that no page references"

    #: Deletes files on disk — same opt-in contract as
    #: :class:`OrphanAttachmentsRule`.
    destructive: ClassVar[bool] = True

    def check(self, wiki: CompiledWiki, *, sources_dir: str | None = None) -> list[LintResult]:
        if sources_dir is None:
            return [LintResult(rule=self.name, outcome=LintRuleOutcome.SKIP, message="No sources directory provided")]

        base_dir = Path(sources_dir).parent
        vp = VaultPaths(base_dir)
        if not vp.attachments_dir.is_dir():
            return [LintResult(rule=self.name, outcome=LintRuleOutcome.SKIP, message="No attachments directory")]

        unreadable = _unreadable_pages(base_dir)
        if unreadable:
            # A page nobody can read may link any attachment, so this run cannot
            # tell a stale copy from a used one. Deleting on that guess is how a
            # wiki loses a figure: report the pages and delete nothing.
            return [
                LintResult(
                    rule=self.name,
                    outcome=LintRuleOutcome.SKIP,
                    severity=Severity.WARNING,
                    message=(
                        f"No attachment was deleted: {len(unreadable)} page(s) could not be read, so their links "
                        "are unknown (fix the encoding and rerun the lint)"
                    ),
                    details={LintField.UNREADABLE_PAGES: list(unreadable)},
                )
            ]

        stale = unreferenced_attachment_files(base_dir)
        if not stale:
            return [LintResult(rule=self.name, outcome=LintRuleOutcome.PASS, message="No unreferenced attachments")]
        return [
            LintResult(
                rule=self.name,
                outcome=LintRuleOutcome.FAIL,
                severity=Severity.WARNING,
                message=(f"Unreferenced attachment '{rel}' — no page links it (recompile after a page change, or delete it with --fix-destructive)"),
                details={LintField.ATTACHMENT_FILE: Path(rel)},
            )
            for rel in stale
        ]

    def fix(
        self,
        wiki: CompiledWiki,
        results: list[LintResult],
        *,
        sources_dir: str | None = None,
    ) -> list[LintResult]:
        """Delete unreferenced, unregistered attachment files (destructive).

        Mirrors :meth:`OrphanAttachmentsRule.fix`: the lint runner's
        ``--fix-destructive`` opt-in is the only trigger, and a failure leaves
        the result FAIL with the error recorded. Empty slug directories are
        pruned afterwards.

        The directory comes from the ``sources_dir`` the caller names, never
        from an earlier :meth:`check` — a fix must act on the vault the scan
        it is answering looked at. ``None`` (no sources directory in this run)
        leaves every finding untouched.
        """
        if not results or sources_dir is None:
            return list(results)

        base_dir = Path(sources_dir).parent
        vp = VaultPaths(base_dir)
        manifest = AttachmentManifest(vp.attachments_manifest_file)
        updated: list[LintResult] = []
        deleted = 0
        for r in results:
            if r.outcome != LintRuleOutcome.FAIL:
                updated.append(r)
                continue
            rel_file = r.details.get(LintField.ATTACHMENT_FILE)
            if rel_file is None:
                updated.append(r)
                continue
            abs_path = base_dir / rel_file
            rel_posix = rel_file.as_posix()
            try:
                if abs_path.is_file():
                    abs_path.unlink()
                    deleted += 1
                # Tombstone the manifest row (auto-adoption registered writer
                # copies too) so the manifest does not keep pointing at a file                # that is gone — the row keeps its history, marked deleted.
                manifest.remove(rel_posix)
                r.fix_applied = True
                r.message = f"Deleted unreferenced attachment '{rel_posix}'"
            except OSError as exc:
                logger.warning("Could not delete unreferenced attachment %s: %s", abs_path, exc)
                r.message = f"Could not delete unreferenced attachment '{rel_posix}': {exc}"
                r.details = cast("LintDetails", {**r.details, LintField.ERROR: str(exc)})
            updated.append(r)

        if deleted:
            logger.info("%s: deleted %d unreferenced attachment file(s)", self.name, deleted)
            _prune_empty_dirs(vp.attachments_dir)
        return updated


class OrphanAttachmentsRule(BaseLintRule):
    """Detect attachment files whose slug matches no source in the vault.

    Files under ``attachments/<slug>/`` whose slug is derivable from a live
    source are auto-adopted at compile start (manifest entry created, flags
    derived from config). Files whose slug matches NO source cannot be
    recovered by that pass — the parent source is gone or was renamed — so
    they are flagged here for manual intervention. ``--fix`` deletes them
    on disk + tombstones them in the ``attachment_manifest`` table (in ``.kompend/kompend.db``); the caller
    must opt in via the lint ``--fix`` flag.

    A file a page still links to is never an orphan, whatever its slug says.
    A vault carries slug forms from older kompend versions (the slug rule
    changed when sources moved into subdirectories), and the compiled pages
    still link those directories. The parent source is alive — only the
    directory name is history — so deleting the file would break the wiki.
    The rule keeps such files (reported as one PASS summary) and flags only
    the files no page links to.
    """

    name = "orphan-attachments"
    description = "Attachment files with no matching source (unrecoverable by auto-adoption)"

    #: Deletes files on disk — never auto-run by the post-compile lint or
    #: default ``kompend lint check``. Only an explicit ``fix_destructive``
    #: opt-in triggers deletion.
    destructive: ClassVar[bool] = True

    def check(self, wiki: CompiledWiki, *, sources_dir: str | None = None) -> list[LintResult]:
        results: list[LintResult] = []
        if sources_dir is None:
            results.append(LintResult(rule=self.name, outcome=LintRuleOutcome.SKIP, message="No sources directory provided"))
            return results

        base_dir = Path(sources_dir).parent
        vp = VaultPaths(base_dir)
        attachments_root = vp.attachments_dir
        if not attachments_root.is_dir():
            results.append(LintResult(rule=self.name, outcome=LintRuleOutcome.SKIP, message="No attachments directory"))
            return results

        # A compile must have run at least once — before that, orphan state
        # is meaningless (nothing was ever adoptable).
        if not TierStateStore(vp.compile_state_file).load().entries:
            results.append(LintResult(rule=self.name, outcome=LintRuleOutcome.SKIP, message="No compile state — run compile first"))
            return results

        sources_root = Path(sources_dir)
        orphans = orphan_attachment_dirs(base_dir, sources_root)
        # A page link outranks the slug: the file is in use even when its
        # directory name comes from an older slug rule. A page nobody can read
        # may link any of them, so nothing is flagged while one is unreadable.
        pages = _scan_pages(base_dir)
        if pages.unreadable:
            results.append(
                LintResult(
                    rule=self.name,
                    outcome=LintRuleOutcome.SKIP,
                    severity=Severity.WARNING,
                    message=(
                        f"No orphan was reported: {len(pages.unreadable)} page(s) could not be read, so their "
                        "links are unknown (fix the encoding and rerun the lint)"
                    ),
                    details={LintField.UNREADABLE_PAGES: list(pages.unreadable)},
                )
            )
            return results
        referenced = set(pages.referenced)
        linked = [rel for rel in orphans if rel in referenced]
        orphans = [rel for rel in orphans if rel not in referenced]

        kept_note = (
            f" — {len(linked)} attachment file(s) in legacy slug directories are still linked from the wiki "
            "and were kept (migrate the links before deleting the directories)"
            if linked
            else ""
        )

        if orphans:
            stats = _group_orphan_dirs(base_dir, orphans)
            total_bytes = sum(stat.size_bytes for stat in stats)
            for stat in stats:
                results.append(
                    LintResult(
                        rule=self.name,
                        outcome=LintRuleOutcome.FAIL,
                        severity=Severity.WARNING,
                        message=(
                            f"Orphaned attachment directory '{stat.directory}' — {stat.file_count} file(s), "
                            f"{stat.size_bytes} bytes; slug matches no source in sources/ "
                            "(re-add the source, migrate it, or delete it with --fix-destructive)"
                        ),
                        details={
                            LintField.ATTACHMENT_DIR: Path(stat.directory),
                            LintField.FILE_COUNT: stat.file_count,
                            LintField.BYTES: stat.size_bytes,
                            LintField.TOTAL_BYTES: total_bytes,
                            LintField.DEAD_SINCE: stat.dead_since,
                            LintField.FILES: list(stat.files),
                        },
                    )
                )
            if linked:
                results.append(
                    LintResult(
                        rule=self.name,
                        outcome=LintRuleOutcome.PASS,
                        message=(
                            f"{len(linked)} attachment file(s) in legacy slug directories are still linked "
                            "from the wiki and were kept — migrate the links before deleting the directories"
                        ),
                        details={LintField.KEPT_LINKED: len(linked)},
                    )
                )
        else:
            results.append(
                LintResult(
                    rule=self.name,
                    outcome=LintRuleOutcome.PASS,
                    message=f"No orphaned attachments{kept_note}",
                    details={LintField.KEPT_LINKED: len(linked)} if linked else {},
                )
            )
        return results

    def fix(
        self,
        wiki: CompiledWiki,
        results: list[LintResult],
        *,
        sources_dir: str | None = None,
    ) -> list[LintResult]:
        """Delete orphan attachment files from disk + tombstone in the manifest.

        Destructive. Each FAIL result becomes a removed file + a tombstone
        entry in the ``attachment_manifest`` table (in ``.kompend/kompend.db``). Empty slug directories are
        also removed after their last file is deleted. Failures (permission
        errors, missing manifest) leave the result outcome FAIL but record
        the error in ``details["error"]`` and log at WARNING.

        The lint runner's ``--fix`` flag is the user's opt-in to this
        destructive action. There is no dry-run.

        The directory comes from the ``sources_dir`` the caller names, never
        from an earlier :meth:`check` — a fix must act on the vault the scan
        it is answering looked at, even when this process has scanned another
        vault since. ``None`` (no sources directory in this run) leaves every
        finding untouched.
        """
        if not results or sources_dir is None:
            return list(results)

        base_dir = Path(sources_dir).parent
        vp = VaultPaths(base_dir)
        manifest = AttachmentManifest(vp.attachments_manifest_file)

        updated: list[LintResult] = []
        for r in results:
            if r.outcome != LintRuleOutcome.FAIL:
                updated.append(r)
                continue
            rel_dir = r.details.get(LintField.ATTACHMENT_DIR)
            if rel_dir is not None:
                listed = r.details.get(LintField.FILES)
                if listed:
                    rel_files = [str(item) for item in listed]
                else:
                    abs_dir = base_dir / rel_dir
                    rel_files = [p.relative_to(base_dir).as_posix() for p in sorted(abs_dir.rglob("*")) if p.is_file()] if abs_dir.is_dir() else []
            else:
                rel_file = r.details.get(LintField.ATTACHMENT_FILE)
                if rel_file is None:
                    updated.append(r)
                    continue
                rel_files = [rel_file.as_posix()]
            errors: list[str] = []
            deleted: list[str] = []
            for rel_posix in rel_files:
                abs_path = base_dir / rel_posix
                try:
                    if abs_path.is_file():
                        abs_path.unlink()
                    manifest.remove(rel_posix)
                    deleted.append(rel_posix)
                except OSError as exc:
                    logger.warning("Could not delete orphan attachment %s: %s", abs_path, exc)
                    errors.append(f"{rel_posix}: {exc}")
            if errors:
                r.message = f"Could not delete orphan attachment '{rel_dir.as_posix() if rel_dir is not None else rel_files[0]}': {'; '.join(errors)}"
                r.details = cast("LintDetails", {**r.details, LintField.ERROR: "; ".join(errors)})
            else:
                r.fix_applied = True
                if rel_dir is not None:
                    directory = rel_dir.as_posix()
                    r.message = f"Deleted orphan attachment directory '{directory}' ({len(deleted)} file(s))"
                    logger.info("%s: deleted orphan attachment directory: %s (%d file(s))", self.name, directory, len(deleted))
                else:
                    rel_posix = rel_files[0]
                    r.message = f"Deleted orphan attachment '{rel_posix}' (was unrecoverable)"
                    logger.info("%s: deleted orphan attachment: %s", self.name, rel_posix)
            updated.append(r)

        if vp.attachments_dir.is_dir():
            _prune_empty_dirs(vp.attachments_dir)
        return updated


#: The rules this family contributes to the structural registry.
ATTACHMENT_RULES: tuple[BaseLintRule, ...] = (
    OrphanAttachmentsRule(),
    UnreferencedAttachmentsRule(),
)


def unreferenced_attachment_files(base_dir: Path) -> list[str]:
    """Vault-relative regenerable media in live source dirs that no page links.

    Page links are the source of truth (markdown-first invariant): a file the
    written pages do not reference is not part of the wiki. Only directories
    whose slug matches a live source are considered — dead slugs are
    :class:`OrphanAttachmentsRule`'s job — and only files byte-identical to an
    extracted image (:func:`_compare_with_cached_extraction`), so nothing the wiki cannot
    recreate is ever reported.

    Returns nothing when a page could not be read: an unreadable page may link
    any of these files, so the question is unanswered rather than answered
    "no". :meth:`UnreferencedAttachmentsRule.check` reports those pages.
    """
    vp = VaultPaths(base_dir)
    if not vp.attachments_dir.is_dir():
        return []

    links = _scan_pages(base_dir)
    if links.unreadable:
        return []
    referenced = set(links.referenced)
    liveness = live_attachment_slugs(vp.sources_dir)
    cache_dir = vp.images_dir

    stale: list[str] = []
    for path in sorted(vp.attachments_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(base_dir).as_posix()
        slug = path.relative_to(vp.attachments_dir).as_posix().split("/", 1)[0]
        if liveness.outcome(slug) is not LiveSlugOutcome.LIVE:
            continue  # orphan-attachments owns dead slugs, protected ones are never pruned
        if rel in referenced:
            continue
        if _compare_with_cached_extraction(path, cache_dir) is not _CacheMatch.COPY:
            continue  # not a provable regenerable copy — leave it alone
        stale.append(rel)
    return stale


def orphan_attachment_dir_stats(base_dir: Path, sources_dir: Path) -> list[OrphanDirStats]:
    """Dead-slug attachment directories with file counts and reclaimable bytes.

    A directory is listed only when every file in it is an orphan no page links
    to; files kept by a page link are excluded, matching the rule's fix action.
    An unreadable page leaves the answer unknown, so no directory is listed.
    """
    orphans = orphan_attachment_dirs(base_dir, sources_dir)
    pages = _scan_pages(base_dir)
    if pages.unreadable:
        return []
    referenced = set(pages.referenced)
    return _group_orphan_dirs(base_dir, [rel for rel in orphans if rel not in referenced])


def orphan_attachment_dirs(base_dir: Path, sources_dir: Path) -> list[str]:
    """Attachment files whose directory slug matches no live source.

    Returns **vault-relative** paths (``attachments/<slug>/<file>``). Shared by
    :class:`OrphanAttachmentsRule` and ``kompend attachments verify`` so the slug
    logic has exactly one implementation — and that implementation is
    :func:`kompend.core.models.attachments.live_attachment_slugs`, which auto-
    adoption calls too. A slug that belongs only to a source under a protected
    subdir of ``sources/`` (:func:`is_protected_source`) is **not** an orphan:
    the capture/learn lifecycle owns that note, so its attachments are neither
    deleted here nor pruned by :class:`UnreferencedAttachmentsRule`. Matches
    both slug forms (full relative path and bare filename) — see
    :func:`attachment_slugs_for_source`.
    """
    attachments_root = VaultPaths(base_dir).attachments_dir
    if not attachments_root.is_dir():
        return []

    liveness = live_attachment_slugs(sources_dir)

    orphans: list[str] = []
    for slug_dir in sorted(attachments_root.iterdir()):
        if not slug_dir.is_dir() or liveness.outcome(slug_dir.name) is not LiveSlugOutcome.DEAD:
            continue
        for f in sorted(slug_dir.rglob("*")):
            if f.is_file():
                orphans.append(f.relative_to(base_dir).as_posix())
    return orphans


def _group_orphan_dirs(base_dir: Path, orphans: list[str]) -> list[OrphanDirStats]:
    """Group vault-relative orphan files by their top-level slug directory."""
    groups: dict[str, list[str]] = {}
    for rel in orphans:
        parts = PurePosixPath(rel).parts
        directory = f"{parts[0]}/{parts[1]}" if len(parts) >= 2 else rel
        groups.setdefault(directory, []).append(rel)
    stats: list[OrphanDirStats] = []
    for directory in sorted(groups):
        files = tuple(sorted(groups[directory]))
        sizes: list[int] = []
        mtimes: list[float] = []
        for rel in files:
            try:
                info = (base_dir / rel).stat()
            except OSError as exc:
                logger.warning("Cannot stat orphan attachment %s: %s", rel, exc)
                continue
            sizes.append(info.st_size)
            mtimes.append(info.st_mtime)
        dead_since = datetime.fromtimestamp(max(mtimes), UTC).isoformat(timespec="seconds") if mtimes else None
        stats.append(
            OrphanDirStats(
                directory=directory,
                files=files,
                file_count=len(files),
                size_bytes=sum(sizes),
                dead_since=dead_since,
            )
        )
    return stats


def _live_attachment_slugs(base_dir: Path) -> set[str]:
    """Slugs of every live source — the shared liveness answer, for the rule."""
    return set(live_attachment_slugs(VaultPaths(base_dir).sources_dir).live)


def _compare_with_cached_extraction(path: Path, cache_dir: Path) -> _CacheMatch:
    """Is *path* a byte-identical copy of an image the parser extracted?

    Compares content, not just the name: same-named files diverge when a source
    is re-parsed, and a re-parse invalidates the copy anyway. Cheap enough —
    the caller only asks about files no page references.

    The three answers are distinct on purpose. An I/O failure on either side is
    ``UNKNOWN``, not ``NOT_A_COPY``: the caller is a destructive rule, and a
    file it cannot read is a file it cannot prove expendable. Both outcomes
    keep the file, but only ``UNKNOWN`` says why anyone should care.
    """
    original = cache_dir / path.name
    try:
        if not original.is_file() or original.stat().st_size != path.stat().st_size:
            return _CacheMatch.NOT_A_COPY
        return _CacheMatch.COPY if original.read_bytes() == path.read_bytes() else _CacheMatch.NOT_A_COPY
    except OSError as exc:
        logger.warning("Cannot compare %s with its cached extraction, keeping it: %s", path, exc)
        return _CacheMatch.UNKNOWN


def _referenced_attachment_paths(base_dir: Path) -> set[str]:
    """Every vault-relative ``attachments/...`` path linked from a markdown file.

    Reads the written pages, not the in-memory graph: the writer rewrites image
    paths to relative links at write time, so only the files on disk show what
    the wiki actually references. Links resolve page-relative first (what the
    wiki writer emits) and vault-relative as a fallback (what an export uses).

    A page that cannot be decoded contributes nothing but is not pretended to be
    empty — :func:`_scan_pages` reports it, and every caller that deletes files
    checks that report first.
    """
    return set(_scan_pages(base_dir).referenced)


def _unreadable_pages(base_dir: Path) -> tuple[str, ...]:
    """The vault-relative paths of written pages that could not be decoded."""
    return _scan_pages(base_dir).unreadable


def _scan_pages(base_dir: Path) -> _PageLinks:
    """Scan the written pages once: the links they carry, and those unreadable."""
    referenced: set[str] = set()
    unreadable: list[str] = []
    for md in base_dir.rglob("*.md"):
        parts = md.relative_to(base_dir).parts[:-1]
        if any(part in _UNSCANNED_ROOT_DIRS for part in parts):
            continue
        try:
            text = md.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            # Not an I/O miss: the page exists and has content, this run just
            # cannot see it. Recorded, logged, and never read as "links nothing".
            rel = md.relative_to(base_dir).as_posix()
            unreadable.append(rel)
            logger.warning("Cannot decode page %s, its links are unknown: %s", rel, exc)
            continue
        except OSError as exc:
            rel = md.relative_to(base_dir).as_posix()
            unreadable.append(rel)
            logger.warning("Cannot read page %s, its links are unknown: %s", rel, exc)
            continue
        for raw in _link_targets(text):
            if "attachments/" not in raw:
                continue
            link = raw.strip().strip("<>").split("#", 1)[0]
            for candidate in (md.parent / link, base_dir / link):
                rel = _vault_relative(base_dir, candidate)
                if rel is not None:
                    referenced.add(rel)
    return _PageLinks(referenced=frozenset(referenced), unreadable=tuple(unreadable))


def _link_targets(text: str) -> list[str]:
    """The destination of every link, image and raw-HTML reference in *text*.

    Read with a markdown parser, not a pattern: the forms a hand-rolled reader
    got wrong (a link title, an angle-bracket destination, a reference
    definition, ``<img src>``) each used to resolve to nothing, so the figure
    behind them looked unreferenced and the destructive rules deleted a page's
    own media. Code spans and fences yield no link tokens here, so a
    documentation example cannot protect a file either.

    A link target may hold balanced parentheses — a figure named
    ``Perceptual_Objective_Listening_Quality_Assessment_(POLQA),_…jpg`` has
    them — and the parser resolves that case too.
    """
    targets: list[str] = []
    # The parser's plugin sandbox. It stays empty because no plugin is
    # registered, so it is typed by what the parser needs (a mutable mapping),
    # not by a payload shape this module would have to invent.
    env: dict[str, object] = {}
    for token in _MARKDOWN.parse(text, env):
        if token.type == "inline":
            for child in token.children or ():
                if child.type == "image" and child.attrGet("src"):
                    targets.append(str(child.attrGet("src")))
                elif child.type == "link_open" and child.attrGet("href"):
                    targets.append(str(child.attrGet("href")))
                elif child.type == "html_inline":
                    targets.extend(_html_targets(child.content))
        elif token.type == "html_block":
            targets.extend(_html_targets(token.content))
    # A reference definition authors the reference even before a link uses it:
    # the definition is page content, and the destructive rules must not delete
    # what the author declared.
    for definition in _declared_references(env):
        href = definition.get("href")
        if href:
            targets.append(str(href))
    return targets


def _declared_references(env: Mapping[str, object]) -> Iterator[Mapping[str, object]]:
    """The reference definitions the parser recorded while reading the page.

    The parser's environment is a loose plugin sandbox, so the entry is
    narrowed to the shape a definition has — a mapping — and anything else is
    skipped rather than trusted.
    """
    declared = env.get("references")
    if not isinstance(declared, Mapping):
        return
    for definition in declared.values():
        if isinstance(definition, Mapping):
            yield definition


def _html_targets(fragment: str) -> Iterator[str]:
    """The ``src``/``href`` values in one raw HTML fragment."""
    for match in _HTML_TARGET_RE.finditer(fragment):
        value = match.group("double") or match.group("single") or match.group("bare")
        if value:
            yield value


def _prune_empty_dirs(attachments_root: Path) -> None:
    """Remove directories left empty under ``attachments/`` (deepest first)."""
    for d in sorted((p for p in attachments_root.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
        _remove_empty_dir(d)


def _remove_empty_dir(path: Path) -> bool:
    """Remove *path* when it is empty; report whether it is gone.

    An empty directory nothing can delete (a lock, a permission, a handle held
    by an editor) is not a lint failure — the files it held were already
    deleted. It is a fact worth logging, because a directory that survives
    every run is a hint that something is watching it.
    """
    try:
        path.rmdir()
    except OSError as exc:
        logger.debug("Could not remove empty attachment directory %s: %s", path, exc)
        return False
    return True


def _vault_relative(base_dir: Path, candidate: Path) -> str | None:
    """``candidate`` as a vault-relative posix path, or ``None`` when outside.

    A link is written relative to the page, so the candidate usually still
    carries ``..`` segments. :func:`rel_to_vault` relativizes without
    collapsing them, so the loop below collapses them **lexically** on
    purpose: :meth:`Path.resolve` follows symlinks, and a symlinked figure
    inside ``attachments/`` would then resolve to a path outside the vault,
    answer ``None`` ("unknown"), and be deleted as unreferenced by the
    destructive rules. Lexically the link names a file in the vault, so it
    protects the file the page shows. Never swap this for a resolved path.

    A path that climbs out of the vault — or comes in already absolute, as an
    ``attachments/...`` href written by an export does — answers ``None``:
    unknown, not linkless, so the scan never records a foreign file as a
    reference.
    """
    rel = rel_to_vault(candidate, base_dir)
    if not rel or Path(rel).is_absolute():
        return None  # outside the vault — unknowable, not empty

    # Lexical collapse, never a resolved path: resolve() follows symlinks, so a
    # figure symlinked out of attachments/ would look unreferenced and be deleted.

    collapsed: list[str] = []
    for part in PurePosixPath(rel).parts:
        if part == "..":
            if not collapsed:
                return None  # climbed out of the vault
            collapsed.pop()
        elif part != ".":
            collapsed.append(part)
    return PurePosixPath(*collapsed).as_posix() if collapsed else None

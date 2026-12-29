"""Vault-writing algorithm for kompend output writers.

The vault-wide algorithm — one ``.md`` file per wiki node, stale-file clearing,
related-edge resolution, in-text citation rewriting, and the
references/index/log orchestration — is implemented exactly once here in
:class:`VaultWriter`.

OKF (Open Knowledge Format v0.2) frontmatter is the **unique, canonical
standard** every vault writer emits. The single markdown writer
(:class:`~kompend.output.markdown.MarkdownWriter`) is OKF-compliant and uses
portable relative links — no Obsidian-only syntax.

The pieces that are not the vault algorithm are mixed in, one concern each:
:class:`~kompend.output.page.OkfPageMixin` (how one page is written),
:class:`~kompend.output.page_paths.PageLayoutMixin` (which folder a page lands
in), :class:`~kompend.output.surfaces.GeneratedSurfaceMixin` (per-source
summaries, ``references.md``, ``quality.md``).

Subclasses fill in the rendering hooks that differ by format:

- :meth:`_wiki_to_documents` — build the ``Document`` list (frontmatter, etc.)
- :meth:`_render_document` — render one page (body already citation-rewritten)
- :meth:`_write_index` — root index page
- :meth:`_write_log` — bundle log page
"""

from __future__ import annotations

import re
import shutil
from abc import abstractmethod
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Final

from kompend.core.config._configs import DisplayConfig, OutputConfig
from kompend.core.models import CompiledWiki, GraphEdge, ImageRef, MetadataField, image_source_key
from kompend.core.models.metadata import meta_str_dict
from kompend.core.paths import (
    ATTACHMENTS_DIR_NAME,
    DEFAULT_OUTPUT_DIR_NAME,
    DEFAULT_SOURCES_DIR_NAME,
    INDEX_FILE,
    KOMP_DIR,
    LOG_FILE,
    attachment_slug,
)
from kompend.core.pipeline.references import ReferenceStore
from kompend.logging import get_logger
from kompend.output.base import BaseOutputWriter
from kompend.output.frontmatter import OKF_VERSION
from kompend.output.models import Document
from kompend.output.page import (
    OkfPageMixin,
    WikilinkResolution,
    WikilinkResolutionVia,
    check_reference_integrity,
    convert_wikilinks,
    relativize,
)
from kompend.output.page_paths import ASSET_FOLDER, PageLayoutMixin, bundle_path, is_asset_stub, node_bundle_path, page_stem
from kompend.output.reference_links import rewrite_citation_links
from kompend.output.surfaces import GeneratedSurfaceMixin

# OKF spec version every vault writer targets.
__all__ = ["OKF_VERSION"]

#: A markdown image whose target may name a cached figure: ``![alt](target)``
#: or ``![alt](<target>)``, with an optional title carried through. The anchor
#: is the cache path *shape* (a figure file name is machine-generated and holds
#: no spaces or parentheses), never "any markdown link": a general pattern is
#: what made the attachment reader mis-resolve titles, angle brackets and
#: balanced parentheses, so link resolution parses (`lint/AGENTS.md`). A target
#: is rewritten only when it resolves into ``.kompend/``; everything else is
#: returned verbatim.
_CACHED_IMAGE_REF: Final[re.Pattern[str]] = re.compile(r"!\[(?P<alt>[^\]]*)\]\(\s*(?P<target><[^>]*>|[^)\s]+)(?P<rest>[^)]*)\)")

logger = get_logger(__name__)


class VaultWriter(OkfPageMixin, PageLayoutMixin, GeneratedSurfaceMixin, BaseOutputWriter):
    """Base class for writers that emit a vault of ``.md`` files.

    Subclasses fill in the rendering hooks that differ between flavors; the
    shared vault algorithm lives here so it is written exactly once. The
    frontmatter is already uniform — see :meth:`okf_frontmatter`.
    """

    def __init__(
        self,
        *,
        max_related_links: int | None = None,
        description_max_chars: int | None = None,
        references_file: Path | None = None,
        assets_file: Path | None = None,
        base_dir: Path | None = None,
        output_dir_name: str = DEFAULT_OUTPUT_DIR_NAME,
        **kwargs: Any,
    ) -> None:
        """Create a vault writer.

        ``max_related_links`` and ``description_max_chars`` default to the
        config values (``output.max_related_links``,
        ``display.description_max_chars``); callers that hold a resolved
        config pass them explicitly.
        """
        super().__init__(**kwargs)
        self.max_related_links = max_related_links if max_related_links is not None else OutputConfig().max_related_links
        self.description_max_chars = description_max_chars if description_max_chars is not None else DisplayConfig().description_max_chars
        self._references_file = references_file
        self._assets_file = assets_file
        self._base_dir = base_dir
        self._output_dir_name = output_dir_name

    def write(self, wiki: CompiledWiki, output_dir: Path) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        self._apply_write_time_gate(wiki)
        docs = self._wiki_to_documents(wiki)
        return self._write_vault(docs, wiki, output_dir)

    def write_pages(
        self,
        wiki: CompiledWiki,
        output_dir: Path,
        node_ids: Iterable[str],
        *,
        write_missing: bool = False,
        refresh_index: bool = False,
    ) -> list[Path]:
        """Write only the pages for *node_ids* without clearing the vault.

        Used by incremental passes (lint remediation and fix persistence): the
        untouched pages, references.md, summaries, quality and log stay
        byte-identical. *write_missing* also materialises nodes whose page file
        does not exist yet; *refresh_index* rewrites index.md from the full
        document set. The writer options, including the resolved references
        path, come from the same construction point as a full compile pass.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        self._apply_write_time_gate(wiki)
        docs = self._wiki_to_documents(wiki)
        ref_store = ReferenceStore(self._references_file) if self._references_file is not None else None
        written = self._write_documents(
            docs,
            wiki,
            output_dir,
            selected_slugs=set(node_ids),
            write_missing=write_missing,
            ref_store=ref_store,
        )
        if refresh_index:
            self._write_index(docs, output_dir, wiki)
        return written

    def portablize_images(
        self,
        images: list[ImageRef],
        provenance: list[str],
        folder: str,
    ) -> list[ImageRef]:
        """Copy ``.kompend/``-internal images into ``attachments/`` and rewrite paths.

        Markdown-only invariant: wiki pages must never reference ``.kompend/``
        (the cache is derived state and may be absent). Any embedded image
        living under ``.kompend/`` is copied to
        ``attachments/<source-slug>/<filename>`` and the reference rewritten to
        a link relative to the page's *folder*. Images outside ``.kompend/`` and
        data URIs pass through unchanged. Requires ``base_dir``; without it
        nothing is rewritten.

        The slug comes from the image's own ``source_file`` matched against the
        page provenance — never from the provenance string itself. Provenance
        is agent-reported and frequently names something that is not a source
        (a venue, a product): slugging it made a directory per invented label
        and filled each with the same copied figures. Images whose source
        matches no provenance entry are dropped, so an unattributable figure
        cannot leave a ``.kompend/`` link behind (the lint rule that enforces the
        invariant forbids one).

        A figure carrying ``attachment_owner`` (a split child's figure, whose
        attachments belong to the parent) is copied into the OWNER's directory
        instead of the matched entry's. The child is a virtual source: no file
        under ``sources/`` backs it, so ``attachments/<child-slug>/`` matches no
        live source and the orphan rule would delete it on the next
        ``lint --fix``, leaving the page with a dangling link. Attribution is
        untouched — the page still embeds the figure because its provenance
        names the child.
        """
        if self._base_dir is None or not images:
            return images
        base_dir = self._base_dir
        # Provenance entries arrive as bare stems ("report") or source-relative
        # paths ("sources/report.pdf"); attachment_slug() strips the sources/
        # prefix so both forms land on the same directory.
        prefix = f"{DEFAULT_SOURCES_DIR_NAME}/"
        prov_by_key: dict[str, str] = {}
        for entry in provenance:
            if not entry:
                continue
            bare = entry[len(prefix) :] if entry.startswith(prefix) else entry
            prov_by_key.setdefault(image_source_key(entry), bare)
        out: list[ImageRef] = []
        for img in images:
            raw = img.get("path", "")
            rel = self._kompend_relative(raw)
            if rel is None:
                out.append(img)
                continue
            src_file = base_dir / rel
            if not src_file.is_file():
                out.append(img)
                continue
            matched = prov_by_key.get(image_source_key(str(img.get(MetadataField.SOURCE_FILE, ""))))
            slug = attachment_slug(matched) if matched else ""
            if not slug:
                # No provenance entry names this image's source — drop it rather
                # than invent a directory or emit a .kompend/ link.
                logger.debug("Dropping image with no provenance match: %s", rel)
                continue
            owner = self._attachment_owner_rel(img, base_dir)
            if owner is not None:
                # The image belongs to a source that is not its own (a split
                # child's figure lives in the parent's directory): slug the
                # owner so the directory matches a live source and survives
                # the orphan rule.
                slug = attachment_slug(owner) or slug
            dest = base_dir / ATTACHMENTS_DIR_NAME / slug / src_file.name
            if not dest.exists() or dest.read_bytes() != src_file.read_bytes():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dest)
            target = Path(self._output_dir_name) / folder if folder else Path(self._output_dir_name)
            link = dest.relative_to(base_dir).relative_to(target, walk_up=True).as_posix()
            new_img = img.copy()
            new_img["path"] = link
            out.append(new_img)
        return out

    def portablize_body_images(self, body: str, provenance: list[str], folder: str) -> str:
        """Rewrite ``.kompend/`` image references written into a page body.

        A parsed document names its figures by their cache path, and the source
        text a generation pass reads carries that line; a model that copies it
        into a page leaves a link into derived state, which the markdown-only
        invariant forbids and which breaks the moment the cache is rebuilt or
        the vault is shared. A cache reference found in the body is copied into
        ``attachments/<source-slug>/`` and rewritten relative to the page's
        folder, exactly as a structured figure is (:meth:`portablize_images`).

        A reference whose file matches no provenance entry is dropped rather
        than left pointing into ``.kompend/``; anything outside the cache passes
        through unchanged. Requires ``base_dir``; without it nothing is
        rewritten.
        """
        if self._base_dir is None or KOMP_DIR not in body:
            return body
        base_dir = self._base_dir

        def rewrite(match: re.Match[str]) -> str:
            raw = match.group("target")
            target = raw[1:-1] if raw.startswith("<") and raw.endswith(">") else raw
            rel = self._kompend_relative(target)
            if rel is None:
                return match.group(0)
            src_file = base_dir / rel
            if not src_file.is_file():
                return match.group(0)
            slug = self._attachments_slug_for(src_file, provenance)
            if not slug:
                logger.warning("Dropping page image with no provenance match: %s", rel)
                return ""
            dest = base_dir / ATTACHMENTS_DIR_NAME / slug / src_file.name
            if not dest.exists() or dest.read_bytes() != src_file.read_bytes():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dest)
            page_dir = Path(self._output_dir_name) / folder if folder else Path(self._output_dir_name)
            link = dest.relative_to(base_dir).relative_to(page_dir, walk_up=True).as_posix()
            return f"![{match.group('alt')}]({link}{match.group('rest')})"

        return _CACHED_IMAGE_REF.sub(rewrite, body)

    def _write_vault(self, docs: list[Document], wiki: CompiledWiki, output_dir: Path) -> Path:
        """Write each document as a separate ``.md`` file, plus index/log pages."""
        # Clear stale compile output so the on-disk vault exactly reflects the
        # current CompiledWiki. Root ``*.md`` plus generated subfolders are
        # removed; user-authored subfolders (``_distilled/``, ``write/``) stay.
        # ``log.md`` is append-only history (Karpathy) and survives recompiles.
        for stale in output_dir.glob("*.md"):
            if stale.name != LOG_FILE:
                stale.unlink()
        for folder in {*self._KIND_FOLDERS.values(), ASSET_FOLDER}:
            sub = output_dir / folder
            if not sub.is_dir():
                continue
            # rglob, not glob: entity pages live in typed subfolders
            # (``entities/<type>/<slug>.md``), so a non-recursive sweep left
            # every stale page behind whenever the entity-type set changed —
            # producing orphaned pages with broken concept links, plus
            # duplicates when a type was renamed (``event/`` → ``conference/``).
            for stale in sub.rglob("*.md"):
                stale.unlink()
            # Prune typed subfolders left empty by the sweep so the vault does
            # not accumulate directories for entity types that no longer exist.
            # Deepest first, so nested empties collapse in one pass.
            for child in sorted((p for p in sub.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
                if next(child.iterdir(), None) is None:
                    child.rmdir()

        ref_store: ReferenceStore | None = None
        if self._references_file is not None:
            ref_store = ReferenceStore(self._references_file)
        self._write_documents(docs, wiki, output_dir, ref_store=ref_store)

        # References page is always generated — an empty bibliography is
        # information too (signals reference extraction found nothing).
        self._write_references_page(ref_store, output_dir, wiki)
        # Per-source summary pages (markdown-only invariant: per-source asset
        # inventory + citation mapping live in the wiki, not only in .kompend/).
        self._write_source_summaries(wiki, output_dir)
        # Verification summary (WiCER) — per-page claim table from
        # .kompend/verification.json; stays internal when no pass ran.
        self._write_quality_page(wiki, output_dir)

        self._write_index(docs, output_dir, wiki)
        self._write_log(output_dir, wiki)
        return output_dir / INDEX_FILE

    def _apply_write_time_gate(self, wiki: CompiledWiki) -> None:
        """Resolve wikilinks in node content before documents are built.

        The bundle on disk and the wiki cache must agree on what a finished
        page is: a target the learned alias map or the shared acceptance
        band resolves becomes a markdown link in the file AND in the content
        the next lint run reads (knox-qfg2). Targets nothing resolves stay
        raw for the lint error path. Every learned or fuzzy resolution is
        recorded and reported once per pass - never silent.
        """
        learned = meta_str_dict(wiki.metadata.get(MetadataField.WIKILINK_ALIASES))
        targets: dict[str, str] = {}
        for node in wiki.nodes:
            path = node_bundle_path(node)
            targets.setdefault(node.id, path)
            if node.title:
                targets.setdefault(node.title, path)
        resolutions: list[WikilinkResolution] = []
        for node in wiki.nodes:
            folder = ASSET_FOLDER if is_asset_stub(node) else self._folder_for_kind(node.node_type, str(node.metadata.get(MetadataField.ENTITY_TYPE) or ""))
            page_targets = {key: relativize(value, folder) for key, value in targets.items()} if folder else targets
            resolved = convert_wikilinks(node.content or "", page_targets, learned_aliases=learned, resolutions=resolutions)
            if resolved != node.content:
                node.content = resolved
        if resolutions:
            learned_count = sum(1 for resolution in resolutions if resolution.via == WikilinkResolutionVia.LEARNED)
            logger.info("Write-time wikilink gate: %d link(s) resolved (%d via learned aliases)", len(resolutions), learned_count)
            for resolution in resolutions:
                logger.debug("Wikilink [[%s]] -> %s via %s", resolution.target, resolution.path, resolution.alias)

    def _write_documents(
        self,
        docs: list[Document],
        wiki: CompiledWiki,
        output_dir: Path,
        *,
        selected_slugs: set[str] | None = None,
        write_missing: bool = False,
        ref_store: ReferenceStore | None = None,
    ) -> list[Path]:
        """Render and write node pages; *selected_slugs* limits the pass."""
        # slug/title -> bundle-relative path mapping for link rendering.
        # Paths are relative (no leading slash) so links stay portable.
        slug_targets: dict[str, str] = {}
        for doc in docs:
            folder = self._folder_for_doc(doc)
            path = bundle_path(folder, doc.page_slug)
            slug_targets[doc.page_slug] = path
            slug_targets[doc.title] = path

        # Asset stubs are link-islands: nothing relates to them, they relate to nothing.
        node_map = {doc.page_slug: doc.title for doc in docs if doc.page_slug and not doc.asset_page}

        related_edges = self._build_related_edges(wiki.edges, node_map)

        nodes_by_id = {node.id: node for node in wiki.nodes}
        citations_recorded = 0
        written: list[Path] = []
        integrity_issues: list[tuple[str, list[str]]] = []
        for doc in docs:
            folder = self._folder_for_doc(doc)
            target_dir = output_dir / folder if folder else output_dir
            filename = f"{page_stem(doc.page_slug)}.md"
            target = target_dir / filename
            if selected_slugs is not None and doc.page_slug not in selected_slugs and not (write_missing and not target.exists()):
                continue
            target_dir.mkdir(parents=True, exist_ok=True)

            # Rewrite in-text citation markers to reference links (shared),
            # page-relative so the fragment targets references.md. Store the
            # rewritten body on the node so lint validates the same text.
            body = doc.body
            if ref_store is not None:
                source_files = doc.frontmatter.get("source_files") or []
                if source_files:
                    body, recorded = self._rewrite_citations(body, source_files, ref_store, folder=folder)
                    citations_recorded += recorded
                    if body != doc.body and doc.page_slug in nodes_by_id:
                        nodes_by_id[doc.page_slug].content = body

            related = [] if doc.asset_page else related_edges.get(doc.page_slug, [])
            rendered = self._render_document(doc, body, related, wiki, slug_targets)
            issues = check_reference_integrity(rendered)
            if issues:
                integrity_issues.append((doc.page_slug, issues))
            target.write_text(rendered, encoding="utf-8")
            written.append(target)

        if integrity_issues:
            pages = ", ".join(slug for slug, _ in integrity_issues)
            logger.warning(
                "Write-time reference integrity: %d page(s) carry footnote/fragment issues left for lint: %s",
                len(integrity_issues),
                pages,
            )
            for slug, issues in integrity_issues:
                logger.debug("Reference integrity %s: %s", slug, "; ".join(issues))

        if ref_store is not None and citations_recorded:
            # One write for the whole pass: the markers are query and
            # bibliography metadata, and a per-page save would rewrite the
            # database once per page.
            ref_store.save()
        return written

    # --- Format-specific hooks (overridden by subclasses) -----------------

    @abstractmethod
    def _wiki_to_documents(self, wiki: CompiledWiki) -> list[Document]: ...

    @abstractmethod
    def _render_document(
        self,
        doc: Document,
        body: str,
        related: list[tuple[str, str, float | None]],
        wiki: CompiledWiki,
        slug_targets: dict[str, str],
    ) -> str: ...

    @abstractmethod
    def _write_index(self, docs: list[Document], output_dir: Path, wiki: CompiledWiki) -> None: ...

    @abstractmethod
    def _write_log(self, output_dir: Path, wiki: CompiledWiki) -> None:
        """Write the bundle log page (no-op for the wikilink variant)."""

    def _normalize_at_write_time(self, rendered: str) -> str:  # noqa: PLR6301 — hook overridden by markdown writers
        """Write-time markdown normalization hook (identity unless a format formats).

        Markdown writers override this with the same rumdl normalization the
        lint FORMAT step runs. Generated surfaces call :meth:`_write_surface`,
        so concept pages and surfaces share one write-time contract.
        """
        return rendered

    def _write_surface(self, path: Path, text: str) -> None:
        """Write generated surface text through the write-time normalizer."""
        path.write_text(self._normalize_at_write_time(text), encoding="utf-8")

    def _kompend_relative(self, raw: str) -> Path | None:
        """Return *raw* as a base_dir-relative path if it lives under ``.kompend/``."""
        if not raw or raw.startswith("data:") or self._base_dir is None:
            return None
        p = Path(raw)
        try:
            rel = p.relative_to(self._base_dir) if p.is_absolute() else p
        except ValueError:
            return None
        return rel if rel.parts and rel.parts[0] == KOMP_DIR else None

    @classmethod
    def _rewrite_citations(
        cls,
        body: str,
        source_files: list[str],
        store: ReferenceStore,
        *,
        folder: str = "",
    ) -> tuple[str, int]:
        """Rewrite a page's citation markers and record the resolved ones.

        A page drawn from one source uses that source's reference list, so
        numeric markers resolve by position. A page that combines several
        sources has no single numbering, so its numeric markers stay
        untouched; string keys and author-year markers still resolve across
        them.

        Returns the rewritten body and the number of references whose
        ``in_text_keys`` gained a marker.
        """
        keys: list[str] = []
        for source in source_files:
            for key in cls._candidate_source_keys([source], store):
                if store.get_source(key):
                    keys.append(key)
                    break
        keys = list(dict.fromkeys(keys))
        if not keys:
            return body, 0
        refs = [ref for key in keys for ref in store.get_source(key)]
        result = rewrite_citation_links(body, refs, allow_numeric=len(keys) == 1, folder=folder)
        return result.text, store.record_in_text_keys(result.keys_by_id())

    @staticmethod
    def _attachments_slug_for(image_file: Path, provenance: list[str]) -> str:
        """The ``attachments/`` directory a cached figure belongs to, or ``""``.

        The figure store names a file ``<safe source stem>__<digest><suffix>``,
        so the stem before ``__`` identifies the source the figure came from,
        while a page's provenance entries name its sources by path or bare
        stem. A split child (``packet#p005-009``) inherits its parent's figures,
        so the page-range suffix is stripped before matching - the owner rule
        :meth:`portablize_images` reads from ``attachment_owner``.
        """
        prefix = attachment_slug(image_file.stem.split("__", 1)[0])
        for entry in provenance:
            if not entry:
                continue
            path = Path(entry)
            bare = path.name if path.is_absolute() else entry
            bare = bare.removeprefix(f"{DEFAULT_SOURCES_DIR_NAME}/").split("#", 1)[0]
            slug = attachment_slug(bare)
            if slug == prefix:
                return slug
        return ""

    @staticmethod
    def _attachment_owner_rel(img: ImageRef, base_dir: Path) -> str | None:
        """The source path whose attachment directory owns *img*, if not its own.

        Only a figure from a split child carries an owner: the child is virtual
        (no file under ``sources/``), so the parent stamped into the chunk at
        split time is the source whose attachments the figure belongs to. The
        stamped value is absolute on the normal pipeline path (the parse stage
        restores the real source path) and relative when a caller partitions a
        document directly; both reduce to a ``sources/``-relative path here, so
        ``attachment_slug()`` derives the same directory from either shape.
        """
        raw = img.get("attachment_owner")
        if not isinstance(raw, str) or not raw:
            return None
        path = Path(raw)
        if path.is_absolute():
            try:
                path = path.relative_to(base_dir)
            except ValueError:
                # An owner outside the vault cannot own an attachments/
                # directory; its bare name still names a live source's slug.
                path = Path(path.name)
        prefix = f"{DEFAULT_SOURCES_DIR_NAME}/"
        text = path.as_posix()
        return text[len(prefix) :] if text.startswith(prefix) else text

    @staticmethod
    def _build_related_edges(
        edges: list[GraphEdge],
        node_map: dict[str, str],
    ) -> dict[str, list[tuple[str, str, float | None]]]:
        """Build a map of page slug -> sorted list of related page entries.

        Each entry is ``(target_title, relation_type, confidence)``. Typed
        relation edges carry their type and confidence; plain entity-reference
        edges are rendered without an annotation.
        """
        related: dict[str, dict[str, tuple[str, float | None]]] = {}
        for edge in edges:
            source = edge.get("source", "")
            target = edge.get("target", "")
            rel_type = edge.get("type", "")
            confidence = edge.get("confidence")
            confidence = float(confidence) if isinstance(confidence, (int, float)) else None

            for src, tgt in ((source, target), (target, source)):
                if not src or not tgt or src == tgt:
                    continue
                if src not in node_map or tgt not in node_map:
                    continue
                target_title = node_map[tgt]
                current = related.setdefault(src, {})
                # Prefer the highest-confidence annotation per target.
                prev = current.get(target_title)
                if prev is None or (confidence is not None and (prev[1] is None or confidence > prev[1])):
                    current[target_title] = (rel_type, confidence)

        result: dict[str, list[tuple[str, str, float | None]]] = {}
        for slug, targets in related.items():
            sorted_targets = sorted(
                targets.items(),
                key=lambda item: (item[1][1] if item[1][1] is not None else -1.0, item[0]),
                reverse=True,
            )
            result[slug] = [(title, rel_type, confidence) for title, (rel_type, confidence) in sorted_targets]
        return result

    @staticmethod
    def _candidate_source_keys(sources: list[str], store: ReferenceStore) -> list[str]:
        """Yield source keys likely to match store entries for the given sources.

        The store is keyed by full source paths (``sources/paper.pdf``); the
        frontmatter ``sources`` list contains stems (``paper``). We try
        multiple candidate formats against the store's actual keys.
        """
        store_keys = set(store.to_dict().keys())
        candidates: list[str] = []
        for src in sources:
            for candidate in (
                src,
                f"sources/{src}",
                f"sources/{src}.pdf",
                f"sources/{src}.md",
                f"sources/{src}.txt",
            ):
                if candidate in store_keys:
                    candidates.append(candidate)
            # Also check for partial matches (stem anywhere in key)
            for key in store_keys:
                if src and src in Path(key).stem:
                    candidates.append(key)
        return candidates

    @staticmethod
    def _embed_images(body: str, images: list[ImageRef]) -> str:
        """Embed image references into the document body.

        Each image dict should have:
        - ``path``: file path or base64 data URI
        - ``caption``: optional VLM-generated caption (used as alt text)
        - ``element_type``: "image" (for future extensibility)

        Images are appended after the body text with proper Markdown syntax.
        """
        lines: list[str] = [body.rstrip(), ""] if body.strip() else []

        for img in images:
            img_file = img.get("path", "")
            caption = img.get("caption", "")

            if not img_file:
                continue

            alt_text = caption or "image"
            lines.append(f"![{alt_text}]({img_file})")
            if caption:
                lines.append(f"*{caption}*")
            lines.append("")

        return "\n".join(lines)

"""Markdown output writer — OKF v0.2-compliant vault (default format).

Produces wiki output conformant with the Google Open Knowledge Format v0.2
spec: https://github.com/GoogleCloudPlatform/knowledge-catalog/blob/main/okf/SPEC.md

OKF is a **compliance spec**, not a separate format — this markdown writer is
the only markdown writer, and it is OKF-compliant by default.

Conformance (§11):
1. Every concept ``.md`` file has parseable YAML frontmatter.
2. Every frontmatter has a non-empty ``type`` field.
3. Reserved filenames (``index.md``, ``log.md``) follow §8/§9 structure when present.

What this writer emits:
- Frontmatter is the **canonical OKF v0.2 schema** built once by
  :meth:`VaultWriter.okf_frontmatter` (shared with every vault writer). It
  emits ``type``, ``title``, ``description``, ``tags``, ``status``,
  ``generated: {by, at}``, optional ``verified``, and structured ``sources``
  objects.
- Cross-links use bundle-relative paths: ``[Title](concepts/title.md)`` —
  portable Markdown that also renders in Obsidian (§6.1 recommends absolute
  links; relative is chosen for portability).
- Per-claim attribution uses markdown footnotes keyed to ``sources[].id``
  (§5.1): inline ``[sources/x.pdf]`` citations are rewritten to ``[^id]``
  references and the definitions are emitted at the foot of each page.
- ``index.md`` has grouped sections with descriptions (§8). Root index declares
  ``okf_version: "0.2"`` — the only frontmatter permitted in an index (§12).
- ``log.md`` follows OKF §9: date-grouped ``## YYYY-MM-DD`` headings,
  newest first; entries are ``- [HH:mm:ss] **Action**: prose`` list items
  that accumulate across recompiles, ingests, queries, and lint passes
  (never wiped).
- ``references.md`` is a ``type: Reference`` concept with a formatted bibliography.

Two modes:
- **Vault mode** (default): one ``.md`` per node. Concept pages are organized
  under ``concepts/``; the overview and index stay at root.
- **Single-file mode**: a single ``wiki.md`` containing all nodes as sections.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, ClassVar, override

from wenmode.nodes import Node, Paragraph, Text

from kompend.core.config import DisplayConfig, Flavor, OutputConfig
from kompend.core.config.rumdl import resolve_rumdl_config
from kompend.core.models import CompiledWiki, MetadataField
from kompend.core.models.enums import NodeType
from kompend.core.models.metadata import meta_int, meta_str, meta_str_list
from kompend.core.page_builder import PageBuilder, link
from kompend.core.paths import (
    ATTACHMENTS_DIR_NAME,
    DEFAULT_OUTPUT_DIR_NAME,
    INDEX_FILE,
    LOG_FILE,
    OVERVIEW_MD,
    QUALITY_FILE,
    REFERENCES_MD,
    SUMMARIES_SUBDIR,
    WIKI_MARKDOWN_FILE,
    VaultPaths,
)
from kompend.core.pipeline.assets import AssetStore
from kompend.core.pipeline.references import ReferenceStore
from kompend.core.text.rumdl import format_markdown_text
from kompend.core.utils.time import iso_local
from kompend.output.base import BaseOutputWriter
from kompend.output.frontmatter import okf_frontmatter_yaml as _okf_frontmatter
from kompend.output.models import Document
from kompend.output.page import (
    convert_wikilinks,
    format_asset_footnotes,
    format_source_footnotes,
    provenance_sources,
    relativize,
    rewrite_citations_to_footnotes,
    trust_events,
)
from kompend.output.page_paths import ASSET_FOLDER, is_asset_stub
from kompend.output.pages.log import append_log_entry
from kompend.output.renderer import DocumentRenderer
from kompend.output.vault import OKF_VERSION, VaultWriter


class MarkdownWriter(VaultWriter):
    """OKF v0.2-compliant vault writer (markdown, the default format).

    Implements the flavor-specific rendering hooks on top of
    :class:`VaultWriter`'s shared vault algorithm (stale-clearing, link
    resolution, citation rewriting, page orchestration). Frontmatter is the
    canonical OKF v0.2 schema from :meth:`VaultWriter.okf_frontmatter`.
    """

    name: ClassVar[str] = "markdown"

    def __init__(
        self,
        flavor: Flavor | None = None,
        frontmatter_defaults: dict[str, Any] | None = None,
        rumdl_config: Path | None = None,
        vault_mode: bool = True,
        max_related_links: int | None = None,
        description_max_chars: int | None = None,
        references_file: Path | None = None,
        assets_file: Path | None = None,
        base_dir: Path | None = None,
        output_dir_name: str = DEFAULT_OUTPUT_DIR_NAME,
    ) -> None:
        super().__init__(
            max_related_links=max_related_links,
            description_max_chars=description_max_chars,
            references_file=references_file,
            assets_file=assets_file,
            base_dir=base_dir,
            output_dir_name=output_dir_name,
            flavor=flavor,
        )
        self.frontmatter_defaults = frontmatter_defaults or {}
        self.renderer = DocumentRenderer(flavor=flavor, rumdl_config=rumdl_config)
        #: The vault's resolved rumdl config - write-time normalization runs
        #: the same one the lint FORMAT step runs (knox-qfg2).
        self._rumdl_config = rumdl_config
        self.vault_mode = vault_mode

    def write(self, wiki: CompiledWiki, output_dir: Path) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        self._apply_write_time_gate(wiki)

        docs = self._wiki_to_documents(wiki)

        if not self.vault_mode:
            markdown = self.renderer.render_all(docs, title=meta_str(wiki.metadata.get("title"), "Compiled Wiki"))
            output_file = output_dir / WIKI_MARKDOWN_FILE
            output_file.write_text(markdown, encoding="utf-8")
            return output_file

        return self._write_vault(docs, wiki, output_dir)

    def _load_ref_store(self) -> ReferenceStore | None:
        """Load the DB-backed reference store when a references path is set."""
        if self._references_file is not None:
            return ReferenceStore(self._references_file)
        return None

    @override
    def _wiki_to_documents(self, wiki: CompiledWiki) -> list[Document]:
        """Build Documents with canonical OKF v0.2 frontmatter.

        Structured ``sources`` are resolved from the :class:`ReferenceStore`;
        ``verified`` trust events are read from ``wiki.metadata`` when present.
        """
        docs: list[Document] = []
        compiled_at = iso_local()
        ref_store = self._load_ref_store()
        verified = trust_events(wiki.metadata.get("verified"))
        verification = self._load_verification()

        for node in wiki.nodes:
            sources = provenance_sources(node, ref_store)
            frontmatter = VaultWriter.okf_frontmatter(
                node,
                compiled_at,
                self.frontmatter_defaults,
                description_max_chars=self.description_max_chars,
                sources=sources or None,
                verified=verified,
            )
            # Per-page verification outcome (machine-readable, no body noise).
            if verification is not None:
                quality = VaultWriter.node_quality(verification, node.id)
                if quality:
                    frontmatter["verified_claims"] = f"{quality['supported']}/{quality['claims']}"
                    frontmatter["quality_score"] = quality["quality_score"]  # nocheck: OKF frontmatter key, not wiki metadata

            body = node.content or ""
            folder = ASSET_FOLDER if is_asset_stub(node) else self._folder_for_kind(node.node_type, str(node.metadata.get(MetadataField.ENTITY_TYPE) or ""))
            provenance = meta_str_list(node.metadata.get(MetadataField.PROVENANCE))
            # The source text names a figure by its cache path; a page that
            # copied that line would link into derived state. Rewrite before
            # the structured figures are appended, so no page references
            # .kompend/ - the markdown-only invariant.
            body = self.portablize_body_images(body, provenance, folder)
            images = node.metadata.get(MetadataField.IMAGES, [])
            if images:
                images = self.portablize_images(images, provenance, folder)
                body = self._embed_images(body, images)

            docs.append(
                Document(
                    title=node.title or "Untitled",
                    body=body,
                    frontmatter=frontmatter,
                    heading_level=meta_int(node.metadata.get("heading_level"), 1),
                    source_chunks=node.source_chunks,
                    page_slug=node.id,
                    node_type=node.node_type,
                    entity_subtype=(str(node.metadata.get(MetadataField.ENTITY_TYPE, "")) if node.node_type is NodeType.ENTITY else ""),
                    asset_page=is_asset_stub(node),
                ),
            )

        return docs

    @override
    def _render_document(
        self,
        doc: Document,
        body: str,
        related: list[tuple[str, str, float | None]],
        wiki: CompiledWiki,
        slug_targets: dict[str, str],
    ) -> str:
        """Render one page: frontmatter + body (relative links) + Related + footnotes."""
        rendered = _okf_frontmatter(doc.frontmatter)
        prefix = "#" * min(doc.heading_level, 6)
        rendered += f"{prefix} {doc.title}\n\n"

        # Link paths must be relative to THIS page's directory (a page inside
        # concepts/ links to ``x.md``, not ``concepts/x.md``).
        folder = self._folder_for_doc(doc)
        page_targets = {k: relativize(v, folder) for k, v in slug_targets.items()} if folder else slug_targets

        # Convert wikilinks to portable relative markdown links, then rewrite
        # inline source citations to footnote references (§5.1).
        body = convert_wikilinks(body, page_targets)
        sources = doc.frontmatter.get("sources") or []
        if sources:
            body = rewrite_citations_to_footnotes(body, sources)
        rendered += body
        if body and not body.endswith("\n"):
            rendered += "\n"

        # Related section with standard markdown links (not wikilinks).
        if related:
            rendered += "\n## Related\n\n"
            for title, rel_type, confidence in related[: self.max_related_links]:
                path = page_targets.get(title, "")
                link = f"[{title}]({path})" if path else title
                annotation = f" ({rel_type})" if rel_type else ""
                if confidence is not None:
                    annotation += f" — confidence {confidence:.2f}"
                rendered += f"- {link}{annotation}\n"

        if sources:
            footnotes = format_source_footnotes(rendered, sources)
            if footnotes:
                rendered += "\n" + footnotes

        # Asset footnotes: ¶ <id> references in body → [^<id>]: <summary>.
        asset_store: AssetStore | None = None
        if self._assets_file is not None:
            asset_store = AssetStore(self._assets_file)
        if asset_store:
            asset_footnotes = format_asset_footnotes(rendered, asset_store)
            if asset_footnotes:
                rendered += "\n" + asset_footnotes

        return self._normalize_at_write_time(rendered)

    @override
    def _normalize_at_write_time(self, rendered: str) -> str:
        """Run the lint FORMAT step's normalization before text hits disk.

        Same rumdl config and flavor the FORMAT step resolves, so
        MD009/MD012/MD022/MD047-class findings never regenerate per compile
        (knox-qfg2). Node pages call it from ``_render_document``; generated
        surfaces (references.md, index.md, log.md, summaries, quality.md) call
        it through :meth:`VaultWriter._write_surface`. A missing rumdl binary
        or a failed call leaves the text untouched
        (:func:`~kompend.core.text.rumdl.format_markdown_text` returns
        ``None``).
        """
        formatted = format_markdown_text(rendered, flavor=self.renderer.flavor, rumdl_config=self._rumdl_config)
        return rendered if formatted is None else formatted

    def _attachments_target(self, output_dir: Path) -> str | None:
        """Link from this index to the vault's ``attachments/``, or ``None``.

        The bundle index lives in *output_dir*; attachments live next to the
        vault root (``base_dir``, falling back to *output_dir*). The target is
        therefore location-derived — ``attachments/`` in a flat vault,
        ``../attachments/`` when the bundle is nested — and omitted entirely
        when the directory does not exist (a dead link is MD057).
        """
        base_dir = self._base_dir if self._base_dir is not None else output_dir
        attachments = base_dir / ATTACHMENTS_DIR_NAME
        if not attachments.is_dir():
            return None
        relative = Path(os.path.relpath(attachments, output_dir)).as_posix()
        return f"{relative}/"

    @override
    def _write_index(self, docs: list[Document], output_dir: Path, wiki: CompiledWiki) -> None:
        """Write ``index.md`` per §8: grouped sections with descriptions.

        Root index MAY declare ``okf_version`` in frontmatter (§12 exception).
        Group headings are ``##`` so the bundle keeps a single top-level H1.
        """
        by_type: dict[str, list[Document]] = {}
        for doc in docs:
            if doc.asset_page:
                continue  # asset stubs stay out of the catalog
            okf_type = doc.frontmatter.get("type", "Concept")
            by_type.setdefault(okf_type, []).append(doc)

        fm = f'---\nokf_version: "{OKF_VERSION}"\n---'
        b = PageBuilder()
        b.heading(1, meta_str(wiki.metadata.get("title"), "Knowledge Bundle"))

        for type_name in sorted(by_type):
            group = by_type[type_name]
            b.heading(2, type_name)
            entries: list[str | Node] = []
            for doc in sorted(group, key=lambda d: d.title):
                folder = self._folder_for_doc(doc)
                relative = f"{folder}/{doc.page_slug}.md" if folder else f"{doc.page_slug}.md"
                description = doc.frontmatter.get("description", "")  # nocheck: OKF frontmatter read
                if description:
                    item = Paragraph()
                    item.children.append(link(relative, doc.title))
                    item.children.append(Text(value=f" — {description}"))
                    entries.append(item)
                else:
                    entries.append(link(relative, doc.title))
            b.bullet_list(entries)

        # Generated surfaces beyond concept pages: summaries + references +
        # quality. Complete-catalog invariant: everything the wiki generates
        # is reachable from this index.
        summaries = sorted((output_dir / SUMMARIES_SUBDIR).glob("*.md")) if (output_dir / SUMMARIES_SUBDIR).is_dir() else []
        if summaries:
            b.heading(2, "Sources")
            b.bullet_list([link(f"summaries/{p.name}", p.stem) for p in summaries])
        surfaces: list[tuple[str, str]] = [(REFERENCES_MD, "Corpus sources + cited works not in corpus")]
        if (output_dir / QUALITY_FILE).exists():
            surfaces.append((QUALITY_FILE, "Claim verification summary (WiCER pass)"))
        if (output_dir / OVERVIEW_MD).exists():
            surfaces.append((OVERVIEW_MD, "Thematic overview of the corpus"))
        if (output_dir / LOG_FILE).exists():
            surfaces.append((LOG_FILE, "Append-only activity journal"))
        attachments_target = self._attachments_target(output_dir)
        if attachments_target is not None:
            surfaces.append((attachments_target, "Media & figures extracted from sources"))
        if surfaces:
            b.heading(2, "References & surfaces")
            b.bullet_list([Paragraph(children=[link(name, name), Text(value=f" — {desc}")]) for name, desc in surfaces])

        self._write_surface(output_dir / INDEX_FILE, fm + "\n\n" + b.render() + "\n")

    @override
    def _write_log(self, output_dir: Path, wiki: CompiledWiki) -> None:
        """Write ``log.md`` per OKF §9: ``## YYYY-MM-DD`` headings, newest first.

        Entries survive recompiles — the log is appended to, never wiped.
        """
        article_count = len(wiki.nodes)
        source_count = wiki.metadata.get(MetadataField.SOURCE_COUNT, 0)
        append_log_entry(
            output_dir / LOG_FILE,
            action="Creation",
            detail=f"Compiled {article_count} page(s) from {source_count} source(s).",
            normalize=self._normalize_at_write_time,
        )


def make_vault_writer(
    writer_cls: type[BaseOutputWriter],
    vp: VaultPaths,
    *,
    output: OutputConfig,
    display: DisplayConfig,
) -> BaseOutputWriter:
    """Build the configured writer class with the resolved vault writer options."""
    return writer_cls(vault_mode=True, **vault_writer_options(vp, output=output, display=display))


def make_markdown_writer(
    vp: VaultPaths,
    *,
    output: OutputConfig,
    display: DisplayConfig,
    vault_mode: bool = True,
) -> MarkdownWriter:
    """Build a MarkdownWriter from VaultPaths + resolved config."""
    options = vault_writer_options(vp, output=output, display=display)
    references_file = options.pop("references_file")
    return MarkdownWriter(vault_mode=vault_mode, references_file=references_file, **options)


def vault_writer_options(
    vp: VaultPaths,
    *,
    output: OutputConfig,
    display: DisplayConfig,
) -> dict[str, Any]:
    """Single construction point for vault writer options from VaultPaths + config.

    Every vault writer passes the resolved references and assets paths; a
    construction site cannot silently drop them.
    """
    return {
        "flavor": output.flavor,
        "frontmatter_defaults": output.frontmatter or {},
        "rumdl_config": resolve_rumdl_config(vp.base_dir, output.rumdl_config),
        "max_related_links": output.max_related_links,
        "description_max_chars": display.description_max_chars,
        "references_file": vp.references_file,
        "assets_file": vp.assets_file,
        "base_dir": vp.base_dir,
        "output_dir_name": vp.output_dir_name,
    }

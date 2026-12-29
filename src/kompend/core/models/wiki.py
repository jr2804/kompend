"""Compiled wiki graph models (Tier 4: Compilation output) and cache loading."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, NotRequired, TypedDict

import yaml
from pydantic import TypeAdapter, ValidationError
from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from kompend.core.models.elements import element_text
from kompend.core.models.enums import (
    EdgeType,
    MetadataField,
    NodeType,
    OkfField,
    WikiField,
    node_type_from_okf_type,
)
from kompend.core.models.metadata import meta_float, meta_int, meta_str
from kompend.core.paths import INDEX_FILE, LOG_FILE, REFERENCES_MD
from kompend.core.store import core_connection, open_store, vault_db_path
from kompend.core.store.tables import wiki_snapshot
from kompend.core.utils.time import iso_local
from kompend.types import JSONDict, JSONValue, MetadataValue

#: Discriminator values for the ``wiki_snapshot`` table. ``last`` is the
#: post-run snapshot (lint/capture/MCP); ``compiled`` is the tier-handoff
#: snapshot (Tier 3 -> Tier 4); ``progress`` is a periodic partial graph
#: written during generation for inspection/crash recovery only.
WIKI_SNAPSHOT_LAST: Final[str] = "last"
WIKI_SNAPSHOT_COMPILED: Final[str] = "compiled"
WIKI_SNAPSHOT_PROGRESS: Final[str] = "progress"

__all__ = [
    "WIKI_SNAPSHOT_COMPILED",
    "WIKI_SNAPSHOT_LAST",
    "WIKI_SNAPSHOT_PROGRESS",
    "CompiledWiki",
    "CrossReferenceIssue",
    "CrossReferenceResult",
    "GraphEdge",
    "TocEntry",
    "WikiNode",
    "load_cached_wiki",
    "load_wiki_from_files",
    "load_wiki_snapshot",
    "truncate_description",
    "write_wiki_snapshot_payload",
]

# Non-content pages that are not wiki nodes.
_SKIP_PAGES: Final[frozenset[str]] = frozenset({INDEX_FILE, LOG_FILE, REFERENCES_MD})

# Links: ``[title](path)`` and ``[[wikilink]]``.
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\.md\)")
_WIKILINK_RE = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")

#: A line that is only a markdown image: a figure, not prose. The description is
#: the first sentence of text, so an embed is skipped rather than published as
#: the page's summary (an image-first page used to describe itself by its path).
_IMAGE_ONLY_LINE_RE = re.compile(r"^!\[[^\]]*\]\([^)]*\)\s*$")


@dataclass
class CrossReferenceIssue:
    """A single consistency issue found by cross-reference checking."""

    issue_type: str  # "conflict", "unresolved", "contradiction"
    description: str
    entity: str = ""
    locations: list[str] = field(default_factory=list)


@dataclass
class CrossReferenceResult:
    """Output of Phase 3 cross-reference checking at data level."""

    issues: list[CrossReferenceIssue] = field(default_factory=list)
    entity_count: int = 0
    resolved_count: int = 0


@dataclass
class ExtractionStats:
    """Per-source extraction timing and counts metadata."""

    source: str = ""
    summary: str = ""
    duration_s: float = 0.0
    summary_chars: int = 0
    summary_words: int = 0
    entity_count: int = 0
    concept_count: int = 0
    tag_count: int = 0
    batches: int = 0

    @classmethod
    def from_mapping(cls, data: Mapping[str, MetadataValue]) -> ExtractionStats:
        """Build the stats from a metadata mapping, coercing the numbers."""
        return cls(
            source=meta_str(data.get("source")),
            summary=meta_str(data.get("summary")),
            duration_s=meta_float(data.get("duration_s")),
            summary_chars=meta_int(data.get("summary_chars")),
            summary_words=meta_int(data.get("summary_words")),
            entity_count=meta_int(data.get("entity_count")),
            concept_count=meta_int(data.get("concept_count")),
            tag_count=meta_int(data.get("tag_count")),
            batches=meta_int(data.get("batches")),
        )


@dataclass
class WikiNode:
    """A node in the compiled knowledge graph."""

    id: str
    title: str
    content: str
    node_type: NodeType
    source_chunks: list[str] | None = None
    structured_sections: dict[str, JSONValue] = field(default_factory=dict)
    metadata: dict[str, MetadataValue] = field(default_factory=dict)
    parent_id: str | None = None
    children_ids: list[str] = field(default_factory=list)
    depth: int = 0
    heading_chain: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        """Normalize the node type into the vocabulary.

        A node type is a :class:`NodeType`, never a bare string. The value
        also arrives from JSON payloads and cached snapshots, so the
        constructor normalizes whatever it is given; an empty kind is a bug
        and raises.
        """
        self.node_type = NodeType.of(self.node_type)

    @property
    def description(self) -> str:
        """One-line description: the first sentence of the first prose line.

        The single source of truth for a page's description — the OKF
        frontmatter writer and the vector store's embed text both read this, so
        retrieval and the written index summarise a page identically. Leading
        markdown headings are skipped (generated pages open with ``##``
        subheadings, so the description must be the first sentence of prose and
        not a heading fragment), media-only lines are skipped (a figure is not
        prose, and its path is not a summary), and ``[[wikilinks]]`` are reduced
        to their display text.

        The description is *not* length-capped here: the cap is a rendering
        decision (``display.description_max_chars``) and belongs to the
        writer, not to the model. Use :func:`truncate_description` to apply it.
        """
        content = element_text(self.content).strip()
        if not content:
            return ""
        for line in content.split("\n"):
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or _IMAGE_ONLY_LINE_RE.match(stripped):
                continue
            first_line = stripped
            break
        else:
            return ""
        text = _WIKILINK_RE.sub(lambda m: m.group(2) or m.group(1), first_line)
        # ponytail: heuristic sentence split — a boundary needs ". " +
        # capitalized/paren continuation, and pseudo-boundaries inside
        # identifiers like "Rec. P.863" are skipped when the next word itself
        # contains a period. Swap for a tokenizer if this ever misfires.
        desc = text
        for match in re.finditer(r"^(.+?[.!?])\s+(?=[A-Z(])", text):
            next_word = text[match.end() :].split(" ", 1)[0]
            if "." in next_word.rstrip(".,;:"):
                continue
            # Skip boundaries after initials — "John G. Beerends is ..." must
            # not truncate to "John G." (single-letter word before the dot).
            preceding = match.group(1).rstrip(".!?")
            last_word = preceding.split(" ")[-1].strip("(")
            if last_word and len(last_word) == 1:
                continue
            desc = match.group(1)
            break
        else:
            tail = re.match(r"^(.+?[.!?])\s*$", text)
            desc = tail.group(1) if tail else text
        return desc


@dataclass
class CompiledWiki:
    """Output of Tier 4: Compilation."""

    nodes: list[WikiNode]
    edges: list[GraphEdge]
    toc: list[TocEntry]
    quality_score: float = 0.0
    iteration: int = 0
    metadata: dict[str, MetadataValue] = field(default_factory=dict)


class GraphEdge(TypedDict):
    """Schema for one entry in ``CompiledWiki.edges``.

    ``entity`` is only present on ``entity_reference`` edges;
    ``confidence`` only on typed relation edges.
    """

    source: str
    target: str
    type: str
    entity: NotRequired[str]
    confidence: NotRequired[float]


class TocEntry(TypedDict):
    """Schema for one entry in ``CompiledWiki.toc``."""

    title: str
    id: str
    level: int


#: Row-validation adapters for the flat ``wiki_snapshot`` columns (store
#: boundary: a malformed row raises where it is read, wrapped with the
#: snapshot kind). The ``nodes``/``metadata`` columns cannot ride a
#: TypeAdapter until ``kompend.types`` declares ``MetadataValue``/
#: ``JSONValue`` as PEP 695 aliases — they are implicit recursive aliases,
#: which pydantic 2.14 refuses — so those columns validate by shape in
#: :func:`_snapshot_nodes` / :func:`_snapshot_metadata` instead.
_SNAPSHOT_EDGES_ADAPTER: Final = TypeAdapter(list[GraphEdge])
_SNAPSHOT_TOC_ADAPTER: Final = TypeAdapter(list[TocEntry])


def truncate_description(text: str, max_chars: int) -> str:
    """Shorten *text* to at most *max_chars* characters, cut at a word boundary.

    The length cap is a rendering decision (OKF frontmatter, index catalog)
    driven by ``display.description_max_chars`` — the model derives the
    description, the renderer decides how much of it fits. A limit of zero
    or less yields an empty description.
    """
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:") + "…"


def write_wiki_snapshot_payload(
    base_dir: Path,
    kind: str,
    *,
    nodes: Sequence[Mapping[str, object]],
    edges: Sequence[GraphEdge],
    toc: Sequence[TocEntry],
    quality_score: float,
    iteration: int,
    metadata: Mapping[str, MetadataValue],
) -> None:
    """Write a wiki snapshot to the ``wiki_snapshot`` table under *kind*.

    *nodes* are pre-shaped by the caller (the two writers rewrite paths
    differently). Loaded back via :func:`load_wiki_snapshot`.
    """
    with open_store(vault_db_path(base_dir)) as conn, core_connection(conn) as core:
        core.execute(
            sqlite_insert(wiki_snapshot)
            .values(
                kind=kind,
                nodes=json.dumps(nodes, default=str),
                edges=json.dumps(list(edges), default=str),
                toc=json.dumps(list(toc), default=str),
                quality_score=quality_score,
                iteration=iteration,
                metadata=json.dumps(dict(metadata), default=str),
                written_at=iso_local(),
            )
            .on_conflict_do_update(
                index_elements=[wiki_snapshot.c.kind],
                set_={
                    WikiField.NODES: json.dumps(nodes, default=str),
                    WikiField.EDGES: json.dumps(list(edges), default=str),
                    WikiField.TOC: json.dumps(list(toc), default=str),
                    WikiField.QUALITY_SCORE: quality_score,
                    WikiField.ITERATION: iteration,
                    WikiField.METADATA: json.dumps(dict(metadata), default=str),
                    "written_at": iso_local(),
                },
            )
        )


def load_cached_wiki(base_dir: Path) -> CompiledWiki | None:
    """Load the last compiled wiki from the on-disk cache.

    Args:
        base_dir: Project root directory (parent of the wiki output directory).

    Returns ``None`` if no cache exists (so callers can prompt the user to
    compile). A corrupt cache file is a bug — it raises so the real cause
    surfaces instead of producing a misleading "run compile first" message.
    Reconstructs nested ``WikiNode`` objects from their dict representation.
    """
    return load_wiki_snapshot(base_dir, WIKI_SNAPSHOT_LAST)


def load_wiki_snapshot(base_dir: Path, kind: str) -> CompiledWiki | None:
    """Load the wiki snapshot of *kind* from the store, or ``None`` on miss."""
    if not vault_db_path(base_dir).exists():
        return None
    with open_store(vault_db_path(base_dir)) as conn, core_connection(conn) as core:
        row = core.execute(
            select(
                wiki_snapshot.c.nodes,
                wiki_snapshot.c.edges,
                wiki_snapshot.c.toc,
                wiki_snapshot.c.quality_score,
                wiki_snapshot.c.iteration,
                wiki_snapshot.c.metadata,
            ).where(wiki_snapshot.c.kind == kind)
        ).fetchone()
    if row is None:
        return None
    try:
        nodes = _snapshot_nodes(json.loads(row.nodes))
        edges = _SNAPSHOT_EDGES_ADAPTER.validate_python(json.loads(row.edges))
        toc = _SNAPSHOT_TOC_ADAPTER.validate_python(json.loads(row.toc))
        metadata = _snapshot_metadata(json.loads(row.metadata))
    except (ValidationError, TypeError, KeyError, ValueError) as exc:
        raise ValueError(f"Corrupt wiki snapshot {kind!r} at {vault_db_path(base_dir)}: {exc}") from exc
    return CompiledWiki(
        nodes=nodes,
        edges=edges,
        toc=toc,
        quality_score=float(row.quality_score),
        iteration=int(row.iteration),
        metadata=metadata,
    )


def _snapshot_nodes(raw: object) -> list[WikiNode]:
    """Rehydrate the ``nodes`` column, raising on a malformed entry.

    Shape check plus the ``WikiNode`` constructor's own guards (missing or
    unknown keys raise ``TypeError``; ``NodeType.of`` rejects bad kinds).
    Deep ``MetadataValue``/``JSONValue`` members stay unvalidated — see the
    adapter note above.
    """
    if not isinstance(raw, list):
        raise TypeError(f"nodes column is {type(raw).__name__}, expected a list")
    nodes: list[WikiNode] = []
    for entry in raw:
        if not isinstance(entry, dict):
            raise TypeError(f"node entry is {type(entry).__name__}, expected an object")
        nodes.append(WikiNode(**entry))
    return nodes


def _snapshot_metadata(raw: object) -> dict[str, MetadataValue]:
    """Validate the ``metadata`` column's container shape."""
    if not isinstance(raw, dict):
        raise TypeError(f"metadata column is {type(raw).__name__}, expected an object")
    return raw


def load_wiki_from_files(output_dir: Path) -> CompiledWiki | None:
    """Load a compiled wiki from the generated markdown files alone.

    **Primary loader** for query/read paths — the markdown bundle is the
    source of truth (markdown-only invariant), with no ``.kompend/`` state
    and no LLM. Builds nodes from the ``.md`` files on disk (frontmatter +
    body + links). Returns ``None`` when *output_dir* has no pages.
    """
    if not output_dir.is_dir():
        return None

    nodes: list[WikiNode] = []
    edges: list[GraphEdge] = []
    slug_to_title: dict[str, str] = {}

    files = sorted(p for p in output_dir.rglob("*.md") if p.is_file() and p.name not in _SKIP_PAGES)
    if not files:
        return None

    for path in files:
        slug = path.stem
        text = path.read_text(encoding="utf-8")
        frontmatter, body = _split_frontmatter(text)
        title = str(frontmatter.get(OkfField.TITLE) or slug.replace("-", " ").title())
        kind = frontmatter.get(OkfField.KIND)
        node_type = NodeType.of(str(kind)) if kind else node_type_from_okf_type(str(frontmatter.get(OkfField.TYPE, "")))
        metadata: dict[str, MetadataValue] = {}
        description = frontmatter.get(OkfField.DESCRIPTION)
        if description:
            metadata[MetadataField.DESCRIPTION] = str(description)
        tags = frontmatter.get(OkfField.TAGS)
        if tags:
            metadata[MetadataField.TAGS] = _as_str_list(tags)
        source_files = frontmatter.get(OkfField.SOURCE_FILES)
        if source_files:
            metadata[MetadataField.PROVENANCE] = _as_str_list(source_files)

        nodes.append(WikiNode(id=slug, title=title, content=body.strip(), node_type=node_type, metadata=metadata))
        slug_to_title[slug] = title

    # Edges from body links: ``[title](concepts/x.md)`` and ``[[x]]``.
    title_to_slug = {title: slug for slug, title in slug_to_title.items()}
    for node in nodes:
        body = node.content
        targets: set[str] = set()
        for m in _MD_LINK_RE.finditer(body):
            target_slug = Path(m.group(2)).stem
            targets.add(target_slug)
        for m in _WIKILINK_RE.finditer(body):
            target = m.group(1).strip()
            targets.add(title_to_slug.get(target, target))
        for target in targets:
            if target in slug_to_title and target != node.id:
                edges.append(GraphEdge(source=node.id, target=target, type=EdgeType.REFERENCE))

    return CompiledWiki(nodes=nodes, edges=edges, toc=[], metadata={})


def _as_str_list(value: JSONValue) -> list[str]:
    """Normalize a frontmatter list-or-scalar into a list of strings."""
    if isinstance(value, list):
        return [str(item) for item in value]
    return [str(value)]


def _split_frontmatter(text: str) -> tuple[JSONDict, str]:
    """Split markdown into (frontmatter dict, body). Empty dict when absent."""
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end == -1:
        return {}, text
    try:
        fm = yaml.safe_load(text[3:end])
    except yaml.YAMLError:
        return {}, text
    return (fm if isinstance(fm, dict) else {}), text[end + 4 :].lstrip("\n")

"""Data models for the kompend pipeline.

Public API re-exported from the split submodules. Import from
``kompend.core.models`` (the package root) — the submodule layout is an
implementation detail.
"""

from __future__ import annotations

from kompend.core.models.attachments import Attachment, AttachmentManifest
from kompend.core.models.chunks import Chunk, ImageRef, ResolvedChunk, image_source_key, images_for_provenance
from kompend.core.models.citations import (
    LIFECYCLE_ARCHIVED,
    LIFECYCLE_DRAFT,
    LIFECYCLE_REVIEWED,
    LIFECYCLE_STALE,
    LIFECYCLE_VERIFIED,
    VALID_LIFECYCLE_STATES,
    Citation,
    extract_citations,
    merge_duplicate_citations,
)
from kompend.core.models.elements import DocumentElement, ParsedDocument, element_text
from kompend.core.models.enums import (
    ChunkField,
    ChunkNodeField,
    ChunkTreeField,
    EdgeType,
    ElementType,
    MetadataField,
    NodeType,
    OkfField,
    StructuredField,
    WikiField,
    node_type_from_okf_type,
)
from kompend.core.models.kinds import KIND_FOLDERS, KindFolder
from kompend.core.models.references import (
    Author,
    Reference,
    ReferenceExtractionOutput,
    ReferenceResolutionOutput,
)
from kompend.core.models.structured import (
    EquationVariable,
    StructuredData,
    StructuredEquation,
    StructuredFigure,
    StructuredTable,
)
from kompend.core.models.trees import CHUNK_TREE_CACHE_VERSION, ChunkNode, ChunkTree
from kompend.core.models.wiki import (
    WIKI_SNAPSHOT_COMPILED,
    WIKI_SNAPSHOT_LAST,
    WIKI_SNAPSHOT_PROGRESS,
    CompiledWiki,
    CrossReferenceIssue,
    CrossReferenceResult,
    ExtractionStats,
    GraphEdge,
    TocEntry,
    WikiNode,
    load_cached_wiki,
    load_wiki_from_files,
    load_wiki_snapshot,
    write_wiki_snapshot_payload,
)

__all__ = [
    "CHUNK_TREE_CACHE_VERSION",
    "KIND_FOLDERS",
    "LIFECYCLE_ARCHIVED",
    "LIFECYCLE_DRAFT",
    "LIFECYCLE_REVIEWED",
    "LIFECYCLE_STALE",
    "LIFECYCLE_VERIFIED",
    "VALID_LIFECYCLE_STATES",
    "WIKI_SNAPSHOT_COMPILED",
    "WIKI_SNAPSHOT_LAST",
    "WIKI_SNAPSHOT_PROGRESS",
    "Attachment",
    "AttachmentManifest",
    "Author",
    "Chunk",
    "ChunkField",
    "ChunkNode",
    "ChunkNodeField",
    "ChunkTree",
    "ChunkTreeField",
    "Citation",
    "CompiledWiki",
    "CrossReferenceIssue",
    "CrossReferenceResult",
    "DocumentElement",
    "EdgeType",
    "ElementType",
    "EquationVariable",
    "ExtractionStats",
    "GraphEdge",
    "ImageRef",
    "KindFolder",
    "MetadataField",
    "NodeType",
    "OkfField",
    "ParsedDocument",
    "Reference",
    "ReferenceExtractionOutput",
    "ReferenceResolutionOutput",
    "ResolvedChunk",
    "StructuredData",
    "StructuredEquation",
    "StructuredField",
    "StructuredFigure",
    "StructuredTable",
    "TocEntry",
    "WikiField",
    "WikiNode",
    "element_text",
    "extract_citations",
    "image_source_key",
    "images_for_provenance",
    "load_cached_wiki",
    "load_wiki_from_files",
    "load_wiki_snapshot",
    "merge_duplicate_citations",
    "node_type_from_okf_type",
    "write_wiki_snapshot_payload",
]

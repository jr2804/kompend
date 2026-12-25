# Hierarchical Chunk Tree

## Fractal Architecture

The same analytical pattern applies at two scales:

| Scale | Structure | Unit | Relations |
|-------|-----------|------|-----------|
| **Intra-document** | ChunkTree (tree) | ChunkNode | parent/child by heading hierarchy |
| **Inter-document** | CompiledWiki (graph) | WikiNode | typed edges (entity_reference, uses, depends_on) |

Both reuse the same abstractions: entity extraction, cross-reference resolution,
relationship graphs, and structured data models. The document level has a
hierarchical tree structure; the wiki level has a graph structure. This fractal
pattern means the same reasoning tools work at both scales.

## ChunkTree / ChunkNode Data Structures

```python
@dataclass
class ChunkNode:
    id: str
    parent_id: str | None = None
    children_ids: list[str] = field(default_factory=list)
    depth: int = 0
    heading_chain: tuple[str, ...] = field(default_factory=tuple)
    chunk: Chunk | None = None  # leaf prose content
    structured: StructuredData | None = None  # leaf table/equation/figure
    token_count: int = 0


@dataclass
class ChunkTree:
    root_id: str
    nodes: dict[str, ChunkNode]
    source_file: Path | None = None
```

### Node types

- **Root node** — single root per document, depth 0, no heading path
- **Internal nodes** — represent heading sections, have `children_ids`; they
  carry no content of their own
- **Leaf prose nodes** — carry `chunk` (text content), no `structured`
- **Leaf structured nodes** — carry `structured` (StructuredTable/Equation/Figure),
  also have `chunk` (text representation for backward compat)

## StructuredData Types

The parsecraft backend already produces structured data (table grids as
`list[list[str]]`, LaTeX for formulas, image captions). The extractors in Phase 2 are
**representation converters** — they transform already-parsed content from raw
text/grids into typed records, preserving structure that was previously
destroyed by stringification during chunking.

```python
@dataclass
class StructuredTable:
    columns: list[str]
    rows: list[dict[str, str]]
    caption: str = ""


@dataclass
class StructuredEquation:
    latex: str
    variables: list[EquationVariable] = field(default_factory=list)
    caption: str = ""


@dataclass
class StructuredFigure:
    caption: str
    alt_text: str = ""
    image_ref: str = ""
    description: str = ""
```

## Tree Shape

The chunker builds the same heading-mirroring tree for every document; its
size budget comes from the model's context window (`chunk_size_min` /
`chunk_size_max`). Leaves carry content (prose `chunk` or `structured`);
internal nodes have no content of their own and only group their children.
Extraction input is built from the leaves: each leaf's full text under its
heading path (see `build_tree_texts`).

## Multi-Pass Processing (future design)

The chunk tree is designed to support a multi-pass processing strategy across
the tree hierarchy. Today's implementation covers Passes 1–2; 3–5 are future
expansions.

| Pass | Purpose | Status |
|------|---------|--------|
| 1. Structure | Build TOC + heading tree | ✅ implemented (ChunkTree) |
| 2. Entity registry | Extract terms, definitions, key concepts | ✅ implemented (EntityRegistry) |
| 3. Deep extraction | Per-section structured analysis | 🔲 future |
| 4. Cross-reference | Resolve refs, detect inconsistencies | ✅ implemented (CrossReferenceChecker) |
| 5. Synthesis | Holistic analysis | 🔲 future |

Verification at data level (entity registry dedup, table consistency checks)
runs before LLM synthesis — the LLM only interprets results that were already
exhaustively checked outside its context.

## Adaptive Retrieval

The ChunkTree enables three retrieval modes:

- **Zoom-in** — section hit → expand to the correct leaf nodes
- **Zoom-out** — many leaf hits → collapse to their section nodes
- **Targeted** — table/equation query → direct structured lookup, no prose retrieval

The ContextBudgetManager ensures retrieval never exceeds available context
tokens, scaling depth based on the query and available budget.

## Implementation Phases

| Phase | Issue | What was built |
|-------|-------|----------------|
| 0 | kompend-evmg | ChunkNode, ChunkTree, StructuredData data structures |
| 1 | kompend-ctwe | HierarchicalChunker replacing HybridChunker |
| 2 | kompend-hhf5 | Structured extractors |
| 3 | kompend-rves | EntityRegistry + CrossReferenceChecker |
| 4 | kompend-96qo | ContextBudgetManager + AdaptiveRetriever |
| 5 | kompend-ne47 | Multi-resolution compilation from ChunkTree |

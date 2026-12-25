# kompend Architecture

## Design Philosophy

kompend decouples **parsing** from **compilation** and adds layers that existing frameworks skip: structure-aware chunking, multi-turn resolution, and a self-correcting targeted refinement loop with an improvement gate. The architecture is tiered so each layer is independently replaceable.

## 5-Tier Architecture

```mermaid
flowchart TD
    classDef source fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px,color:#1B1B1B
    classDef process fill:#e3f2fd,stroke:#1565c0,stroke-width:2px,color:#1B1B1B
    classDef output fill:#fff9c4,stroke:#f57f17,stroke-width:2px,color:#1B1B1B
    classDef storage fill:#f3e5f5,stroke:#6a1b9a,stroke-width:2px,color:#1B1B1B

    SRC[Raw Sources<br/>PDF / DOCX / PPTX / EPUB / MD / TXT / URLs]
    T1[Tier 1<br/>Pre-Processing<br/>parsecraft / downloaders]
    T2[Tier 2<br/>Chunking<br/>Hierarchical ChunkTree]
    T3[Tier 3<br/>Resolution<br/>EntityRegistry + VLMEnricher]
    T4[Tier 4<br/>Compilation<br/>Graph / TwoPhase (+ experimental WiCER)]
    T5[Tier 5<br/>Output<br/>Markdown / JSON / Typst / MCP]
    CACHE[Cache<br/>.kompend/cache/]
    IDX[Index<br/>FTS + vectors]

    SRC --> T1
    T1 --> T2
    T2 --> T3
    T3 --> T4
    T4 --> T5
    T4 -.-> CACHE
    T5 -.-> IDX

    class SRC source
    class T1,T2,T3,T4,T5 process
    class T5 output
    class CACHE,IDX storage
```

## Data Models

### `ParsedDocument`

The output of Tier 1 (pre-processing).

```python
@dataclass
class ParsedDocument:
    source_file: Path
    elements: list[DocumentElement]
    title: str = ""
    author: str = ""
    language: str = "en"
    page_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
```

### `DocumentElement`

```python
class ElementType(StrEnum):
    TEXT = "text"
    HEADING = "heading"
    TABLE = "table"
    IMAGE = "image"
    FORMULA = "formula"
    CODE = "code"
    LIST_ITEM = "list_item"
    METADATA = "metadata"


@dataclass
class DocumentElement:
    type: ElementType
    content: str | list[list[str]] | bytes
    page: int | None = None
    reading_order: int | None = None
    heading_level: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    source_file: Path | None = None
```

### `Chunk` (leaf content)

```python
@dataclass
class Chunk:
    id: str
    text: str
    element_types: list[ElementType]
    source_elements: list[int]
    source_file: Path | None = None
    heading_context: str = ""
    token_count: int = 0
    reading_order: tuple[int, int] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
```

### `ChunkNode` / `ChunkTree` (hierarchical)

```python
@dataclass
class ChunkNode:
    id: str
    parent_id: str | None = None
    children_ids: list[str] = field(default_factory=list)
    depth: int = 0
    heading_chain: tuple[str, ...] = field(default_factory=tuple)
    chunk: Chunk | None = None  # leaf prose
    structured: StructuredData | None = None  # leaf table/equation/figure
    summary: str = ""  # internal node summary
    token_count: int = 0


@dataclass
class ChunkTree:
    root_id: str
    nodes: dict[str, ChunkNode]
    source_file: Path | None = None
    strategy: ChunkStrategy = SINGLE_PASS
```

### `StructuredData` types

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

### `ResolvedChunk`

```python
@dataclass
class ResolvedChunk:
    chunk: Chunk
    entities: list[dict[str, Any]]  # resolved terms, abbreviations, etc.
    relations: list[dict[str, Any]]  # typed, confidence-scored edges
    resolved_references: list[str]
    metadata: dict[str, Any]
```

### `CompiledWiki`

```python
@dataclass
class CompiledWiki:
    nodes: list[WikiNode]
    edges: list[dict[str, Any]]  # typed graph edges (entity_reference, uses, …)
    toc: list[dict[str, Any]]  # table of contents
    quality_score: float  # refinement evaluation metric
    iteration: int  # refinement loop count
    metadata: dict[str, Any]  # source_count, kinds, memory, …
```

## Core Principles (Expanded)

### 1. Parser-Agnostic

No parser is baked into kompend's core. Everything downstream of parsing consumes
a `ParsedDocument`, and one adapter (`preprocessing/parsers/parsecraft/`, re-exported lazily)
produces it — parsecraft routes each page across its own sub-backends (docling,
liteparse, pandoc, native text, OCR), so kompend keeps no selector, no chain and
no per-backend preference of its own. If a second parser is ever needed, it
implements the `ParserBackend` protocol and `build_parser` returns it — no other
tier changes.

### 2. Structure-Preserving

Flattening a 50-row comparison table to markdown destroys queryability. kompend stores tables as structured JSON (`list[list[str]]` with cell type annotations). Figures retain captions, bounding boxes, and extracted PNGs. Equations keep LaTeX source and image fallback.

### 3. Model-Aware

Model strings (`provider/model`) resolve through pydantic-ai, and kompend goes further:

- Auto-detect context window from model metadata
- Hold back a safety margin for system prompts (8% of the window, minimum 512 tokens)
- Cheap local model for pre-processing (chunking heuristics)
- Expensive/remote model for the compile and refine passes
- Fallback chain: local → remote → error

### 4. Agent-Native

Three interfaces, same core:

- **CLI:** `kompend compile sources/ --output wiki/`
- **Python SDK:** `pipeline.compile(sources=[Path("paper.pdf")])`
- **MCP Server:** the full tool surface (56 tools across wiki, memory, attachments, config, sources, references, lint/quality and packs) for Hermes/Claude Code/Codex. See [MCP Server](../guides/mcp.md).

No GUI. No web server required. Headless cron-friendly.

### 5. Resolution-Ready

Default: one-shot ingestion (fast). Opt-in per document: multi-turn resolution
(accurate). Resolvers are pluggable parts of the resolution phase: the
`reference_resolver` agent matches citations to extracted references, and the
resolution stage can run additional passes per document. Integrations reach
them through the CLI or the Python library; there are no separate resolver MCP
tools.

### 6. Multimodal

Vision-capable LLMs analyze extracted figures during compilation. The `VLMEnricher` sends figure images + surrounding text + figure caption to a vision model. Output: searchable caption + classification ("architecture diagram", "performance graph", "workflow"). Figures become first-class wiki nodes. Enable with `--vlm-model` or `KOMP_VLM_MODEL`.

### 7. Targeted Refinement

Blind compilation over-compresses 2–3× beyond targets. `kompend refine`
probes, evaluates and diagnoses the selected pages, regenerates only the
affected units with the diagnosed facts pinned, and keeps the candidate only
when the same probe set scores it strictly better than the baseline — a
regression or a tie discards it. The whole-corpus loop that inspired this
(arXiv:2605.07068v1) remains as an explicit experimental mode. See
[Targeted Refinement](../concepts/refinement.md).

### 8. Hierarchical Chunk Tree

Structure-aware first: tables, figures and display equations are never split.
Heading hierarchy builds a `ChunkTree` with parent/child `ChunkNode` relationships — not a flat
list. Internal nodes carry LLM-generated summaries; leaf nodes carry prose
chunks or typed structured data (StructuredTable, StructuredEquation,
StructuredFigure). Adaptive strategy selects tree depth based on
(doc_size, context_window) ratio: single_pass, two_level, or multi_resolution.
This preserves queryability of structured data while enabling hierarchical
zoom for retrieval.

## Integration Points

### Hermes Agent

kompend provides an MCP server (`src/kompend/mcp/server.py`) exposing the full
tool surface — wiki, memory, attachments, config, sources, references,
lint/quality and packs (56 tools). Hermes skills can call them directly. Tools
use the same library layer as the CLI; the server is an adapter, not a wrapper
around subprocesses. See [MCP Server](../guides/mcp.md).

### Open-WebUI

No custom GUI. kompend exposes a queryable JSON graph / SQLite database. Open-WebUI connects via API. This follows the user's explicit requirement to minimize UI overhead.

### Hybrid RAG

`kompend query` fuses multiple signals when an index has been built with `kompend compile --index`:

- **FTS5** over compiled wiki pages
- **vector search** over chunk embeddings
- **Token overlap** fallback
- **BM25** over raw-source files for hybrid scope

Results are combined with reciprocal rank fusion (RRF) so that each signal can rescue results the others miss. A sidecar vector index is stored in `.kompend/vectors.db`; an FTS index is stored in `.kompend/search.db`.

The `query` command supports a `--search-mode` (or `--scope`) option:

- `wiki` — Search only compiled wiki pages (FTS + vector + token).
- `raw` — Search only raw source files using BM25.
- `hybrid` — Combine wiki and raw results via RRF (default).
- `graph` — Hybrid search plus graph-traversal expansion, which follows typed relations (e.g., `depends_on`, `related_to`) to surface connected nodes with a decayed score.

Three opt-in passes sit on top of the default pipeline:

- **Intent routing** (`[decision] enabled = true`) classifies small talk before
  retrieval, so non-knowledge messages do not consume a search.
- **Adaptive retrieval** (`--adaptive`) walks the chunk tree with zoom-in,
  zoom-out and targeted modes instead of returning a flat top-K.

Optional extras:

- **sqlite-vec** — embedded vector extension for similarity search
- **tobi/qmd** — local CLI search engine over the wiki corpus

## File Flow

```text
source.pdf
    → Tier 1: ParsecraftParser.parse() → ParsedDocument (structured JSON)
    → Tier 2: HierarchicalChunker.chunk() → ChunkTree (hierarchical)
    → Tier 3: EntityRegistry.scan_tree() + VLMEnricher.enrich()
    → Tier 4: TwoPhaseCompiler.compile(resolved, trees=all_trees) → compiled_wiki.json
    → Tier 5: MarkdownOutputWriter.write() → wiki/ (markdown files)
```

## References

- Karpathy's compiled LLM-wiki: <https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f>
- WiCER paper (arXiv:2605.07068v1): <https://arxiv.org/pdf/2605.07068v1>
- Docling: <https://github.com/docling-project/docling>
- Chonkie: <https://github.com/feyninc/chonkie>

## See also

| Document | Description |
|---|---|
| [Output architecture](output.md) | Output writers, DocumentRenderer, flavor system |
| [Cache and state directory](cache.md) | `.kompend/` layout, project-local vs global, cache lifecycle |
| [Decision log](decisions.md) | Architectural decisions and rationale |
| [Chunk tree design](chunk-tree.md) | Hierarchical chunk tree, fractal analysis, scaling matrix |

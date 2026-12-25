---
---

# kompend

## Knowledge-Oriented Markdown Processing and ENtity Distillation

A compiled LLM-wiki system for scientific and technical documents.
Parse, chunk, resolve, and compile PDFs, DOCX, spreadsheets, and
web sources into an interlinked, queryable knowledge base.

Unlike most tools in this space, kompend is provider-agnostic, adapts
to whatever LLM you have — from a local 8B model to a frontier API —
and uses structure-preserving parsing so technical content (tables,
equations, figures) survives extraction intact. [Read why →](about/motivation.md)

---

## 5-Tier Pipeline

kompend follows a parser-agnostic, structure-preserving pipeline:

``` mermaid
graph LR
  T1[Preprocessing] --> T2[Chunking]
  T2 --> T3[Resolution]
  T3 --> T4[Compilation]
  T4 --> T5[Output]
```

### Quick Start

```bash
# Initialize a project
kompend init ./my-wiki && cd ./my-wiki

# Compile documents into a wiki
kompend compile *.pdf

# Query the compiled wiki
kompend query "what is the main result?"
```

### Key Features

- **Parser-agnostic** — one configured backend per vault; parsecraft routes each page across its own sub-backends (native, LiteParse, docling, pandoc, OCR) and claims 32 suffixes. [See full breakdown](guides/document-extraction.md)
- **Hybrid chunking** — Atomic elements + recursive token-aware splitting
- **VLM enrichment** — Image/figure captioning via vision-language models (`--vlm-model`)
- **Typed knowledge graph** — Entity relations with confidence (`uses`, `depends_on`, `contradicts`, …)
- **Memory lifecycle** — Confidence decay, tier promotion (working→episodic→semantic→procedural), supersession
- **Hybrid search** — FTS + vector + token-overlap fused with reciprocal rank fusion (RRF)
- **Distill** — Synthesize captured notes into coherent wiki pages
- **Event hooks** — Pluggable callbacks at compile/capture/query/lint lifecycle points
- **Targeted refinement** — Probe, evaluate and regenerate selected pages behind an improvement gate
- **Multi-format output** — Markdown (default, [OKF v0.2](https://github.com/GoogleCloudPlatform/knowledge-catalog/blob/main/okf/SPEC.md)-compliant), JSON, Typst
- **LLM-powered linting** — 14 structural rules + 4 LLM rules (incl. contradiction detection)

---

## Documentation

### Getting Started

- [Motivation](about/motivation.md) — Why kompend exists and what makes it different
- [Getting Started](guides/cli.md) — CLI setup, compile/query examples
- [Input Pipeline](guides/input-pipeline.md) — capture/learn/distill/consolidate: turning notes into wiki sources
- [Initialization](guides/initialization.md) — `kompend init` project scaffolding
- [Configuration](guides/configuration.md) — 6-layer config system, `kompend config` subcommands
- [Basic Principles](concepts/basic-principles.md) — What kompend does and why
- [Document Extraction](guides/document-extraction.md) — Supported formats, parser selection, framework decisions

### Pipeline & Architecture

- [Architecture](architecture/index.md) — 5-tier pipeline design
- [Pipeline Tiers](concepts/pipeline-tiers.md) — Per-tier component reference
- [Decision Log](architecture/decisions.md) — Architectural decisions and rationale
- [Caching](reference/caching.md) — Multi-level content-addressed caching
- [Cache Layout](architecture/cache.md) — `.kompend/` directory layout
- [Output Architecture](architecture/output.md) — Output writers, renderer, flavor system

### Compilation & Output

- [Compilation Guide](guides/compilation.md) — Compilers, VLM, relations, memory, hooks
- [Output Configuration](guides/output.md) — Markdown flavors, frontmatter, formatting
- [Attachments](guides/attachments.md) — Supplementary files per source, opt-in ingestion
- [Targeted Refinement](concepts/refinement.md) — Selective probe/evaluate/refine loop with an improvement gate
- [Review Queue](guides/review.md) — Human-in-the-loop approval for wiki pages
- [Wiki Structure](guides/wiki-structure.md) — index.md, log.md, overview.md

### LLM Configuration

- [LLM Configuration](guides/llm-config.md) — Provider setup, role routing, failover chains
- [PydanticAI Agents & Skills](reference/pydantic-ai-agents.md) — Agent architecture, per-role models, skill configuration
- [Model Context Adaptation](guides/model-context.md) — Context window discovery, adaptive sizing
- [Model Selection](guides/model-selection.md) — Local models that fit an 8 GB card, quantization, and a fast evaluation protocol

### Linting & Quality

- [Linting Guide](guides/lint.md) — Structural + LLM-powered rules
- [Provenance](guides/provenance.md) — Trace wiki pages back to their source files
- [Trust & Memory](guides/trust.md) — Provenance, memory lifecycle, decay
- [Dedup](guides/dedup.md) — Content-level duplicate detection and suppression

### Memory & Knowledge

- [Memory Lifecycle](concepts/memory-lifecycle.md) — Confidence, tiers, decay, supersession
- [Query Memory](guides/query-memory.md) — Episodic memory, context synthesis, and MCP integration
- [Distill](concepts/distill.md) — Captured notes → synthesized wiki pages

### Integrations

- [MCP Server](architecture/index.md#4-agent-native) — Agent integration via MCP
- [ACP Agent](integrations/acp-agent.md) — Editor integration via Agent Client Protocol
- [Open-WebUI](integrations/open-webui.md) — Connecting kompend with Open-WebUI
- [Ecosystem](reference/ecosystem.md) — LLM-wiki tool survey

### Project & Community

- [Architecture Decisions](architecture/decisions.md) — Design choices and rationale
- [Acknowledgements](about/acknowledgements.md) — Credits and investigated projects

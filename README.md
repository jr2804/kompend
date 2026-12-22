# kompend

![kompend — compile scattered documents into an interlinked, queryable wiki with any LLM](./assets/readme/hero.svg)

kompend refuses to pick a side in the LLM-wiki space. Existing tools either
demand a frontier-model subscription **and** lock you into their stack, or
insist everything run on an underpowered local model while lecturing you
about _privacy_. kompend is provider-agnostic, adapts to whatever LLM you have
— from a local 8B model to a frontier API — and uses structure-preserving
parsing so technical content (tables, equations, figures) survives
extraction intact. [Read the full motivation →](https://jr2804.github.io/kompend/about/motivation/)

> **OKF v0.2 compliant** — produces [Open Knowledge Format](https://github.com/GoogleCloudPlatform/knowledge-catalog/blob/main/okf/SPEC.md) bundles by default.
> **ACP agent** — implements the [Agent Client Protocol](https://agentclientprotocol.com) for credential-free LLM injection via `kompend agent`.
> **PydanticAI-native** — every LLM call routes through typed agents with failover chains; [models.dev](https://models.dev) catalog resolves any provider.

## Contents

- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Commands](#commands)
- [Key subsystems](#key-subsystems)
- [LLM configuration](#llm-configuration)
- [Limitations](#limitations)
- [Documentation](#documentation)
- [Development](#development)
- [Installing kompend as a dependency](#installing-kompend-as-a-dependency)
- [License](#license)
- [Acknowledgments](#acknowledgments)

## How it works

![kompend 5-tier pipeline: Preprocessing → Chunking → Resolution → Compilation → Output](./assets/readme/pipeline.svg)

kompend runs a 5-tier pipeline — each tier independently replaceable, with a
clear `Base` interface:

| Tier                 | What it does                                                                                                                                                                 | Needs LLM? |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------: |
| **T1 Preprocessing** | Parse PDF, DOCX, PPTX, EPUB, XLSX, HTML, URLs into a uniform `ParsedDocument` preserving structure (headings, tables, figures, equations, code).                             |     ❌     |
| **T2 Chunking**      | Split into a `ChunkTree` sized to the model's context window (auto-detected). Atomic elements never split; text runs via recursive paragraph→line→sentence→token boundaries. |     ✅     |
| **T3 Resolution**    | Extract entities, resolve cross-references, acronym/definition consistency. Optional VLM enricher for figure captioning.                                                     |     ✅     |
| **T4 Compilation**   | Build an interlinked `CompiledWiki` graph. Two backends: `TwoPhaseCompiler` (default, extract→generate) and `WiCERCompiler` (iterative compile→evaluate→refine).             |     ✅     |
| **T5 Output**        | Write OKF bundles (default), Markdown, JSON, or Typst. Optionally index for semantic search and synthesize an overview.                                                      |     ❌     |

`kompend ingest` stops at T1 — **no LLM, no cost**. `kompend compile` runs T2–T5.

## Quick start

```bash
uv tool install kompend

# 1. Initialize a project
kompend init ./my-wiki && cd ./my-wiki

# 2. Ingest sources (T1 only — no LLM needed)
kompend ingest                              # everything in sources/
kompend ingest paper.pdf notes.docx *.xlsx  # explicit files
kompend ingest --url https://arxiv.org/pdf/2605.07068v1

# 3. Compile the wiki (T2–T5 — needs an LLM)
kompend compile --set compile.llm.default_model=ollama/qwen3

# 4. Query it
kompend query "How does attention scale with sequence length?"
```

> **Debugging tip:** `kompend parse paper.pdf --elements` inspects one file's
> extracted structure before ingesting the full corpus. If parsing looks
> wrong, fix it first — the pipeline won't recover from bad extraction.

## Commands

| Command                                    | Purpose                                                   |
| ------------------------------------------ | --------------------------------------------------------- |
| `kompend init [DIR]`                          | Scaffold a wiki project (`--bare`, `--force`, `--git`)    |
| `kompend ingest FILES...`                     | Parse sources into `.kompend/cache/` (T0–1, no LLM)          |
| `kompend compile FILES...`                    | Full pipeline → interlinked wiki (T2–5, needs LLM)        |
| `kompend query "..."`                         | Ask a natural-language question against the wiki          |
| `kompend organize`                            | LLM-categorize `sources/` into a hierarchy and move files |
| `kompend parse FILES...`                      | Debug: parse documents and print structure (`--elements`) |
| `kompend doctor`                              | Validate dirs, parsers, LLM/VLM connectivity              |
| `kompend status`                              | Show source/article/word counts and last compile time     |
| `kompend config get/set/list/path`            | Inspect and edit configuration (6-layer precedence)       |
| `kompend lint check`                          | Structural lint only — 13 deterministic rules, no LLM (`--fix` on by default) |
| `kompend lint all`                            | Every lint step — check, rumdl format, semantic, gaps, remediation       |
| `kompend lint semantic`                       | LLM rules only — factual consistency, clarity, coverage gaps, contradictions |
| `kompend review list/approve/reject/lock`     | Manage the review queue for compiled pages                |
| `kompend capture "..."` / `learn` / `distill` | Capture notes → synthesize into wiki pages                |
| `kompend write "TITLE"`                       | One-shot wiki page from a title + optional sources        |
| `kompend provenance [SLUG]`               | Trace a page to its source files                          |
| `kompend memory add/search/synthesize`        | Manage query memory and context synthesis                 |
| `kompend serve`                               | Start the web UI (`--host`, `--port`, `--open`)           |
| `kompend mcp`                                 | Start the MCP server (stdio, for AI clients)              |
| `kompend agent`                               | Start the ACP agent (editor integration)                  |

Full option reference: `kompend <command> --help`

## Key subsystems

| Subsystem            | Description                                                                                                                                               |
| -------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **RAG / Search**     | `HybridRetriever` answers from the sqlite-vec store (`vectors.db`); `KeywordRetriever` covers wikis without an index. Embeddings are opt-in via `compile.embedding.model` (any pydantic-ai provider) — unset means keyword search. Query expansions (expansion, CRAG, re-rank, HyDE, contextual) are off by default. |
| **Memory lifecycle** | Confidence decay, tier promotion (working → episodic → semantic → procedural), supersession detection.                                                    |
| **Review queue**     | Route compiled pages through approve/reject/lock before publishing.                                                                                       |
| **MCP server**       | Stdio server exposing 57 tools (`wiki_parse`, `wiki_compile`, `wiki_query`, `wiki_capture`, `memory_*`, `lint_*`, …) to Claude Code, Cursor, etc.            |
| **ACP agent**        | Agent Client Protocol server: editors drive kompend's own tools over stdio; the LLM model comes from your config.                                            |
| **Configuration**    | 6-layer precedence: CLI > project (`.kompend/config.toml`, walks up) > global (`~/.config/kompend/`) > env (`KOMP_*`) > system > defaults.                               |

## LLM configuration

kompend uses `provider/model` strings resolved by `build_model()`, in this order:

1. **pydantic-ai native** — standard providers (`ollama/`, `openai/`, `anthropic/`, `google/`) via `infer_model()`.
2. **User-defined providers** — a `[providers.<name>]` block with a `base_url` (plus optional `api_key`, `api_type`, `context_window`). A user block wins over the catalog for the same provider id.
3. **models.dev catalog** — custom providers with known API URLs (`claudinio/`, `opencode/`, `deepseek/`) construct OpenAI-compatible models.

Native and catalog providers read the API key from the env var each provider advertises — no key in config. A user-defined `[providers.<name>]` block is the exception: it takes `api_key` directly, or a `${VAR_NAME}` reference.

```toml
[compile.llm]
default_model = "ollama/qwen3"
fallback_chain = ["openai/gpt-4o"]   # tried when the primary fails
reasoning_effort = "none"             # tame over-thinking local models
```

kompend auto-detects each model's context window and sizes every call to fit.
**Recommended: a model with ≥ 32K context** (8K–16K is the functional floor).
The answer reserve is a quarter of the window, capped at 8K tokens, and kompend
sends no `max_tokens` — the window is what stops a reply. See the
[LLM configuration guide](https://jr2804.github.io/kompend/guides/llm-config/#context-window-requirements)
for the full breakdown and the per-window numbers.

## Limitations

What kompend deliberately does not do:

- **It is not a service.** Every run is an explicit command — no watch mode, no daemon, no lock file, so two compiles against the same vault will race.
- **One vault per invocation.** `--wiki-dir` picks the project; there is no multi-vault workspace and no cross-vault graph.
- **The web UI has no authentication.** `kompend serve` binds `127.0.0.1:8765`; put your own auth in front before exposing it.
- **Semantic search is opt-in.** Without `compile.embedding.model` the vector store is never built and queries fall back to keyword search.
- **Scanned documents need extras.** OCR and layout-aware parsing live in `kompend[ocr]`, `kompend[mineru]` and `kompend[pymupdf]`; the default install keeps cheap native text and marks degraded pages rather than inventing content.
- **Parsing parallelism is GIL-bound.** Document parsing only runs in parallel on free-threaded CPython (3.14t+), and heavy parses are serialized by default (`ingest.max_concurrent_heavy_parses = 1`).

## Documentation

> **[jr2804.github.io/kompend](https://jr2804.github.io/kompend/)** — the complete documentation site: architecture deep-dives, tier references, the WiCER loop, CLI guides, and integrations.

## Development

```bash
git clone <repo-url> && cd kompend
uv sync                    # install deps
uv run kompend --help         # verify CLI
uv run pytest tests/       # run tests
mise all                   # every gate: tests, ruff, ty, codespell, rumdl, mkdocs
```

## Installing kompend as a dependency

Install from PyPI:

```bash
uv add kompend
# or
uv tool install kompend
```

The published package is [`kompend`](https://pypi.org/project/kompend/) (released as a `YYYY.M.N` tag; [`uv tool install kompend`](https://pypi.org/project/kompend/) always gets the newest one). The parser backends (PyMuPDF, word, docling, web) and the flashrank reranker ship with kompend; the optional extras - `mineru`, `ocr`, `otel` - are declared in the repository's `pyproject.toml` and resolve as `uv tool install "kompend[<extras>]"` on a workstation or `uv add "kompend[<extras>]"` in a project.

## License

MIT. See [LICENSE](./LICENSE).

## Acknowledgments

- [Karpathy's compiled LLM-wiki Gist](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f) — the core concept
- [Rohit G00's LLM Wiki v2 Gist](https://gist.github.com/rohitg00/2067ab416f7bbe447c1977edaaa681e2) — memory lifecycle, knowledge graph, hybrid search
- [WiCER paper](https://arxiv.org/pdf/2605.07068v1) (Huerta, Zinnia Tech) — iterative compilation loop
- [Docling](https://github.com/docling-project/docling) (IBM) — structure-preserving parsing
- [Chonkie](https://github.com/feyninc/chonkie) — multi-strategy chunking
- [pydantic-ai](https://ai.pydantic.dev) — typed agent framework
- [models.dev](https://models.dev) — provider/model catalog

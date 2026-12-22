# Configuration

kompend uses a layered configuration system. Values are resolved from multiple sources, with CLI flags taking the highest priority and built-in defaults the lowest. Config files outrank environment variables: the environment is the fallback when no project or user config sets a key.

## 6-Layer Precedence

```text
1. CLI flags (--wiki-dir, --set, model swaps, ...)   - highest
2. Project config (.kompend/config.toml + kompend.toml) - discovered from --wiki-dir when set
3. User config (~/.config/kompend/config.toml)
4. Environment variables (KOMP_*)
5. System config (/etc/kompend/config.toml)
6. Built-in defaults                                - lowest
```

### Layer 1: CLI flags

Most options can be passed directly on the command line. See `kompend <command> --help` for available flags.

### Layer 2: Project config (hierarchical)

kompend searches for project config files by walking up from the current directory to the filesystem root. Two committed filenames are recognized:

- **`.kompend/config.toml`** — the primary project config (created by `kompend init`)
- **`kompend.toml`** — an alternative project config at the repository root

Each committed config can be overlaid by a **local, gitignored twin** —
`.kompend/config.local.toml` next to `.kompend/config.toml`, `kompend.local.toml`
next to `kompend.toml` (mise-style, created by appending `.local` to the
filename). Local values win over the committed config in the same
directory. Use it for machine-specific secrets like provider API keys;
`kompend init` ignores these files in the generated `.gitignore`.

Within one directory the precedence order is
`.kompend/config.local.toml` > `.kompend/config.toml` >
`kompend.local.toml` > `kompend.toml`. If multiple files exist in the
hierarchy, they are merged with **closest-to-CWD wins** semantics. Deep merge
at the section level; individual keys are overwritten (lists replaced, not
concatenated).

Example hierarchy:

```text
/home/user/projects/monorepo/
├── .kompend/config.toml          ← parent config (shared defaults)
└── packages/
    └── my-wiki/
        └── .kompend/config.toml  ← child config (overrides parent)
```

Running `kompend compile` from `my-wiki/` resolves both files; the child's keys win.

### Layer 3: User config

A user-wide config file at `~/.config/kompend/config.toml` (honouring an
absolute `$XDG_CONFIG_HOME`). `config.local.toml` and `conf.d/*.toml`
drop-ins in the same directory are applied as lower-precedence overlays. Use
this layer for machine-wide defaults like LLM model selection.

### Layer 4: Environment variables

Environment variables are the fallback below both the project and user config
files. A key set in either config file wins; when neither sets it, the
`KOMP_*` variable applies. All environment variables use the `KOMP_` prefix and
map to dotted config keys:

| Variable | Config Key |
|----------|------------|
| `KOMP_WIKI_DIR` | `paths.wiki_dir` |
| `KOMP_SOURCES_DIR` | `paths.sources_dir` |
| `KOMP_OUTPUT_DIR` | `paths.output_dir` |
| `KOMP_NOTES_FILE` | `notes.file` |
| `KOMP_LLM_DEFAULT_MODEL` | `compile.llm.default_model` |
| `KOMP_VLM_MODEL` | `compile.llm.vlm_model` |
| `KOMP_SEARCH_EXPANSION_ENABLED` | `search.expansion.enabled` |
| `KOMP_SEARCH_EXPANSION_VARIANTS` | `search.expansion.variants` |
| `KOMP_SEARCH_CRAG_ENABLED` | `search.crag.enabled` |
| `KOMP_SEARCH_CRAG_THRESHOLD` | `search.crag.threshold` |
| `KOMP_SEARCH_RERANKER_ENABLED` | `search.reranker.enabled` |
| `KOMP_SEARCH_RERANKER_MODEL` | `search.reranker.model` |
| `KOMP_SEARCH_RERANKER_TOP_K` | `search.reranker.top_k` |
| `KOMP_SEARCH_HYDE_ENABLED` | `search.hyde.enabled` |
| `KOMP_SEARCH_CONTEXTUAL_ENABLED` | `search.contextual.enabled` |
| `KOMP_SEARCH_CONTEXTUAL_MODEL` | `search.contextual.model` |

### Layer 5: System config

An optional system-wide file at `/etc/kompend/config.toml`, with the same
`config.local.toml` and `conf.d/*.toml` overlay layout. Use it for defaults
shared by every user on the machine.

### Layer 6: Defaults

Built-in defaults ship with the package. Inspect them via `kompend config list`.

## Managing Configuration

### `kompend config get`

```bash
kompend config get compile.output.format
kompend config get paths.wiki_dir
```

Prints the resolved value, respecting all six layers.

### `kompend config set`

```bash
# Write to project config (.kompend/config.toml)
kompend config set compile.output.format json
kompend config set compile.chunk_size 1024

# Write to global config
kompend config set --global compile.llm.default_model gpt-4o
```

`set` validates keys against the schema, coerces types (int, float, bool, string, list), writes atomically, and creates a `.bak` backup before mutating.

### `kompend config list`

```bash
kompend config list
```

Prints all resolved keys with provenance — which file or source supplied each value.
Provider `api_key` values are redacted (`***`) unless they are `${ENV_VAR}` references.

### `kompend config path`

```bash
kompend config path           # project config path
kompend config path --global  # global config path
```

### `kompend config check`

Diff a TOML config file against the built-in schema defaults. Useful when
upgrading kompend or migrating between versions — the report lists every key
that differs from the shipped default plus any unknown keys or
validation errors.

```bash
# Discover the project config automatically.
kompend config check

# Use a specific vault's config.
kompend -w wiki config check

# Explicit file — exits 0 clean, 1 if any modified, 2 if any errors.
kompend config check ./kompend.toml

# Multiple files — merged (later wins); reports one combined diff.
kompend config check ./base.toml ./local.toml

# Independent per-file reports.
kompend config check ./base.toml ./local.toml --no-merge

# Machine-readable JSON.
kompend config check --json
```

Status legend:

| Status | Meaning |
|--------|---------|
| `ok`       | Value matches the schema default. |
| `modified` | User value differs from the default (expected for any customised key). |
| `error`    | Unknown key, or wrong type/value (pydantic validation failed). |

The exit code is `0` (clean), `1` (only modified), or `2` (errors), so
this command plugs straight into CI to catch typos in checked-in config.

### Malformed TOML

Config files must be valid TOML. A duplicate key, a re-opened table, or any
other syntax error raises `HierarchyError` naming the offending file — kompend
never silently replaces a broken config with empty values. `${VAR}` and
`${VAR:-default}` interpolation is applied to string values; an unset variable
without a default stays verbatim.

### Removed keys

A config key either has an effect or does not exist. Keys without a
reader were removed from the schema; an old vault that still carries one
gets a warning and the key is ignored — the file keeps loading.

| Removed key | Why |
|-------------|-----|
| `compile.mode` | The tier flags (`start_at_tier` / `stop_at_tier`) cover the same ground and are the only ones the pipeline reads. |
| `compile.llm.fallback_max_retries` | Unused; the fallback chain is tried in order. |
| `compile.llm.role_models` | Superseded by `compile.llm.default_model`. |
| `eval.threshold`, `eval.history_size` | The evaluation loop no longer exists. |
| `display.error_chars`, `display.json_chars` | Never read — the renderers use their own formatting. |
| `display.query_expansions` | No expander behind the key. |
| `display.wiki_topics` | Fed an index section that was dropped. |
| `ingest.parser`, `ingest.parser_fallback` | Parsecraft is the only backend and routes internally. |
| `compile.pdf.*` | The kompend-owned docling/liteparse backends were replaced by parsecraft. |

`kompend config check` reports them as deprecations.

## Configuration Reference

The main configuration sections:

| Section | Purpose |
|---------|---------|
| `[paths]` | Wiki directory, source/output/cache/state paths; `recursive` controls whether `sources/` subdirectories are scanned (`--recursive/--no-recursive`) |
| `[compile]` | Compile settings: format, chunk size, image mode, workers, figure-caption gates (byte/dimension floors; opt-in structural/pixel pre-filter, `vlm_heuristic_*` thresholds, default off) |
| `[compile.budget]` | Token budget settings — budgets shape the work, they never exclude it (see [Model Context Adaptation](model-context.md) for full reference) |
| `[compile.llm]` | LLM model, provider, fallback chain, role models |
| `[compile.embedding]` | Embedding model for the vector index (`<provider>:<model>`, e.g. `ollama:granite-embedding:278m`; empty disables) |
| `[compile.memory]` | Memory lifecycle (confidence decay, tiers) |
| `[display]` | Output limits (excerpts, snippets, description length, CLI previews) |
| `[ingest]` | Ingestion settings: heavy-parse limits and where figures land; routing *and* the judge are parsecraft's config (`~/.config/parsecraft/config.toml`, `<wiki>/.kompend/parsecraft.toml`, `./parsecraft.toml`) |
| `[providers.<id>]` | User-defined OpenAI-compatible endpoints (self-hosted llama.cpp, vLLM, TGI). See [LLM Configuration](llm-config.md#user-defined-providers) |
| `[export]` | `kompend sources export` placement of extracted data (`annotations` / `summary`: `off` \| `inline` \| `asset`) |
| `[decision]` | Optional decision-model sidecar for error triage, query-intent routing and figure relevance (see [LLM Configuration](llm-config.md#decision-model-optional-sidecar)) |
| `[query]` | Query defaults (scope and result limits) |
| `[search]` | RAG query pipeline: expansion, HyDE, reranker, CRAG, contextual and agentic retrieval (see [RAG Pipeline](../concepts/rag-pipeline.md)) |
| `[trust]` | Privacy filter and local user tracking |
| `[ignore]` | Source ignore patterns - applied in `iter_sources`, so they exclude files from every compile, bare scan or file list; `paths.recursive` and `compile.respect_gitignore` shape the same scan |
| `[organize]` | `kompend organize` tree defaults (depth, sub-category and collapse rules) |
| `[attachments]` | Attachment adoption, ingestion and vector-index gates |
| `[dedup]` | Opt-in near-duplicate detection (matchers and thresholds; see [Duplicate Detection](dedup.md)) |
| `[downloader]` | Downloader settings |
| `[logging]` | Per-module log levels (see below) |
| `[notes]` | User notes file configuration |
| `[hooks]` | Event hook callbacks |

The full annotated reference is available in the config template created by `kompend init` at `.kompend/config.toml`. Enum-like keys carry a trailing comment listing the remaining valid values (e.g. `format = "markdown"  # json, typst`).

### Per-module log levels

`[logging] modules` raises the level of one logger without changing the
terminal threshold:

```toml
[logging]
modules = { docling = "DEBUG" }
```

The mapping is applied after config resolution. A module set to `DEBUG` writes
its detail to the run log, while the terminal handler keeps its own level, so
the extra output is there when you read `run-*.log` and invisible when you
don't.

## Migration from `--sources-dir` / `--output-dir`

In earlier versions, path flags were per-command (`kompend compile --sources-dir X --output-dir Y`). These have been replaced by the global `--wiki-dir` flag.

**Before:**

```bash
kompend compile --sources-dir ./my_docs --output-dir ./output
```

**After:**

```bash
# Set the project root; sources/ and wiki/ are derived from it
kompend --wiki-dir ./my-project compile

# Or configure via .kompend/config.toml
[paths]
sources_dir = "my_docs"
output_dir = "output"
```

Individual paths can still be overridden via config or environment variables for advanced use cases.

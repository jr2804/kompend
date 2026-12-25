# CLI Reference

kompend provides a Cyclopts-based CLI with the following commands:

| Command | Description |
|---------|-------------|
| `kompend init` | Scaffold a new wiki project |
| `kompend config` | Inspect and manage configuration |
| `kompend parse` | Parse documents and show their structure |
| `kompend compile` | Compile documents into a knowledge wiki |
| `kompend ingest` | Copy files into sources without compiling |
| `kompend query` | Query the compiled wiki with natural language |
| `kompend doctor` | Validate configuration and connectivity, with a last-run summary |
| `kompend status` | Show per-wiki statistics, including parse quality |
| `kompend explain` | Trace one source through the ledger: stage timings, facts, degradations |
| `kompend list-parsers` | Show the ingestion backend and the formats it claims |
| `kompend lint all` | Full lint pipeline: check → format → semantic → gaps → remediate (single weighted progress bar; LLM steps skipped without a model) |
| `kompend lint check` | Deterministic structural rules, auto-fix on |
| `kompend lint semantic` | LLM-powered rules (factual-consistency, clarity, coverage-gap, contradictions) |
| `kompend lint history` | Show past lint runs and score trends |
| `kompend lint gaps` | Analyze lint results for knowledge gaps and source recommendations |
| `kompend lint remediate` | LLM-generate missing pages for lint findings |
| `kompend lint prune` | Remove old lint history entries |
| `kompend review` | Manage the review queue |
| `kompend sources list` | List ingested source files with their tags (`--tags` filter) |
| `kompend sources tag` | Add a tag to an ingested source file |
| `kompend sources untag` | Remove a tag from an ingested source file |
| `kompend sources export` | Render an ingested source as clean markdown |
| `kompend provenance [SLUG]` | List pages with slugs, or trace a page to its sources |
| `kompend capture` | LLM-extract knowledge items from free text (`--tag`, `--attr`) |
| `kompend learn` | Store a fact verbatim as a source, no LLM (`--tag`, `--attr`) |
| `kompend distill` | Merge captured notes into wiki pages (updates in place, archives originals) |
| `kompend consolidate` | Find and archive redundant captured/learned/distilled notes |
| `kompend write` | Write or overwrite a wiki page from source |
| `kompend pack-list` | List available content packs |
| `kompend pack-install` | Install a content pack |
| `kompend mcp` | Run the MCP server |
| `kompend serve` | Serve the web UI |

## Global Options

| Flag | Description |
|------|-------------|
| `--version`, `-v` | Show version and exit |
| `--wiki-dir`, `-w` | Set project root — `sources/`, `wiki/`, `.kompend/` resolved from here |
| `--config`, `-c` | Use an explicit config file instead of the discovered one |
| `--no-user-tracking` | Do not record the OS user in metadata for this run |
| `--verbose` | Show full tracebacks for errors (fatal crashes and recoverable parse failures). Default is a one-line error. |
| `--help` | Show help message and exit (`-h` is **not** registered, so a mistyped short flag fails instead of printing help) |
| `--install-completion` | Install shell completion for the detected shell |
| `--show-completion` | Print the completion script (`--shell bash|zsh|fish|powershell` to choose) |

`--wiki-dir` can also be set via the `KOMP_WIKI_DIR` environment variable,
`--config` via `KOMP_CONFIG`, and `--verbose` via `KOMP_VERBOSE=1`.

The run-level flags are accepted **before or after** the sub-command, because
they configure the whole invocation rather than one command:

```bash
kompend --wiki-dir ~/notes --config ~/alt.toml lint all
kompend lint all --wiki-dir ~/notes
```

Errors are **quiet by default**: a failed parse logs a single
`WARNING: Failed to parse <file>: <error>` line and the run continues, and a
fatal error prints one `error: <Type>: <message>` line. `--verbose` (or
`KOMP_VERBOSE=1`) restores full tracebacks for both.

## `kompend init`

Scaffold a new wiki project with the standard directory structure.

```text
kompend init [OPTIONS] [DIR]
```

**Arguments:**

| Name | Description |
|------|-------------|
| `DIR` | Target directory (default: current directory) |

**Options:**

| Flag | Description |
|------|-------------|
| `--bare` | Skip authored templates (`NOTES.md`, `README.md`) |
| `--force` | Overwrite existing project config |
| `--git` | Initialize a git repo with an initial commit |
| `--seed-config` | Install this TOML file as `.kompend/config.toml` instead of the generated default (it is copied verbatim, e.g. a cloud-LLM profile) |
| `--wiki-dir`, `-w` | Target directory, alternative to the `DIR` argument |

Creates the following structure:

```text
<dir>/
├── sources/           # Source documents (PDF, DOCX, ...)
├── wiki/              # Compiled wiki output
├── .kompend/
│   ├── config.toml    # Project configuration
│   ├── kompend.db        # Single non-vector store
│   └── cache/         # Runtime cache
├── NOTES.md           # Free-form notes (injected into LLM templates)
├── README.md          # Project readme
└── .gitignore         # Managed block: derived state is ignored
```

## `kompend gitignore`

Write or refresh the managed `.gitignore` block of the current vault.

```text
kompend gitignore [--check | --print]
```

| Option | Effect |
|--------|--------|
| *(none)* | Create the file, or replace its managed block in place |
| `--check` | Exit 1 when the block is missing or outdated, without writing |
| `--print` | Print the rendered file instead of writing it |

Only the block between `# >>> kompend gitignore (managed …)` and
`# <<< kompend gitignore (managed) <<<` belongs to kompend; every other line is
preserved. The block lists the artifacts `kompend` rebuilds on demand (cache,
vector/memory/step indexes, run logs, failure bundles, dedup fingerprints, legacy
flat state) plus the compiled wiki and `*.local.toml`. It does **not** list the
config or `.kompend/kompend.db` — those hold hand edits and rows that exist
nowhere else. See [Wiki Structure](./wiki-structure.md#version-control) for the
commit/optional/never decision per artifact. The MCP equivalent is
`wiki_gitignore`.

## `kompend purge`

Remove the derived state a vault accumulated, so the vault can be rebuilt
from its sources.

```text
kompend purge [--sources] [--cache] [--pages] [--embeddings] [--memory] [--logs] [--all] [--dry-run] [--yes] [--json]
```

| Option | Effect |
|--------|--------|
| `--sources` | Parse cache, extracted figures, references, per-source tier state |
| `--cache` | Cached model answers and chunks |
| `--pages` | Compiled pages, wiki snapshot, provenance, review drafts |
| `--embeddings` | Vector index over the compiled wiki (`kompend index` rebuilds it) |
| `--memory` | Query memory: the log and its semantic index |
| `--logs` | Run history, stage ledger, lint history |
| `--all` | Every layer above |
| `--dry-run` | Print the plan and remove nothing |
| `--yes` | Confirm the removal |
| `--json` | Machine-readable report |

Without `--yes` the command refuses with a usage error — a removal is never
implicit. Sources, attachments, configuration and the agent notebook are
never removed, and the `attachment_manifest` rows stay: a tombstone there
records a user removal, not derived state.

What a target costs is stated before it runs: `--sources` discards the tags
and attributes stored with the parsed documents, `--cache` makes the next
compile ask the model again, `--pages` discards review drafts, and
`--memory` discards the semantic index, which has no rebuild path.
Removing the tier state makes every source look un-indexed, so the next
compile starts over.

The running command's own run log is held back — it is still being written —
so `--logs` removes the other run logs and keeps that one. A path that
another process holds open is reported as kept instead of aborting the purge;
the command then exits 1 and names the paths it could not remove.

The MCP equivalent is `wiki_purge`.

## `kompend config`

Inspect and manage configuration files.

```text
kompend config COMMAND [OPTIONS]
```

**Subcommands:**

| Command | Description |
|------|-------------|
| `get <key>` | Print resolved value for a dotted config key (e.g. `compile.output.format`) |
| `set <key> <value>` | Write a key to project config (or `--global` for global config) |
| `list` | Print all resolved config keys with provenance |
| `path` | Print the config file path (or `--global`) |
| `check [FILES]` | Diff config files against defaults (omits to check the project config; `-w` supported) |

`set` validates keys against the schema, coerces types, writes atomically, and creates a `.bak` backup.

## `kompend parse`

Parse documents and display their structural elements.

```text
kompend parse [OPTIONS] FILES...
```

**Arguments:**

| Name | Description |
|------|-------------|
| `FILES...` | Files, glob patterns, or directories to parse (required) |

**Options:**

| Flag | Description |
|------|-------------|
| `--recursive/--no-recursive` | Scan subdirectories of a directory argument; overrides `paths.recursive` (default on) |
| `--elements`, `-e` | Print extracted elements |

## `kompend compile`

Compile documents into a knowledge wiki.

```text
kompend compile [OPTIONS] FILES...
```

**Arguments:**

| Name | Description |
|------|-------------|
| `FILES...` | Files, glob patterns, or directories to compile |

**Options:**

| Flag | Default | Description |
|------|---------|------------|
| Output shape (`--format`, `--image-mode`, `--flavor`, `--compiler`, `--kind`) and tuning values (budgets, timeouts, decay params) are **config-only** — set them with `kompend config set compile.<key> <val>` or override per-run with `--set compile.<key>=<val>`. |  |  |
| `--index/--no-index` | on | Index compiled wiki in the vector store for semantic search |
| `--embed-model` | — | Embedding model for the vector store |
| `--vlm-model` | — | Vision model for captioning images during resolution |
| `--verify/--no-verify` | on | Run grounding verification on each claim |
| `--synthesize/--no-synthesize` | on | Generate LLM-synthesized overview.md |
| `--distill` | off | Distill pending notes from `sources/_captured/` + `sources/_learned/` into `sources/_distilled/` pages before compiling (archives the notes it merged) |
| `--ignore` | — | Ignore pattern (glob-style, repeatable) |
| `--recursive/--no-recursive` | on | Scan `sources/` subdirectories for source files; overrides `paths.recursive` |
| `--progress/--no-progress` | auto | Show rich progress bars (auto-detected for TTY) |

Source and output directories are resolved from `--wiki-dir` (or `KOMP_WIKI_DIR`), defaulting to the current directory. See [Configuration](./configuration.md) for details.

### Pending notes

When `sources/_captured/` or `sources/_learned/` still hold notes, `compile`
prints a one-line reminder that they are not distilled yet. It never distills
them on its own — refining the note corpus is an explicit step:

```bash
# Distill pending notes, then compile in one run
kompend compile --distill

# Equivalent two-step form
kompend distill && kompend compile
```

`--distill` runs the exact flow of [`kompend distill`](#kompend-distill),
including its archiving of the merged notes, so the input zones end up empty
and later compiles only pay for new notes. Archived notes under
`sources/_archive/` are never compiled.

### Ignore patterns

Files matching ignore patterns are excluded from compilation. Patterns use
`.gitignore`-style glob syntax:

```bash
kompend compile *.pdf --ignore "*.bak" --ignore "drafts/**"
```

Ignore patterns can also be configured in `.kompend/config.toml`:

```toml
[compile]
ignore = ["*.tmp", "drafts/*", "**/private/*.pdf"]
```

By default, `.gitignore` in the source directory is respected. Set
`ignore_gitignore: false` in config to disable.

### Progress bars

When stdout is a TTY, both `kompend ingest` and `kompend compile` show rich progress
bars:

- **Across-file**: `Parsing sources [45/50] ████████████████░░░░ 90% 0:02:34`
- **Within-file** (compile only): Pipeline steps per file (Download, Parse,
  Chunk, Resolve, Compile, Write)

During `kompend compile` the bar names the work in the units the flow actually
uses - the sections of a document, its batches, the concepts of a generation
segment - so a long document shows movement instead of a frozen bar. Every
line carries counters only; the numbers carry the meaning:

```text
extracting [3/100] PolqaOemLibManualV3.18.pdf (12/234 · 2450/9800 sections), consolidating context
generating [57/338] (4/12) · 12.3 tok/s
```

The second pair is the run-wide counter: every document's units are counted
before the first call (the chunk tier already built the trees), so the
position in the whole run is readable in the same unit as the document's.
The bar's percentage and ETA stay character-weighted - time follows tokens,
and a 40 K-token section costs an order of magnitude more than a 2 K one -
so a document's share is paid out as its units complete.

When dedup is enabled, `kompend ingest` runs two progress phases — a parse pass
followed by a separate embedding pass — so GPU-bound parsers and the embedding
model don't compete for GPU memory.

Use `--no-progress` to disable, or `--progress` to force enable.

### Cancelling a running command

While a progress bar is shown, press **ESC twice within one second** to cancel
`kompend compile` or `kompend ingest` gracefully:

- The command stops at the next safe boundary (current file / tier step),
  saves its progress state, and exits with code `130`.
- A rerun of the same command resumes from the saved state instead of
  redoing finished work.
- Any other key resets the sequence, so a stray ESC press does nothing;
  Ctrl+C behaviour is unchanged.

`--json-progress` output shows no bar and therefore installs no key watcher —
machine consumers should rely on their own process signal handling instead.

## `kompend refine`

Targeted refinement of selected wiki pages behind an improvement gate. The
run loads the compiled baseline, probes and evaluates only the selected
targets, regenerates just the affected units with the diagnosed facts pinned,
and keeps the candidate only when the same probe set scores it strictly
better than the baseline — a regression or a tie discards it. See
[Targeted Refinement](../concepts/refinement.md) for the loop and the gate.

```bash
# Refine one page and one concept, plus everything a source feeds
kompend refine --page "Audio Quality" --concept "Loudness Range" --source 3gpp-ts-26251
```

| Option | Meaning |
|--------|---------|
| `--page` | Wiki page by node id or title (repeatable) |
| `--concept` | Concept by name (repeatable) |
| `--source` | Source by stem (repeatable) |
| `--json` | Machine-readable verdict: iterations, metrics, gate reasons |

At least one target is required — refinement is selective by design.
Iterations and the budget come from config
(`compile.budget.refine_max_iterations`, default `1`;
`compile.budget.refine_max_seconds`, default `1800`). The verdict, the
baseline and candidate metrics and the stop reason are recorded in the wiki
metadata (`refine_*` keys) and printed on completion.

## `kompend ingest`

Copy files (or URLs) into `sources/` without compiling. Like `capture`/`learn`,
ingest accepts `--tag` (repeatable) and `--attr KEY=VALUE` (repeatable) —
written to the parse-cache metadata and propagated to wiki nodes on the next
`kompend compile`. See [Input pipeline](input-pipeline.md) for the full
capture/learn/distill/consolidate lifecycle.

```bash
kompend ingest paper.pdf --tag audio --tag standards --attr version=2
kompend ingest --url https://example.com/report.pdf --attr status=draft
```

`--recursive/--no-recursive` controls whether source selection descends into
subdirectories (directory arguments and the no-arguments scan of `sources/`).
Unset, it follows the `paths.recursive` config value (default on).

### Forced re-ingest (parser setting change)

`kompend ingest --reparse` forces a re-parse of every selected source. Two
things make this safe and sufficient for a parser-related change:

- **Tags and attributes are preserved.** `kompend sources tag` / `attr add` write
  into the parse-cache entry; a re-parse carries them forward instead of
  overwriting them from fresh parser output. CLI `--tag` / `--attr` are merged
  on top of the preserved values.
- **Attachments are untouched.** They live in the attachment manifest in
  `.kompend/kompend.db` and `attachments/<slug>/`; `ingest` never writes those.

The parse cache is content-addressed: an entry is reused when the source bytes
hash to the same key. A parser setting change does not invalidate it by
itself, so after editing an `[ingest] parsecraft_*` knob, ask for the re-parse
explicitly:

```bash
# change a parser knob: edit [ingest] parsecraft_*, then
kompend ingest --reparse        # re-parse every source
kompend compile                # re-chunk from the new parser output
```

`--reparse` re-parses the sources and re-chunks them; cached LLM results are
kept, so only changed content is recompiled. To drop the LLM results as well,
set `compile.no_cache` (config file, `kompend config set`, or
`--set compile.no_cache=true`).

The `[ingest]` block holds only what is kompend's own. The parser selector is
retired (the parser chain is parsecraft and only parsecraft, with per-page
routing inside it), and so is every routing key kompend used to mirror from
parsecraft: those are parsecraft's settings and are read from parsecraft's own
files. A vault that still sets `ingest.parser` or one of the six retired
`ingest.parsecraft_*` routing keys loads, is warned by `kompend config check`,
and ignores the key; they live in `REMOVED_KEYS`. The live shape is:

```toml
[ingest]
# parse_timeout_s       = 0.0      # 0 parses in-process, no bound
# parsecraft_docling_threads = 4  # ONNX thread bound for the docling engine
# parse_min_free_commit_mb = 5120   # free commit charge a planned engine needs
# max_concurrent_heavy_parses = 1   # heavy parses running at once
```

Routing lives in parsecraft's configuration instead, lowest priority first:
schema defaults, `~/.config/parsecraft/config.toml`, then the vault's
`<vault>/.kompend/parsecraft.toml`, then `./parsecraft.toml` in the directory
kompend runs from, then `PARSECRAFT_CONFIG_*`. The routing *judge* is one of
those settings (`[judge] model = "ollama/tev1"`; `PARSECRAFT_JUDGE_MODEL`
overrides it for one run) — kompend has no judge key:

```toml
[judge]
model = "ollama/tev1"             # <provider>/<model>; omit for the rule table

[routing]
preference        = "balanced"   # speed | balanced | quality
allow_ocr         = false        # unset: permitted when the host can do OCR
engines           = ["pandoc"]   # unset: the engines this host has
preferred_backend = "docling"    # rank first where eligible
only_backend      = "mineru"     # hard pin; uncovered pages fail loudly
max_passes        = 1            # parsecraft's default; kompend injects 3

[routing.backend_options.mineru]
effort = "high"                  # flash | medium | high | xhigh
[routing.backend_options.liteparse]
extract_vector_graphics = true
```

Every value written there is part of the parse-cache fingerprint, so changing
one re-parses; the derived `liteparse.extract_images` follows
`compile.image_mode` and a written option wins over it. Unknown backend or
engine names fail loudly, naming the accepted set.

parsecraft is a core dependency — stock kompend already has it, its
sub-backends and the judge tier's SDK (no extra since parsecraft 2026.10.5);
`kompend[mineru]` adds MinerU as a parsecraft sub-backend; marker is
parsecraft's bring-your-own dependency. See
[ParsecraftParser](document-extraction.md#parsecraftparser-external-adapter)
for the fallback interaction and the diagnostics parsecraft carries into
kompend metadata.

## `kompend index`

Rebuild the vector index for semantic search from the cached wiki.

```text
kompend index [OPTIONS]
```

This is a **recovery command**. A normal `kompend compile` already builds the
index automatically (unless `--no-index`); you only need `kompend index` when
the index is missing, stale, or you changed `compile.embedding.model` or
`attachments.embed` and want to re-embed without a full LLM recompile.

It reads the compiled-wiki snapshot from `.kompend/kompend.db` and rebuilds the
store in place. It does **not** re-ingest attachments or recompile the wiki —
for that use `kompend compile --force --start-at-tier chunk`.

**Options:**

| Flag | Default | Description |
|------|---------|------------|
| `--embed-model` | `compile.embedding.model` | Embedding model for the vector store (overrides config) |
| `--set key=val` | — | Override any config key for this run |

The `attachments.embed` setting (and per-attachment `--embed`/`--no-embed`
flags at registration) controls whether attachment-derived nodes are indexed.
The key was renamed from `search.embed_attachments`; a config still setting the old name is migrated with a warning (see `docs/guides/attachments.md`).

## `kompend attachments`

Manage per-source supplementary files. `add`, `remove`, and `list` are covered
in the [Attachments guide](attachments.md); two maintenance commands need no
compile:

| Command | Description |
|---------|-------------|
| `kompend attachments verify` | Read-only check: orphan directories (slug matches no source) and manifest rows with no file on disk. Exits `1` when anything is found, `0` when clean. |
| `kompend attachments adopt` | Register orphaned files under `attachments/<slug>/` — the same adoption the compile hook runs. Idempotent. |

## `kompend doctor`

Validate configuration and connectivity.

```text
kompend doctor [OPTIONS]
```

**Options:**

| Flag | Description |
|------|-------------|
| `--verbose` | Show the full last-run block and verbose probe logging |
| `--json` | Output in JSON format for machine readability |
| `--extended-model-check` | Also run time-boxed workload probes (prefill rate, bibliography extraction, dependent tool loop, window projection) to judge suitability for a long compile |
| `--reasoning-sweep` | Sweep reasoning effort levels (none/low/medium) across extraction, page-writing and tool-loop probes to compare tokens, latency and validity per stage (several model calls; time-boxed) |

Checks are grouped, and each result prints as soon as it completes:

| Group | Checks |
|-------|--------|
| Providers | `[providers.<name>]` cross-check, Ollama device |
| Workspace | source directory, output directory, parsers, git repository, disk space |
| Decision model | offline result-type grammar, live SystemOne ping |
| Model · `<llm>` | connectivity, capability probes, context window and source, window fit, server window; with `--extended-model-check`, workload probes and projection |
| Vision · `<vlm>` | connectivity, capability probes, context window |
| Embeddings · `<embed>` | connectivity, recorded-tag mismatch |

The LLM block runs after the decision checks - a locally hosted decision model
would otherwise evict the completion model the probes just loaded - and the
embedder runs last for the same reason. A check never raises: a failure is a
printed result.

Every line carries the time its check took (blank below 0.1 s, so the slow lines
stand out), and the run ends with a summary naming the failed checks.

Example output:

```text
kompend doctor  D:\wiki

Last run
  09abe43d · compile · error · 1h 06m
  574 rows across 390 sources · parse cache 100% · degradations: none
  7 failure(s) · most: summarizer/error [context_overflow] ×7
  slowest: parse 21.4s (source_root)
  log: D:\wiki\.kompend\logs\run-09abe43d.log

Providers
  ok      0.9s  ollama-device                     gpu offload 100%

Workspace
  ok           sources-directory                 1204 file(s)
  ok           output-directory                  writable
  fail    0.1s  disk-space                        120 MB free, below 500 MB

Model · provider/model
  ok     21.4s  connectivity-llm                  answered in 3.1s
  ok     48.2s  capabilities-llm                  structured output: prompted; tools: yes

  24 checks · 23 passed · 1 failed · 1m 12s
  failed: disk-space
```

Exit code `0` when nothing fails; warnings print but do not fail the run,
except a missing LLM (`connectivity-llm`), which is a hard failure.

### Last run

`doctor` opens with the last ledger run, because it is available before the
first probe: run id, command, status and duration, rows and sources, the
parse-cache hit rate, degradations, the biggest failure bucket, the slowest item
and the path to the full flight-recorder log. `--verbose` prints the full block

- every slow item and every failure reason - instead of the five-line summary.
`--json` carries the same data under `last_run`. A vault with no runs prints
`last run: no ledger rows recorded yet`.

For one file rather than the whole run, use [`kompend explain`](#kompend-explain).

## `kompend status`

Show per-wiki statistics.

```text
kompend status [OPTIONS]
```

**Options:**

| Flag | Description |
|------|-------------|
| `--json` | Output in JSON format |

Displays:

- Wiki name and config file path
- Source count and total size
- Article count and total word count
- Last compile timestamp
- Health score (if eval is set up)
- Parse quality: how many documents were measured, how many are suspicious,
  and up to three flagged sources with their replacement-character ratio and
  empty-block count (also under `parse_quality` in `--json`)

## `kompend explain`

Explain what the pipeline did to one source file — without `--verbose`. Reads
the per-item ledger and prints the stage-by-stage rows of the latest run that
touched the file, where the wall-clock time went, the attempt's facts
(parser, backend, judge model, cache identity) and every degradation with its
reason code.

```bash
kompend explain sources/notes/stuck.md          # latest run for that file
kompend explain stuck.md                        # file name is enough
kompend explain stuck.md --run r-20261107-3     # a specific run
kompend explain stuck.md --json                 # machine-readable
```

The source argument accepts the ledger name (`sources/notes/a.md`), a bare
file name, or any unambiguous fragment; ambiguous fragments list their
candidates and exit non-zero. The matching MCP tool is `explain`.

## `kompend list-parsers`

Show the ingestion backend and the formats it claims. There is one backend:
parsecraft, which routes each page across its own sub-backends. The command
reports the suffixes it can read and, when `compile.image_mode` extracts figures,
whether the backend crops images itself.

```text
kompend list-parsers [OPTIONS]
```

**Options:**

| Flag | Description |
|------|-------------|
| `--json` | Output in JSON format |

## `kompend query`

Ask a natural-language question against the compiled wiki.

```text
kompend query [OPTIONS] QUESTION
```

`kompend query` loads the cached wiki and uses hybrid search (FTS + vector + token overlap + raw sources fused with reciprocal rank fusion) when an index has been built with `kompend compile --index`.

| Flag | Default | Description |
|------|---------|-------------|
| `--top-k` | `5` | Number of context chunks to retrieve |
| `--scope` | `hybrid` | Search scope: `wiki`, `raw`, `hybrid`, or `graph` (hybrid plus relation traversal) |
| `--format` | `text` | Output format: `text`, `json`, `toon`, or `ison` |
| `--raw` | — | Return raw context chunks without LLM synthesis |
| `--no-classify` | — | Skip intent classification |
| `--adaptive` | — | Adaptive retrieval: zoom in/out or target structured nodes instead of a flat top-K |
| `--remember` | — | Save the question and synthesized answer to the memory store |
| `--verbosity` | `standard` | Answer verbosity: `brief`, `standard`, or `comprehensive` |
| `--tags <group>` | — | Filter results by tag. Comma-separated values within one flag are AND'd; multiple `--tags` flags are OR'd (e.g. `--tags audio,paper --tags video`) |
| `--attr KEY=VALUE` | — | Filter results by source attribute. Repeatable; multiple flags are AND'd. Bare `KEY` matches any value for that key (e.g. `--attr version=2 --attr status`) |

## `kompend capture` and `kompend learn`

Quickly persist notes, facts, or conversation snippets as **source material**
for future compilation. Files land in `sources/_captured/` (capture) and
`sources/_learned/` (learn) — they are *inputs* that the next `kompend compile`
will parse, chunk, and resolve like any other source. See
[Input pipeline](input-pipeline.md) for the full capture/learn/distill/
consolidate story, and
[Wiki structure: input vs output](wiki-structure.md#input-vs-output-where-files-land)
for why captures go under `sources/` rather than `wiki/`.

```bash
# LLM extraction into one or more knowledge items (needs substantive input)
kompend capture "We decided to use QKV projections with RoPE for the attention mechanism"

# Store a fact verbatim (short notes are fine here)
kompend learn "The transformer uses d_model=512 and h=8" --tag attention

# Both accept --attr KEY=VALUE (repeatable) for filterable facts
kompend capture "..." --attr version=2 --attr status=confirmed
kompend learn "..." --attr version=2
```

`capture` runs an LLM extraction over the text, so it rejects inputs shorter
than 80 characters — use `learn` for short verbatim facts.

## `kompend distill`

Synthesize captured notes from `sources/_captured/` and `sources/_learned/`
into coherent wiki pages. Notes are grouped by tag and merged (LLM-powered or
deterministic fallback). Output goes to `sources/_distilled/` — like
`capture`/`learn`, distilled pages are still *inputs* that the next
`kompend compile` will fold into the compiled wiki.

Repeated runs **update** the existing page for each tag group in place (no
accumulating timestamped duplicates), and by default the distilled source
notes are archived to `sources/_archive/<kind>/`. Pass `--no-archive` to
keep them in place.

```bash
# Merge all captured notes into synthesized pages (archives originals)
kompend distill

# Keep the source notes in place
kompend distill --no-archive

# Then compile to incorporate distilled pages
kompend compile
```

`kompend compile --distill` runs this same flow (with the default archiving)
just before compiling, when a single command is more convenient.

## `kompend consolidate`

Find and archive redundant notes across `sources/_captured/`,
`sources/_learned/` and `sources/_distilled/`. Near-duplicates are detected
with rapidfuzz token similarity, plus an embedding tier when an embedding
model is configured. For each duplicate group the newest or longest note is
kept; the rest are archived to `sources/_archive/<kind>/`.

```bash
# Preview what would be archived
kompend consolidate --dry-run

# Archive duplicates (default)
kompend consolidate

# Report only, keep everything in place
kompend consolidate --no-archive
```

## `kompend write`

Write or overwrite a single **finished wiki page** from one or more sources.
Unlike `capture`/`learn`/`distill` (which produce *input* material under
`sources/`), `write` produces a *publication artifact*: output lands directly
in `wiki/write/`, outside the compile pipeline. The page is synthesized from
the cached parse of each `--source` file (continuous prose via LLM, with a
concatenation fallback) and written with default frontmatter
(`title`, `kind=page`, `compiled_at`, `sources`).

```bash
# Write a page from one source
kompend write "Attention Mechanism" --source sources/paper.pdf

# Write from multiple sources with extra frontmatter
kompend write "Transformers" --source a.pdf --source b.docx \
  --frontmatter kind=concept status=draft

# Scaffold a placeholder page (no sources -> body is a pending marker)
kompend write "TODO: fill this in"
```

Because `write` output is not a source, it is **not** re-parsed on subsequent
compiles — it persists as-is under `wiki/write/` until overwritten by another
`write`.

`--source` accepts files, glob patterns, and directories; a bare filename is
searched under `sources/`. `--recursive/--no-recursive` controls whether a
directory argument is descended into and follows `paths.recursive` when unset
(default on).

## `kompend organize`

Re-categorize the files in `sources/` into a hierarchical directory tree
generated by the LLM. Requires a prior `kompend compile` so per-source summaries
are available in `.kompend/kompend.db`. The LLM is given the summaries and
returns a JSON category tree which is then validated and applied.

```bash
# Preview the proposed tree without moving files
kompend organize --dry-run

# Cap the tree at 2 directory levels, require ≥3 sub-categories
kompend organize --max-depth 2 --min-subcategories 3

# Disable single-file collapse (keep deep sub-trees with one file each)
kompend organize --no-collapse-single-file
```

When applied, `kompend organize` first flattens nested files in `sources/` (with
`-2`, `-3` suffixing on collisions), materializes the new directory tree,
moves each file into its assigned category, and rewrites wiki links that
reference the old paths. Updated locations:

- Inline `[filename:start-end]` citations in `wiki/**/*.md`
- the `provenance` table in `.kompend/kompend.db` (per-node citation records)
- `metadata.source_file` in the compiled-wiki snapshot in `.kompend/kompend.db`
- `source_file` in the `tier_state` table of `.kompend/kompend.db`

A report is written to `.kompend/last_organize.json`. Files without an
extraction summary are left in place at the top level.

## `kompend sources`

Manage ingested source files: list them, tag them, set attributes, and export them as clean
markdown. Tags are the same
`metadata.tags` field written by `--tag` at ingestion time; changes here are
persisted in the parse cache in `.kompend/kompend.db` and propagate to
wiki nodes on the next `kompend compile`.

Attributes are `KEY=VALUE` facts per source (`version=2`, `status=draft`) —
same parse-cache persistence and compile propagation as tags. Unlike tags,
attribute values are collected **per source**: a page built from sources with
`version=1` and `version=2` carries `{version: ["1", "2"]}` in its frontmatter
and matches either value in a query filter. Tags stay flat strings for
hierarchy-style structuring (`ml/transformers`).

```bash
# List every ingested source with its tags
kompend sources list

# List only sources carrying a tag (same AND/OR group semantics as query --tags)
kompend sources list --tags paper,attention --tags transformer

# Add / remove a tag on an already-ingested source (no re-ingest needed)
kompend sources tag sources/paper.pdf attention
kompend sources untag sources/paper.pdf attention
# Set / remove a key=value attribute on an ingested source
kompend sources attr sources/paper.pdf version=2
kompend sources attr-rm sources/paper.pdf version

# Export a source as clean markdown, reconstructed from the parse cache
# ("as ingested" — not from the original file)
kompend sources export sources/paper.pdf out.md
```

### `kompend sources export`

The source is rebuilt from the Tier-1 parse cache in `.kompend/cache/`, so the
result is a faithful markdown rendering of what kompend ingested. Figures are
copied to `<output stem>_assets/` next to the output file by default, or
embedded as data URIs with `--inline`. Attachments stay in the vault and are
listed in an `## Attachments` table at the end with relative links.

```bash
# Default: images to out_assets/, annotations + summary as markdown sections
kompend sources export sources/paper.pdf out.md

# Embed images inline; skip extracted knowledge
kompend sources export sources/paper.pdf out.md --inline --annotations off --summary off

# Write extracted knowledge to out_assets/extracted.json instead of sections
kompend sources export sources/paper.pdf out.md --annotations asset --summary asset
```

`--annotations` / `--summary` take `off | inline | asset` and override the
`export.annotations` / `export.summary` config keys (default `inline`). The
`source_id` argument matches the `source_file` recorded at ingestion —
`kompend sources list` shows the exact value to use.

## Environment Variables

All environment variables use the `KOMP_` prefix and map to dotted config keys.

| Variable | Config Key | Description |
|----------|------------|-------------|
| `KOMP_WIKI_DIR` | `paths.wiki_dir` | Project root directory |
| `KOMP_SOURCES_DIR` | `paths.sources_dir` | Sources directory (relative to wiki_dir) |
| `KOMP_OUTPUT_DIR` | `paths.output_dir` | Output directory (relative to wiki_dir) |
| `KOMP_PATHS_RECURSIVE` | `paths.recursive` | Discover sources in `sources/` subdirectories (true/false) |
| `KOMP_INGEST_PARSE_TIMEOUT_S` | `ingest.parse_timeout_s` | Wall-clock budget per parsed source, in seconds (0 = no bound) |
| `KOMP_BLAS_THREADS` | — | Cap for the numeric thread pools (default `min(8, cores)`) |
| `KOMP_LLM_DEFAULT_MODEL` | `compile.llm.default_model` | Default LLM model |
| `KOMP_VLM_MODEL` | `compile.llm.vlm_model` | Vision model for image captioning |
| `KOMP_VLM_HEURISTIC_FILTER_ENABLED` | `compile.vlm_heuristic_filter_enabled` | Enable the structural/pixel figure pre-filter (default false) |
| `KOMP_VLM_HEURISTIC_MIN_ASPECT_RATIO` | `compile.vlm_heuristic_min_aspect_ratio` | Aspect ratio above which a thin figure counts as line-like (default 20.0) |
| `KOMP_VLM_HEURISTIC_MAX_THIN_EDGE` | `compile.vlm_heuristic_max_thin_edge` | Short-edge pixel cap for the line-like verdict (default 96) |
| `KOMP_VLM_HEURISTIC_MAX_ANALYSIS_EDGE` | `compile.vlm_heuristic_max_analysis_edge` | Long-edge cap of the downscaled sample (default 320) |
| `KOMP_VLM_HEURISTIC_MAX_ANALYSIS_PIXELS` | `compile.vlm_heuristic_max_analysis_pixels` | Pixel area above which pixel analysis is skipped (default 2000000) |
| `KOMP_VLM_HEURISTIC_UNIFORM_STDDEV` | `compile.vlm_heuristic_uniform_stddev` | Grayscale stddev at or below which a figure is a near-uniform fill (default 1.0) |
| `KOMP_VLM_HEURISTIC_NEAR_BLANK_STDDEV` | `compile.vlm_heuristic_near_blank_stddev` | Stddev half of the near-blank verdict (default 4.0) |
| `KOMP_VLM_HEURISTIC_NEAR_BLANK_EDGE_DENSITY` | `compile.vlm_heuristic_near_blank_edge_density` | Edge-density half of the near-blank verdict (default 0.001) |
| `KOMP_VLM_HEURISTIC_TRANSPARENCY_RATIO` | `compile.vlm_heuristic_transparency_ratio` | Alpha ratio treated as transparency-dominant — a hint, never a drop (default 0.995) |
| `KOMP_VLM_HEURISTIC_MIN_CONFIDENCE` | `compile.vlm_heuristic_min_confidence` | Minimum verdict confidence for a pre-filter drop (default 0.9) |
| `KOMP_VLM_HEURISTIC_FILTER_ENABLED` | `compile.vlm_heuristic_filter_enabled` | Enable the structural/pixel figure pre-filter (default false) |
| `KOMP_VLM_HEURISTIC_MIN_ASPECT_RATIO` | `compile.vlm_heuristic_min_aspect_ratio` | Aspect ratio above which a thin figure counts as line-like (default 20.0) |
| `KOMP_VLM_HEURISTIC_MAX_THIN_EDGE` | `compile.vlm_heuristic_max_thin_edge` | Short-edge pixel cap for the line-like verdict (default 96) |
| `KOMP_VLM_HEURISTIC_MAX_ANALYSIS_EDGE` | `compile.vlm_heuristic_max_analysis_edge` | Long-edge cap of the downscaled analysis sample (default 320) |
| `KOMP_VLM_HEURISTIC_MAX_ANALYSIS_PIXELS` | `compile.vlm_heuristic_max_analysis_pixels` | Pixel area above which analysis is skipped (default 2000000) |
| `KOMP_VLM_HEURISTIC_UNIFORM_STDDEV` | `compile.vlm_heuristic_uniform_stddev` | Grayscale stddev at or below which a figure counts as a near-uniform fill (default 1.0) |
| `KOMP_VLM_HEURISTIC_NEAR_BLANK_STDDEV` | `compile.vlm_heuristic_near_blank_stddev` | Stddev half of the near-blank verdict (default 4.0) |
| `KOMP_VLM_HEURISTIC_NEAR_BLANK_EDGE_DENSITY` | `compile.vlm_heuristic_near_blank_edge_density` | Edge-density half of the near-blank verdict (default 0.001) |
| `KOMP_VLM_HEURISTIC_TRANSPARENCY_RATIO` | `compile.vlm_heuristic_transparency_ratio` | Alpha ratio treated as transparency-dominant — a hint, never a drop (default 0.995) |
| `KOMP_VLM_HEURISTIC_MIN_CONFIDENCE` | `compile.vlm_heuristic_min_confidence` | Minimum verdict confidence for a pre-filter drop (default 0.9) |
| `KOMP_NOTES_FILE` | `notes.file` | User notes filename |
| `KOMP_RESOLVE_RELATIONS` | `compile.resolve_relations` | Enable typed relation extraction |
| `KOMP_RELATION_CONFIDENCE_THRESHOLD` | `compile.relation_confidence_threshold` | Minimum confidence for relations |
| `KOMP_LLM_AGENTIC_OUTPUT_RETRIES` | `compile.llm.agentic_output_retries` | Output retry budget for agentic agents (default 4) |
| `KOMP_LLM_THROUGHPUT_WINDOW_TOKENS` | `compile.llm.throughput_window_tokens` | Rolling window (output tokens) for the short-term tok/s rate (default 1000) |

## Agentic Mode

kompend uses **agentic multi-turn workflows** for LLM operations that benefit
from on-demand fetching or cross-item synthesis in one session. Instead of a
single-shot call per item, an agentic agent runs one session per task and
iterates via tools — fetching data on demand, batching work, and synthesizing
across sources.

Agentic mode activates when `compile.llm.default_model` is set and the
operation routes through the agentic factory. For the operations it covers,
the agentic variant is the default for the affected CLI commands and MCP
tools, for example:

- `kompend distill` → `DistillAgent` (one session over all tag groups)
- `kompend write` → `WriteAgent` (one session; loads sources on demand)
- `kompend lint verify` → `VerificationAgent` (one session over claims)

Not every operation is agentic: a set is **single-shot by design** (reference
extraction/resolution, capture, categorization, lint rules, WiCER
sub-calls, VLM captioning, doctor, query expansion/CRAG/HyDE). See the
[decision record](../architecture/decisions.md#decision-which-llm-actions-stay-single-shot-by-design)
before proposing to convert one.

The `compile.llm.agentic_output_retries` config key controls the output
retry budget for agentic agents separately from tool retries (see
`compile.llm.output_retries`).

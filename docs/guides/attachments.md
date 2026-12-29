# Attachments

Attachments are supplementary files that belong to a source - photographs, binaries, source code, spreadsheets, or anything else
that is not a parseable document in its own right. Each attachment maintains an explicit
relationship to its parent source, and `attachments.mode` decides how far it travels
through the pipeline (see [Processing modes](#processing-modes)).

## How it works

```text
base_dir/
├── sources/              ← documents (auto-ingested)
│   └── report.pdf
├── attachments/          ← attachments (opt-in)
│   └── report/           ← one subdir per source slug
│       ├── photo.jpg
│       └── data.csv
└── .kompend/
    └── kompend.db           ← single store (attachment manifest, with tombstones)
```

**Slug convention**: `attachments/<source-slug>/`, where the slug is the source's
relative path with `/` → `_`. For `report.pdf` → `report/`. For
`papers/thesis.pdf` → `papers_thesis/`.

Extracted figures share this layout: a page's images are copied to the slug of
**the source they came from** (not of the page's first provenance entry, which
may name a venue or product that is not a source at all). One directory per
source holds each figure once; images a page cannot attribute to a source are
not embedded.

## Processing modes

`attachments.mode` decides how far an attachment travels through the pipeline.
It has three levels:

| Mode | Stored | Orphans auto-adopted | Mentioned in frontmatter | Parsed + indexed | Vector index | Compiled |
|------|--------|----------------------|--------------------------|------------------|--------------|----------|
| `off` | yes | yes | yes | no | no | no |
| `index-only` **(default)** | yes | yes | yes | yes | yes¹ | no |
| `full-ingest` | yes | yes | yes | yes | yes¹ | yes |

¹ needs a configured embedder plus `attachments.embed = true` (the default).
Adoption and the frontmatter mention are mode-independent — `mode` governs only
the content pipeline.

- **`off`** — the file is registered in the manifest and linked from its
  source's frontmatter (`attachments:` list). No parsing, no indexing.
- **`index-only`** — supported attachments (text via the standard parser,
  images via the VLM captioner) are parsed and become raw wiki stub pages that
  the vector index can embed when `attachments.embed = true`. They never enter
  compilation: no summarization tiers, no concept pages. Indexing is node-level,
  so chunking would add nothing. Stubs render into the vault's `assets/`
  folder, stay out of the index catalog, and carry no related-page links -
  the wiki reads clean while search still finds them.
- **`full-ingest`** — attachments are ingested *and* compiled like sources.

The mode governs the content pipeline only: adoption and the frontmatter
mention happen in every mode. Explicitly marked attachments
(`kompend attachments ingest`) are honored wherever the tier runs — indexed as
stubs in `index-only`, compiled as sources in `full-ingest`; `off` is the
kill-switch for the whole tier (no content processing at all). A vault whose
config predates `mode` and sets `ingest_adopted = true` keeps its old behavior
— the resolver upgrades it to `full-ingest` (explicitly naming `mode` always
wins).

## Registering attachments

Use `kompend attachments add` (alias `kompend att add`) to register a file:

```bash
# Register a photo for report.pdf (not ingested)
kompend attachments add report.pdf ./photo.jpg

# Register and mark as ingestible (parsed at compile time)
kompend attachments add report.pdf ./notes.md --ingest

# Override the global embed_attachments setting for this attachment
kompend attachments add report.pdf ./data.csv --ingest --embed
kompend attachments add report.pdf ./private.txt --ingest --no-embed
```

**Flags:**

| Flag | Description |
|------|-------------|
| `--ingest` | Mark as ingestible (parsed during compile). Text/markdown via standard parser; PNG/JPG via VLM caption (if configured). |
| `--embed` / `--no-embed` | Override global `attachments.embed` for this attachment. Without the flag, inherits the global setting. |

## Managing attachments

```bash
# List all attachments (or filter by source)
kompend attachments list
kompend attachments list --source report

# Remove an attachment (tombstone in manifest; file kept on disk)
kompend attachments remove report/photo.jpg

# Read-only check: orphan dirs + manifest rows with no file on disk (no compile needed)
kompend attachments verify

# Register orphaned files on disk (same adoption the compile hook runs; idempotent)
kompend attachments adopt
```

The manifest records one row per path in `.kompend/kompend.db`. Removing an attachment
writes a tombstone row (the file stays on disk); re-adding the same path clears the
tombstone (latest wins).

`kompend attachments verify` reports two findings separately — directories whose slug
matches no source in `sources/`, and manifest rows whose file is missing on disk —
and exits `1` when it finds any, `0` when clean. It is read-only and works before a
compile, unlike the `orphan-attachments` lint rule (which needs a compiled wiki).

## Auto-adoption

At compile start, kompend scans `attachments/<slug>/` for files that have no
manifest entry and registers them automatically:

- `ingestible` depends on `attachments.ingest_adopted` (default `true`):
  text and image extensions become ingestible, binaries are registered
  only. With `false`, adoption only registers the file.
- `embed` inherits the global `attachments.embed` setting.
- Tombstoned paths (explicit `attachments remove`) are never re-adopted.
- Subdirectories whose slug matches no source in `sources/` are skipped —
  the `orphan-attachments` lint rule flags them instead.

This makes recovery from a deleted `.kompend/` lossless for attachments: the
files under `attachments/` are re-registered on the next compile. Run the same
pass on demand with `kompend attachments adopt` (idempotent); check the result
before a compile with `kompend attachments verify`.

## Configuration

```toml
[attachments]
mode = "index-only"     # off / index-only (default) / full-ingest
ingest_adopted = true   # adopted text/image files are marked ingestible (default)
embed = true            # include attachment content in the vector index (default)
```

`search.embed_attachments` is gone from the schema — it was renamed to
`attachments.embed`. An existing config still setting the old name is migrated
at resolve time with a deprecation warning (`kompend config check` reports it as
deprecated, not as an unknown key); new configs use `[attachments] embed`.

## Ingestion rules

| Type | Extensions | Ingestible via |
|------|------------|----------------|
| Text | `.md`, `.txt`, `.csv`, `.json`, `.yaml`, `.xml`, `.html`, ... | Standard parser |
| Image | `.png`, `.jpg` | VLM captioner (requires VLM model configured) |
| Other | `.pdf`, `.docx`, ... | **Rejected** — these are sources, not attachments |
| Binary | `.exe`, `.bin`, ... | Registered only; never ingested |

## Compile behavior

What happens to an ingestible attachment depends on `attachments.mode`
(see [Processing modes](#processing-modes)):

1. **Parse tier**: text attachments are parsed through the standard parser;
   image attachments are captioned via VLM (if `compile.llm.vlm_model` is set,
   otherwise skipped with a warning). In `index-only` mode the result becomes a
   raw stub page; in `full-ingest` mode it is chunked and enters compilation.
   When the decision sidecar is enabled, the figure gate answers
   `informative`, `marginal` or `decorative` for every image first: a
   `decorative` figure is skipped, a `marginal` one is captioned into its
   parent's prose but gets no stub page of its own (see
   [the figure gate](../guides/llm-config.md#decision-model-optional-sidecar)).
2. **Chunk/compile** (full-ingest only): attachment content becomes wiki nodes
   tagged with `source_asset: true` and `parent_source: <slug>` metadata.
   Stub pages carry the same metadata without chunking.
3. **Output**: attachments are not duplicated into the compiled wiki — they stay
   in the vault at `attachments/<slug>/<filename>`; pages mention them via the
   `attachments:` frontmatter key.

## Embedding (search/RAG)

Set `attachments.embed = true` in `kompend.toml` to include ingestible attachments
in the vector index. Per-attachment `--embed` / `--no-embed` overrides take
precedence.

```toml
[attachments]
embed = true   # the default
```

When `attachments.embed = false`, attachment pages are still written into the wiki
but excluded from the vector index.

## MCP tools

Five MCP tools provide attachment access to agents:

| Tool | Description |
|------|-------------|
| `wiki_list_attachments(source?)` | List registered attachments (optionally filtered by source). |
| `wiki_read_attachment(source, attachment_name, offset?)` | Read text content (up to 100KB per call) or metadata for binary files. A longer file names the `next_offset` in the reply — read it to get the rest. |
| `wiki_attachment_info(source, attachment_name)` | Return manifest entry + file metadata. |
| `attachments_verify(wiki_dir?)` | Read-only check: orphan dirs + manifest rows with no file on disk. |
| `attachments_adopt(wiki_dir?)` | Register orphaned files on disk (compile-hook adoption). |
| `attachments_migrate(legacy_slug, live_slug, force=false, wiki_dir?)` | Merge/rename a legacy slug directory and rewrite links; refuses a live target without `force`. |

## Captured and distilled sources

Attachments can be attached to captured or distilled inputs as well:

```bash
kompend attachments add _captured/quick-note.md ./screenshot.png --ingest
```

The source argument is the source slug (relative path with `/` → `_`).

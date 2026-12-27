# Multi-Level Caching in kompend

## Overview

kompend implements a multi-level, content-addressed caching system that makes the
pipeline fully incremental: adding a single source file only re-processes the
minimum necessary work. Every tier output is cached with full dependency tracking —
if nothing changed, everything is skipped.

## Architecture

```text
                          ┌─────────────────────────────────────┐
                          │          CacheStore                  │
                          │  get(layer, deps) → value | None    │
                          │  set(layer, deps, value)             │
                          │  invalidate(layer | None)            │
                          │  has(layer, deps) → bool             │
                          └─────────────────────────────────────┘
                                   │
              ┌────────────────────┼────────────────────┐
              ▼                    ▼                    ▼
        ┌──────────┐        ┌──────────┐        ┌──────────┐
        │  chunk/  │        │ resolve/ │        │ extract/ │
        │ *.pkl    │        │ *.pkl    │        │ *.pkl    │
        └──────────┘        └──────────┘        └──────────┘
              ▼                    ▼                    ▼
        ┌──────────┐        ┌──────────┐        ┌──────────┐
        │generate/ │        │ overview/│        │ (future) │
        │ *.pkl    │        │ *.pkl    │        │          │
        └──────────┘        └──────────┘        └──────────┘
```

## Cache Layers (bottom-up)

Every layer is a row in the vault database (`.kompend/kompend.db`): the chunk
tree lives in `chunks`, everything else in `extractions`. A row is keyed by
`make_cache_key(deps)` and stores its dependency block, so an entry is served
only when every stored dependency still matches the caller's.

### Layer 1: Parse Cache (Tier 1, *existing*)

- **Location**: `.kompend/cache/<sha256-prefix>.json`
- **Key**: SHA-256 of source file bytes + `image_mode`
- **Deps**: none (file content is the input)
- **Value**: `ParsedDocument` (JSON-serialized)
- **Inherited**: was already implemented before this caching work

### Layer 2: Chunk Cache (Tier 1, *new*)

- **Location**: `chunks` table of `.kompend/kompend.db`
- **Key**: `make_cache_key(deps)` over the dependency block below
- **Deps**: `{"source": <sha256 of the document>, "chunk_effective_max": "<n>", "chunker_rule": "<CHUNKER_RULE>"}`
- **Value**: `ChunkTree` (type-tagged JSON)
- **Hooks**: `Pipeline._process_one()` in `pipeline.py`
- **On hit**: skips `chunker.chunk()` entirely

### Layer 3: Resolution Cache (Tier 2, *new*)

- **Location**: `.kompend/cache/resolve/<sha256-key>.pkl`
- **Key**: `sha256(chunk.text)` + `vlm_model`
- **Deps**: `{"chunk_text": <sha256>, "vlm_model": "<model>"}`
- **Value**: `ResolvedChunk`
- **Hooks**: `Pipeline._resolve_chunks()` in `pipeline.py`
- **On hit**: skips VLM enrichment for that chunk

### Layer 4: Extraction Cache (Tier 3 Phase 1, *new*)

- **Location**: `.kompend/cache/extract/<sha256-key>.pkl`
- **Key**: `sha256(source_text)` + `model` + `extract_budget`
- **Deps**: `{"source_text": <sha256>, "model": "<model>", "extract_budget": "<n>"}`
- **Value**: `Extraction` (summary, entities, concepts, tags)
- **Hooks**: `TwoPhaseCompiler._extract_one()` in `two_phase.py`
- **On hit**: skips LLM extraction call for that source
- **Gate**: the reference-extraction pre-pass that runs before extraction (and caches its located sections) is opt-in via `compile.reference_extraction` (default off) — when off, no reference calls are made and bibliography sections stay in source chunks

### Layer 5: Generation Cache (Tier 3 Phase 2, *new*)

- **Location**: `.kompend/kompend.db` (`generate` layer)
- **Key**: `sha256(all_extractions)` + `model` + `gen_source_segment` + `concepts_per_batch`
- **Deps**: `{"extractions": <sha256>, "model": "<model>", "gen_source_segment": "<n>", "concepts_per_batch": "<n>"}`
- **Value**: `CompiledWiki` (nodes, edges, toc)
- **Hooks**: `TwoPhaseCompiler.compile()` in `two_phase.py`
- **Per-page cache**: `.kompend/kompend.db` (`generate_page` layer) caches each validated `GenerationPage` under `{"source_text": <hash of the concept's own source texts>, "concept": <concept hash>, "pinned_facts": <hash>, "prompt": <template+config hash>, "stage": "page_source_local", "model": "<model>"}`. The concept hash is order-independent for list fields (sources, definitions, aspects), so reordering from extraction or merge does not invalidate a page; raw-hash entries from the first source-local cache release migrate on hit. The cache is resolved before planning generation units, so cached concepts are absorbed first and never create sessions; the remaining concepts are then packed into as few sessions as the concept and material budgets allow (mixed-source sessions use whole material when it fits, otherwise relevant evidence windows with full sources reachable through `search_sources`/`read_source_window`). Entries written under the previous whole-segment key are migrated on first hit (matched by concept payload and config, ignoring the old segment hash, so migration also survives source-set growth); `no_cache` bypasses it, `cache_ignore_model` drops `model`.
- **On hit**: skips all LLM generation calls; returns cached wiki directly

### Layer 6: Overview Cache (post-compile, *new*)

- **Location**: `.kompend/cache/overview/<sha256-key>.pkl`
- **Key**: `sha256(all_node_contents)` + `model` + `overview_budget`
- **Deps**: `{"source_texts": <sha256>, "model": "<model>", "overview_budget": "<n>"}`
- **Value**: `str` (the overview markdown)
- **Hooks**: `write_overview()` in `wiki_index.py`
- **On hit**: skips LLM overview synthesis, reads cached markdown

## Dependency Tracking

Every cache entry stores a `deps` dict mapping dependency names to their
content hashes *at the time the entry was created*. On lookup, the caller
provides the **current** hashes of all dependencies. If any stored hash
differs from the current one, the entry is treated as stale and a cache
miss is returned.

This means:

- **File change**: source file modified → `sha256(source_bytes)` changes →
  chunk, resolve, extract caches all miss automatically
- **Config change**: `chunk_size` changed → `chunk_size` in deps changes →
  chunk cache miss; downstream caches still hit if their deps unchanged
- **Model change**: `default_model` changed → extract/generation cache miss
  (opt out with `compile.cache_ignore_model` / `--ignore-model`, then the
  model is left out of the keys entirely)

## Invalidation & Bypass

| Control | Mechanism | Effect |
|---------|-----------|--------|
| `--reparse` | `PipelineConfig.reparse` | Re-parses every source (bypasses the parse and chunk caches); cached LLM results are kept |
| `compile.no_cache` | `PipelineConfig.no_cache` | Bypasses all cache reads (still writes), LLM results included |
| `--ignore-model` | `PipelineConfig.cache_ignore_model` | Drops the model from the extract/generation/summary cache keys, so a model switch keeps cached LLM products (pages keep the model tag they were generated with) |
| `--force` | `PipelineConfig.force` | Calls `CacheStore.invalidate()` at pipeline start, then re-processes everything |
| Per-layer | `KOMP_CACHE_DISABLE=chunk,resolve` | Future - env var parsed after tier state work |

## Tier State (Complementary)

The `TierStateStore` (`.kompend/compile_state.json`) tracks the highest
completed tier per source file. It works alongside the CacheStore:

- **Tier 1**: recorded after chunking
- **Tier 2**: recorded after resolution
- **Tier 3**: recorded after compilation
- **Tier 4**: recorded after output

This provides a "nothing to do" fast path: if all sources have
`current_tier >= N` and all cache dependencies match, the tier can be
skipped without cache lookups.

## Implementation Details

### CacheStore (`src/kompend/core/cache_store.py`)

```python
class CacheStore:
    def get(self, layer: str, deps: dict[str, str]) -> Any | None
    def set(self, layer: str, deps: dict[str, str], value: Any) -> None
    def has(self, layer: str, deps: dict[str, str]) -> bool
    def invalidate(self, layer: str | None = None) -> None
```

- **Storage format**: Pickle files (`.pkl`) with atomic write-to-temp-then-rename
- **Key derivation**: `sha256(json.dumps(deps, sort_keys=True))[:16]`
- **Cache directory**: `.kompend/cache/<layer>/<key>.pkl` (resolved via `VaultPaths.cache_dir`)
- **Thread safety**: Different keys → different files → no contention;
  atomic writes prevent partial reads

### Make Cache Key (`src/kompend/core/cache_store.py`)

```python
def make_cache_key(deps: dict[str, str]) -> str:
    """16-char hex key from sorted dependency dict."""
```

Used externally by callers that need to reference cache entries without
loading them.

## Commits

| Commit | Layer | Description |
|--------|-------|-------------|
| `02167c1` | Foundation | CacheStore class + 17 unit tests |
| `9824ae3` | Chunk, Resolve, Extract | Per-source cache wiring in pipeline.py and two_phase.py |
| `c60b569` | Generate, Overview | Generation cache + overview cache |
| `b23c68b` | Tier state + invalidation | Tier state updates, force invalidation |

## Future Optimizations

1. **SQLite backend**: replace remaining legacy pickle paths with SQLite for better concurrent
   access and lower overhead
2. **Cache compaction**: periodic cleanup of orphaned entries
3. **Memory cache**: LRU cache in front of disk cache for hot paths

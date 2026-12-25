# DOX — kompend.core.cache

<!-- on entry: loaded when agent enters src/kompend/core/cache -->
<!-- parent: ../../../../AGENTS.md | .agents/POLICIES.md, .agents/CODE.md, .agents/FILES.md, .agents/CHECKS.md -->

## Purpose

Content-addressed JSON cache with dependency validation. Serializes
dataclasses, `Path`, `StrEnum`, `bytes`, and `tuple` via custom JSON codecs.

## Modules

| Module | Contents |
|--------|----------|
| `store.py` | `CacheStore`, `make_cache_key`, `_encode_json`, `_decode_json`; plan keys: `SUMMARIZER_PLAN_LAYER`, `summarizer_tree_hash`, `summarizer_task_hash`, `summarizer_policy_key`, `summarizer_plan_deps` |

## Layers in use

| Layer | Key | Value |
|-------|-----|-------|
| `caption` | image digest (`Attachment.content_digest` or path) + caption prompt identity + model | caption, gate verdict, `AttachmentStatus` |
| `reference` | source path + window digest + reference-extraction prompt identity + model | extracted references |
| `probe` | WiCER batch text + probe prompt identity + model | probe Q&A pairs |
| `wicer-eval` | wiki segment digest + probes digest + judge prompt identity + model | per-probe verdicts |
| `generate_page` | segment text digest + concept payload + pinned facts + generation prompt identity + model | one validated `GenerationPage` |

Every layer omits the model when `compile.cache_ignore_model` is set: a model
swap is not a content change.

## Rules

- Import: `from kompend.core.cache.store import CacheStore`.
- A `StrEnum` that reaches the cache must be registered in `_CACHE_ENUMS` —
  the codec tags enums by class name and raises `ValueError` on an unknown
  tag when decoding — so every `StrEnum` reachable from a cached dataclass
  (`CompiledWiki.edges` → `EdgeType`, `WikiNode.node_type` → `NodeType`, …)
  must be in `_CACHE_ENUMS`. A missing entry is not a normal miss: the entry
  was paid for, cannot be read, and `get()` now logs that at `WARNING`.
- Depends on `kompend.core.models` (for dataclass serialization) and
  `kompend.core.utils.time` (for cache timestamps).
- Different inputs write to different cache files; writes are atomic
  (temp-then-rename). Thread-safe by design.

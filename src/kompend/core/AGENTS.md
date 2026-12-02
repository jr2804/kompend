# DOX — kompend.core

<!-- on entry: loaded when agent enters src/kompend/core -->
<!-- parent: ../../../AGENTS.md | .agents/POLICIES.md, .agents/CODE.md, .agents/FILES.md, .agents/CHECKS.md -->

## Purpose

Core data models, pipeline orchestration, configuration, caching, and shared
utilities for the kompend pipeline. This is the foundational layer that all
other kompend subsystems build on.

## Ownership

- `src/kompend/core/` — shared foundation (models, paths, config, pipeline, utils)
- No business logic belongs here beyond pipeline orchestration and data model
  serialization

## Local Contracts

- Import paths follow the nested-package layout; import from the package root
  (e.g. `from kompend.core.models import Chunk`), not from individual submodules
- `core/text/` holds pure text utilities with no `kompend.*` imports at module
  scope (`matching.py` similarity, `encoding.py` UTF-8 detection,
  `pipes.py` prose-pipe escaping, `rumdl.py` markdown normalisation,
  `windows.py` line-aligned content windowing, `page_media.py` the figures
  and tables a page body shows). They are the only sanctioned
  place for string-in/string-out helpers shared across tiers.
- `core/text/density.py` owns the chars-per-token heuristic
  (`CONSERVATIVE_CHARS_PER_TOKEN`, `conservative_tokens`). Every stage that
  sizes a request counts with it — the planner, the request-fit guard and the
  compaction estimator — so a planned request cannot arrive over the window.
  A second ratio anywhere else is a bug.
- `identity.py` owns **how a source is identified**: `source_key(stem,
  content_hash)` → `<stem>-<hash8>`, never the path. The parse cache, the chunk
  cache and `tier_state` all derive their keys from it, so a source may be
  moved or regrouped and stays the same source, while two same-named files with
  different content stay two. Do not hand-build such a key anywhere else.
- One normaliser per concern: markdown formatting goes through
  `core.text.rumdl` (text/batch variants) or `output.renderer.format_output`
  (file sweep) — never a second hand-rolled formatter
- Path constants — see `.agents/FILES.md`; new-code checklist — see
  `.agents/CHECKS.md`
- Python antipatterns — see `.agents/CODE.md`; text-in-code — see
  `src/kompend/AGENTS.md`

## Child DOX Index

| Path | Scope |
|------|-------|
| `page_builder.py` | Wenmode-based Markdown AST builder (shared by core and output modules) |
| `keys.py` | Config dotted-key constants and the `EnvVar` re-export - the light boundary the CLI imports |
| `vocab.py` | CLI-facing `StrEnum` vocabularies (verbosity, export, lint output, LLM data format) - no pydantic |
| `types.py` | Cross-cutting runtime vocabularies — `ReasonCode` (item-path failure/degradation code) and `StageOutcome` (per-attempt stage outcome: ok/cached/skipped/failed/timeout/degraded); stdlib-only, import-cheap |
| `cancel.py` | Cooperative cancellation — `CancelState` token, `KompendCancelled` (BaseException), `CANCEL_WINDOW_SECONDS`, `CANCEL_EXIT_CODE` |
| `ignore.py` | Central ignore/pattern matching + special-dir exclusion (`.kompend/`, `sources/_archive/`) for all source discovery |
| `config/AGENTS.md` | Configuration system — resolution, precedence, TOML schema |
| `models/AGENTS.md` | Data models — enums, elements, chunks, structured data, trees, wiki, citations |
| `pipeline/AGENTS.md` | Pipeline orchestration — orchestrator, config, state, ingest |
| `purge/AGENTS.md` | Derived-state removal — the targets a purge may remove, and what it keeps |
| `purge/AGENTS.md` | Derived-state removal — the purge targets and what each one removes |
| `resolution/AGENTS.md` | Programmatic Tier 3 resolution — entity registry, cross-reference checker |
| `cache/AGENTS.md` | Content-addressed cache store |
| `store/AGENTS.md` | Single non-vector SQLite store (`.kompend/kompend.db`) — schema, connection, clean-cut policy |
| `templates/AGENTS.md` | Layered Jinja2 template loading |
| `trust/AGENTS.md` | Actor identity and trust/privacy |
| `reporting/AGENTS.md` | CLI observability reports — log, runlog |
| `utils/AGENTS.md` | Pure utilities — time, exception formatting |

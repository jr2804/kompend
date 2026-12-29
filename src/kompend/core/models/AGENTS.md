# DOX — kompend.core.models

<!-- on entry: loaded when agent enters src/kompend/core/models -->
<!-- parent: ../../../../AGENTS.md | .agents/POLICIES.md, .agents/CODE.md, .agents/FILES.md, .agents/CHECKS.md -->

## Purpose

Canonical data models and serialization contracts for the kompend pipeline.
Every data structure that crosses a tier boundary or a file boundary is
defined here. Import from the package root: `from kompend.core.models import Chunk`.

## Structure

| Module          | Contents                                                                                                                                                                  |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `enums.py`      | StrEnum key contracts (`MetadataField`, `WikiField`, `ChunkField`, `ChunkNodeField`, `ChunkTreeField`, `StructuredField`), `ElementType`, `ATOMIC_TYPES`, `NodeType`, `OkfField`, `EdgeType` |
| `kinds.py`      | `KIND_FOLDERS` (NodeType value → vault folder) and `KindFolder` — lives here, not `core/paths.py`, because paths → models → paths would cycle |
| `elements.py`   | `DocumentElement`, `ParsedDocument` (Tier 1 output)                                                                                                                       |
| `chunks.py`     | `Chunk`, `ResolvedChunk` (Tier 2–3 output), `ImageRef` — `source_file` is a figure's attribution; optional `attachment_owner` names the source whose `attachments/` dir holds it (a split child's parent) |
| `structured.py` | `EquationVariable`, `StructuredTable`, `StructuredEquation`, `StructuredFigure`, `StructuredData`, serialization helpers                                                  |
| `trees.py`      | `ChunkNode`, `ChunkTree`, `CHUNK_TREE_CACHE_VERSION`                                                                                                                      |
| `wiki.py`       | `WikiNode`, `CompiledWiki`, `CrossReferenceIssue`, `CrossReferenceResult`, `ExtractionStats`, `load_cached_wiki` (Tier 4 output), and the `wiki_snapshot` kinds `last`/`compiled`/`progress` with `write_wiki_snapshot_payload`/`load_wiki_snapshot` (`progress` is inspection-only, never a load input). `WikiNode.description` is the first prose line: headings and media-only lines (a figure embed) are skipped, so a page never describes itself by a figure path |
| `metadata.py`   | Narrowing helpers for `MetadataValue` — `meta_str`, `meta_int`, `meta_float`, `meta_str_list`, `meta_str_dict`, `meta_str_list_dict`, `meta_dict`, `meta_dict_list`, `meta_list_dict`, `meta_float_dict` |
| `citations.py`  | `Citation`, `extract_citations`, `merge_duplicate_citations`, `LIFECYCLE_*` constants                                                                                     |
| `references.py` | `Reference`, `Author`, `ReferenceExtractionOutput` — bibliographic refs (CSL JSON-aligned)                                                                                |
| `attachments.py` | `Attachment`, `AttachmentManifest`, `adopt_orphan_attachments`, `compute_content_digest`, `live_attachment_slugs` (+ `AttachmentLiveness`/`LiveSlugOutcome`) — attachment registry (store-backed, latest-wins). `content_digest` (sha256\[:16\] of the bytes) is computed at every registration, `''` on legacy rows. `live_attachment_slugs` is the one liveness answer the lint rules and adoption share: a slug under a protected source subdir is `protected`, not `dead` |
| `__init__.py`   | Public re-exports — import from here, not from submodules                                                                                                                 |

## Rules

- **Import from the package root.** Never import from `kompend.core.models.chunks`
  etc. — use `from kompend.core.models import Chunk`.
- **Every dict key is a StrEnum member.** See `src/kompend/AGENTS.md`:
  Antipattern 5 (hard-coded schema/field-name strings).
- **One vocabulary per domain.** `NodeType` is the only node-type vocabulary
  (`node_type` values, OKF `type` labels — `node_type_from_okf_type()` maps an
  OKF label back, unknown → `NodeType.CONCEPT`); `OkfField` holds the OKF
  frontmatter keys. No bare `"concept"` / `"type"` literals at a call site.
- **Serialization methods live on the dataclass.** Each model has `to_dict()`
  / `from_dict()` using enum-backed keys — no standalone helpers.
- **Narrow metadata through the helpers.** `WikiNode.metadata` holds
  `MetadataValue`; read it with `meta_*` from `metadata.py` instead of casting
  by hand — they return an empty list/dict or the given default, never raise.
- **No text-in-code.** See parent doc.
- **Statements are Core objects, not SQL strings.** A model module that reads or
  writes its table goes through `core_connection` and the shared table from
  `core.store.tables` (`select(...)`, `sqlite_insert(...).on_conflict_do_update`).
  String-built SQL would need a `# ruff: noqa: S608` waiver, and a module-wide
  waiver hides every later statement in that file from bandit.
- `enums.py` has zero internal dependencies; all other modules import from it.

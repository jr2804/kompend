# DOX — kompend.core.purge

<!-- on entry: loaded when agent enters src/kompend/core/purge -->
<!-- parent: ../../../AGENTS.md | .agents/POLICIES.md, .agents/CODE.md, .agents/FILES.md, .agents/CHECKS.md -->

## Purpose

Describe and remove the derived state a vault accumulated: the parse cache,
the cached model answers, the compiled pages, the vector index, the query
memory and the run history.

## Ownership

- `src/kompend/core/purge/plan.py` — the targets and what each one removes
- `src/kompend/core/purge/run.py` — the removal itself
- The CLI command and the MCP tool only delegate here; neither decides what a
  target removes.

## Local Contracts

- A plan is built before anything is deleted, and the dry run and the real
  run share that plan — a dry run shows exactly what a real run would do.
- A purge never removes user input or configuration: `sources/`,
  `attachments/`, `kompend.toml`, `.kompend/config.toml`,
  `.kompend/rumdl.toml`, `.kompend/parsecraft.toml`, `.gitignore` and
  `.kompend/agent-memory/` stay. The `attachment_manifest` rows stay too —
  a tombstone there is a user removal, not derived state.
- Every target names its store tables and its paths in `plan.py`. A new
  layer joins a target there, never in a command module.
- Store table names come from `kompend.core.store.schema`, artifact paths
  from `kompend.core.paths` — never a literal.
- The wiki sweep mirrors the wiki writer's own stale sweep: generated pages
  go, the folders a user wrote in stay, and the log page stays (it is a run
  log, not a compiled page).
- The removal is idempotent: a target that was already purged removes
  nothing and reports nothing.
- The running command's own run log is held back (the plan lists it under
  `keep`): the command is still writing it.
- A path that cannot be removed — another process holds it open — is reported
  as kept, never raised: the rest of the purge still has to happen. The
  command then exits 1 and names the paths it could not remove.
- Each target states what it costs the user (`_NOTES`); those notes are
  printed before the removal is confirmed.

## Work Guidance

- A new target is a `PurgeTarget` member plus its tables, paths and note in
  `plan.py`; the run path needs no change.

## Verification

- `uv run --no-sync pytest tests/unit/test_purge.py -q`

## Child DOX Index

| Path | Scope |
|------|-------|

# DOX — kompend.lint

<!-- on entry: loaded when agent enters src/kompend/lint -->
<!-- parent: ../../../AGENTS.md | .agents/POLICIES.md, .agents/CODE.md, .agents/FILES.md, .agents/CHECKS.md -->

## Purpose

Linting and remediation for compiled wiki pages. Structural rules run
programmatically; LLM-powered rules use ``LintRuleAgent`` for semantic checks.
Remediation uses ``RemediationAgent`` to auto-fix findings.

## Ownership

- ``src/kompend/lint/`` — lint rules, runner, remediation, gap analysis, history

## Architecture

| Module | Contents |
|--------|----------|
| ``base.py`` | ``Severity``, ``LintRuleOutcome``, ``LintResult``, ``BaseLintRule`` ABC |
| ``details.py`` | ``LintField`` — the only owner of a finding's ``details`` keys — and ``LintDetails``, the shape those keys describe. Its own module because a dataclass default names it, and the formatter sorts plain classes BELOW the dataclasses |
| ``runner.py`` | ``LintRunner``, ``LintReport`` — orchestrates rule execution; ``LintReportPayload``/``LintResultPayload`` are the validated wire shapes (dumped to JSON, loaded from history) |
| ``structural/`` | The programmatic rules, one module per family (see **Structural families** below); ``structural/__init__.py`` is the registry — ``STRUCTURAL_RULES``, ``RULE_BY_NAME`` and the re-exported rule classes, so ``kompend.lint.structural`` stays the one import path |
| ``flow.py`` | ``LintStep`` (the planned step names, also the history ``context``), ``run_full_lint_flow``/``_run_pass`` (one pass over a rule set, fixes persisted), ``persist_lint_fixes``, ``_make_lint_agent``, and ``CHECK_STEP_RULES`` — the deterministic rules of the ``check`` step |
| ``llm_rules.py`` | ``LLM_RULE_BY_NAME`` — LLM-powered semantic rules |
| ``remediation.py`` | ``RemediationAutoFixer`` — auto-fix for structural + LLM findings |
| ``gap_analysis.py`` | Gap recommendations from lint reports; broken-wikilink findings stratified into ``alias`` vs ``missing`` resolutions; recorded generation holes (``decision_unjudged_segments``, ``budget_exhausted_segments``) named as HIGH recommendations via ``unjudged_from_cached_wiki`` / ``budget_exhausted_from_cached_wiki``, wired into the `lint gaps` CLI and the MCP `lint_gaps` tool |
| ``_remediation_gaps.py`` | Gap-specific remediation logic; generated pages route through ``MarkdownWriter`` (→ ``concepts/`` + index regen) |
| ``history.py`` | Nested pydantic records (``LintEntry``/``LintRunOptions``/``LintLlmMeta``/``LintConfigSnapshot``/``LintWikiMeta``) + ``save_lint_entry``/``load_lint_history``/``prune_lint_history``/``report_from_dict`` and ``persist_history`` (one run → one entry) — lint run history in the ``lint_runs`` table of ``.kompend/kompend.db``. ``LintEntry.from_row()``/``to_columns()`` are the only owners of the table's 7-column shape; adding a column means adding a field and a ``_COLUMNS`` name |

## Structural families

``src/kompend/lint/structural/`` — one module per rule family.

| Module | Rules |
|--------|-------|
| ``links.py`` | ``broken-wikilinks``, ``kompend-reference`` + the wikilink vocabulary |
| ``images.py`` | ``image-embed`` + the image vocabulary |
| ``structure.py`` | ``orphan-page``, ``duplicate-title``, ``empty-page``, ``heading-skip`` |
| ``metadata.py`` | ``missing-frontmatter`` |
| ``sources.py`` | ``stale-page``, ``source-not-found`` |
| ``attachments.py`` | ``orphan-attachments``, ``unreferenced-attachments`` + the two public helpers |
| ``references.py`` | ``duplicate-references`` |
| ``markdown.py`` | ``rumdl`` (+ ``RumdlFinding``, the rumdl wire shape) |

## Rules

- **An LLM rule call is long-context and slow.** `lint.llm_timeout` (default
  300 s) governs it, separately from `compile.llm.request_ceiling_s`. The retry policy is
  not lint's own: `LlmLintRule._call_agent` makes one attempt and the agent base
  retries a transient failure (`compile.llm.transient_retries`). A failed call
  raises — it never returns `None`.
- **A failed unit becomes a SKIP result, not a missing one.** Every rule opens
  `UnitFailureLog(stage=self.name)` (vocabulary in `agents/AGENTS.md`), calls
  `attempted()` per unit, records each exception, emits one `SKIP` result whose
  message names the kind (`No result (empty_answer): …`), then `check()`s
  against `compile.llm.batch_failure_threshold_ratio` / `_min` before returning.
  Dropping a page silently shrinks the denominator and *raises* the health
  score — never do it.
- **One scorer.** `flow._rich_report` IS `runner._build_report`
  (severity-weighted: ERROR=3, WARNING=2, INFO=1, `100*max(0, 1-penalty/max)`).
  A second formula anywhere means two different numbers for one run.
- **The semantic pass runs LLM rules only.** A `LintRunner` without explicit
  `rules` and with `enable_llm=True` resolves to `LLM_RULE_BY_NAME` alone: the
  structural rules ran in the deterministic pass and must not run again - the
  old shape re-ran them, duplicating every finding and doubling wall time
  (knox-a8lo). Explicit `rules=[...]` is never reshaped.
- **The score counts unique, open findings.** `flow._merge_results` returns
  `(unique, raw_total)`, keeping the first of each exactly-equal finding
  (rule, outcome, severity, message, page_id, canonicalized details JSON).
  `_rich_report` scores over `unique` and records `raw_findings` in the
  payload and the log header, so the raw count survives without inflating
  the score. A FAIL result with `fix_applied` is resolved: it counts in
  `fixed`, not in `failures`, and costs no health penalty
  (`total_checks == failures + fixed + passes + skips`).
- **Lint verifies; the write-time gate fixes.** The vault writer resolves
  wikilinks (learned alias map first, then the shared acceptance band
  `core.text.matching.WIKILINK_ALIAS_ACCEPTANCE` - lint's short-form-alias
  WARNING band IS that band) and normalizes markdown before the write
  (knox-qfg2), so a freshly compiled bundle carries no resolvable broken
  wikilinks and no MD009/MD012/MD022/MD047 findings. `broken-wikilinks`
  fires for targets the writer could not resolve; the detection floor (25)
  stays lint's own severity policy.
- **The terminal shows a bounded report; the file shows everything.** A
  lint run over a big vault yields hundreds of findings, so the console prints
  the verdict plus (at most) one line per failing rule and points at
  ``.kompend/lint-log/<stamp>.md``. Never print `report_to_text` from a
  pipeline path: it is for `--verbose-lint` and `kompend lint show`.
  The progress bar renders on transitions only (`auto_refresh=False` +
  `flow._tick`) - never on a timer (knox-6ut8). `run_full_lint_flow` starts
  the bar explicitly (an unstarted rich Progress renders nothing), `_plan`
  counts the loaded wiki's nodes, and the LLM rules report per-page/per-batch
  ticks through `LintRunner.run(on_item=...)` / `BaseLintRule.report_progress`
  so the bar moves during a long semantic pass.
- **Remediation writes pages, rules write JSON.** The remediation step uses
  `RemediationAgent` (free-text page writer); the lint-rule agent's
  `BaseModel | str` output cannot produce a page and fails validation. A single
  failed page is a skipped action, never an exception that ends `lint all`.
- **The shipped rumdl default allows only the bibliography anchor.** MD033
  ``allowed-elements = ["a"]`` (other inline HTML still fails); footnote
  ordering is guarded by MD067 being explicitly enabled (rumdl 0.4.4 has no
  ``[footnotes] check-ordering`` table); enable/fix lists stay empty so a
  rule kompend's lint flow never runs is not silently turned on.
- **Fragment links must resolve to an emitted anchor.** ``kompend-reference``
  checks cross-page ``page.md#anchor`` links against the target node's anchors
  and ``wiki.metadata[REFERENCES_ANCHORS]`` (or the written bundle when
  ``sources_dir`` is supplied); a dangling ``references.md#missing`` fails.
- **A lint pass writes only the pages it changed.** Remediation and
  fix persistence use `VaultWriter.write_pages` — never a full vault rewrite —
  so `references.md`, summaries, quality, log and untouched pages keep their
  bytes (including rumdl formatting). A missing bundle file for a fix is a
  WARNING naming the node, never a silent no-op; written paths come from
  `output.page_paths.node_bundle_path`, the same mapping the writer uses.
- **One definition per question.** Which rules count as the deterministic
  ``check`` step (``flow.CHECK_STEP_RULES``), what the steps are called
  (``flow.LintStep`` — the same values the history row records as
  ``context``), and how a finished run becomes a history entry
  (``history.persist_history``) live here, never in a caller: the
  CLI commands and the MCP tools both consume them, and a copy in either layer
  drifts (the MCP tools used to import both from the CLI command module).
- **One home for the structural registry.** ``structural/__init__.py`` owns
  ``STRUCTURAL_RULES`` and ``RULE_BY_NAME``. Each family module names the rules
  it contributes (``IMAGE_RULES``, ``LINK_RULES``, ``METADATA_RULES``,
  ``PAGE_STRUCTURE_RULES``, ``SOURCE_RULES``, ``ATTACHMENT_RULES``) and the
  registry concatenates them — a family gains a rule without the registry
  changing. ``rumdl`` and ``duplicate-references`` are config-dependent
  factories: they are registered by name in ``RULE_BY_NAME`` only and
  instantiated by ``LintRunner._resolve_rules``.
- **A finding's details have a documented shape.** ``LintField`` in
  ``details.py`` owns every key a rule writes into a finding's ``details``;
  ``LintDetails`` declares its type, and both ``LintResult.details`` and
  ``RemediationAction.details`` are typed with it. Write and read through the
  enum member — a bare key string is a field-name literal. A typo is then a
  type error instead of a silently different record in the lint history. A new
  key is declared in both, in the block of the rule that owns it; a fix path
  may add ``error`` to a finding that already carries one.
- **A detail key that names a file holds a ``Path``, and says ``_file``.**
  ``attachment_file``, ``markdown_file``, ``source_file`` — never ``path``,
  ``file`` or ``target`` for a filesystem path; those bare nouns name nothing
  a reader can act on. ``_PATH_KEYS`` in ``details.py`` lists them and
  ``tests/unit/test_lint_details.py`` pins the set to the annotations, so a new
  path key cannot be added as a string. The payload is relative in memory and a
  relative POSIX string in the store: ``details_for_storage`` refuses an
  absolute path at that boundary, because ``.kompend/kompend.db`` must survive a
  moved vault. ``target`` stays a ``str`` — a wikilink target is a page name.
- **The reader drops nothing** — a legacy record keeps every key it carries, and
  a string under a path key (a row an older build wrote) loads as a ``Path``.
- **Rule names and detail keys are contracts.** Rule names are dispatched by
  string outside this package (``gap_analysis.py``, ``runner.py``, ``flow.py``),
  and ``broken-wikilinks`` findings carry the ``alias_of``/``target`` detail
  keys that ``compilation/flows/generation`` reads to learn aliases. Renaming
  a rule or a key degrades gap analysis and alias learning silently.
- **One liveness answer.** ``live_attachment_slugs`` in
  ``core/models/attachments.py`` is the only place that decides whether an
  attachment slug belongs to a source: ``live`` for an ordinary source,
  ``protected`` for one under ``sources/_captured/`` and friends, ``dead``
  otherwise. Both destructive rules and auto-adoption call it — three copies
  used to disagree, and ``orphan-attachments`` deleted the figures of a
  captured note while ``unreferenced-attachments`` kept them. A protected slug
  is neither an orphan nor prunable, and it is not adopted.
- **An orphan finding is one dead-slug directory, not one file.** The
  directory finding carries `attachment_dir`, `file_count`, `bytes` (this
  directory), `total_bytes` (all orphan directories), `dead_since` and
  `files` (per-file detail for verbose consumers), and costs one score penalty;
  fix deletes only its listed files. `kompend lint check --fix-destructive`
  prints each directory and its bytes before the runner deletes it, and
  `kompend attachments migrate <legacy> <live>` merges/renames the directory
  and rewrites bundle references, node metadata and manifest rows (refusing a
  live/existing target without `--force`).
- **The attachment rules delete files.** ``orphan-attachments`` and
  ``unreferenced-attachments`` are ``destructive`` and run only behind the
  runner's ``fix_destructive`` opt-in. Their ``fix()`` takes the ``sources_dir``
  it is told about, exactly as ``check()`` does — never a directory remembered
  from an earlier call, which is how a fix once deleted figures in a vault the
  scan it answered had never seen.
- **A page link outranks the slug.** ``orphan-attachments`` keeps every file a
  compiled page links to, whatever its directory is named. A vault carries slug
  forms from older kompend versions (the slug grew a path prefix when sources
  moved into subdirectories) and the pages still link those directories — the
  source is alive, only the directory name is history. Deleting such a file
  breaks the wiki (a legacy-slug vault had 1391 live links into it). The kept
  files are reported as one PASS summary; only files no page links to stay in
  the FAIL set.
- **A link target is parsed, not pattern-matched.** ``_link_targets`` reads a
  page with markdown-it-py (``commonmark`` + ``html``) and takes the
  destination from image/link tokens plus ``src``/``href`` in raw HTML. Three
  hand-rolled misses each deleted a page's own figure: a link title
  (``![f](x.png "Figure 1")``) kept the title inside the path, an
  angle-bracket destination kept its brackets, and a reference definition was
  invisible. A destination may hold balanced parentheses — a figure named
  ``..._Assessment_(POLQA),_Standard__0b467ca.jpg`` — and the parser resolves
  that too, so no depth counter is needed. Fenced and inline code yield no
  link token: a documentation example never protects a file. A reference
  definition protects its target even when no link uses it — the definition is
  page content an author wrote, not an optimisation to drop.
- **A failed probe keeps the file.** ``_compare_with_cached_extraction`` returns
  ``COPY`` / ``NOT_A_COPY`` / ``UNKNOWN``, never a bare bool: an ``OSError`` on
  either side is ``UNKNOWN`` and the file is kept, with a WARNING naming it. An
  empty directory that cannot be removed is logged at DEBUG and the run still
  succeeds — ``contextlib.suppress`` used to report both as the happy path.
- **An unreadable page cancels the destructive decision.** A page that cannot be
  decoded may link any attachment, so a run with one gets a SKIP naming the
  pages (``details[LintField.UNREADABLE_PAGES]``) and deletes nothing, rather than the
  old silent ``continue`` that read "cannot read" as "links nothing".
- **A code example is not a page link.** Both directions of the rule read only
  prose: a fenced block or an inline span that mentions
  ``attachments/<slug>/x.png`` neither protects a file the wiki dropped nor
  condemns one it shows. The same reader is the sole source for both
  destructive rules, so they cannot disagree about what a page links.
- **A fix never drops a finding.** A rule's ``fix()`` receives only the failing
  findings and returns one updated finding per input, in the same order; the
  runner splices them back into the rule's full result list. The findings that
  passed (or were skipped) must survive the fix — otherwise the pass count
  collapses, the check total shrinks and the health score is computed over the
  wrong denominator. A rule that returns fewer findings than it was given lost
  one: the runner logs an ERROR and keeps the lost finding, because a silent
  drop reads as "there was nothing to fix".
- **A fix sees the same directory the scan saw.** ``fix()`` receives the
  ``sources_dir`` of the run that produced the findings, so it can never act on
  a vault the scan did not look at. The rule boundary speaks ``str | None``
  for that directory — the runner stores a string and passes it unchanged; a
  rule that touches files converts it to a ``Path`` itself.
- Import: ``from kompend.lint.runner import LintRunner``,
  ``from kompend.lint.base import LintResult``.
- Structural rules are fast and run always; LLM rules are gated by config.
- ``LlmLintRule`` takes ``data_format`` — the `compile.llm.data_format` the
  rule's structured prompt payloads are encoded in. `LintRunner` owns the value
  (``data_format=``) and hands it to every LLM rule through its kwargs; a rule
  must encode its payload with ``kompend.llm.format.encode_payload`` rather
  than ``json.dumps`` so the format setting has one source.
- ``RemediationAutoFixer`` calls ``RemediationAgent`` for LLM auto-fixes.
- ``LintRuleAgent`` and ``RemediationAgent`` live in ``kompend.agents.lint``.
- ``history.py`` I/O takes a vault path and resolves ``kompend.db`` via
  ``core.store.vault_db_path`` — it no longer writes ``lint_history.jsonl``.

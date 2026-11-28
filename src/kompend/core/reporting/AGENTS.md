# DOX — kompend.core.reporting

<!-- on entry: loaded when agent enters src/kompend/core/reporting -->
<!-- parent: ../../../../AGENTS.md | .agents/POLICIES.md, .agents/CODE.md, .agents/FILES.md, .agents/CHECKS.md -->

## Purpose

On-demand report builders for CLI observability. Aggregates structured
stores into human-readable markdown — no LLM calls.

## Modules

| Module             | Contents                                                                                                                                                                                                                                                                               |
| ------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `log.py`           | `build_log_report` - the engine behind `kompend log`                                                                                                                                                                                                                                   |
| `handle.py`        | `RunHandle` - the run identity the CLI holds between start and end; the `_CURRENT_RUN_ID` ContextVar + `set_current_run_id`/`current_run_id`                                                                                                                                           |
| `runlog.py`        | `log_run_start`, `log_run_end` - append-only audit trail in the `runs` table; attaches/detaches the flight recorder (see Rules)                                                                                                                                                        |
| `ledger.py`        | `StageLedger`, `stage_ledger` - per-item stage ledger in the `stages` table; documented queries (`slowest_items`, `failure_histogram`, `cache_hit_rate`, `matching_sources`, `source_runs`, `source_attempts`); traversal rows via `record_traversal_plan` + `format_traversal_detail` |
| `parse_quality.py` | `ParseQuality`, `measure_parse_quality`, `read_parse_quality` - per-document parse verdict (replacement ratio, empty blocks, coverage, chars per page) persisted one row per source; `read_parse_quality` is read-only and returns `[]` for a missing store or table                   |
| `explain.py`       | `build_explain_report`, `render_explain`, `resolve_source` - the engine behind `kompend explain` (one file's ledger rows, stage totals, degradations); raises `AmbiguousSourceError` on fragment collisions                                                                            |
| `last_run.py`      | `build_last_run_report`, `render_last_run` - the doctor's last-run block: degradation counts against their calls, slowest items overall and per stage, failure histogram, and the run-log path; `compact=True` is the five-line block doctor opens with; read-only and empty-safe |
| `progress.py`      | `ProgressLog`, `format_duration`, `DEFAULT_PROGRESS_LOG_INTERVAL_S` — at most one INFO line per interval (percentage, units, rate, ETA) for a phase that runs for hours                                                                                                                |

## Rules

- Progress reaches the log, not only the bar: `BaseCompiler._report` owns the
  `compile` limiter, `NodeSummarizer` owns `summary`; a new long phase calls
  `ProgressLog.report(done, total)` instead of inventing its own cadence.
- The ETA is unit-checked arithmetic: remaining **percent** divided by
  percent-per-minute, then seconds. The old `(1 - fraction) * 60 / rate`
  mixed a fraction with a percentage and minutes with seconds (run da2070aa
  printed `ETA 1m 15s` with 40 % left); `test_eta_is_remaining_percent_over_the_percentage_rate`
  pins the corrected value.
- Import: `from kompend.core.reporting.log import build_log_report`,
  `from kompend.core.reporting.runlog import log_run_start`.
- These are CLI-facing presentation modules, not pipeline core logic.
- `runlog.py` inserts `start`/`end` rows into the `runs` table of `.kompend/kompend.db`
  (via `core.store.open_store`) and prunes to a soft cap. `log.py` reads `runs`
  and `lint_runs`. No JSONL — the store is the single opener.
- `ledger.py` writes one row per (run, source, stage, attempt) into the `stages`
  table: outcome (`StageOutcome`), `duration_ms`, `reason_code` (`ReasonCode`),
  a capped detail excerpt, and the attempt's facts (parser/backend/judge
  model/cache key/sha/bytes). Rows correlate with `runs` through the
  `current_run_id()` ContextVar (set by `log_run_start`), so no run id is
  threaded through the pipeline. It is an observer: every write failure is
  swallowed (`sqlite3.Error` → debug log); each row commits on its own so a
  crash keeps what was written; pruning reuses the runlog soft-cap pattern
  (`_SOFT_CAP_ROWS`/`_KEEP_ROWS`). Callers pass `StageLedger` down or open it
  with `stage_ledger(db_path)`; `record()` never raises. Traversal plans are
  the exception to one-row-per-attempt: `record_traversal_plan` writes one
  row per tree (`stage="summarize"`, `reason_code=TRAVERSAL`) with only the
  counters in the detail — the full plan JSON belongs to the
  `summarizer_plan` cache layer.
- `parse_quality` is the one table that outlives ledger pruning: one row per
  source (latest parse wins), written by `record_parse_quality` at the parse
  call sites. It stores a **suspicion**, never a gate — no parse is rejected
  and no run fails because of a quality row. Read it with
  `read_parse_quality`; never open the store for writing from a read-only
  command.
- The run log is written for **every** command, so it must never fail because
  of a config value: the display limits (`cli_arg_preview`, `log_error_chars`)
  are read from the *merged* config (`cfg.get(...)`), not from the validated
  model — `cfg.kompend` raises on a vault whose config does not validate yet
  (`kompend config path` must still work there).
- `last_run.py` reads the ledger and the run log **read-only**: a missing
  store, a missing table, or a vault with no runs yields an empty report,
  never an exception. Degradations counted from log-only warnings
  (`embedding_merge_disabled`, judge fallbacks) are attributed to the run log
  so they are never mistaken for ledger rows.
- The **flight recorder** (`kompend.logging.RunLogHandler`) is attached by
  `log_run_start` (root logger, run id minted there) and detached by
  `log_run_end`: INFO+ straight to `.kompend/logs/run-<id>.log`, DEBUG held
  in a bounded ring dumped into the same file only when `status != "ok"`.
  `RunHandle.log_file` carries the path. Each side also writes one INFO
  bookend (command, status, duration), so a run that logs nothing else still
  yields a file that explains itself. The handler lives in
  `kompend.logging` (the module that owns logging configuration); root runs
  at DEBUG and the terminal handler's own level gates the console — never
  the other way round.
- `kompend.logging.route_third_party_loggers` raises `docling`,
  `transformers`, `httpx` and `ollama` to DEBUG so their records reach the
  recorder's ring; the terminal handler's level keeps them off screen.
  Operator overrides come from the `[logging] modules` config key
  (knox-nnm6): the CLI meta command resolves the config once and calls
  `apply_logging_config`, which keeps the built-in defaults for names the
  mapping does not mention. Native stderr from docling-rs and tqdm progress
  bars bypasses `logging` entirely and is not captured here.

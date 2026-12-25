# DOX — kompend.diagnostics

<!-- on entry: loaded when agent enters src/kompend/diagnostics -->
<!-- parent: ../../AGENTS.md | .agents/POLICIES.md, .agents/CODE.md, .agents/CHECKS.md -->

## Purpose

Host and configuration diagnostics behind `kompend doctor` and the
`doctor` MCP tool. Each check answers one question about the machine or the
configuration — it never runs the pipeline, never writes to the vault, and
never raises.

## Ownership

- `src/kompend/diagnostics/` — the checks, the result type, the run order
- Not here: rendering (`src/kompend/cli/cmds/quality/doctor.py` prints text and
  JSON), command wiring (`doctor_cmd.py`), MCP exposure (`mcp/tools/quality/doctor.py`)

## Architecture

| Module | Contents |
|--------|----------|
| `base.py` | `CheckResult` — the frozen result record every check returns |
| `environment.py` | Sources/output directories, git, disk headroom, the parser build — the parts that need no model |
| `providers.py` | Model catalogue, `[providers.<name>]` endpoints, Ollama offload + tag identity (`ollama_show_lookup`), `nvidia-smi` |
| `models.py` | Connectivity ping (one measured call), structured-output probes, context window discovery (once per model, passed down), window fit via `RequestBudget`, server window, output ceiling from the provider's protocol |
| `decision.py` | The two decision-model checks: the offline result-type grammar (`decision-schema`) and the live SystemOne ping (`connectivity-decision`) |
| `capabilities.py` | The capability probes themselves (`probe_*`, `measure_compact_formats`): structured output, tool use, and `probe_vision` - the one that sends a real image part, because the connectivity ping is text only and can pass while every figure fails |
| `runner.py` | `run_doctor` — which checks run, in which order |

## Local Contracts

- **A check returns a result; it never raises.** A failure is a fact the doctor
  prints (`CheckResult(passed=False, message=…)`), so an unreachable provider,
  a missing wheel or an empty catalogue is reported, not thrown.
- **Every probe of an external system is best-effort and RECORDS its failure** —
  the catalogue, the Ollama daemon, a provider endpoint, a model build. The
  failure is the report: it lands in the `CheckResult` message (or a debug log
  when the degraded answer already speaks for itself), so a broad catch here is
  the contract, not a suppression, and it is never silent.
- **A capability probe samples; it does not gamble** (`capabilities.py`): the
  tool-use probe repeats a sample that answered without calling the tool
  (the reference model skips one in five) and names the two distinct failures - an
  answer from memory, or a `<tool_call>` block that leaked as text because the
  chat template and the wire format disagree. One sample is not a capability
  measurement.
- **One question, one answer** (`capabilities.py`, `runner.py`, `base.py`):
  every probe builds its agent through `_agent` (no probe owns its own
  `Agent`), `run_doctor` discovers a model's window once and passes it to the
  three window checks, `check_window_fit` reads `RequestBudget` instead of
  recomputing `window - reserve`. A second place that derives the same number
  is a second answer.
- **Workload probes are opt-in and time-boxed** (`capabilities.probe_workload`,
  behind `--extended-model-check`): prefill rate on a large prompt, a
  bibliography extraction at realistic output size, a dependent tool loop and
  a projection verdict, each single-attempt under its own timeout cap so a
  slow model fails fast instead of stalling the doctor. The opt-in
  `--reasoning-sweep` (`probe_reasoning_sweep`) compares none/low/medium across
  extraction, page-writing and tool-loop probes with token/cache/reasoning
  telemetry.
- **The ping measures one call** (`models.py`): no warm-up generation to
  flatter the reported rate; the label says "first call" because that is what
  the number is. Warm throughput belongs to the run logs, where later calls
  are warm.
- **Order is part of the contract** (`runner.py` docstring): the catalogue
  and the provider checks first, then the free workspace checks, then the
  decision checks, then per-model blocks so a model is never swapped out
  between two of its own checks, then the embedder last — loading it evicts the
  completion models from VRAM. The decision checks sit before the llm block because a decision
  model speaks a different endpoint family (SystemOne): running it first keeps
  a locally hosted decision model from evicting the completion model those
  measurements just loaded.
- **`CheckResult.name` is kebab-case and stable** — the JSON output and the MCP
  tool expose it, so renaming one is a user-visible change. The decision checks
  are `decision-schema` and `connectivity-decision`.
- **The run streams, the list stays the contract** (`runner.py`): a caller that
  passes `on_section`/`on_result` sees a section title before each group and each
  result as it lands; the returned list is unchanged, and every result carries
  the time its check took (`duration_s` — presentation only, never in
  `to_dict`). `--json` buffers because it is one document.
- **A decision model is optional, its verdict is not.** `connectivity-decision`
  is a WARNING when `[decision]` is disabled or has no model — the pipeline
  keeps its deterministic fallbacks — and a FAILURE when a configured model
  cannot answer. The offline schema check never touches the network: it builds
  the request the grammar would build for every type in
  `llm.decision.DECISION_RESULT_TYPES` and for one representative of the dynamic
  split-boundary family (`boundary_verdict_model`, validated at the six-page
  `SourceSplitter.min_pages` floor), judged against the caps the shipped
  `TypeSafeModel` declares rather than against no limits at all — a cap copied
  into this package would be the first thing to go stale. If the pydantic-ai
  internals it reads move, it reports that as a warning instead of passing
  silently, and an unimportable splitting package is a warning too.
- **No catalogue side effects.** Context windows come from pydantic-ai
  model profiles (``model.context_window``); no check downloads or caches a
  model catalogue, and none writes into the vault.
- Model-string parsing (`provider_id_of`/`model_slug`) is not owned here — it lives
  in `../llm/model_id.py` (see `../llm/AGENTS.md`). The doctor imports it, so its
  provider lookups and Ollama calls cannot disagree with the build path.
- **The embed check reads the manifest, it never writes.** `doctor_cmd.py` hands
  `run_doctor` the embedding string recorded in `kompend.db`
  (`rag.recorded_embedding_model`), and `ping_embed_model` resolves both tags to
  digests to flag an alias-tag rebuild that would produce byte-identical
  vectors. A digest it cannot resolve degrades to plain tag reporting — never
  a guess, never a write.
- **The last-run section is not a check.** `core.reporting.last_run` builds it
  from the ledger and the run log and `print_doctor_results` renders it; the
  checks stay host/model probes and never read the ledger. The section is
  read-only and prints an explicit empty state for a vault with no runs.

## Verification

- `uv run pytest tests/unit/test_cli_doctor_status.py tests/unit/test_doctor_decision.py tests/unit/test_capability_probes.py -q`
- `uv run python scripts/checks/check_field_consistency.py` (a renamed result
  field breaks the JSON contract silently otherwise)

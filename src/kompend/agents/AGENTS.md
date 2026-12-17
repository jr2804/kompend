# DOX — kompend.agents

<!-- on entry: loaded when agent enters src/kompend/agents -->
<!-- parent: ../../../AGENTS.md | .agents/POLICIES.md, .agents/CODE.md, .agents/FILES.md, .agents/CHECKS.md -->

## Purpose

PydanticAI-based agents for every LLM call in the kompend pipeline. Each
pipeline stage is a structured-output agent returning a typed Pydantic model;
this package is the **only** layer that talks to pydantic-ai `Agent` directly.

## Ownership

- `src/kompend/agents/` — all PydanticAI agent classes, their dependency
  dataclasses, and the `KompendModel` wrapper
- No pipeline orchestration belongs here — agents are built from their spec
  at the call site (e.g. `compilation/two_phase.py`)

## Architecture

### Class hierarchy

Every agent is a registered `AgentSpec`; the typed class is its facade and
extends `KompendAgentBase[ResultT, DepsT]`. The 34 specs cover every pipeline
stage from extraction to write. Each concrete agent declares one
`SPEC: AgentSpec` (name, `result_type`, `deps_type`, templates, delta-retry
and streaming flags, prompt hooks); `build_agent("name", ...)` materialises
it. Add a `SPEC` or a registry entry in `agents/specs.py` instead of hand-wiring a class.

Prompt or validation behaviour a template cannot express belongs on the spec as
`user_prompt` / `system_prompt` / `validate_output`. The hook receives `(agent,
deps)`, so it reads `agent.rlm`, `agent.skills` and `agent._template_loader`; the
base installs it as the method. Never override `render_*` or `validate_output`.

### The `base/` package

`KompendAgentBase` and its machinery, split by concern. The import path
`kompend.agents.base` is stable — `base/__init__.py` re-exports the public
surface, so importers never name a submodule:

| Module | Scope |
|--------|-------|
| `base/agent.py` | the `KompendAgentBase` dataclass: construction defaults (`_apply_config_defaults`), run entry points, prompt rendering, lazy `_build_agent()` |
| `factory.py` | shared agent construction: `build_harness` and `build_session_agent` (used by every agent factory) |
| `base/spec.py` | `AgentSpec` (data-only agent definition), `agent_class()`, `install_hooks()` and `build_agent()`; the agent modules' `SPEC` constants are the definitions |
| `base/deps.py` | `AgentDeps` protocol, `ResultT`/`DepsT` typevars, `resolve_retry_budget()`, the `UNSET_*` sentinels |
| `base/models.py` | top-level model assembly (failover chain), output-ceiling arithmetic, the request-fit price (`estimate_prompt_tokens`, the harness estimate compaction uses) plus the raw text measure (`request_text_chars`), and the streamed-response repair hook (`make_response_repair_hook`) |
| `base/context.py` | context-manager and RLM capability assembly, judge resolution, `_CONTEXT_PRESETS`, `resolve_compact_on_request` |
| `base/retries.py` | pre-send input-fit gate (with `base/input_fit.py`, which prices every request of a run - a retry carries the failed answer), transient-retry loop, failure mapping, cache-rejection sniffing, session limits |
| `base/delta_retry.py` | the delta-retry salvage hook and its six helpers |
| `base/protocols.py` | `ContextHost`, `ModelHost`, `RetryHost`, `DeltaRetryHost` — the agent surface each helper reads |

A helper takes its agent as one of those protocols, never `KompendAgentBase`:
`base/agent.py` imports the helpers, so naming the class would close the cycle.

### Context management — one governor, a contract per stage

`agents/context/` owns `ContextContract`, `ContextUnit`, `ContextGovernor`,
`ContextCause`/`ContextReport`, and `history.py` (the shared history
estimator and the `RequestBudget`-derived history target every payload and
compaction trigger reads). A stage declares its shape (`single`, `windowed`,
`session`, `nested`), the semantic `split`, an optional `reset`, which tool
results are rehydratable, its adaptation cap and its failure policy. The
governor owns both `budget_for(contract)` and the plans: `plan(unit, contract)`
prices a request and `plan_from_sizes(contract, sizes)` prices measured
overflow parts; `adapt` names the cause of an overflow and applies one
action only when the next request shrinks, with a non-shrinking action
terminal.

The governor is **composed**: a service plus a pydantic-ai capability
adapter. Agents do not inherit it; a new stage declares a contract and must
not add a second compaction stack or a truncating clamp. The stack and the
request-fit guard price a request with the same estimator
(`estimate_context_tokens`, anchored on provider usage) and the same
tokenizer — the run's calibrated density, re-read on every request — so a
compaction trigger cannot lag behind the guard that refuses the same prompt.
The growth gate is measured in raw message text, not the anchored estimate,
so a rewrite cannot invert its basis. A tool result that
may be needed later is served in windows and marked rehydratable, never
cropped. A stage also names its `protected_tool_results`; the clear tier
excludes them, and `_restore_protected_results` puts back after a fold or a
sliding trim only those that cannot be requested again (a queue such as
`fetch_concepts`, which advances its cursor). An idempotent read
(`read_segment(offset)`) is deliberately *not* restored — the model can
re-issue it, and restoring the windows kept a folded history at 47–56k against
a 45.6k trigger and made the escalation delete the summary 15 times in one
pass (run c34f72d5). Generation protects `fetch_concepts`
(served once — a cleared batch cannot be fetched again) and `read_segment` (its
windows are the working set the pass was sized for); losing either sent the
model back to the source and spent the pass's request budget on recovery
(runs f5ac3c38, ddbe3efc).

The base class provides:

- **Model bridge** — `KompendModel` wraps a native pydantic-ai `Model` from a
  `provider/model` string; the `pydantic_ai.Agent` is built on first `run()`, so
- **Context management** — `build_fallback_compaction()`
  (`context_manager.py`) comes from the `context_manager` preset
  (`"default"`/`"aggressive"`/`"sliding"`/`false`), tuned by
  `[compile.llm.compaction]` (`CompactionConfig`: `judge`, `keep_tokens`,
  `min_growth_tokens`, `fallback_step_after`, `fallback_step_fraction`). Default/aggressive is a `_PinningFallbackCompaction`:
  a `GrowthGatedCompaction` around a `TieredCompaction` (clear tool results →
  dedupe superseded reads via `_file_key` → `RelevanceCompaction` when a
  `judge` is set → doctrine summarizer; cheapest first, stopping when the
  history fits), then a token-triggered `SlidingWindowCompaction` for when the
  summarizer cannot answer (`UnexpectedModelBehavior`,
  pydantic/pydantic-ai#12307). The gated entry reports real outcomes to the
  owner (`_ReportingGrowthGatedCompaction`): a failure names its kind, moving
  a streak that steps the trigger down; folding breaks it. The `sliding` preset is
  `build_sliding_compaction()`: a `_GuardedSlidingCompaction` trim on a token
  trigger (not just the 100-message count) with the same pin and gate, every
  figure using `conservative_tokens` (the shared density floor, see the guide).
- **Compaction invariants** — `_pin_first_user_turn` pins the task assignment
  (harness `pin()`, model-invisible) before any tier runs and every strategy
  re-injects it; the gate re-arms only after `min_growth_tokens` of growth since
  the last pass — a skip never moves the baseline, so growth accumulates;
  summaries come from `templates/compaction/doctrine.md.j2`; every trim is logged; a
  retained message that alone exceeds the trigger — a fraction of the *usable*
  window (`llm/AGENTS.md`), never of the raw one — or the per-message history
  budget is dropped (never the pin, never half a tool call/return pair); the
  one exception is a turn whose calls are all idempotent reads, dropped whole
  because the model can re-issue the identical call (a turn of parallel
  windows reached 41k tokens, run 8b200b50); a history the tiers cannot shrink
  loses its largest turn, named in the log —
  but only down to the *usable window*, not down to the compaction target: the
  target is an optimisation point, and dropping the summary to reach it cost
  the model its digest on every pass (run 9a57ec80).
  The current request is owned by `RequestBudget`, never the history cap: if alone over budget it raises typed `context_overflow` for the caller to re-plan. The summarizer and its optional relevance judge run on nested agents the pre-send gate cannot see: a transcript above the usable window is summarized window by window and the summaries are merged, while a single message that alone exceeds the window is refused (`UnexpectedModelBehavior`: tier skipped, nothing cropped); each caps its own bounds by the window it runs against. `compaction.judge` overrides `[decision]`; an unbuildable judge is logged and its tier skipped.
  Never add a path that skips the pin, crops instead of folding, or fires on message count alone.
  `compact_on_request: ClassVar[bool]` adds model-triggered `CompactOnRequest`
  for history-threading agents; `auto_compaction = False` (extraction) drops
  the capability - a request that is the payload cannot be shrunk by it.
- **RLM (code exploration)** — `RLMCapability` (`rlm.py`, optional
  `[rlm]` extra) attaches from the `compile.llm.rlm` group (`RlmConfig`;
  `enable` is the only switch; explicit fields override the preset
  baseline). It registers an `execute_code` tool (sandboxed REPL, deps
  context from `rlm_context_field`) plus RLM instructions, usage-tracked
  via `KompendModel`. With `max_depth > 0` the REPL also exposes
  `rlm_query(prompt, slice)` — a child agent recursing to the depth budget,
  guarded by a per-root-run node budget (default 16) and cycle detection on (depth,
  prompt, context fingerprint). The per-run REPL cache is keyed by `id(deps)`
  and a lookup must confirm the entry still belongs to that deps object (ids
  are recycled; a stale REPL would run against the previous namespace, guard
  and model). When RLM is enabled the `rlm_context_field` deps value is
  replaced in rendered prompts by `RLM_CONTEXT_PLACEHOLDER` (the deps keep the
  full value for the REPL). Disabled by default (`rlm=False`).
- **Skill injection** — `compile.skills` entries append to the system prompt under `## Skill: <name>`
- **Output validation + retry** — PydanticAI validates against
  `result_type`; `ModelRetry` triggers a retry with feedback
- **Output schema is build-time** — `result_type` snapshots at build; reassigning it is silently ignored (`knox-t5ol`).
- **Usage tracking** — token usage recorded per call
- **Usage limits** — `run()`/`run_with_messages()` pass `_usage_limits_for(deps)`
  (default: the RLM preset limits, else None → pydantic-ai's implicit 50-request
  cap). Session agents override `_session_limits(units=…, per_unit=…)`: planned
  turns + a fixed 2-request cost + `_retry_requests()`, scaled by
  `headroom_frac` (units/per-unit cost from `budget.*`, the rest class
  constants). The generation agent also exposes that plan as
  `request_budget_for(deps)`, the figure its per-pass research share is taken
  from (`compilation/AGENTS.md`). A session counts progress only for ids in
  its own payload;
  `summarize_node` rejects unknown ids with `ModelRetry`, and `NodeSummarizer`
  re-requests unsummarized nodes per `SummarizerSessionPolicy`.
- **Reasoning effort** — config string mapped to provider thinking controls
  (e.g. `think=False` for Ollama)
- **VLM captioning** — `VlmAgent` sends a LIST user prompt: the rendered
  template plus the image bytes as `BinaryContent`; its deps carry the image
  path and surroundings, never a ready-made prompt.

### Construction contract

Agents take their limits from the config, not the call site: a construction site
hands over the `compile.llm` group and inherits the rest.
`_apply_config_defaults()` (`base/agent.py`) fills every gap from its `compile.llm`
twin (the tool/output retry split collapses to 0 when `output_retries_enabled` is
false); an explicitly passed value always wins.

There is no `max_tokens`/`budget` kwarg: an answer is bounded by the window
minus its prompt; Anthropic is the one protocol exception (`llm/AGENTS.md`).
  A template that branches on a configuration value declares the variable in its
  frontmatter and the agent supplies it through `_prompt_vars`; both renderers
  pass only declared names, so a template that declares nothing renders exactly
  as before. The extraction and generation prompts branch on
  `concept_granularity` (`compile.llm.extraction_granularity`) this way, and the
  generation page budget scales with a concept's aspect count.

`agent.data_format` is the resolved `llm.data_format`, read off the agent
rather than passed (`llm/AGENTS.md`).

A **transient** failure (timeout, dropped connection, 429/5xx) is retried in the
base's `_invoke` - `compile.llm.transient_retries` times, `transient_backoff`
doubling. That is the only whole-request retry: stages must not add backoff
loops. Tool, output-schema and session-progress retries are other axes.

**A session is bounded by a clock, not only by turns.** `_session_limits` arms
`DeadlineState` from the same plan, priced by measured throughput, and
`RequestDeadline` replaces each request's timeout with `min(ceiling, fit,
remaining)` - so a slow model stops at the estimate, not the full ceiling.

### Failure vocabulary (`failure.py`)

`classify_agent_failure(exc)` maps any raised error onto an `AgentFailureKind`
(`empty_answer`, `schema_mismatch`, `context_overflow`, `output_limit`,
`request_budget`, `transient`, `other`) through the whole `__cause__` chain;
window-shaped kinds match first, since cut JSON was misread as a schema
mismatch and re-sent four times (8c05bd11). `output_limit` covers the reserve
abort and the provider's own limit; `request_budget` (the session spent its own
turns) logs at `INFO` - a smaller session is the remedy, never a re-ask.
`is_retry_pointless(kind)` says when a repeat cannot help. `run()` and
`run_with_messages()` always raise `LLMOutputError` (or
`LLMTransientError`/`LLMContextOverflowError`) with `__cause__` set; the broad
catches in `base/agent.py` and `base/retries.py` are THE boundary. An empty
answer never spends the budget: `KompendModel` resamples a blank response once,
then raises `EmptyAnswerError` (all but `text`). Stages call
`record_unit_failure(...)` per failed unit (one log line naming unit, kind and
count) and `UnitFailureLog.check()` raises once more than
`compile.llm.batch_failure_threshold_ratio` of the units failed; a stage never swallows a failure into a smaller result set.

`resolve_retry_budget(llm, retries=…, output_retries=…)` derives the
tool/output retry split from the same config — the agentic factories use it so
a multi-turn agent does not share the single-shot budget (correction attempt
vs regeneration). `KompendAgentBase.tool_retry_budget()` exposes the tool
half to the capabilities that need it (the context manager's summarizer agent).

The agentic harness offers the memory capability only on request
(`AgenticHarness(memory=True)`). The notebook is a `read_memory`/`write_memory`
tool pair: an invented file name gets `ModelRetry`, and once the tool budget
is spent the run dies with the node left unsummarized. `compile.llm.agent_memory`
(default on) decides which stages request it; it only helps a stage where one
instance handles MANY outputs (summarisation, verification, remediation,
distillation) — fresh-agent-per-unit stages gain nothing. `compile.llm.memory_store`
(default `vault`) picks the backend: `vault` roots it at
`.kompend/agent-memory/<agent_name>/MEMORY.md` via `DirectoryMemoryStore`
(`vault_memory.py`), resolved by `build_notebook_store(llm, memory_dir)` — prompt
context, not a cache key.

Three harness capabilities ride on `AgenticHarness` (`agentic_harness.py`):
**StepPersistence** (`step_store`) saves each run's transcript per turn, so a
hard kill resumes from the last snapshot (keys in
`compilation/step_recovery.py`); **ConversationSearch** (`search_history`) adds
a BM25 tool over that store; **SystemReminders** (`reminder_content` +
`reminder_interval`) appends a cache-safe tail reminder from a template.

The delta-retry salvage hook (`base/delta_retry.py`) is opt-in per class via
`supports_delta_retry: ClassVar[bool] = True` (a plain attribute would `__init__`
and never take effect) and fires only with `llm.delta_retry_enabled`.

### KompendModel (`kompend_model.py`)

Thin delegate around any native pydantic-ai `Model`. Adds `_merge_reasoning()`
(reasoning effort → provider settings), `_track_usage()` (input/output tokens),
`_fail_on_empty_answer()` (`EmptyAnswerError` instead of letting a blank
response burn four output retries), `_save_debug()` (LLM debug log), and
`_repair_tool_call_args()`/`_repair_text_part()` (`json_repair` before the
strict validator, for malformed JSON from small local models). Repair is
request-scoped: `_schema_resolver_for()` reads the current request's
`output_mode`, so a nested plain-text caller (the compaction summarizer
sharing this model) never inherits the parent's structured `result_type` —
only a structured request runs structured repair.
`request_stream()` mirrors the delegate's stream (pydantic-ai 2.70 routes any run
whose agent has an `@on_event` listener — the usage gauge — through it): reasoning
is merged and usage lands in the tracker, but the wrapper's response *repairs*
cannot reach the graph's own assembly on that path (`FallbackModel` documents the
same limitation). So every structured agent carries `make_response_repair_hook`
(`base/models.py`): an `after_model_request` hook that applies
`kompend.llm.postprocess.repair_pipeline` to the copy the graph validates, after
the delta-retry hook. Without it a LaTeX backslash inside a JSON answer reached
pydantic-ai's strict parser and was asked for again (run ae07d945).
History compression lives on the Agent layer; the doctrine lives in `templates/compaction/`.

### Dependency types (`types.py`, `deps.py`)

| Deps class          | Used by                                                                               |
| ------------------- | ------------------------------------------------------------------------------------- |
| `PipelineAgentDeps` | extraction, search, capture, lint, verification, categorize, summarize, context-chunk |
| `QueryAgentDeps`    | QueryAgent session (question, context, retriever, sub-questions, findings)            |
| `Wicer*` deps       | the three WICER agents (probe, evaluate, diagnose)                                    |
| `DoctorDeps`        | DoctorAgent                                                                           |
| `DecisionProbeDeps` | DecisionProbeAgent (`decision_probe.py`, the `connectivity-decision` doctor ping: one typed yes/no through the SystemOne endpoint) |
| `SummarizerDeps`    | SummarizerAgent session (payload: `SummaryNode`)                                      |
| `MemoryConsolidationDeps` | MemoryConsolidationAgent (`previous` + delta digest, `target_tokens`)      |
| `ContextChunkDeps`  | ContextChunkAgent session (chunks, current chunk, collected contexts)                     |
| `DistillAgentDeps`  | DistillAgent session (payload: `DistillGroup`, `DistillPage`)                         |
| `VerificationDeps`  | VerificationAgent session (claims, sources, pages, collected verdicts) |
| `WriteDeps`         | WriteAgent session (`source_texts`, served in `source_char_max` windows)               |
| `VlmDeps`          | VlmAgent (`image_file`, the figure's `context`)                                        |
| `TraversalDeps`    | TraversalAgent (one chunk-tree level: title/purpose/task, `outline`, depth, budgets) |

Agentic-session payloads are `TypedDict`s in `types.py`; `DistillPage` is
`total=False` because it mirrors untrusted model output.

## Local Contracts

- **Never crop what the model sees or returns** — a window splits, it never truncates (`.agents/CODE.md` "LLM calls").
- **No text in code.** All prompts are Jinja2 templates in
  `src/kompend/templates/<module>/`. See parent doc.
- **No direct pydantic-ai `Agent` construction outside this package**, and no
  `litellm` imports: pipeline code imports an agent class and calls
  `agent.run(deps)`; models come from `kompend.llm.models.build_model()`.
- **Roles.** Every agent names an `LLMRole` value from `kompend.llm.roles`; add one there when adding an agent.
- **Export new agents** from `__init__.py`; **result types** live in the
  consuming module (e.g. `kompend.compilation.schema.ExtractionOutput`).
  The package surface is attached **lazily** (`lazy_loader.attach`, mirroring
  `kompend.rag`): importing `kompend.agents` must not pull the pydantic-ai
  stack — extend the `submod_attrs` map instead of adding a module-level import
  (the eager facade cost ~4-5 s per CLI spawn).

## Relationship to other layers

Distinct from `kompend/acp/` (the editor protocol adapter): editor request →
`kompend/acp/` → MCP tools → pipeline → **these** agents. Per-role model
overrides, skills and how to write a new agent: `docs/reference/pydantic-ai-agents.md`.

# DOX — kompend.llm

<!-- on entry: loaded when agent enters src/kompend/llm -->
<!-- parent: ../../../AGENTS.md | .agents/POLICIES.md, .agents/CODE.md, .agents/FILES.md, .agents/CHECKS.md -->

## Purpose

LLM layer: model construction, context-window discovery, format utilities
(JSON/TOON/ISON), and usage tracking. Business modules build models via
`build_model()` - never construct pydantic-ai models or import LLM SDKs directly.

LLM settings follow the config precedence `CLI > project > user global > env >
system > defaults`: a value in the user's global config outranks a `KOMP_*`
environment variable, and the environment is only the fallback when neither
config file sets the key.

## Model construction - `kompend.llm.models`

`build_model(model_string)` is the single entry point to native pydantic-ai
`Model` instances. Strings are pydantic-ai `<prefix>:<model>` or legacy
`<provider>/<model>` (one normalizer splits by first separator). Built-in
providers resolve via `infer_model` (ollama, openai, anthropic, google,
groq, mistral, cohere, bedrock, deepseek, openrouter, decisions, ...), with
`[providers.<name>]` overrides forwarded to the native provider constructor
(`[providers.google] api_key` works without `GOOGLE_API_KEY`).

Custom endpoints are `[providers.<name>]` blocks with `base_url`, built by
`kompend.llm.providers.build_endpoint_provider` on native classes:
`OpenAICompatibleProvider` for `openai-chat`/`openai-responses` (never
`OpenAIProvider`), `AnthropicProvider`, `GoogleProvider`, `SystemOneProvider`,
`TypeSafeProvider`. One block spans endpoints under one key via per-model
overrides (`models."<model>"`: `base_url`, `api_key`, `api_type`,
`context_window`, `profile`) - no `<provider>-<subprovider>` aliases.
`api_type` is a model-class prefix (`openai-chat`, `openai-responses`,
`anthropic`, `google`, `system-one`, `typesafe`, `openai-decisions`,
`google-decisions`). `${VAR}` resolves in every protocol; unknown strings
raise `ValueError`. Provider configs arrive via a `ContextVar` from
`resolve_config` - no global registry, no `os.environ` mutation.

## Model string parsing - `kompend.llm.model_id`

`provider_id_of` -> provider or `None`; `model_slug` -> model part;
`to_native_model_string` -> colon form. First `/` or `:` wins (never
position 0); the remainder is verbatim. No call site keeps its own split.

## Context-window discovery

`discover_context_window()` takes a string or built `Model`: per-model or
provider `context_window` override -> `model.context_window` (native profile
merging provider profiles + bundled genai-prices, matched by base URL) ->
`[compile.llm]` fallback -> `LookupError`; optional cap bounds the result.
`ContextWindow`/`ContextSource` name the planning tier. Unbuildable strings
use the fallback when configured. Ollama served `num_ctx` is probed once per
model (cached), never per request; doctor compares it to the config.

### Answer room - `ContextWindow`

No kompend output ceiling exists: answers are bounded by window minus prompt;
protocols requiring `max_tokens` (Anthropic) use pydantic-ai's native profile
default. `answer_reserve` (quarter window, 512..8192) sizes the prompt;
values only split work into fitting requests (`window-fit` doctor check).

## Usage accounting - `kompend.llm.usage`

`UsageTracker` is the single token account: provider-reported usage per call
(never estimates), per-model and per-stage totals - stage keys name the agent
(`agenticgeneration`, `extraction`, `source_search_judge`) or a segment-scoped
`agenticgeneration:<seg>` - throughput samples, and the compaction counter
(`compactions`, fired per fold by the compaction stack). `to_snapshot()` is the
wire shape of `WikiField.LLM_USAGE` metadata; counters stay zero when nothing
fired.

## Reasoning levels

`compile.llm.reasoning_effort` maps to native `thinking` (`none` -> `False`,
`default`/unset -> omit; `thinking_setting` in `agents/base/models.py`).
pydantic-ai maps levels per backend/profile. Per-model
`explicit_reasoning_effort` maps to native `thinking`/`openai_reasoning_effort`.

## Request-fit planner — `kompend.llm.request_budget`

`RequestBudget` is the one place that decides whether a request fits the
window. A stage declares the window and the **named** payloads it reserves
(system prompt, known titles, pinned facts) and reads the content budget:

```python
contract = ContextContract(stage="stage", shape=ContextShape.WINDOWED, window=cw, reserved={"system": sys_tokens})
budget = ContextGovernor().budget_for(contract)
chars = budget.content_chars(chars_per_token)
```

| Member | Meaning |
|--------|---------|
| `window` | The `ContextWindow` the request is measured against |
| `reserved` | Named fixed payloads; only the sum is subtracted |
| `answer_tokens` | Defaults to `window.answer_reserve` |
| `safety_tokens` | Defaults to `context_safety_tokens(window.max_input)` |
| `utilization` | Content share of usable (default `compile.llm.request_utilization` = 0.9); the rest is headroom for tokenizer and framing drift |
| `next_turn_reserve` | Tokens kept free for one future tool result (or retry); `0` for single-shot stages |
| `available_tokens` | Signed: window − answer − safety − reserved |
| `history_target` | Sendable tail for conversation history: available − next-turn reserve; compaction targets this, not a fraction |
| `content_tokens` / `content_chars()` | What is left for content (≥ 1), sized by `compile.llm.content_window_tokens` and reduced by `next_turn_reserve` |
| `fits()` / `require()` | Check, or raise `LLMOutputError` naming the components |
| `report()` | One-line log description of the budget |

Contracts:

- **Content is never cropped to fit.** A too-small budget makes the work split
  across more batches or segments; it never drops text.
- The answer reserve and the safety margin are paid by default, so a stage cannot forget either.
- `context_safety_tokens` is defined **once** here (8% of the window, floor
  512 tokens); `kompend.compilation.two_phase` re-exports it for the root path.
- `agents.context.session_history_chars(contract, …)` is the **session**
  bound: the payload becomes the history it reasons over, so it stays under
  half the compaction trigger.
- `chars_to_tokens` / `tokens_to_chars` are the single chars-per-token
  conversion; stages size with `calibrated_density_for` — the floor tightened
  by the run's measured density, never loosened past it. Content keeps
  `compile.llm.request_utilization` (0.9) of usable as headroom.

Stages that size a request use this planner, never their own arithmetic
(extraction batching, generation segments, references, section digest, probes).
The base compaction stack and the request-fit guard price a request with the
same harness estimate (`estimate_context_tokens`, anchored on provider usage)
and the same calibrated tokenizer, so the trigger cannot lag behind the gate
that refuses the same prompt. The stack's growth gate uses raw message text,
so a compaction rewrite cannot invert its basis.
`kompend.agents.context.ContextGovernor` composes the budget with the stage's
`ContextContract`: `budget_for(contract)` is the stage's budget,
`plan(unit, contract)` and `plan_from_sizes(contract, sizes)` price payload +
history + pinned share and name the cause (`payload`, `history`, `pinned`,
`tool_round`, `fixed_overhead`), and `adapt` applies the stage's split or
reset only when the next request actually shrinks. Stage code builds budgets
through the governor rather than constructing `RequestBudget` directly.

**Time is the second bound** (`kompend.llm.throughput`). `fit()` solves prefill
and decode rates from recorded calls, `timeout_for()` prices one request and
clamps it to `compile.llm.request_ceiling_s`, and `time_bounded_chars()` turns
that into a payload size; below `MIN_SAMPLES` the ceiling stands.

## Provider overflow — `kompend.llm.errors`

Discovery reports what a model *can* do; a server may enforce less. The
server says so in the rejection, and it usually names its own limit: `request
(33145 tokens) exceeds the available context size (32768 tokens), try
increasing it`.

| Member | Meaning |
|--------|---------|
| native category | `ModelContextWindowExceededError`, plus the llama.cpp phrase fallback pydantic-ai reports as request-rejected |
| `is_context_overflow(exc)` | Whether *exc* is that failure (walks the `raise … from …` chain) |
| `stated_context_size(exc)` | The limit the provider named, or `None` |

Contracts:

- **Only the limit lowers the window, never the request size.** The pattern
  set matches the *server's* number; a message naming only the requested size
  yields `None`.
- A provider that names no limit gives kompend nothing to plan against — the
  caller must not guess, so the failure propagates.
- The markers live here and nowhere else. A stage that needs to recognise an
  overflow imports `is_context_overflow`; it does not carry its own list.

`EffectiveWindow` (`kompend.llm.request_budget`) holds the window a run
actually plans against and lowers it once, for the rest of the run:

| Member | Meaning |
|--------|---------|
| `current` | The window stages size against |
| `clamp(max_input, reason=…)` | Lower it; returns whether it changed |
| `clamped` / `discovered` / `reason` / `report()` | What changed, and why |

Lowering is **one-way**: a provider that rejected a request of size *N* has
rejected the evidence for a larger window. A limit at or above the current
window is ignored - the provider either repeated the limit kompend already
planned against, or named a number larger than the real one. `clamp` and the
read accessors hold a lock because parallel extraction threads may clamp
concurrently; an unlocked read-modify-write could lose the lower limit.

`LLMContextOverflowError` (`kompend.core.utils.exceptions`) carries the
provider's number in `stated_limit`. `KompendAgentBase` raises it in place of
the raw provider error, so a stage can lower the window and re-plan instead of
retrying the same rejected request.

## Format module

`kompend.llm.format` is the single source of truth for LLM communication
formats, owning `salvage_json`, `encode_for_llm`, `decode_from_llm`,
`format_note` and `encode_payload`. Supported formats
(`LlmDataFormat` enum, config key `compile.llm.data_format`):

| Value | Token reduction | Package | Scope |
|-------|----------------|---------|-------|
| `JSON` | baseline | stdlib | input + output |
| `TOON` | 30-60% | `toon_format` (core dep) | input only |
| `ISON` | 30-70% | `ison-py` → `ison_parser` (core dep) | input only |

- **Input only.** TOON/ISON encode context data; output stays JSON (providers
  enforce `response_format: json_object`).
- **Teach the format.** `encode_payload` appends the `format_note` spec — use
  it for every structured blob; `encode_for_llm` only when the caller supplies
  the spec itself.
- **The format travels with the agent.** Read `KompendAgentBase.data_format`;
  holders without an agent read `config.llm.data_format`.
- `decode_from_llm` never raises: an unreadable format is a doctor fact.

## One sentence for a missing model

`kompend.llm.messages.NO_MODEL_CONFIGURED_MESSAGE` is the single wording every surface raises
when `compile.llm.default_model` is unset; it names the key and `kompend config set`, a surface
appends only its own next step, and `tests/unit/test_llm_messages.py` fails on a second copy of
the literal. `kompend doctor` probes each format on the configured model
(`cli/cmds/quality/_capabilities.py`) and prints the input-side size saving.

## Failure classification and the decision sidecar

`kompend.llm.errors` classifies failures by pydantic-ai's native error
categories: `is_transient_error` matches `TRANSIENT_MODEL_ERRORS` (rate limit,
unavailable, server, connection, empty response) plus overload/timeout,
walking the cause chain; `is_quota_refusal` is `ModelQuotaExceededError`
(exhausted allowance - never transient, dead-model failover applies);
`is_context_overflow` is `ModelContextWindowExceededError` plus the llama.cpp
phrase fallback pydantic-ai reports as request-rejected, and
`stated_context_size` reads the limit a provider named. `KompendAgentBase`
raises `LLMTransientError` for transient causes and passes dead-quota
refusals through unchanged so stages stop instead of retrying every unit.
A size verdict (`CONTEXT_OVERFLOW` / `OUTPUT_LIMIT`) is request-sizing
feedback: the stage halves the payload or lowers the window and re-plans.
A spent session budget (`REQUEST_BUDGET`) is the same shape - arithmetic
about the session, not a model fault.

Failover uses pydantic-ai's `ModelFallback` capability (`sticky` off by
default at the agent seam); transient whole-request retries stay in
`kompend.agents.base.retries.invoke_agent` because they are priced by
kompend's throughput deadline, not by the provider SDK.

`kompend.llm.decision` holds the **decision model** vocabulary (native
pydantic-ai `DecisionModel` families: TypeSafe Jev, SystemOne, OpenAI/Google/
OpenRouter Decisions, or any structured-output chat model):
`ErrorAction`, `ErrorDecision` (action only - never free text),
`DECISION_RESULT_TYPES` (the doctor's offline schema check reads it). The model is an
ordinary agent; `decision.enabled/model/timeout` name it through the same
`build_model()` as every other model, `[providers.*]` carries credentials and
per-model endpoint overrides. `decide_query_intent` returns the verdict or
`None`; the generation helpers return a three-state outcome (`ANSWERED`, silent
`NOT_CONFIGURED`, `UNAVAILABLE` = degrade the run and say so). A quota-dead primary
fails over to `compile.llm.fallback_chain` first (dead-model errors only; config errors
stay `UNAVAILABLE`).

Decision models are built by the one `build_model()`: the model string's
prefix or `api_type` (`system-one`, `typesafe`, `openai-decisions`,
`google-decisions`) selects the native decision class - there is no second
factory and no agent-side `model_builder` hook. SystemOne endpoints are
spoken by pydantic-ai's plain-`httpx2` `SystemOneModel` (no SDK zstd
compression), and `ModelRuntimeHooks` never intercepts `DecisionModel`
responses as chat JSON.

## Verification

- `uv run pytest tests/unit/test_llm_models.py tests/unit/test_llm_context_window.py tests/unit/test_request_budget.py tests/unit/test_throughput.py tests/unit/test_llm_overflow.py tests/unit/test_doctor_decision.py tests/unit/test_llm_messages.py -q` — model construction, native profile windows, request-fit planner, provider overflow, the decision result-type registry against the real grammar, the missing-model sentence

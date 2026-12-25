# LLM Configuration

kompend routes every LLM call through **PydanticAI agents** (`kompend.agents.*`)
so every pipeline stage — extraction, generation, query, WiCER, doctor,
capture — gets the same retry, failover, and observability semantics.

Under the hood, each agent wraps a native pydantic-ai Model built by
[`kompend.llm.models.build_model`](https://github.com/jr2804/kompend/src/branch/main/src/kompend/llm/models.py)
from a `provider/model` string. This guide covers:

- Model strings and provider resolution
- API key discovery
- The fallback chain
- Retry and reasoning-effort controls
- Token usage observability

## Model strings

kompend model strings use pydantic-ai's `<provider>:<model>` form
(`ollama:qwen3`, `openai:gpt-4o`, `google:gemini-2.5-flash`,
`system-one:...`) - the legacy `<provider>/<model>` spelling is accepted and
normalized to the same native model:

1. **Native pydantic-ai providers** - `infer_model()` handles standard
   providers (`ollama`, `openai`, `anthropic`, `google`, `groq`, `mistral`,
   `cohere`, bedrock, deepseek, openrouter, decision models, ... - the
   authoritative prefix list is pydantic-ai's
   [provider directory](https://pydantic.dev/docs/ai/models/overview/)). Model
   class, provider and profile (including context window from the bundled
   genai-prices data) come from pydantic-ai.
2. **User-defined providers** - any endpoint declared under
   `[providers.<name>]` in `kompend.toml`, including OpenAI-compatible
   mirrors built on `OpenAICompatibleProvider` and per-model Anthropic,
   Google or SystemOne endpoints under the same provider key (see below).

If no path resolves, `build_model()` raises `ValueError`.

## User-defined providers

Use this when your model host is not a native pydantic-ai provider -
typical cases are a self-hosted `llama.cpp` server, vLLM,
text-generation-inference, an OpenAI-compatible mirror, or an API proxy
that exposes multiple protocols under one key.

**Recommended location:** define providers **globally** in
`~/.config/kompend/config.toml` — they carry credentials and are usually
machine-wide, not per-vault. Per-vault definitions in `.kompend/config.toml`
work too.

```toml
[providers.my-llama]
base_url = "http://localhost:8081/v1"
api_key = "${MY_API_KEY}"            # optional; resolved from env var
api_type = "openai-chat"             # openai-chat (default) | openai-responses | anthropic | google | system-one | typesafe
context_window = 32768               # default context window for all its models

# Per-model context window — finest granularity, wins over provider-level:
[providers.my-llama.models."mistral-nemo"]
context_window = 131072

[compile.llm]
default_model = "my-llama/mistral-nemo"
```

The provider `id` (`my-llama` above) is just the TOML table key and becomes
the `<id>/` prefix in model strings (or `<id>:` for native prefixes).
Individual models can override endpoint or protocol via
`[providers.<id>.models."<model>"]` - one key, several endpoints. The endpoint is
referenced asreferenced as `<id>/<model_name>` everywhere `build_model()` is used,
including `default_model`, `fallback_chain`, and CLI overrides.

| Field | Required | Notes |
| ----- | -------- | ---------------------------------------------------- |
| `base_url` | no¹  | Provider base URL (e.g. `http://host:8081/v1`). Omit for an override-only block on an integrated provider (see below) |
| `api_key` | no | Literal value or `${ENV_VAR}` reference |
| `api_type` | no | Protocol prefix: `openai-chat` (default), `openai-responses`, `anthropic`, `google`, `system-one`, `typesafe`, `openai-decisions`, `google-decisions` |
| `context_window` | no | Default context window length for all models on this provider |
| `max_connections` | no | Client-side limit on parallel LLM connections to this provider; clips `compile.workers`. `None` (default) = no limit |
| `models."<name>".context_window` | no | Per-model context window (wins over provider-level) |

¹ `base_url` is required to _define_ a custom endpoint; omit it to write an
**override-only block** that only tunes settings for an existing provider
(integrated like `ollama` or native), e.g.:

```toml
[providers.ollama]        # no base_url — override-only
max_connections = 2       # clip compile.workers to 2 for ollama models
```

`max_connections` applies wherever kompend creates parallel workers for a model
on that provider (parse today, and future parallel LLM stages) — a quiet way
to rate-limit online APIs so tokens aren't burned faster than intended, or to
stop two local GPU servers from starving each other under `compile.workers > 1`.

The count it clips is a **thread** count. Threads only run Python code in
parallel on a free-threaded interpreter (CPython 3.14t+); on a standard GIL
build, not how much runs concurrently. See
[Parallel workers and the GIL](compilation.md#parallel-workers-and-the-gil).

`api_key` supports the same `${ENV_VAR}` interpolation kompend uses elsewhere.
A plain literal works too. Omit `api_key` entirely for keyless endpoints;
kompend sends a placeholder token because pydantic-ai/OpenAI SDK require one.

**`api_type`** selects the pydantic-ai model class for the endpoint:

- `openai-chat` - OpenAI Chat Completions (`/v1/chat/completions`); the
  default for OpenAI-compatible servers (built on `OpenAICompatibleProvider`).
- `openai-responses` - OpenAI Responses API (`/v1/responses`).
- `anthropic` - Anthropic Messages API (`/v1/messages`; base URL without `/v1`).
- `google` - Google Gemini API (`google:` native models by default).
- `system-one` / `typesafe` / `openai-decisions` / `google-decisions` -
  native decision models (typed questions, not chat text).

**Context window resolution order** (finest wins):

1. `[providers.X.models."<model>"] context_window`
2. `[providers.X] context_window`
3. the model's native pydantic-ai profile (`model.context_window`, incl.
   bundled genai-prices limits)
4. `[compile.llm] fallback_max_input` (last resort)

Set `context_window` so kompend knows the model's token budget — without it,
kompend uses the native profile window, then `fallback_max_input` from `[compile.llm]`.

> **Deprecated:** `context_window_cap` (provider level and
> `compile.llm.context_window_cap`) was renamed to `context_window`. A config
> still setting it keeps working - the value is migrated and a deprecation
> warning is logged - but please update it.

The window is a planning target, not a hard ceiling: kompend sizes each
request so its planned answer fits; kompend configures no `max_tokens` (native providers may send their profile defaults). It does not
inspect the answer's length either - whatever the provider returns is taken as
delivered. The provider's own window is the hard limit; a rejection is
classified as a context overflow and the stage splits the payload instead of
dropping content. Prompt size is estimated with the model's own measured
chars-per-token rate once the run has samples, never looser than the 2.5
chars-per-token floor. A configured window above the slot the server actually
serves stops the run before any work starts (see the discovery rules above).

## API key discovery

Native providers read their own advertised environment variables by default
(`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, ...). A
`[providers.<name>]` block overrides them from config - literal or
`${ENV_VAR}` - and applies to native providers too, so
`[providers.google] api_key = "${GOOGLE_API_KEY}"` works without exporting
the variable:

```toml
[providers.google]
api_key = "${GOOGLE_API_KEY}"
```

Custom endpoints take `api_key` the same way.

## Configuring the primary model

Set the primary model in `[compile.llm]`:

```toml
[compile.llm]
default_model = "ollama/qwen3"
vlm_model = "ollama/qwen3"          # separate VLM if desired
request_ceiling_s = 120.0            # upper bound for one request, in seconds
```

## Fallback chain

A chain is an ordered list of models. The primary is tried first; each
subsequent model is tried only when the previous one fails.

Fallback is implemented with pydantic-ai's native `ModelFallback`
capability at agent construction time, so each attempt re-resolves the
serving model's profile and preparation.

### CLI

```bash
kompend compile \
  --llm-fallback-chain openai/gpt-4o \
  --llm-fallback-chain anthropic/claude-3-haiku-20240307 \
  --llm-fallback-chain ollama/llama3.2
```

`--llm-fallback-chain` is repeatable. Without it, the pipeline runs in
single-model mode.

### Environment

```bash
export KOMP_LLM_FALLBACK_CHAIN="openai/gpt-4o,anthropic/claude-3-haiku-20240307,ollama/llama3.2"
```

### TOML

```toml
[compile.llm]
default_model = "ollama/qwen3"
fallback_chain = ["openai/gpt-4o", "anthropic/claude-3-haiku-20240307"]
```

## Context window requirements

kompend takes each model's context window from its native pydantic-ai profile (Ollama `num_ctx` included at build time) -> `fallback_max_input` and sizes
every LLM call to fit.every LLM call to fit. So there is **no hard minimum** that the pipeline
enforces — but a model that's too small produces tiny, low-quality chunks.

### How input is budgeted

Each compile stage carves out room for the answer _before_ sizing input:

```text
answer_reserve    = clamp(context_window / 4, 512, 8192)
stage_input_tokens = context_window - system_prompt - answer_reserve - safety_margin
```

The reserve is derived from the model's window (`ContextWindow.answer_reserve`)

- there is no per-stage output ceiling and kompend never sends `max_tokens`.
A stage that writes a longer answer simply gets it: the window stops it, not a
configured number. What the reserve buys is a _planned_ prompt that leaves the
answer somewhere to go.

There is **no answer guard**: a longer-but-valid answer is accepted as the
provider delivers it, and the provider's window is the only hard limit. The
run never truncates or aborts a response for its length; if the provider
rejects a request because the prompt plus answer does not fit, that failure is
a size verdict and the stage splits the payload.

**Protocol-required output limits stay native.** Anthropic-compatible
endpoints are served by pydantic-ai's `AnthropicModel`, which sends the
model profile's maximum output as `max_tokens` by default (capped when a
setting is present). Kompend computes no ceiling of its own.

Practical effect by window (generation, the binding stage):

| Context window | Answer reserve | Input for a generation call |
| -------------- | -------------- | --------------------------- |
| 8 K            | 2 048          | ~5.9 K tokens               |
| 32 K           | 8 192          | ~24.5 K tokens              |
| 128 K          | 8 192          | ~119 K tokens               |

### What the window pays for

The generation stage reserves its fixed cost from the window before it sizes a
segment: the system template, the rendered user prompt, the tool-call framing
(one `read_segment` + one `fetch_concepts` round, plus one `list_known_titles`
round), a safety margin and the answer reserve. One reserved block grows with
the corpus — the **known-titles list** (every page title the LLM may link to,
plus the previous compile's learned aliases). It gets **10 % of the window in
total**, split in two windows: the head is inlined in the prompt and the rest
is served by the `list_known_titles(offset)` tool, which names the offset of
the next window. Nothing is dropped — the prompt states how many titles it
shows (`N of M`) and the model pages through the remainder when it needs a
title it cannot see.

All of this is sized by the **shared request-fit planner**
(`kompend.llm.request_budget.RequestBudget`), so every stage — extraction
batching, generation segments, reference extraction, the agentic section
digest, WiCER probes — pays the same answer reserve and the same safety
margin, and declares its fixed payloads by name. See
[Model and context](model-context.md#one-planner-for-every-request).

If the fixed cost plus the answer reserve leaves no room for even the smallest
segment, the run stops **before the first LLM call**:

```text
Segment sizing impossible: fixed request overhead (…) + source labels (…) +
answer reserve (…) + minimum segment (…) exceeds the …-token context window.
```

Raise `compile.llm.context_window` (and the Ollama server's `num_ctx`) to match
the corpus. Content is never cropped to fit — a segment that does not fit is
split, and a corpus that cannot fit at all fails with the numbers above.

If the server enforces less than the configured window, kompend learns it from
the rejection and re-plans against the server's limit instead of repeating the
same request — see
[When the server enforces less](model-context.md#when-the-server-enforces-less-than-kompend-planned-for).

### Recommended minimums

| Context window | Verdict                                                                                                      |
| -------------- | ------------------------------------------------------------------------------------------------------------ |
| **< 8 K**      | Not enough room for a chunk plus an answer - chunks become near-empty. Avoid. |
| **8 K-16 K**   | Functional floor: generation gets ~6 K tokens of input - usable, cramped when dense. |
| **32 K**       | Comfortable minimum for typical PDFs and web pages. The default `fallback_max_input`. |
| **128 K+**     | Recommended for large/long documents. The chunker ceiling is 131 072 tokens. |

The binding constraint is the smallest window that still fits a minimum chunk plus
the answer reserve:

```text
chunk_size_min (2 048) + answer_reserve (window / 4, at most 8 192)
```

For best results use a model with **≥ 32 K** context. Set
`fallback_max_input` if your model has no native profile window:

```toml
[compile.llm]
fallback_max_input = 32768    # used when auto-detection fails
```

Cap an over-large window (e.g. to bound memory) with `context_window`:

```toml
[compile.llm]
context_window = 65536    # hard ceiling on effective window
```

## Extraction strategies

`compile.llm.extraction_strategy` only affects **multi-chunk sources** — a
source that fits in one chunk is extracted the same way under all three.

| Strategy       | Mechanics                                                                                                                                                                                                                            | Cache                    |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------ |
| `incremental` _(default)_ | One agent conversation per source: batches are fed sequentially via `message_history`, so each batch sees what earlier batches contributed. History is compacted when it exceeds 2× the answer reserve (oldest batches first), so the window never overflows. | Per batch                |
| `reduce`       | Map-reduce: every batch is extracted independently, then one LLM pass merges the partial results into a document-level extraction. Every request is bounded by construction.                                                           | Per batch (+1 merge call) |
| `agentic`      | One agent walks the source's sections in order, accumulating a structured memory digest (concepts, entities, tags, recent section summaries). The digest is injected as a compact system-prompt part and model-consolidated when it outgrows its budget — never cropped. | Per source               |

### Choosing a strategy

- **`incremental` is the right default** for mixed corpora and typical PDFs and
  web pages: cross-batch continuity, per-batch resume, and no model skills
  beyond ordinary structured output.
- **`reduce` for small windows and small models** (roughly ≤ 16–32 K, or any
  model whose tool-calling is shaky). Every request fits by construction; the
  price is one extra merge call per source and no cross-batch context during
  extraction.
- **`agentic` for long, coherent, high-value sources** — manuals, standards,
  books — with a comfortable window (rule of thumb **≥ 48–64 K**) and a model
  that keeps multi-turn tool loops on track. It is the most demanding strategy:
  a rerun re-extracts the whole source (source-level cache only), and the
  digest must fit beside each section. When it cannot, the run aborts with
  `increase compile.llm.context_window or lower compile.budget.chunk_size_max`
  instead of silently cropping — nothing is ever dropped from the digest.
- **Dense, table-heavy references are the agentic edge case.** An API manual
  that chunks into 100+ sections can drive the consolidated digest past
  ~20 K tokens; at a 32 K window that burns. Use `incremental` or `reduce`
  there, or raise the window (a 64 K window fits the same document with room
  to spare).

### One page per aspect, or one page per topic

`compile.llm.extraction_granularity` (`aspect` by default, or `topic`) is a
separate decision from the strategy above — either strategy can emit either
shape. It decides what one concept _is_: at `aspect` every aspect of a
mechanism gets its own concept and page; at `topic` the subject is one concept,
the aspects it covers are listed on it, and the page renders each as a `##`
section.

Pick `topic` for specification or standards corpora that a reader consults by
subject, and `aspect` when per-subject depth or run time matters more than
consolidation. [Tuning Compilation](tuning.md#extraction-granularity-one-page-per-aspect-or-one-page-per-topic)
carries the measured cost, the failure mode to watch and the cache
consequence of switching.

### Local models: match the window to the server, not the metadata

Which local models fit an 8 GB card, and how to evaluate one before a corpus
run, is [Model Selection](model-selection.md).

kompend sizes every request from the _discovered_ window, but an Ollama server
serves whatever context it was launched with (`OLLAMA_CONTEXT_LENGTH`). When
the two disagree, oversized sections fail per request with
`request exceeds the available context size`. Point `compile.llm.context_window`
at the server's real value — and restart Ollama after raising it.

## Retry and structured output

PydanticAI validates structured output against the result type's schema.
When validation fails, the agent retries before surfacing the error.

### Retry controls

```toml
[compile.llm]
tool_retries = 3                   # retries when a tool raises ModelRetry (missing file, bad argument)
transient_retries = 2                # whole-request retries after a timeout / 429 / 5xx
transient_backoff = 5.0              # first backoff in seconds, doubled per attempt
output_retries = 2                  # PydanticAI retry count for output validation (N = N+1 total attempts)
output_retries_enabled = true       # Master switch — set false to disable all retries
delta_retry_enabled = true          # Delta-retry: fix partial output instead of regenerating
```

Three failure modes get separate budgets:

- **`tool_retries`** — a tool that raises `ModelRetry` (a file that does not
  exist, an invalid argument). The tool answers with feedback and the model
  gets another attempt. The default is 3: one hallucinated tool call must not
  abort a run.
- **`output_retries`** — the model produced output that does not match the
  expected schema. A validation error is a different problem with a different
  remedy, so it has its own budget.
- **`transient_retries`** — the request never produced an answer (a timeout, a
  dropped connection, a 429 or 5xx). Nothing about the request needs to change,
  so the same request is repeated with exponential backoff.

The transient policy lives on `KompendAgentBase` (`_invoke`), which every stage
inherits — generation, extraction, lint, verification, decision. A stage must
not grow its own backoff loop: when a call needs more tries, raise
`transient_retries`, not a copy of the loop.

`agentic_output_retries` (default 4) replaces `output_retries` for agentic
agents: they run multi-turn loops where every turn can invalidate the result.

When `output_retries_enabled = false`, the agent makes a single attempt with
no retries regardless of `output_retries` and `tool_retries`.

`delta_retry_enabled` controls the delta-retry hook: when the model returns
partially valid JSON, the hook sends a **correction message** identifying
exactly which fields are broken, rather than asking for a full regeneration.
**For smaller models (< 3 B parameters), disabling delta-retry is
recommended** — the correction message often confuses small models further,
increasing latency without improving results:

```toml
[compile.llm]
delta_retry_enabled = false  # recommended for small models
```

### Lint call timeout

```toml
[lint]
llm_timeout = 300.0    # seconds, per LLM lint call
```

`kompend lint --llm` and the post-compile lint run four LLM rules. They are
long-context JSON requests - `coverage-gap` sends a batch of page summaries,
`clarity-score` and `factual-consistency` send whole pages - so they need more
headroom than a compile call of the same model. `lint.llm_timeout` is separate
from `compile.llm.request_ceiling_s` for that reason. A transient failure is retried by
the agent base (`compile.llm.transient_retries`) before the rule reports
nothing. A semantic failure is not retried.

### Interaction format (JSON / TOON / ISON)

```toml
[compile.llm]
data_format = "json"   # json | toon | ison | text
```

Structured context that kompend injects into a prompt (lint gap lists, the
organizer's file inventory, partial extractions, WiCER probes, distilled notes)
can be encoded in a compact format:

| Format | Input tokens | Notes |
|--------|--------------|-------|
| `json` | baseline | universal, the default |
| `toon` | ~30–60 % fewer | indentation-based, tabular |
| `ison` | ~30–70 % fewer | table rows, `null`/reference syntax |

The saving is on the **input** side — the model reads fewer tokens, so more of
the context window is left for the answer. Model _output_ stays JSON: providers
enforce `response_format: json_object`, and the structured-output validation is
JSON-schema based.

Every compact payload carries a short syntax specification (rendered from
`templates/llm/format_<format>.md.j2`), because a small model has never seen
TOON or ISON. That costs a few hundred tokens per call, so a compact format only
pays off when the payload is larger than the specification.

Check the model first:

```bash
kompend doctor
```

The doctor probes, per model, native tool-call output and schema-in-prompt
output, and reports the input-side size saving per wire format once, in the
workspace section (`input-format-size` - it measures the codec, not a model).
A model that fails the `structured-output-toon` probe should keep
`data_format = "json"`.

For the VLM it also runs `vision` - one real image part through the captioning
path. The connectivity line alone cannot answer this: it is a text ping, so it
can report `vlm OK` while every figure fails on a container the endpoint will
not decode. A failing `vision` probe names the endpoint's refusal, and the
run will fail the same way; captioning does not depend on the figure's
container being one the endpoint accepts, because the VLM agent converts
anything outside PNG/JPEG/WEBP to PNG on the way out.

### Agent notebook (memory)

```toml
[compile.llm]
agent_memory = true    # default
memory_store = "vault" # default
```

The agentic harness can give an agent a scratch notebook (`write_memory`,
`read_memory`, `search_memory`). It only helps a stage where **one agent
instance handles many outputs**: summarisation (one session, many nodes),
verification (one pass, many claims), remediation (one pass, many findings),
distillation (one session, many tag groups).

It does not help stages that build a fresh agent per unit — generation per
segment, page writing per page, query per question, indexing per run: the
notebook dies with the agent. Those stages deliberately keep it off.

`memory_store` picks where the notebook lives:

- `vault` (default) — `.kompend/agent-memory/`: a `MEMORY.md` index per agent
  (injected into prompts, capped at ~2000 tokens) plus topic files the model
  reads on demand. The agent writes that notebook itself, so it is not part of
  the summary cache key — edit it and cached summaries are reused as they are.
  The vault backend backs every notebook stage: summarisation, verification,
  remediation, distillation.
- `session` — in-process only, fresh per stage run.

Turn the notebook off for small models. A model that invents a memory file name
gets `ModelRetry` from `read_memory`; once the tool budget is spent the run dies
with the node left unsummarized.

### Decision model (optional sidecar)

```toml
[decision]
enabled = true
model = "ollama/clef"          # any provider that serves a decision model
timeout = 10.0                 # credentials + base URL come from [providers.*]
```

A decision model answers questions the pipeline cannot answer from types:
"is this failure worth repeating, should this unit of work be skipped, or is
the run doomed?". It is named exactly like every other model
(`provider/model`), so its credentials and base URL come from the same
`[providers.*]` block you already use - TypeSafe's Jev
(`typesafe/jev-latest`) and Ollama's Clef (`ollama/clef`) are both valid.

Where it is used today: **error triage** in the generation loop, **query
intent routing**, the **relevance judge** of context compaction (it ranks
history steps keep/reduce/drop), and the **figure relevance gate** in front of
VLM captions. A failed
model call is classified first by type (`kompend.llm.errors`): a timeout, a
dropped connection or a retryable status (408, 409, 425, 429, 5xx, 529) raises
`LLMTransientError` and is retried with backoff; a validation or schema failure
is not retried. With `decision.enabled = true`, the decision model gets the
last word - `retry`, `skip` or `abort` - and can therefore also abort a run
when retrying is pointless.

Query routing is the second consumer: `kompend query` classifies the message
with its regex rules first (a bare "hello", "thanks", a joke), and only the
queries those rules leave as knowledge reach the decision model, which
recognises small talk the patterns miss. A model verdict other than
`knowledge` answers with the same canned reply the regex path uses; a disabled
or failing sidecar keeps the deterministic answer.

A decision model can only fill choices and booleans, never free text, so its
output type is a single `StrEnum` field (`ErrorAction`). When the sidecar is
disabled or unreachable, the deterministic classification applies and the
pipeline behaves exactly as it does without it.

`[decision]` is the one place a decision model is configured. The per-feature
keys - `splitting.judge_model`,
`compile.budget.summary_traversal_model` - only override it for their own
feature, so a vault that enabled `[decision]` never repeats the model name. A
per-feature value that does not build (a missing `[providers.*]` block, a bare
model name without `/`) is logged and its optional feature is skipped instead
of failing the run.

The figure gate is the third consumer: before a figure is captioned, the
decision model judges from the surrounding text alone - section, neighbouring
prose, and the figure's contextual summary; the image itself is never sent -
what the figure is worth. It answers one of three verdicts:

| Verdict | Captioned | Own corpus entry | Used for |
|---|---|---|---|
| `informative` | yes | yes | diagrams, charts, screenshots, scans the text depends on |
| `marginal` | yes | no | repeated, generic or merely illustrative images: kept in the parent prose, never a page |
| `decorative` | no | no | logos, rules, icons, blank frames |

A `decorative` verdict skips the VLM call and is recorded under its own status
(`vlm_relevance_skipped`), distinct from the VLM's own SKIP answer. A
`marginal` figure is still captioned - the prose may need it - but a standalone
figure arriving as an attachment gets no stub page of its own; the gate has
already answered the corpus question, so it is not asked twice. In
`full-ingest` mode the same verdicts apply, except that an attachment the gate
calls `decorative` is skipped before captioning. A failed classification is
recorded as a failed unit at stage `vlm:relevance` and the figure is treated as
`informative` - the conservative direction: a page is kept rather than
silently dropped.

### Prompt caching

```toml
[compile.llm]
prompt_cache = true   # default
```

Agent runs resend the whole conversation at every step, and the agentic loops
(generation, extraction, summarization) resend the same long prefix on every
pass. With `prompt_cache = true` the agent sets pydantic-ai's unified `cache`
model setting, which is translated per provider:

| Provider | What it becomes |
|---|---|
| Anthropic (API, Vertex, Foundry, Bedrock Messages) | `anthropic_cache` breakpoints on tools, instructions and conversation |
| OpenAI GPT-5.6+ | `openai_prompt_cache_options` (implicit, 30 min) plus an instruction breakpoint |
| OpenAI before GPT-5.6, OpenRouter | implicit caching, with explicit breakpoints passed through |
| Gemini, DeepSeek, xAI, Mistral | implicit caching, or a cache key — nothing extra to send |
| Ollama and other local backends | no cross-request cache exists |

Caching is not free: a cache write costs 1.25x (5-minute retention) or 2x
(1-hour) the input price, while a cache read costs 0.1x. A prefix therefore
breaks even after one read (5 min) or two (1 hour) — which a multi-pass loop
reaches immediately. A one-off request that is never repeated pays the write
premium, so the setting is worth turning off for purely single-shot pipelines.

A gateway that does not accept the field answers 400 with the field name in the
body. The agent detects that once, logs `Prompt caching rejected by …`, rebuilds
itself without caching and retries the same call; set
`prompt_cache = false` to skip that probe.

### Batch failure detection

The two-phase compiler tracks per-batch success/failure via a circuit
breaker (`BatchFailureTracker`). When too many batches fail, it stops early
and logs that the model is unsuitable for structured JSON output:

```toml
[compile.llm]
batch_failure_threshold_ratio = 0.5  # stop when >50 % of batches fail
batch_failure_threshold_min   = 5    # minimum batches before the ratio is trusted
batch_retry_attempts          = 3    # extra per-batch retries before counting as failed
```

For small corpora (fewer than 5 sources), lower `batch_failure_threshold_min`
so the circuit breaker can trigger:

```toml
[compile.llm]
batch_failure_threshold_min = 2
```

### Pre-compilation check

Run `kompend doctor` before compiling to verify the configured model can
produce structured JSON. The doctor command probes the model with a trivial
request and reports pass/fail — catching the "empty string" failure mode
before it wastes a full pipeline run.

See [Architecture Decisions → Extraction Retry](../architecture/decisions.md)
for the full failure-cascade diagram.

## Reasoning effort

Controls how much a model "thinks" before responding - useful for local
models that tend to over-reason:

```toml
[compile.llm]
# Five rungs: "none" (off), "low", "medium", "high", "max"; "default" (unset).
# Each backend's own ladder is interpolated from the rung - see
# concepts/reasoning.md. Historic "off"/"minimal"/"xhigh" still parse.
reasoning_effort = "none"
```

Set via `KOMP_LLM_REASONING_EFFORT`. A server that needs a native value the
ladder cannot produce can name it per model with
`[providers.<name>.models."<model>"] explicit_reasoning_effort = "..."`.

Per-stage overrides and adaptive reasoning (pydantic-ai native `Thinking` /
`AdaptiveReasoning`):

```toml
[compile.llm]
# Per-stage overrides (stage/spec names: extraction, agentic_generation, ...)
reasoning_by_stage = { extraction = "low", agentic_generation = "none" }
# Deliberate on new prompt/failed tool, routine after successful tool results
adaptive_reasoning = false
adaptive_reasoning_deliberate = "high"
adaptive_reasoning_routine = "low"
```

Adaptive reasoning changes effort between requests, which can invalidate provider
prompt caches on models without mid-conversation effort support; compare cache
hits before enabling it broadly. `kompend doctor --reasoning-sweep` measures
none/low/medium across extraction, page writing and tool-loop probes.

## Compile concurrency

`compile.llm.max_concurrency` (default `1`, env `KOMP_LLM_MAX_CONCURRENCY`) caps
concurrent LLM work (independent source extraction currently runs in parallel).
The effective limit is `min(max_concurrency, [providers.<name>].max_connections
when set)`; all models for a provider share one pydantic-ai
`ConcurrencyLimiter`. Keep `1` for a local single-slot inference server and raise
it for hosted APIs.

Per-stage token accounting (including cache-read/write and reasoning tokens when
the provider reports them) is stored in the usage snapshot (`per_stage`) and
logged at compile end.

## Token usage observability

Every successful call feeds a shared
[`UsageTracker`](https://github.com/jr2804/kompend/src/branch/main/src/kompend/llm/usage.py)
which accumulates token counts across the whole pipeline run:

| Field               | Meaning                                            |
| ------------------- | -------------------------------------------------- |
| `prompt_tokens`     | Total input tokens across all calls                |
| `completion_tokens` | Total output tokens across all calls               |
| `call_count`        | Number of successful calls                         |
| `per_model`         | Per-model breakdown: `{prompt, completion, calls}` |
| `avg_ttft`          | Average time-to-first-token                        |

After a compile run, the tracker's data is attached to the wiki's
metadata for the [`kompend log`](cli.md) command to render.

## Debug logging

Set `KOMP_DEBUG_LLM_DIR` to a directory path to dump every LLM call
(message list + response) to disk for manual inspection:

```bash
export KOMP_DEBUG_LLM_DIR=".kompend/cache/debug"
```

## OpenTelemetry tracing

kompend can emit [OpenTelemetry](https://opentelemetry.io) traces for its
pydantic-ai agent runs — including the agent run, every model request,
and every tool call — so you can replay and inspect exactly what the
compiler's agents did, including where a local/quantized model hits its
retry ceiling or where the WiCER evaluate/probe steps diverge from the
graph compiler.

The SDKs are already shipped with kompend (`opentelemetry-sdk` is an
optional `otel` extra). Enable tracing with two environment variables:

```bash
export KOMP_OTEL_ENABLED=true
export KOMP_OTEL_ENDPOINT="http://localhost:4318"   # your OTLP backend
```

Options:

- `KOMP_OTEL_ENABLED` — `true`/`1`/`yes` turns tracing on. Unset or any
  other value keeps kompend fully uninstrumented (zero overhead). Default off.
- `KOMP_OTEL_ENDPOINT` — OTLP HTTP endpoint. Default
  `http://localhost:4318`. For local observability, use
  Arize Phoenix: ``http://localhost:6006``.
- `KOMP_OTEL_SERVICE_NAME` — service label in the OTel UI (default `kompend`).
- `KOMP_OTEL_HEADERS` — optional `key=value` HTTP headers for the endpoint,
  e.g. `Authorization=Bearer <token>`.

Install the extra if it isn't present already:

```bash
uv add kompend[otel]
# or, in this repo's editable install:
uv sync --extra otel
```

## Errors

When an agent's LLM call fails (network error, empty content after
retries, non-salvageable output), it raises
[`LLMOutputError`](https://github.com/jr2804/kompend/src/branch/main/src/kompend/core/utils/exceptions.py)
from `kompend.core.utils.exceptions`. Callers (pipeline, WiCER, lint)
surface this as a hard stop rather than silently skipping — a model that
cannot produce usable output should abort cleanly so you can pick a
different one.

## FAQ

### Why did the LLM call fail?

Set `KOMP_DEBUG_LLM_DIR` and re-run. The dumped request/response files
show exactly what was sent and returned. Common causes: wrong provider
prefix (check pydantic-ai's provider directory for the
exact name), missing API key env var, or a model too small to produce
valid structured output.

### Does failover apply to single-model setups?

A single model still gets `output_retries` attempts on schema-validation
failures, but there is no secondary model to fall back to.

### How do I use a custom OpenAI-compatible provider?

Declare it under `[providers.<name>]` with its `base_url` (and `api_key` when
it needs one) and reference it as `<name>/<model>` or `<name>:<model>`.
Per-model `api_type`/`base_url` overrides route individual models to
Anthropic, Google or SystemOne endpoints under the same key. Native
pydantic-ai providers need no block at all - just the `<prefix>:<model>` string.

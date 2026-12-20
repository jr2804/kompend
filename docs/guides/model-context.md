# Model Context Adaptation

kompend is designed to work with any LLM — from a 4K-token local model running
on a laptop to a 1M-token frontier model behind an API. This guide explains
how kompend detects model capabilities, adapts its chunking and processing
strategy accordingly, and what tradeoffs you should expect when choosing
between small/local and large/remote models.

> **Honest summary:** kompend enables any model to participate in the pipeline,
> but it does **not** equalize quality. A 7B local model will produce
> noticeably lower-quality wiki pages than a frontier model. The adaptive
> machinery ensures the *input* always fits — the *output quality* is yours
> to control through model selection.

## How kompend Discovers the Context Window

At startup, [`discover_context_window()`](https://github.com/jr2804/kompend/src/branch/main/src/kompend/llm/context_window.py)
in `kompend.llm.context_window` resolves the model's real input and output token
capacity through the chain below — the first tier that answers wins:

```mermaid
flowchart TD
    A[Model name] --> B{"[providers.*]<br/>context_window?"}
    B -- yes --> S{"served /models<br/>meta.n_ctx smaller?"}
    S -- yes --> C2["Use the served window<br/>(mismatch is logged)"]
    S -- no --> C[Use as-is]
    C2 --> H
    B -- no --> D{Ollama model?}
    D -- yes --> E["min of OLLAMA_CONTEXT_LENGTH,<br/>loaded slot (ollama.ps),<br/>Modelfile num_ctx,<br/>GGUF context_length"]
    E --> C
    D -- no --> F{models.dev catalog?}
    F -- yes --> C
    F -- no --> P{"model profile /<br/>genai-prices?"}
    P -- yes --> C
    P -- no --> G["[compile.llm]<br/>fallback_max_input / _output"]
    G --> C
    C --> H{"compile.llm.context_window<br/>cap set?"}
    H -- yes --> I["min(discovered, cap)"]
    H -- no --> J[Final ContextWindow]
    I --> J
    G -.->|nothing resolved| K["LookupError —<br/>wrong model name,<br/>unreachable provider,<br/>or config missing"]
```

| Tier | Source | Typical models |
|------|--------|----------------|
| 1 — User config | `context_window` in `[providers.<name>]`, or finer-grained in `[providers.<name>.models."<model>"]` | Self-hosted OpenAI-compatible endpoints (llama.cpp, vLLM, TGI); any provider you want to pin explicitly |
| 1b — Served window | `GET /models` → `meta.n_ctx` of a `[providers.<name>]` endpoint that has a `base_url`; a smaller served window wins, a larger one never raises the config | Self-hosted OpenAI-compatible servers (llama.cpp, vLLM) whose slot is smaller than the configured window |
| 2 — Ollama | most restrictive of `OLLAMA_CONTEXT_LENGTH`, the context the server actually loaded the model with (`ollama.ps()`), Modelfile `parameters.num_ctx`, and GGUF metadata (`ollama.show()`) | Local Ollama models |
| 3 — models.dev | [models.dev](https://models.dev) catalog via `kompend.llm.models.resolve_model_limits()` | Hosted models and custom-provider mirrors present in the catalog |
| 3b — Model profile | pydantic-ai's model profile (`infer_model_profile`, including genai-prices limits) | Native models missing from the catalog, e.g. TypeSafe Jev's 32k decision window |
| 4 — Fallback | `[compile.llm] fallback_max_input` / `fallback_max_output` | Models nothing else knows about |
| — | none of the above | raises `LookupError` — an unresolved window usually means a wrong model name or an unreachable provider |

When the exact model id is not in the catalogue, a version/build tag such as
`deepseek-v4.1-flash:1214` or `model:latest` falls back to the base entry;
size/format tags such as `:0.6b` or `:free` never do. If a catalogue provider
still misses, discovery logs a warning naming the model before using the
fallback window - refresh the catalogue with `kompend doctor` or pin
`context_window` on the provider/model block.

Tiers 1–2 are used **as-is** — never clamped (except by the explicit cap) —
with one correction: an endpoint with a `base_url` may serve a *smaller*
window than the config declares, and the server wins because it enforces
it — run 191e31e6 configured 64 000 tokens against a 4 096-token slot and
every summarizer request died on `prompt of 36656 tokens fills the
context`. When several Ollama values exist the most restrictive wins: if
GGUF metadata claims 128K but the server loaded the model with 65536
tokens, kompend sizes against 65536.

You can enforce a hard ceiling with `compile.llm.context_window`:

```toml
[compile.llm]
default_model = "ollama/llama3.1"
context_window = 32768   # never exceed 32K even if the model reports more
```

A large window is not the same as a model that can use it. A small local
model may accept a 40K-token prompt and answer it with nothing at all, and
raising `context_window` then makes each request *heavier* instead of better.
`compile.llm.content_window_tokens` sets how much content one request carries,
independently of the window:

```toml
[compile.llm]
context_window = 65536
content_window_tokens = 16000   # at most 16K tokens of source per request
```

Nothing is cropped to meet it. The stages size their payload and split what
does not fit: extraction packs more batches, generation emits more segments,
the summarizer and WiCER probe in more windows. A smaller value therefore
means more calls and the same content — not less content.

`context_window_cap` was renamed to `context_window` in both `[compile.llm]`
and `[providers.<name>]`; a config still setting the old name keeps working
(the value is migrated, with a deprecation warning) — but please update it.

## Adaptive Chunking

### The Sizing Formula

Once the context window is known, the chunker
([`kompend.chunking.hierarchical.HierarchicalChunker`](https://github.com/jr2804/kompend/src/branch/main/src/kompend/chunking/hierarchical.py))
computes the target chunk size:

```text
raw        = max(0, max_input - reserve_tokens)
effective  = max(chunk_size_min, min(raw, chunk_size_max))
```

| Parameter | Default | Env var | Meaning |
|-----------|---------|---------|---------|
| `reserve_tokens` | `8192` | — | Absolute headroom for system prompt + LLM output budget |
| `chunk_size_min` | `2048` tokens | `KOMP_BUDGET_CHUNK_SIZE_MIN` | Safety floor — never produce smaller chunks |
| `chunk_size_max` | `131072` tokens | `KOMP_BUDGET_CHUNK_SIZE_MAX` | Safety ceiling — never produce larger chunks |

> **Why absolute, not percentage?** A 20% ratio reserves 200K tokens on a
> 1M-context model where the real overhead (system prompt + output budget)
> is bounded at a few thousand tokens. Absolute reserves scale correctly:
> the chunker recovers ~25K extra tokens at 128K and ~190K at 1M without
> sacrificing safety on small models, where the ``chunk_size_min`` floor
> still applies.

### Headroom margin

Every stage that sizes a request against the context window also holds back a
safety margin, defined once as ``context_safety_tokens()`` in
`kompend.llm.request_budget` (re-exported from
`kompend.compilation.two_phase`):

```text
margin = max(512, 8% of the context window)
```

Two reasons it is not simply "whatever the measured overhead leaves free":

1. A server's **effective** usable context is smaller than the nominal window
   (KV-cache slotting, prompt-cache rollover).
2. ``default_chars_per_token`` (2.5) is a heuristic - it **undercounts**
   token-dense content (formulas, tables, identifiers), so a nominally
   exact-fit request can still overflow. Observed on a formula-heavy standard:
   `request (65762 tokens) exceeds the available context size (65536 tokens)`.
   The value is the pessimistic density bound measured across a corpus, and
   the planner, the request-fit guard and the compaction estimator all size
   with it, so a planned request cannot arrive over the window. A configured
   value above 2.5 is clamped to it (`sizing_density`), so configuration can
   widen the margin but never undo the guarantee; a lower value is honoured
   and widens the margin at the cost of more requests. Once the run has
   `density_min_samples` of its own prompts, `calibrated_density_for`
   replaces the floor with the rate actually measured, never looser than
   the floor: a model that packs fewer characters into a token gets
   proportionally smaller batches instead of an over-filled request.

The margin never crops content — the content budget shrinks, so the work
splits across more batches or segments.

### One planner for every request

The margin is part of a single shared planner,
`kompend.llm.request_budget.RequestBudget`. A stage declares the window and
the **named** payloads it reserves, and reads the content budget from the
plan:

```python
budget = RequestBudget(window=cw, reserved={"system": sys_tokens})
chars = budget.content_chars(chars_per_token)
```

The answer reserve and the safety margin are paid by default, so a stage
cannot forget either. When a request cannot fit at all, the planner raises
`LLMOutputError` naming the components (window, answer reserve, safety
margin, each reserved payload) — content is never cropped to fit, and the
failure surfaces at planning time instead of as a provider 400 after minutes
of upstream work.

Stages that use it: extraction batching, agentic generation segments,
reference extraction, the agentic section digest, and WiCER probes.

### When the server enforces less than kompend planned for

Discovery reports what a model *can* do. A server may enforce less — it was
started with `-c 32768` while the configuration asked for 64000 — and the
mismatch shows up only when a request is rejected. The rejection names the
server's own limit:

```text
request (33145 tokens) exceeds the available context size (32768 tokens), try increasing it
```

kompend reads that number and adapts instead of repeating the same rejected
request: the window is lowered to the limit for the rest of the run, and the
work is re-planned against it. Extraction re-batches the source, generation
re-segments it — the content is split across more requests, never cropped.

Two rules keep this honest:

- **Only the server's limit lowers the window.** The message also carries the
  size of the request kompend sent; that number is never used as the limit.
- **The window never goes back up.** A provider that rejected a request of
  size *N* has rejected the evidence for a larger window.

When the provider names no limit, kompend cannot plan against it and the
failure surfaces instead of guessing.

### Concrete Sizing by Model Class

| Model context | Available (− reserve) | Effective after clamp | Clamped? |
|---------------|-----------------------|-----------------------|----------|
| 4K (e.g. Phi-3-mini) | −4 096 | **2 048** | Yes — floored to min |
| 8K (e.g. Llama 3.1 8B) | 0 | **2 048** | Yes — floored to min |
| 32K (e.g. Mistral 7B) | 23 808 | **23 808** | No |
| 128K (e.g. GPT-4o) | 122 880 | **122 880** | No |
| 200K (e.g. Claude 3.5) | 196 608 | **131 072** | Yes — capped at max |
| 1M (e.g. Gemini 1.5) | 991 808 | **131 072** | Yes — capped at max |

Without the clamp, a 1M-token model would produce 992K-token chunks —
far too large for retrieval quality. The `chunk_size_max` rail prevents this.

> **Configuring the rails:** Lower `chunk_size_max` for finer-grained
> retrieval chunks. Raise `chunk_size_min` to avoid tiny fragments from
> very small models. Both are in tokens, measured with the `cl100k_base`
> tokenizer.

### Splitting Strategy

kompend never blindly cuts text at a token boundary. The `HybridChunker` uses
a custom `RecursiveRules` stack that respects document structure:

```mermaid
flowchart LR
    A[Text run] --> B{Contains \n\n ?}
    B -- yes --> C[Split at paragraph boundary]
    B -- no --> D{Contains \n ?}
    D -- yes --> E[Split at line boundary]
    D -- no --> F{Contains sentence end?}
    F -- yes --> G[Split at . ! ?]
    F -- no --> H[Split at token boundary]
    C --> I[Chunk]
    E --> I
    G --> I
    H --> I
```

**Atomic elements** — tables, images, formulas, and code blocks — are
**never split** regardless of size. Each gets its own dedicated chunk.
This preserves structural integrity for downstream processing.

```mermaid
flowchart TD
    subgraph Document
        H[Heading]
        T1[Text paragraph]
        TBL[Table — atomic]
        T2[Text paragraph]
        IMG[Image — atomic]
        T3[Text paragraph]
    end

    H --> RUN1[Text run: H + T1]
    T1 --> RUN1
    TBL --> AC1[Atomic chunk: TBL]
    T2 --> RUN2[Text run: T2]
    IMG --> AC2[Atomic chunk: IMG]
    T3 --> RUN2

    RUN1 -->|Chonkie RecursiveChunker| C1[Chunk 1]
    RUN2 -->|Chonkie RecursiveChunker| C2[Chunk 2]
    AC1 --> C3[Chunk 3 — whole table]
    AC2 --> C4[Chunk 4 — whole image]
```

## Small/Local vs Large/Remote: The Quality Tradeoff

kompend's adaptive sizing guarantees that **inputs always fit** the model's
context window. But input fitting is only half the story — the other half
is **output quality**, which is entirely model-dependent.

### What kompend Adapts Automatically

| Aspect | How kompend adapts |
|--------|-----------------|
| Chunk size | `context_window − reserve_tokens`, clamped to rails |
| Number of chunks | Inversely proportional to chunk size |
| Answer room | A quarter of the window (max 8 192 tokens), reserved by the planners |
| Retrieval system-prompt reserve | 4 096 tokens absolute |
| Retrieval response reserve | 4 096 tokens absolute |

### What kompend Does NOT Equalize

| Aspect | Small/local model | Large/remote model |
|--------|-------------------|--------------------|
| Extraction quality | More entity misses, noisier results | Fewer misses, cleaner entities |
| Concept synthesis | Shallower summaries, simpler prose | Richer synthesis, better cross-referencing |
| Verification accuracy | Lower precision/recall on WiCER checks | More reliable verification |
| Latency | Fast (local), but many more round-trips | Slper API, but fewer round-trips |
| Cost | Free (local) or low | Per-token API cost |
| Privacy | Fully local — data never leaves the machine | Data sent to provider API |
| Round-trips | Many (smaller chunks = more LLM calls) | Fewer (larger chunks = fewer calls) |

### Why More Chunks ≠ Better

With a small model (e.g. 8K context), a 50-page document might produce
15 chunks → 15 extraction calls → 15 synthesis calls. Each call has
independent error surface. A large model (128K+) might handle the same
document in 2 chunks → 2 calls, with the model seeing more context per
call for better cross-referencing.

The cost/quality curve is **not linear** — the jump from 8K to 32K is
more impactful than from 128K to 1M, because below ~16K the chunker is
forced to split semantic units that belong together.

## How Far the Answer May Go

kompend sends **no output ceiling**. There is no `max_tokens` in any request:
an answer is bounded by physics - the context window minus its prompt - so a
configured number could only make it shorter than the model allows, and a
number larger than the window fails the request outright
(`Model token limit (N) exceeded before any response was generated`, where N
is the ceiling kompend sent).

What the pipeline does instead is *plan* the request:

```text
answer_reserve = clamp(context_window / 4, 512, 8192)   # ContextWindow.answer_reserve
input_budget   = context_window - answer_reserve - measured_overhead
```

`answer_reserve` is what a planner leaves free for the answer when it decides
how much source text to put in one call (`ContextWindow.input_budget`). It is
an assumption, not a limit: a model whose prompt ended up smaller than planned
simply gets more room to answer, and the window is what stops it.

Consequences worth knowing:

- A stage that writes long pages works on a 32K window exactly as it does on a
  1M window: the segments get smaller, the calls get more numerous, no content
  is dropped.
- Nothing truncates an answer except the window itself. If a reply is cut off,
  the prompt was too big for the model - shrink the input (smaller
  `chunk_size_max`, fewer nodes per summarizer session), not the output.
- A run is bounded by three things, and the only knob among them is a
  ceiling. `compile.llm.request_ceiling_s` is the *maximum* one request may
  take; the timeout actually handed to a request is estimated from the
  measured prefill/decode rates, so it shrinks as the prompt grows and a
  model that cannot finish stops at the estimate instead of the ceiling. A
  session gets a wall-clock deadline derived from the number of units it has
  to cover, and the multi-turn request budgets of agentic sessions
  (`budget.summary_requests_per_node`, WiCER's per-batch deadlines) still apply.

## Structural Controls

Beyond token budgets, `BudgetConfig` provides content-quality controls:

| Field | Default | Env var | Purpose |
|-------|---------|---------|---------|
| `min_content_length` | `50` | `KOMP_BUDGET_MIN_CONTENT_LENGTH` | Warning threshold for body length (heading-only fragments are dropped, short pages are kept) |
| `min_concept_sources` | `2` | `KOMP_BUDGET_MIN_CONCEPT_SOURCES` | Min distinct sources for a cross-cutting concept page |
| `max_concept_pages` | `50` | `KOMP_BUDGET_MAX_CONCEPT_PAGES` | Warning threshold for generated concept pages (all candidates are compiled) |
| `concepts_per_batch` | `8` | `KOMP_BUDGET_CONCEPTS_PER_BATCH` | Concepts extracted per LLM batch |
| `wicer_max_iterations` | `0` | `KOMP_BUDGET_WICER_MAX_ITERATIONS` | Refinement rounds — `0` runs until the loop converges |
| `wicer_max_seconds` | `1800` | `KOMP_BUDGET_WICER_MAX_SECONDS` | Ceiling on the derived per-pass refinement budget (`0` leaves the derived budget unbounded; the blind compile is never charged to it) |

### Traversal planning

Big trees are mostly scaffolding around the branches the task needs. The
traversal planner (`summarizer_traversal` and friends — defaults live in
`kompend.toml.example`, not here) asks the decision model per tree level
which branches to expand, summarize with a focus, or skip, and the
summarizer then works the planned set only. See
[Summarization Traversal](../architecture/summarization-traversal.md) for
the passes, the cost model, and the invariants.

Set `summary_traversal = "auto"` when a vault holds long documents whose
summaries serve one task: the planner prunes task-irrelevant subtrees
before the worker calls run, and the plan is cached per task statement so
recompiles reuse it. Keep `"off"` (the default) when summaries must serve
unknown future questions — a task-conditioned summary spends less but sees
less. Switching the mode never invalidates the off-path summary cache, and
turning it back off restores today's path byte-for-byte.

## No Silent Exclusions

A budget never decides what gets compiled. It only decides how many calls a
piece of work needs:

- **Content is windowed, never truncated.** Node summaries split long
  content into several calls (`summary_max_content_chars`). The agentic
  summarizer derives `summary_window_chars = 0` from the active model's
  input budget, so one window fills one safe request; a positive value remains
  an explicit per-vault override. Each summarize window costs one call,
  reference sections are split per source
  window, and the write-page synthesis reads a source in windows of
  `capture_source_char_max` (the agent pages through it with the offset the
  reply names) — the tail always reaches the model, the cost is extra LLM
  calls.
- **Thresholds warn, they do not drop.** `min_content_length` and
  `max_concept_pages` log a warning when a page is short or a run produces
  many concept pages; the content is still compiled.
- **Only empty content is dropped.** A page without any body text has
  nothing to compile.
- **Timeouts and loops are the only stop reasons.** A provider timeout, a
  wall-clock budget, or a model that never stops calling tools ends the
  work — and what was already compiled is kept.

If a run reports a warning about a threshold, the fix is a bigger budget
or a faster model — never a smaller exclusion.

## Conversation Compaction

Multi-turn and multi-batch agents (extraction, the agentic summarizer,
generation, reference resolution) thread one `message_history` across their
units. When that history approaches the window, kompend folds it instead of
failing the run — and instead of cropping anything the model still needs.

`compile.context_manager` picks the shape:

| Value | Trigger | What runs |
|-------|---------|-----------|
| `"default"` | 90% of the window | The rank-based stack below |
| `"aggressive"` | 70% of the window, 5 trailing messages kept | The rank-based stack below |
| `"sliding"` | 80% of the window (or 100 messages) | Oldest messages trimmed to a token tail, 50 messages otherwise (no LLM call) |
| `false` | — | History preserved verbatim |

The `"sliding"` preset trims rather than folds, so its trigger is a *token*
fraction with the message count as a coarser second bound. A message count
alone cannot protect a token budget: a reference vault ran this preset and the
provider rejected one request at 90 154 actual tokens against a 65 536-token
window. The fraction fires with a fifth of the window to spare, which also
absorbs a server that enforces a smaller window than kompend was configured
for. Every trim logs the messages kept and dropped plus the token estimate
before and after, and the preset honours the same `keep_tokens` tail,
`min_growth_tokens` gate and pinned task assignment as the stack below.

### How the estimate is defended

The harness's estimator anchors on the newest provider-reported usage: the
provider's own `input_tokens` covers instructions, tool schemas and every
message up to that response, so most of a mature history is exact. Only the
messages after the anchor are estimated from characters, and those are the
dense ones — tool returns, tables, minified JSON, retry echoes.

Kompend counts that tail at **2.5 characters per token**, not the harness's
default of 4 (`conservative_tokens` in `kompend.core.text.density`).
Every compaction strategy kompend builds gets the same callable, so a
trigger, its reclaim accounting and its logged figures cannot disagree
about the size of the context.

Why 2.5: measured on a reference corpus, over 733 request tails (the growth
between two responses that each reported usage, minus the later response's
own output):

| density assumed | tails it under-counts | worst under-count |
|-----------------|----------------------|-------------------|
| 4.0 chars/token (harness default) | 560 of 733 (76%) | 2.02× |
| 3.5 chars/token | 84 of 733 (11%) | 1.77× |
| 3.0 chars/token | 37 of 733 (5%) | 1.52× |
| **2.5 chars/token** | **7 of 733 (1.0%)** | **1.27×** |
| 2.0 chars/token | 5 of 733 (0.7%) | 1.01× |

True density across those tails: p01 2.65, p05 2.95, p10 3.18, median 3.86
chars per token. Erring high is cheap — a trim slightly early costs
prompt-cache writes — while a trim late is a provider 400 after minutes of
upstream work. The price: a `keep_tokens` tail is counted in these
conservative units, so a named 8 000-token tail retains roughly 5 200 real
tokens of the same text (it held ~8 300 at 4 chars/token).

What the estimate cannot save is a request dominated by one part. In that
failure the retained tail held a single 380 538-character
`RetryFeedbackPart` — an echo of a response that had already reported
84 325 output tokens — so no amount of dropping older messages could bring
the request under the window. Trims therefore also **drop** a retained
message whose estimate alone exceeds the trigger: it is an echo of an
already-counted response, and keeping it makes the request unshippable. Two
messages are never dropped that way — the pinned first user turn (the task
assignment; if it alone exceeds the compaction trigger, not merely the
tighter per-message cap, the trim warns that the request cannot be saved)
and either half of a tool call/return pair (a provider rejects a return
without its call). One log line carries both facts: the
dropped part with its size, and the largest surviving message with its
role and estimate, so a run log explains a ranking instead of merely
complaining about it.

The stack runs cheapest first and stops as soon as the history fits:

1. **Clear old tool results** — every tool return older than the newest five
   call/return pairs is blanked in place. Zero LLM calls.
2. **Deduplicate file reads** — an earlier result of an idempotent read
   (`read_source`, `read_segment`, `search_sources`, …) with identical
   arguments is blanked once a later identical call exists. Writes and
   queue-style tools are never touched: their results differ per call.
3. **Judge-ranked relevance** (only when `compile.llm.compaction.judge` is
   set) — a decision model scores each step for "must stay verbatim" and
   "still matters", keeps the highest-ranked steps until the target fits,
   and routes the rest to the summarizer. The most recent
   `keep_tokens` tokens are never judged.
4. **Summary** — the remaining steps are folded into one summary written
   from the project doctrine (`templates/compaction/doctrine.md.j2`), which
   names what must survive (the goal and how it evolved, decisions and why,
   exact paths with line numbers, signatures, config keys, error strings,
   exact values, open objectives) and what may go (consumed tool output,
   duplicate reads, dead ends, back-and-forth).

Two properties keep this from becoming the cropping this project forbids:

- **The task assignment is pinned.** The first user turn is marked with the
  harness pin contract before any tier runs; every strategy, including the
  sliding fallback, re-injects it verbatim.
- **Nothing re-derivable is lost.** Source text never rides in a prompt
  alone — agents re-read it through their tools — and load-bearing state
  (pinned facts, known titles, the extraction digest, the plan) lives in
  agent deps and is re-rendered into each prompt, not carried in history.

If the summarizer model cannot answer, the run continues on the zero-cost
sliding window (a logged warning) rather than dying; provider and
programming errors still propagate.

```toml
[compile.llm.compaction]
judge = "system-one:jev-latest"   # optional: rank steps before summarising
keep_tokens = 8000               # recent tail the judge never touches
min_growth_tokens = 2048         # token growth that re-arms compaction
```

`min_growth_tokens` exists because a fold rewrites older messages and
invalidates the provider's prompt cache from the rewrite point on: re-folding
a static oversized context would pay that cache write again while reclaiming
nothing. A pass therefore runs only when the history grew by
`min_growth_tokens` since the last pass that was allowed through; a skipped
request does not reset that baseline, so small increments accumulate until
they add up to a pass.

Agents that thread history across many turns additionally get the
`compact_context` tool (model-triggered compaction at a natural break);
single-call agents do not, where it would only cost prompt space.

## Example Configurations

### Local-Only Setup (Ollama, 8K–32K)

```toml
[compile.llm]
default_model = "ollama/llama3.1"
# Ollama auto-detected via /api/show or OLLAMA_CONTEXT_LENGTH.
# For models without metadata, set explicitly:
# context_window = 32768

[compile.budget]
# Smaller chunks for finer retrieval granularity.
chunk_size_min = 2048
chunk_size_max = 24576      # 32K context − 8192 reserve_tokens
# Lower concept-page generation to reduce LLM calls.
max_concept_pages = 20
# Tighter output budgets — small models work better with focused prompts.
```

**When to use:** Privacy-sensitive documents, air-gapped environments,
cost-sensitive projects, rapid prototyping.

### Balanced Setup (32K–128K hosted)

```toml
[compile.llm]
default_model = "openai/gpt-4o"
# models.dev auto-detects 128K context.
fallback_chain = ["anthropic/claude-3.5-sonnet"]

[compile.budget]
# Defaults are well-tuned for mid-range models.
# chunk_size_min = 2048    # default
# chunk_size_max = 131072  # default
```

**When to use:** Production wikis, collaborative knowledge bases, best
quality-to-cost ratio.

### Enterprise Setup (128K–1M)

```toml
[compile.llm]
default_model = "gemini/gemini-1.5-pro"
# the catalog reports 1M; kompend clamps chunks to chunk_size_max=131072.
fallback_chain = ["anthropic/claude-3.5-sonnet", "openai/gpt-4o"]

[compile.budget]
# Larger chunks leverage the model's long-context reasoning.
chunk_size_max = 131072     # default — already optimal
# Richer concept pages for deep knowledge bases.
max_concept_pages = 100
```

**When to use:** Large document corpora (500+ pages), research compendia,
enterprise documentation projects where quality is the priority.

## Tier-Based Model Strategy

kompend's 5-tier pipeline has different model requirements per tier:

```mermaid
flowchart TD
    subgraph "Tier 1–2: Preprocessing + Chunking"
        P1[Parser] --> P2[Chunker]
    end
    P2 --> R{Needs LLM?}

    subgraph "Tier 3: Resolution"
        R -- yes --> RES[Entity extraction<br/>+ cross-reference resolution]
    end

    subgraph "Tier 4: Compilation"
        RES --> COMPILE[Concept synthesis<br/>+ overview generation<br/>+ page assembly]
    end

    subgraph "Tier 5: Output + Lint"
        COMPILE --> OUT[Markdown rendering<br/>+ rumdl lint<br/>+ WiCER verification]
    end

    style P1 fill:#4a9,stroke:#333
    style P2 fill:#4a9,stroke:#333
    style RES fill:#fa3,stroke:#333
    style COMPILE fill:#f63,stroke:#333
    style OUT fill:#c3f,stroke:#333
```

| Tier | LLM needed? | Model preference | Why |
|------|-------------|------------------|-----|
| 1 — Preprocessing | No | — | Pure parsing, no model involvement |
| 2 — Chunking | No | — | Token-based splitting, no model involvement |
| 3 — Resolution | Yes | **Capable model** | Entity extraction and cross-referencing require reasoning |
| 4 — Compilation | Yes | **Strongest model** | Concept synthesis and overview generation are quality-critical |
| 5 — Output + Lint | Yes (lint/WiCER) | **Capable model** | Verification and quality checks need judgment |

> **Practical tip:** The compilation tier (Tier 4) benefits most from model
> quality. If budget is limited, use a cheaper model for Tier 3 (resolution)
> and reserve the strongest model for Tier 4 (compilation) via the fallback
> chain.

## Configuring the Fallback Chain for Model Tiers

The fallback chain lets you define a quality cascade:

```bash
kompend compile sources/ \
  --llm-default-model anthropic/claude-3.5-sonnet \
  --llm-fallback-chain openai/gpt-4o \
  --llm-fallback-chain ollama/llama3.1
```

The primary model is tried first. If it fails with transient errors
(rate limits, timeouts), the chain advances. This gives you:

1. **Quality first** — the best model handles the majority of work.
2. **Resilience** — if the primary is unavailable, a cheaper model steps in.
3. **Privacy escape hatch** — a local Ollama model at the end of the chain
   ensures the pipeline can complete even without network access.

## Summary

| Concern | kompend handles it? | How |
|---------|------------------|-----|
| Input always fits context | Yes | Auto-detect + clamp + 8% safety margin (min 512 tokens) |
| Chunk boundaries are natural | Yes | Paragraph → line → sentence → token rules |
| Atomic elements preserved | Yes | Tables/images/formulas/code never split |
| Output quality | **No — model-dependent** | Choose models by tier importance |
| Privacy | **User's choice** | Local Ollama vs remote API |
| Cost optimization | **User's choice** | Fallback chain + budget config |

kompend ensures every model can *participate* in the pipeline. It does not
promise every model will produce the *same output*. The adaptive machinery
removes the mechanical barriers (context overflow, truncation, structural
breakage); the intellectual quality of the resulting wiki is bounded by
the model you select.

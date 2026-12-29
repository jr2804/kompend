# Tuning Compilation

This guide collects every parameter that moves compile time or wiki quality,
in the order the pipeline meets them. It is a how-to, not the parameter
reference: [Configuration](configuration.md) explains the six config layers,
[Model Context Adaptation](model-context.md) explains window discovery and
sizing, and [LLM Configuration](llm-config.md) explains providers and models.

!!! note "Budgets shape work, they never exclude it"
    A budget parameter splits text into more windows, batches or segments; it
    never drops content to fit. The only parameters that *exclude* anything
    are thresholds that warn — see
    [Warning thresholds](#warning-thresholds-they-never-exclude) — and the
    concept merge, which is a deduplication judgement, not a size limit.

## Before you tune: measure

Changing numbers blind is how two weeks go. The run log already reports the
four signals that matter; `kompend doctor` verifies model and decision-model
reachability before you spend hours.

| Log signal | What it means | First knob to look at |
|---|---|---|
| `request_budget ... re-queued as 2 sub-units` | passes are researching instead of writing | `compile.budget.generation_research_share`, then model tool discipline |
| `Compaction escalation: dropped ... [compaction]` | a history above the usable window lost a turn | `compile.llm.context_window` (too small for the segments) |
| `Source search judge on '…': 0 of N candidates relevant` | previews rejected; ranking falls through to lexical | nothing — by design; watch for it becoming the majority |
| `Concept merge guard limited the merge` | a cluster exceeded a local cap | `compile.budget.concept_merge_threshold`, `concept_merge_max_cluster_size`, `concept_merge_max_sources` |
| `repaired … via salvage_json` repeatedly | the model struggles with structured output | model choice, then `compile.llm.delta_retry_enabled` |

A useful sanity check after any change: compare *pages per model request*
and *requests per finished unit* between runs. Both are in the step store
transcripts (`.kompend/steps.db`) and in the progress line.

!!! warning "Changing extraction-affecting settings restarts generation"
    The generation conversation is keyed on the extraction result, the model
    and the chunk sizes. Change any of those — different extraction model,
    chunk sizes, categories — and finished segments do **not** resume; a
    fresh conversation starts and every page is regenerated. Change
    generation-only parameters (concepts per segment, research share,
    merge settings) when you can, and expect a restart to be a full re-run
    whenever extraction moves.

## Model and context window

The window decides everything downstream: segment size, batch size, how much
history compaction must fold. Which local model to point it at — and what
fits an 8 GB card — is [Model Selection](model-selection.md).

| Parameter | Default | Effect | Recommendation |
|---|---|---|---|
| `compile.llm.default_model` | — | every stage's model unless overridden per role | pick for tool discipline first, speed second; a model that cannot follow tools costs more than a slow one |
| `compile.llm.context_window` | auto-discovered | hard cap on the discovered window | set only to *lower* it to what your server actually serves; a value above the served window fails late and expensively |
| `compile.llm.content_window_tokens` | `None` | caps usable content per request below the window fraction | leave unset; set it only for a model that answers long prompts badly |
| `compile.llm.request_utilization` | `0.9` | share of usable window content may occupy | `0.9` is the calibrated default; lower to `0.8` when the provider enforces less than advertised |
| `compile.llm.min_segment_tokens` | `512` | smallest generation segment the planner may emit | leave; planning fails loudly below it instead of sending an unfittable request |
| `compile.llm.fallback_chain` | `[]` | failover models for dead-model errors | list a second provider for long unattended runs; a quota-dead primary otherwise ends the compile |
| `compile.llm.fallback_max_input` / `fallback_max_output` | `32768` / `4096` | planning window for fallback models without catalog data | size to your fallback, not your primary |
| `compile.llm.reasoning_effort` | unset | thinking controls sent to the provider | `none` for local models whose chat template ignores or mishandles reasoning blocks in tool loops |

### Density and throughput calibration

kompend prices prompts with a measured density (characters per token) and
prices timeouts from measured throughput. Both tighten themselves from real
responses; these knobs bound the learning, they do not replace it.

| Parameter | Default | Effect |
|---|---|---|
| `compile.llm.default_chars_per_token` | `2.5` | density floor before samples exist, and the loosest density ever used |
| `compile.llm.density_min_samples` | `5` | samples before the measured density replaces the floor |
| `compile.llm.throughput_window_tokens` | `1000` | tokens of measured throughput the deadline fit is priced from |
| `compile.llm.request_ceiling_s` | `120` | per-request timeout ceiling; a fitted deadline may be shorter, never longer |
| `compile.llm.prompt_cache` | `true` | provider prompt caching; auto-disabled with one retry if the gateway rejects the cache field |

A slow model is not a reason to raise `request_ceiling_s` first: a request
that needs the ceiling is usually oversized. Halve the payload
(`chunk_size_max`, `concepts_per_segment`) before buying time.

## Extraction and chunking

Extraction decides what concepts exist. Everything after it only pages them.

| Parameter | Default | Effect | Recommendation |
|---|---|---|---|
| `compile.llm.extraction_strategy` | `incremental` | `incremental` threads a digest between batches; `agentic` gives each section an agent with memory | `incremental` for large repetitive documents (cheaper, cache-stable); `agentic` when sections need cross-references |
| `compile.llm.extraction_granularity` | `aspect` | what one page is: `aspect` gives every aspect its own page; `topic` gives the subject one page with an aspect per `##` section | `topic` for spec corpora read by subject (fewer, longer pages, 2.6–6× slower per page); `aspect` for depth per facet and cheaper runs — see [the decision section](#extraction-granularity-one-page-per-aspect-or-one-page-per-topic) |
| `compile.budget.chunk_size_min` | `2048` | smallest chunk; also extraction's shrink floor | raise only when tiny chunks fragment tables; it is part of every cache key |
| `compile.budget.chunk_size_max` | `131072` | largest chunk; the planner clamps it to the window anyway | leave at default — the window, not this number, sizes requests |
| `compile.budget.capture_source_char_max` | `4000` | characters per `read_source()` window in write-page synthesis | raise for models that read several windows per page anyway |
| `compile.extraction.categories` | `{}` | extra page kinds beyond the mandatory taxonomy | add kinds only when the corpus uses them; every kind is a modelling decision the LLM must make |

Extraction failures are size signals before they are model failures: a
timeout or empty answer at a window-legal size halves the batch and relearns
per source. If extraction stalls repeatedly at the same size, the batch is
right and the model is wrong for the job.

## Concept merge and entities

Merging runs before generation and decides how many pages exist. This is
where page counts come from - not from the generation loop.

| Parameter | Default | Effect | Recommendation |
|---|---|---|---|
| `compile.budget.concept_merge_threshold` | `0.82` | combined weighted similarity above which concepts cluster | **the** page-count knob; calibrate per embedding model below |
| `compile.budget.concept_merge_string_threshold` | `0.7` | string/alias fallback when no embedding model is configured | leave unless you run without embeddings |
| `compile.budget.concept_merge_name_weight` | `0.5` | weight of name similarity vs name+definition similarity | raise when a shared domain template inflates definitions |
| `compile.budget.concept_merge_name_min_similarity` | `0.5` | minimum name similarity before embeddings may merge a pair | raise to stop same-domain neighbours merging |
| `compile.budget.concept_merge_max_sources` | `24` | largest number of sources one merged concept may hold | lower for multi-document corpora to stop domain-level merges |
| `compile.budget.concept_merge_max_cluster_size` | `24` | largest number of concepts one merged concept may hold | lower to cap page size from merging; `0` disables it |
| `compile.budget.concept_merge_collapse_share` | `0.5` | share of potential reductions the three largest clusters may hold before the string/alias fallback runs | leave; `1.0` disables it |
| `compile.budget.concept_merge_stability_delta` | `0.02` | relative delta for the cliff check at `threshold * (1 ± delta)` | leave; `0` disables it |
| `compile.budget.concept_merge_similarity_margin` | `0.95` | inside an oversized cluster, only pairs at least this fraction of the cluster's best pair merge | leave; it is relative, so it needs no calibration |
| `compile.budget.concept_merge_dominant_share` | `0.5` | largest pool share one embedding cluster may hold before the embedding merge is skipped | lower only if a smaller majority should also fall back; `1.0` disables it |
| `compile.budget.concept_merge_borderline_band` | `0.03` | band below the threshold where the optional decision model may adjudicate | set `0` to disable decision calls |
| `compile.budget.concept_merge_decision_max_pairs` | `32` | most borderline pairs the decision model is asked about per merge | lower to cap cost; `0` disables adjudication |
| `compile.budget.concept_merge_review_clusters` | `true` | the decision model reviews large clusters before they merge | `false` never judges clusters |
| `compile.budget.concept_merge_review_min_size` | `4` | smallest cluster the decision model judges | raise to judge only very large clusters |
| `compile.budget.concept_merge_review_max_clusters` | `64` | most clusters one merge judges, largest first | lower to cap cost; `0` disables review |
| `compile.budget.concept_merge_profiles` | `{}` | per-embedding-model overrides keyed by model string or slug | calibrate each embedding model once and store it here |
| `compile.budget.jaccard_min_token_len` | `1` | shortest token the string merge considers | raise if acronyms merge spuriously |
| `compile.embedding.model` | unset | embedding model for the merge (and semantic search tier) | unset = string/alias merge only; set for cross-document corpora |
| `compile.budget.entity_min_sources` | `2` | an entity spanning fewer sources folds into its source summary page | `2` for multi-source corpora, `1` for single-document vaults that still want entity pages |
| `compile.budget.entity_min_sources_by_type` | `{}` | per-type overrides of the entity source gate | use for standards/bodies you always want paged |

!!! warning "Guards bound the result, not the page count"
    `concept_merge_max_sources` and `concept_merge_max_cluster_size` bound what
    one merged concept may hold; a cluster over either cap merges pairwise
    within the caps instead of being refused whole. If the three largest
    clusters hold more than `concept_merge_collapse_share` of all potential
    reductions, or the threshold sits on a stability cliff
    (`concept_merge_stability_delta`), the embedding merge falls back to the
    deterministic string/alias merge and says so in the log. These are safety
    guards against a mis-set threshold, not a size dial: if the pool is too
    large, calibrate `concept_merge_threshold` and read the merged groups
    before believing the count.

### How the merge decides

- **Name signal first.** The pair score is
  `name_weight * name_similarity + (1 - name_weight) * full_similarity`,
  where name similarity is the best of normalized-name string similarity and
  the name-only embedding cosine. A pair below `name_min_similarity` never
  merges, so a shared domain-template definition cannot cluster distinct
  concepts. Distinct acronyms never merge without an alias.
- **Aliases and types are deterministic.** Normalized-key equality, reordered
  name tokens, explicit `aliases`, parenthetical acronyms and acronym/initials
  expansions merge before embeddings. Entries of different types (concept,
  entity, person, organization, standard) do not merge without an explicit
  alias.
- **Complete-linkage clustering.** Every pair of members in a cluster clears
  the threshold; a chain of near pairs cannot absorb the pool. The grouping is
  deterministic in input order.
- **Local caps.** A merged concept holds at most
  `concept_merge_max_sources` distinct sources and
  `concept_merge_max_cluster_size` concepts; a cluster over either cap is
  merged pairwise, most similar pairs first within
  `concept_merge_similarity_margin` of the cluster's own best pair.
- **Collapse and stability fallbacks.** When the three largest clusters hold
  more than `concept_merge_collapse_share` of all potential reductions, or
  re-clustering at `threshold * (1 ± concept_merge_stability_delta)` more
  than halves or doubles the reduction, the embedding merge is skipped for
  the deterministic string/alias merge.
- **Dominant-cluster fallback.** When one embedding cluster holds more than
  `concept_merge_dominant_share` of a pool of at least 8 concepts, the
  embedding merge is skipped and the deterministic string/alias merge runs
  instead. The warning names the measured share and the threshold to fix; the
  resulting wiki keeps the concepts separate instead of applying a partial
  top-k collapse.
- **Optional decision adjudication.** When `[decision]` is configured, pairs
  in `[threshold - borderline_band, threshold)` (at most
  `decision_max_pairs`, strongest first) are sent to the decision model, one
  pair per request with names, types and definitions, bounded concurrency (8)
  and cached in the `decision` cache layer. An accepted pair merges; a
  rejected or unavailable one stays separate (fail closed). Pairs outside the
  band never cost a model call. Rejected and unjudged pairs are the report's
  `review_queue`. Clusters of at least `concept_merge_review_min_size`
  concepts are judged the same way - whether their entries, each with its
  full definition, belong on one coarse page (topic family / umbrella concept;
  fewer, coarser categories are preferred, false only for clearly different
  topics). An accepted cluster merges (the local caps may still split it); a
  rejected or unavailable cluster keeps its members separate (fail closed).
  `concept_merge_review_clusters = false` never judges clusters.

### Calibrating the merge threshold

The threshold is a property of the embedding model's similarity distribution,
not of the pool. Measure it with the dry-run report before changing the
default:

```python
from kompend.compilation.flows import diagnose_concepts_for_budget
from kompend.core.config import resolve_config

cfg = resolve_config()
report = diagnose_concepts_for_budget(concepts, cfg.embedding.model, cfg.kompend.compile.budget)
print(report.to_json())
```

The report carries the nearest-neighbor similarity distribution, eligible
candidate pairs with their name/full component scores, cluster outcomes under
the guards and top-k plan, decision-model records and review queue, and a
threshold sweep (`report.threshold_sensitivity`) showing how many concepts
merge at each swept threshold. Use the sweep to pick a threshold where the
nearest-neighbor cluster stays well below `dominant_share`, then store it for
that model:

```toml
[compile.budget.concept_merge_profiles."embeddinggemma-2:440m"]
threshold = 0.88
name_weight = 0.55
```

A profile key matches the full embedding model string or its slug after the
provider separator, case-insensitively; unset fields keep the scalar budget
values. Re-run the report after changing the embedding model - thresholds
are not portable across embedding spaces.

Two cautions. First, what merges at any threshold is not only true duplicates:
neighbouring tools (`VBAP`, `SPAR`, `AllRAD`) and sibling parameters
(`ICLD` estimation vs quantization) merge too if their names pass the gate.
Second, roughly 11 % of a measured pool was name-identical duplicates - the
rest is extraction granularity (one concept per aspect: coding, decoding,
panning). If you want fewer, broader pages, that is an extraction-prompt
decision, not a merge setting.

## Generation: segments, passes and research

| Parameter | Default | Effect | Recommendation |
|---|---|---|---|
| `compile.budget.concepts_per_segment` | `12` | concepts one segment owns; sizes the pass request budget | `12` for strong tool models; `6` when passes keep dying on their request budget — each pass then costs half the research |
| `compile.budget.segment_shrink_attempts` | `2` | how often an overflowing unit halves (text or batch) before failing | `2`; `0` restores the old loud failure |
| `compile.budget.progress_snapshot_units` | `5` | completed generation units between partial `progress` wiki snapshots; `0` disables the unit trigger | lower for closer crash visibility; raise (or use both `0`) to cut the O(pages) serialization cost |
| `compile.budget.progress_snapshot_minutes` | `5` | minutes since the last progress snapshot before the next completed unit writes one; `0` disables the time trigger | lower for long units; both `0` disables periodic snapshots |
| `compile.budget.generation_research_share` | `0.7` | share of a pass's request budget that corpus-wide research may spend (0.0-1.0; `0` unbounded) | leave `0.7`; lower to `0.3`-`0.5` when passes die on their request budget, raise only for a strong tool model - see [Research share](#research-share) |
| `compile.llm.context_manager` | `default` | compaction preset: `default`, `aggressive`, `sliding`, `false` | `default` everywhere; `sliding` only for models whose summarizer calls fail repeatedly |
| `compile.llm.compaction.keep_tokens` | `8000` | recent tail the summary/sliding trim keeps unchanged | raise for agents that thread long histories |
| `compile.llm.compaction.min_growth_tokens` | `2048` | growth that re-arms a compaction pass | leave |
| `compile.llm.compaction.fallback_step_after` / `_fraction` | `2` / `0.9` | trigger steps down after consecutive summarizer failures | leave |

### Research share

`search_sources` and `read_source_window` reach outside the segment. They
are also how a pass dies: a model that keeps searching spends its whole
request budget and writes nothing. The bound is a **share of the pass's own
request budget**, counted in turns (one model response, however many
research calls it batches), and it is armed fresh for every pass. Reading
the segment itself (`read_segment`) is not research and is never charged.

Measured on a 34-pass run: passes that wrote 10+ pages researched for a
median of 11 turns (max 41, never more than two thirds of their budget);
every pass that researched past three quarters wrote nothing. Hence `0.7`.

The value is validated to **0.0–1.0**. `0` disables the bound (research may
spend the whole pass); `1` is the same ceiling written as a fraction. Tune in
this direction:

| Direction | What it buys | What it risks | Signals that call for it |
|---|---|---|---|
| lower, `0.3`–`0.5` | more turns left for writing; fewer passes dying on their request budget | pages drawn only from the segment and the concept definitions; cross-source material missed | repeated `request_budget` deaths, `re-queued as 2 sub-units`, many `Source search judge … 0 of N candidates relevant` lines |
| `0.7` (default) | every measured productive pass kept its research | — | — |
| higher, or `0` | cross-source synthesis and multi-document concepts | a pass can spend the budget searching and write nothing | a strong tool model on a corpus where synthesis is the point |

The share is **not** part of the generation cache key (the conversation is
model, chunk sizes and pinned facts), so changing it between two runs of the
same vault resumes every finished unit — only the pass in flight repeats.
Changing `concepts_per_segment` does not have that property: it re-plans the
units and invalidates generation.

A turn's tool results arrive as **one message**, so a model that batches
three windows in one turn creates a ~25k-token message that compaction
cannot shrink below the window — the request then fails the input-fit guard
and the segment resets until the run dies. `generation_research_calls_per_turn`
(default `1`) bounds that: a model that wants several windows spends several
turns, which the turn allowance already limits.

| Parameter | Default | Effect |
|---|---|---|
| `compile.budget.generation_research_share` | `0.7` | research turns a pass may spend, as a share of its request budget; `0` leaves research unbounded |
| `compile.budget.generation_research_calls_per_turn` | `1` | research calls one turn may make; each window is one message, so a batch can outgrow the window |

Once the share is spent, both tools answer with a redirect instead of
searching, and the pass writes from its segment and the concept definitions.
A unit that still produces nothing is recorded in the wiki's
`budget_exhausted_segments` metadata and named by `kompend lint gaps`.
The log line `Generation research budget spent after N turn(s)` is the one
to watch: if it fires on most passes, the share is too low or the model is
searching because its segment does not hold the material — which is an
assignment problem, not a budget problem.

### Extraction granularity: one page per aspect, or one page per topic

`compile.llm.extraction_granularity` decides what one extracted concept *is*,
and therefore what one wiki page is. Both values run the same pipeline — this
is a shape decision, not a correctness one.

| | `aspect` (default) | `topic` |
|---|---|---|
| Extraction | one concept per aspect — `Spread Coherence Coding`, `… Decoding`, `… Panning` | the subject once, with the aspects it covers in the concept's `aspects` field |
| Page | one focused 150–400-word page per aspect | a topic page: short overview, then one `##` section per aspect at 150–400 words each |
| Measured shape (one 130 KB spec) | 8 pages × 2.6–3.1k characters | 4 pages × 3.1–3.6k characters (one at 8.0k) |
| Measured cost | 19–32 s/page, 0.38 requests/page | 41–122 s/page, 0.5–1.5 requests/page |
| Strength | depth per subject: its own page, its own sections and links | breadth per page: one subject with all its aspects; the wiki reads as an encyclopedia |
| Weakness | an index-like wiki; ~11 % name-level duplicates on the reference corpus; a subject spread over several pages | each aspect gets a section, not a page; a pass can emit a catch-all topic whose aspects belong to different subjects |

**Choose `topic`** for specification or standards corpora that a reader
consults by subject ("how does the renderer work"), where one-page-per-aspect
reads as a term index and the page count is itself the noise. Accept two
costs: generation takes roughly 2.6–6× longer per page, because the page is
two to three times the text, and each aspect is treated at section depth
(~190 words measured) rather than page depth.

**Choose `aspect`** when per-subject depth matters, when a run has to stay
fast and cheap, or when the wiki is a lookup reference for individual
mechanisms: pages are cheaper, requests smaller, and the output-limit path is
far less exposed. The reference corpus compiled at ~810 pages and ~52 pages per
hour in this mode.

Measured basis (`tools/spike_granularity_batch`, one 130 KB specification, four
runs): 75–80 % of topic concepts carried aspects (mean 4.0–4.3) and every
named aspect became a section; a seven-aspect page came out at 8,016 characters
with ~190 words per section, where the compressed rule had given each aspect
~450 characters. Aspect-mode pages stayed at ~2,600 characters. The same run
also produced one catch-all topic, and topic mode covered two subjects that
the aspect run missed — extraction variance at one-document scale, so read a
handful of pages after switching.

Watch these in a topic run:

| Signal | Meaning | Action |
|---|---|---|
| `N concept(s) ready for generation` right after extraction | the concept pool the switch produced | compare with the aspect baseline (~930 concepts, ~745 queued for the two reference specifications); a collapse to a few dozen is under-extraction, not consolidation |
| `re-queued as 2 sub-units` | a pass hit the provider's output limit | a long topic page is the cause; a single oversized concept cannot be halved, so it becomes a recorded hole |
| page length on disk | aspects were rendered as sections | multi-aspect topics land at 5–10k characters; pages far shorter than that mean the aspect list was ignored |

The choice is part of the extraction cache key
(`CacheDeps.CONCEPT_GRANULARITY`), so switching it is a deliberate miss:
an aspect-era extraction carries no aspects, and replaying it into a topic
run would silently produce aspect pages. Expect one full re-extraction per
switch — budget it like a new corpus, not like a config tweak. The generation
conversation is keyed on the extracted concepts too, so a switch also starts
generation fresh; the writer clears the stale pages.

Do not reach for the merge threshold to fake topics: at `0.90` the merge
groups neighbouring tools (`VBAP`/`SPAR`/`AllRAD`) into one page, which is a
wrong page rather than a broader one. Granularity belongs to extraction;
merging belongs to duplicates.

### What is *not* a parameter

- **Requests per concept** (`4`, internal): the per-pass request budget is
  derived from it — `concepts_per_segment × 4 + overhead + retries`, scaled
  by headroom. Measured over 14 finished units at `topic` granularity, the
  write-and-read work is 1.0–1.4 requests per page; the spread up to ~5 is
  research, which `generation_research_share` bounds. A longer page costs
  output tokens, not turns, so the value is shape-independent — do not raise
  it for topic pages, or the extra turns become research. Tune it only
  indirectly, through `concepts_per_segment`.
- **Window size for `read_source_window`**: the pass's segment window,
  derived from the request budget. A fixed character count would decide how
  many calls a long source takes; it must not.
- **Pages per pass**: bounded by the answer reserve and the window, not by a
  setting. A pass that wants more pages than the reserve holds gets
  `output_limit` and the unit halves.

## Retries and failure policy

| Parameter | Default | Effect | Recommendation |
|---|---|---|---|
| `compile.llm.transient_retries` | `2` | whole-request retries for timeouts, drops, 429/5xx — the only verbatim retry | raise for flaky endpoints; it also sets the circuit breaker's trip run |
| `compile.llm.transient_backoff` | `5.0` | first backoff in seconds, doubling | leave; `0` for tests |
| `compile.llm.tool_retries` | `3` | retries for a tool that answers `ModelRetry` | raise for small models with shaky argument shapes |
| `compile.llm.output_retries` | `2` | schema-validation retries for single-shot agents | leave |
| `compile.llm.agentic_output_retries` | `4` | same, for multi-turn agents (generation uses this) | raise when structured output arrives after several corrections |
| `compile.llm.output_retries_enabled` | `true` | `false` collapses the output budget to `0` | `false` only for models derailed by correction messages |
| `compile.llm.delta_retry_enabled` | `true` | salvage hook for partially valid structured output | disable after a log full of salvage failures from a very small model |
| `compile.llm.batch_retry_attempts` | `3` | extraction batch retries before a unit is recorded failed | leave |
| `compile.llm.batch_failure_threshold_ratio` | `0.5` | declare a batch failed when more than this share of units failed | leave; lowering it fails runs earlier and louder |
| `compile.llm.batch_failure_threshold_min` | `5` | minimum units before the ratio applies | leave |

A spent request budget, a size refusal and a dead model are three different
failures with three different remedies (halve the batch, halve the payload,
fail over). Only the third trips the circuit breaker; the first two never do.

## Decision model

`[decision]` enables a typed yes/no sidecar (TypeSafe SystemOne, e.g.
`typesafe/jev-latest`). **Enabled alone does nothing** — a model must be
named, or `resolved_model()` returns `None` and every consumer keeps its
deterministic path:

```toml
[decision]
enabled = true
model = "typesafe/jev-latest"   # without this line the tier is off
timeout = 10.0
```

With a model named, it decides: error triage (`RETRY` / `SKIP` / `ABORT`)
after a failed pass, whether a declined unit earns one more split, reference
navigation, the source-search judge tier, and the VLM relevance gate.

It deliberately does **not** decide arithmetic: halving a batch or a payload
after a spent budget or an overflow is deterministic and never consults the
tier. Only the floor case — a batch that cannot halve further — is judged.
`kompend doctor` runs both decision checks (offline schema, one live
request); run it before a long compile.

| Parameter | Default | Effect |
|---|---|---|
| `decision.enabled` | `false` | master switch; meaningless without `model` |
| `decision.model` | unset | the sidecar model string; also the default compaction judge |
| `decision.timeout` | `10.0` | per-request timeout; a slow sidecar degrades to the deterministic path, never blocks the caller |

## Warning thresholds (they never exclude)

Lowering the threshold does not remove content, and raising it does not
create any.

| Parameter | Default | Behaviour |
|---|---|---|
| `compile.budget.min_content_length` | `50` | pages shorter than this are kept and named in a warning |

## Refinement and vision

| Parameter | Default | Effect | Recommendation |
|---|---|---|---|
| `compile.budget.refine_max_iterations` | `1` | `kompend refine` rounds — each round is one gated candidate | raise only when an accepted candidate should seed another round |
| `compile.budget.refine_max_seconds` | `1800` | `kompend refine` wall-clock budget (`0` unbounded); the baseline load and caches are not charged to it | raise for slow local models |
| `compile.llm.vlm_model` | unset | image captioning model; unset disables captioning | set only with a capable VLM — a weak one captions worse than none |
| `compile.vlm_context_chars` | `1200` | surrounding text per image caption request | leave |
| `compile.vlm_min_image_bytes` / `_min_image_dimension` | `2048` / `64` | smallest images worth a VLM call | raise to cut captioning cost on icon-heavy corpora |
| `compile.vlm_heuristic_*` | various | cheap pre-filters (aspect ratio, confidence, blankness) before the VLM gate | leave; they are calibrated against decorative images |

## Cache and resume

| Parameter | Default | Effect | Recommendation |
|---|---|---|---|
| `compile.no_cache` | `false` | ignores step-store transcripts and the wiki cache | use for a genuinely fresh start; it discards resumable work |
| `compile.cache_ignore_model` | `false` | drops the model from extraction/generation cache keys | only when finishing a run on a second model on purpose — the per-page `model` tag keeps it attributable |
| `compile.reparse` | `false` | re-parse sources instead of reusing parsed state | leave |
| `compile.force` | `false` | force the chosen tiers | leave |
| `compile.start_at_tier` / `stop_at_tier` | `index` / `output` | tier range for this run | `compile` to skip a finished parse; see the tier list in the [Compilation guide](compilation.md#tier-listing) |

Generation transcripts live in the step store and are keyed per unit by the
material the unit works on — its source segment text plus the concepts
assigned to it. A killed run resumes every untouched unit even when the
corpus grew elsewhere in between; a unit whose segment or concepts changed
gets a new key and runs fresh, and a changed **model** still starts a new
conversation (the scope carries the model, the chunk sizes and the pinned
facts). Adding a document therefore costs the new document's units, not the
whole wiki — earlier versions hashed the extraction set and discarded
everything.

## Recipes

### Small local model (8K–32K window)

```toml
[compile.llm]
context_window = 32768          # what the server actually serves
request_utilization = 0.8

[compile.budget]
concepts_per_segment = 6        # passes must finish inside ~30 requests
generation_research_share = 0.6
chunk_size_max = 32768
```

Expect lower page quality and more recorded holes; the machinery keeps the
run alive instead of failing it.

### Large local model, long specifications (64K window)

```toml
[compile.budget]
generation_research_share = 0.7   # default; productive passes stay under it
concepts_per_segment = 12         # default
concept_merge_threshold = 0.82    # default; raise only after reading merged groups

[decision]
enabled = true
model = "typesafe/jev-latest"     # reference navigation + judge tiers
```

The binding constraint is model tool discipline, not the window: budget for
roughly half the units to need a halving, and watch the research-spent line.

### Hosted model, large window (128K+)

Defaults. Raise `compile.budget.chunk_size_max` only if extraction batches
feel fragmented; the planner already sizes to the window. Consider
`compile.llm.reasoning_effort = "low"` for extraction-heavy corpora — it is
the stage where speed buys the most and reasoning the least.

### Many small documents

Lower `compile.budget.entity_min_sources` to `1` if entity pages never
appear, and prefer `compile.budget.concept_merge_max_sources` small: with
many sources, one over-merged concept can span the whole corpus.

### Long repetitive specifications

This is the merge case above. Keep the default local caps and the
collapse/stability guards, raise the threshold in steps of `0.03`, and
inspect the merged groups each time.
Expect page counts to fall by roughly a quarter per `0.05` of threshold —
with neighbouring topics merging alongside the duplicates.

## Symptom → knob

| Symptom in the log | Look at | Not at |
|---|---|---|
| passes die on `request_limit` with no page | `generation_research_share`, model tool discipline | the concept-merge guards |
| `0 of N candidates relevant` on most searches | decision-model endpoint health (`kompend doctor`) | the merge threshold |
| history keeps escalating | discovered window vs served window | `compaction.keep_tokens` |
| `output_limit` on large passes | `concepts_per_segment` | `max_tokens` (kompend sends none) |
| pool collapses to a handful of concepts | `concept_merge_threshold`, `concept_merge_collapse_share` / `concept_merge_stability_delta` fallback | extraction |
| extraction times out at legal sizes | model speed vs batch size; `chunk_size_max` | `request_ceiling_s` first |
| pages are short or empty-prose | model, `delta_retry_enabled` | `min_content_length` (it only warns) |
| a restart regenerates everything | extraction settings moved between runs | `no_cache` |

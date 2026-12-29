# DOX — kompend.compilation

<!-- on entry: loaded when agent enters src/kompend/compilation -->
<!-- parent: ../../../AGENTS.md | .agents/POLICIES.md, .agents/CODE.md, .agents/FILES.md, .agents/CHECKS.md -->

## Purpose

Tier 4 compilation — build an interlinked knowledge graph (`CompiledWiki`)
from resolved chunks. Two-phase extraction-then-generation with cross-source
merging and targeted refinement behind an improvement gate (`kompend refine`).

## Ownership

- `src/kompend/compilation/` - compilers, graph construction, schema, transcript recovery

## Architecture

| Module                  | Contents                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| ----------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `base.py`               | `BaseCompiler` ABC — compiler interface with progress hook                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `two_phase/`            | `TwoPhaseCompiler` package — `compiler.py` extract-first then generate with cross-source merge; `state.py` extraction data, failure policy, runtime protocol; `core.py` planning/measurement helpers + budget re-exports, and `segment_sources` (a segment ends at a line break; only a line longer than a whole segment is cut); `writer.py` page upsert/merge                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `refinement_probe.py`   | `RefinementProbeLoop` - the shared probe/evaluate/diagnose service (batching, `probe`/`wicer-eval` cache layers, judge calls) used by targeted refinement; the whole-corpus WiCER compiler is gone |
| `refinement.py`         | `TargetedRefiner` — selective refinement (`kompend refine`): target scope, narrowed regeneration of the affected units, page-level merge, improvement gate + decision-model adjudication (`decide_refinement_gate`), verdict/metrics in wiki metadata |
| `schema.py`             | Wiki graph schema: predicates, entity types, relation types                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `step_recovery.py`      | Transcript-key derivation + scan/extract for step-store resume                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `flows/`                | Flow-based compilation building blocks                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `flows/assembly.py`     | Cross-source assembly flow                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `flows/extraction/`     | Extraction flow package. `flow.py` — source grouping, strategy dispatch, progress and stats (`run_extraction`, `_extract_batches`, `_source_progress`, `extraction_detail`); `units.py` — batching and per-unit calls (`batch_texts`, `_text_groups`, `_fit_texts`, `_extract_payload_budget`, `_extract_char_budget`, `_digest_thread_tokens`, `_replan_after_overflow`, `_extract_cache_deps`, `extract_one`, `extract_incremental`, `combine_extractions`, `reduce_extractions`); `prompt.py` — history budgeting (`_compact_history_inplace`, `_synthetic_history_response`) over the shared estimator. Batch packing is stable across runs for cache-key reuse: `_extract_payload_budget` is the window/time cap, never the live digest thread; the digest lives in planner slack (`_digest_thread_tokens`) so thread growth cannot repack batches. A per-text coverage ledger (`_EXTRACT_TEXT_LAYER`) maps each extracted text to its `extract` row, so texts already extracted by an earlier run are reused even when batch boundaries move. A failed unit is recorded through `UnitFailureLog` and skipped, never silently dropped; a `BreakerOpenError` refusal is re-raised so the remaining batches are not asked. |
| `flows/agentic.py`      | AGENTIC extraction flow — per-section `ExtractionMemory` digest sized by the shared planner (`_digest_budget_tokens`: window − answer reserve − safety − system − section); over budget the digest is model-consolidated (`MemoryConsolidationAgent`, rolling delta, never cropped); provider context-overflow 400s lower the window to the provider's limit and split the section into windows that fit (`_replan_section`), and the section/consolidation agents are rebuilt against the clamped window (`_section_agents` — they turn it into compaction thresholds and the output ceiling at construction); only an overflow that cannot be split skips the section — a rejected payload is never resent unchanged                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `flows/generation/`     | Generation flow package. `flow.py` — orchestration and the agentic pass loop (`run_generation`, `generate_all_pages_agentic`, `generation_detail`, `gen_cache_deps`, `_research_budget`); `budget.py` — request accounting (`_agentic_budget`, `_known_titles_windows`, `_MAX_CONTEXT_CLAMPS`); `context.py` — generation context adapter (`generation_context_contract`, `plan_generation_request`, `adapt_generation_context`: pre-pass fit through `ContextGovernor.plan`, measured `ContextSizes` and cause through `ContextGovernor.plan_from_sizes`/`adapt`); `segments.py` — source sizing and failure adaptation (`prepare_source_segments`, `_CoverageCredit`, `_shrink_and_requeue`, `_consult_loop2`, `_failure_action`); `prompt.py` — prompt assembly (`build_known_titles`, `_categories_block`); `writer.py` — page writing and assembly (`assemble_wiki`, `learn_wikilink_aliases`, `_allowed_kind`, `_resolve_page_kind`, placeholder gate `drop_placeholder_pages`, `drop_unnameable_concepts`); `snapshots.py` - periodic partial `progress` wiki snapshots (`ProgressSnapshotter`; inspection-only, never a resume source). `build_known_titles` (canonical titles for wikilinks) is the only reserved payload that grows with the corpus, so `_known_titles_windows` splits its `_KNOWN_TITLES_MAX_FRACTION` window share into an inline prompt head and a `list_known_titles()` page — windowed, never truncated; `prepare_source_segments` raises when even the minimum segment does not fit the plan (planning-time failure, before any LLM call); the pre-pass fit gate plans payload + resumed thread through `ContextGovernor.plan` (`plan_generation_request`) so the refusal carries its cause — a segment that only fits without its thread splits before the first pass; `learn_wikilink_aliases` builds the post-generation alias map persisted as `MetadataField.WIKILINK_ALIASES`; cause-aware overflow adaptation goes through `ContextGovernor.adapt` (`context.py`) while broker requeue/adopt stays in `segments.py`: a `history`/`tool_round` cause resets the conversation, a `pinned`/`fixed_overhead` cause is declined, and a `payload` cause splits; Loop-1 deterministic shrink (`adaptation.py`): a unit that overflows the window, or whose answer a provider output cap cut short (an `output_limit` verdict), or that fails ambiguously at the pipeline's own measured pressure (`plan_adaptation`'s `pressure_ratio` = `compile.llm.request_utilization`, plus the output-side evidence that the answer did not fit its reserve) — is halved and its halves re-queued (`_shrink_and_requeue`), bounded by `budget.segment_shrink_attempts`; `split_sources` halves the text — at a pair boundary when that leaves at least a quarter of the text on each side, otherwise through the pair that straddles the midpoint — so both halves carry source text; fetched-but-unpaged concepts move with the split, never stranded; Loop-2 decision model (`agents/decision.py::decide_unit_adaptation`, `decision/adaptation_triage.md.j2`): an ambiguous failure Loop 1 declines is asked once — the verdict (`ErrorDecision.shrink`) routes through the same `_shrink_and_requeue` and budget, `SKIP` spends the pass and the segment asks again, `ABORT` fails loudly; placeholder ingestion gate: `drop_placeholder_pages` drops the offending page — empty provenance, filler body text (`PlaceholderMarker` StrEnum), or a degenerate title — on the live pass result and on a transcript replayed from the step store, names it in a warning, and refuses the whole submission with `PlaceholderPageError` (an `EmptyAnswerError` subclass) only when every page is a placeholder, so a placeholder fails the unit on the existing empty-answer path and never reaches the wiki; one junk page never sinks the honest pages beside it; `drop_unnameable_concepts` keeps a concept whose name cannot carry a page title (a bare `x`) out of the concept pool — such a name is extraction noise and would chase the pass loop until the segment failed; the pass loop emits one INFO line per pass - usage deltas under the segment-scoped ``agenticgeneration:<seg>`` stage key, pages added, pages per call, turns, research turns spent/limit, wall seconds |
| `flows/references.py`   | Reference-extraction flow (pre-extraction pass; retries = `llm.output_retries`; splits oversized sections into windows bounded by the planner's input room and the window's answer reserve (`ContextWindow.answer_reserve`); every window is processed)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                A window whose answer cannot be produced is retried as two smaller windows before it is recorded as failed. A refusal from the run's model breaker is re-raised, not halved: the model is tripped for the run, so the stage stops instead of re-asking every remaining window. The whole reference section is the cache unit: a section with every window answered is stored under `(source, section hash, prompt, model)`, so a window re-split (a model or budget change) reuses the merged result instead of re-reading every new window; a section with a failed window is never stored. |
| `reference_navigation.py` | Decision-model navigation over a source (`locate_regions`, `NavigationQuestion`, `NavigationUnit`, `ReferenceJudge`, `DecisionModelJudge`, `cache_identity`): the judge answers one typed yes/no per piece with its heading path, an oversized piece is split (never truncated), verdicts cache under `(question, material, heading, prompt, model)`, and an unjudged piece yields no region instead of a silent negative. No regex: citation styles and section positions share no spelling                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `write_tools.py`        | Tools of the agentic write agent — `read_source(stem, offset)` serves a source in windows of `budget.capture_source_char_max` characters and names the next offset, so a long source is paged through, never shortened                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `source_search.py` | `SourceIndex` — search over the run's sources for the generation tools: BM25 over each source's tokens, then a **judge** tier when `[decision]` is configured (a TypeSafe decision model answers one typed yes/no per top `JUDGE_CANDIDATES` candidate, one candidate per request with `JUDGE_CONCURRENCY` in flight — the decision grammar refuses a list of verdicts; verdicts fuse by rank — judge-relevant first, BM25 order inside each group — never by thresholding a probability, and are cached per `(query, snippet)`), otherwise **cosine** over the matched snippet when `[embedding] model` is set (cached per string, like `_CoverageCredit`). A hit is `(stem, offset, total_chars, score, snippet)` whose preview opens on the window where the query terms cluster (rarity-weighted, repetitions discounted), never on the first mention — in a converted document that is the table of contents, and a contents preview is what the judge rejects and what sends the reader paging from the contents page (run ca5ed259); `read_window()` pages a source in windows that name the next offset — the generation tool passes the pass's segment window, which the flow derives from the request budget; `SOURCE_WINDOW_CHARS` is only the default for a caller without a budget (a fixed 6,000 made a 2.8M-character source take ~470 reads). A candidate whose judge request fails is unjudged and keeps its BM25 rank; when every request fails — or every preview is judged irrelevant, because BM25 matched the source as a whole and the judge read only its preview — the tier falls through to cosine, and a dead embedding provider keeps the lexical ranking. The judge is built lazily, one agent per worker thread (never shared), and refuses to block a running event loop. The index is per run and owns that pool, so `close()` releases the threads (in-flight verdicts awaited, queued cancelled) and the generation flow calls it on every exit — a closed index stays searchable and rebuilds the pool if a later search needs the judge. `gen_tools.py` exposes it as `search_sources(query, k)` + `read_source_window(stem, offset)`, calling `search()` through `asyncio.to_thread` so no endpoint call blocks the generation loop; both charge the pass's `ResearchBudget` and answer with a redirect once it is spent; judge calls record under the run's usage account (stage `source_search_judge`), and the judge INFO line names the relevant candidates' BM25 positions and the fresh/cached verdict counts |
| `query_tools.py`        | Tools of the agentic query agent — `search_wiki`, `read_page`, `get_figures`, `get_tables`, `add_finding`. The media tools read the page body (`core.text.page_media`): a figure is a caption and a path, a table is its whole markdown block                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |

## Rules

- **Concept merge guard limits are one summary per pass** (`flows/assembly.py`):
  when any cluster is partial or refused the WARNING states the counts and the
  cluster shape once; per-cluster detail, including fully merged pairwise
  clusters, goes to DEBUG, and threshold sweeps (`log=False`) stay silent.
- Import from the package root: `from kompend.compilation import TargetedRefiner`,
  `from kompend.compilation.refinement_probe import RefinementProbeLoop`.
- `two_phase/` is the package; `TwoPhaseCompiler` is the entry point. Import
  from its root, never from a submodule.
- **An extraction with no concepts fails the run.** `TwoPhaseCompiler.compile`
  raises `LLMOutputError` when extraction returned nothing, naming the failed
  batch count; it never generates, writes, or caches an empty wiki. Generation
  is concept-driven, so an empty concept pool is a model-stage failure, not a
  valid result. `run_generation` keeps its own empty return for direct callers.
- **Reference location is a decision, not a pattern** (`reference_navigation.py`):
  the decision model answers a typed yes/no per piece of the document, with
  the piece's heading path, and only yes-pieces reach the extraction agent.
  A piece larger than the judge budget is split and both halves judged -
  never truncated. Verdicts are cached as data (`decision` layer, keyed by the
  question, the material, the heading path and the prompt/model identity), so
  a re-run pays nothing and an edited prompt misses. No decision model means
  no references extracted, a WARNING, and no regex fallback; an unjudged piece
  (no verdict at all) extracts nothing from that source - unjudged and negative
  are different answers. Pieces are independent, so `locate_regions` judges
  them with a bounded pool (8 workers, mirroring `source_search`) and
  reassembles verdicts in document order, never completion order;
  `DecisionModelJudge` keeps one agent per worker thread because an agent
  carries per-run state. The first unjudged piece stops new submissions, lets
  the in-flight calls finish, and discards the source's regions. The whole
  pre-pass is opt-in: `compile.reference_extraction` (default off;
  `--references` / `KOMP_COMPILE_REFERENCE_EXTRACTION`). When off,
  `TwoPhaseCompiler.compile` skips `run_reference_extraction` entirely -
  bibliography sections stay in source chunks, `references.md` keeps its last
  parsed state, and enabling it later extracts as usual (per-section cache and
  failure handling unchanged).
- **A breaker refusal stops the stage.** `flows/references.py`,
  `flows/extraction/units.py`, `flows/generation/flow.py` and `refinement_probe.py`
  re-raise `BreakerOpenError` instead of recording it as a unit failure: a
  tripped model refuses every remaining unit, and the loop would otherwise report
  "no refusals" from zero probes.
- `RefinementProbeLoop` (`refinement_probe.py`) owns the probe/evaluate/diagnose
  steps and their cache layers for targeted refinement. The whole-corpus WiCER
  compiler and compiler selection are gone: `build_pipeline` always builds
  `build_two_phase_compiler`, and targeted refinement is `kompend refine`.
- **Targeted refinement is selective and gated** (`refinement.py`,
  `kompend refine`): `TargetedRefiner` loads the compiled baseline, probes the
  selected targets' source material only, diagnoses the failures into facts,
  regenerates only the affected units through the two-phase flow with a
  narrowed extraction set (facts pinned to that call alone — `_active_gen_deps`
  is set so the transcripts persist under the refinement's conversation; units
  outside the target scope are not in the call at all), merges candidate pages
  by node id or concept key (the replaced page keeps its id, hierarchy and
  inbound edges), and accepts the candidate only on strict improvement of the
  same fixed cached probe set (probes passed, catastrophic score-1 failures,
  mean score, citation coverage). Equal/regression discards the candidate and
  stops; the mixed band goes to `decide_refinement_gate` when a decision model
  is configured, else fails closed. Verdict and metrics are recorded in the
  wiki metadata (`refine_*`). The probe/evaluate/diagnose steps and their
  cache layers live in `refinement_probe.py`.
- No prompt text belongs here - templates live in `src/kompend/templates/`.
- **LLM-product cache keys carry the model** (extraction deps, generation
  deps, summary deps): a model switch invalidates them by
  design. `compile.cache_ignore_model` (`--ignore-model`) drops the model
  from all three keys so a run can be finished on another model - the
  per-page `MetadataField.MODEL` tag keeps the result attributable.
- **A figure caption is an `image_description`; everything else is an
  `image_caption_status`** (`two_phase.extract_images_from_chunks`):
  only a real caption (the parser's own description or a successful VLM
  caption) may be published as the figure's caption. A skipped, filtered,
  failed or placeholder figure carries a status entity instead. The
  status names are reserved (`_RESERVED_CONCEPT_NAMES` in
  `two_phase/state.py`, `_STATUS_ENTITY_NAMES` in `two_phase/core.py`), so a
  status never becomes a page.
- **Segment transcripts live in the step store, not in a checkpoint file**
  (`step_recovery.py` + `flows/generation/`): the harness
  `StepPersistence` capability persists every run into
  `SqliteStepStore(paths.step_db_file)`. The conversation is scoped to the
  model, chunk sizes and pinned facts — never the extraction set — and each
  unit's run prefix is `unit_run_prefix(conversation, segment, concept
  names)`, a hash of the material it works on, so a re-run that re-extracts
  elsewhere keeps every unchanged unit (`...-u<hash>-aNNpNN`). A unit whose
  segment or concepts changed gets a new key and runs fresh; the old
  positional `...-segNNN` form still scans for transcripts written before
  that scheme. A complete snapshot whose final result
  validates as `GenerationOutput` skips the segment; an interrupted one
  resumes with its history; `compile.no_cache` ignores both. The store is a
  separate SQLite file because `kompend.db` is recreated clean-cut on
  schema bumps.
- **Progress snapshots are observability, not resume authority**
  (`flows/generation/snapshots.py`): `ProgressSnapshotter` writes a partial
  `progress` wiki snapshot synchronously from the generation loop every
  `compile.budget.progress_snapshot_units` completed units or
  `progress_snapshot_minutes` since the last write (checked at unit
  completion; `0` disables a trigger, both `0` disables). Its metadata marks
  the graph partial and records units completed/total, pages done and the
  write time; cadence and O(pages) JSON serialization cost are logged once at
  INFO per run. A write failure (`OSError`/`sqlite3.Error`) warns once and
  disables further progress snapshots for the run without failing generation.
  Resume stays on step-store transcripts; the `compiled` snapshot remains the
  only complete artifact and nothing loads `progress` as generation input.
- **A corrupt wiki cache raises; only a locked one is tolerated.**
  `build_known_titles` (`flows/generation/prompt.py`) reads the previous
  compile's `WIKILINK_ALIASES` for prompt context, and losing it is never a
  reason to fail a compile — but a cache whose payload does not validate is a
  bug, so `sqlite3.OperationalError` is swallowed only for
  `SQLITE_BUSY`/`SQLITE_LOCKED` and `OSError` only as an unreadable file; every
  other error propagates from `load_cached_wiki`, as its docstring promises.
- **No content is excluded by size or by a threshold** (see the budget rule in
  `.agents/CODE.md`). `min_content_length` is a warning threshold: short
  pages are kept. Only content without any body text is dropped. The targeted-refinement budgets are
  `refine_max_iterations` / `refine_max_seconds` (`kompend refine`).
- **One tracker for the refinement probe/eval/diagnose agents** (`refinement_probe.py`): the three agents
  (probe, evaluate, diagnose) record into one shared `UsageTracker`, and the
  done line reads it. A per-agent counter that is never set would report zero
  calls for every run.
- **A probe/eval batch is bounded by its own deadline, not the pass** (`agents/wicer.py`): each probe/evaluate/diagnose batch arms a per-batch session deadline (one unit per batch, segment, or diagnosis) priced from the shared tracker's throughput fit, on top of the agent's fitted per-request timeout — a hung batch stops at its own deadline instead of consuming the whole pass.
- **An unavailable evaluation ends the pass; it is not a failed probe**
  (`refinement_probe.py`): `_evaluate` returns an `EvalOutcome` — the probes a judge
  call actually judged, plus a `WicerEvalStatus` of `EVALUATED` or
  `UNAVAILABLE`. A probe no judge call covered is absent from the result
  set, never marked wrong: "unevaluated" and "wrong" are different values,
  and reading the first as the second recompiled the whole corpus behind no
  evaluation at all (run 594a0c4d). An unavailable evaluation ends the pass
  with no diagnose and no recompile; the summary says `evaluation
  unavailable`, never `N probes failed`. The judge's probes are batched per
  segment from the measured answer throughput, and a failed batch is retried
  once at half its size before it counts as unevaluated.
- **Concept dedup uses a gated name signal, complete linkage and a dominant-cluster fallback**
  (`flows/assembly.py::merge_similar_concepts`). The score is
  `name_weight * name_similarity + (1 - name_weight) * full_similarity`, where
  name similarity is the best of normalized-name string similarity and the
  name-only embedding cosine; a pair below `concept_merge_name_min_similarity`
  or lacking an alias never merges, and distinct acronyms never merge.
  Deterministic aliases (normalized key, reordered tokens, explicit `aliases`,
  parenthetical acronym, acronym/initials expansion) merge before embeddings;
  different types merge only through an explicit alias. Clustering is
  complete-linkage — every pair of members clears the threshold — and
  deterministic in input order. A cluster larger than
  `concept_merge_dominant_share` of a pool of at least 8 concepts is a
  mis-calibrated domain cluster: the embedding merge is skipped and the
  deterministic string/alias merge runs instead, never a partial top-k
  collapse; the warning names the measured share and `concept_merge_threshold`.
  `concept_merge_max_sources` bounds the distinct sources one merged concept
  may hold and `concept_merge_max_cluster_size` bounds its concept count; a
  cluster over either cap merges pairwise (`_top_k_merge`) within
  `concept_merge_similarity_margin` of its own best pair with a cap derived
  only from those two local caps. A clustering whose three largest clusters
  hold more than `concept_merge_collapse_share` of potential reductions, or a
  threshold on a stability cliff under `concept_merge_stability_delta`, skips
  the embedding merge for the deterministic string/alias merge
  (`MergeStrategy.GUARD_FALLBACK`, `fallback_reason`). Guard-limited passes
  log one summary with the cluster-size distribution; fully merged pairwise
  clusters stay at DEBUG; a `vetoed` cluster key stays separate with guard
  `decision_model`. `diagnose_concept_merge` /
  `diagnose_concepts_for_budget` return the dry-run report (nearest-neighbor
  distribution, candidate pairs, guard/top-k outcomes, threshold sweep);
  `concept_merge_profiles` calibrates per embedding model. When
  `[decision]` is configured, pairs in the band
  `[threshold - concept_merge_borderline_band, threshold)` (at most
  `concept_merge_decision_max_pairs`, strongest first) are adjudicated by
  `decide_concept_merge` - one pair per request, bounded concurrency, cached
  in the `decision` layer; accepted merges, rejected or unavailable stays
  separate (fail closed), and pairs outside the band never call the model.
  Clusters of at least `concept_merge_review_min_size` concepts (largest
  first, up to `concept_merge_review_max_clusters`) are reviewed the same way
  by `decide_concept_cluster` - whether their entries, each with name, type
  and FULL definition, belong on one coarse page (topic family / umbrella
  concept; the coarse-category policy, not exact synonyms only); an accepted
  cluster merges under the local caps, a rejected or unavailable one keeps its
  members separate (guard `decision_model`), and
  `concept_merge_review_clusters = false` never judges. The review runs only
  on the embedding path, after the pair adjudication and after the
  collapse/stability checks.
- **Every request is sized by the shared planner**
  (`kompend.llm.request_budget.RequestBudget`, through
  `kompend.agents.context.ContextGovernor` when the stage declares a
  `ContextContract`), never by stage-local arithmetic. A stage declares the window and its named reserved payloads
  (`{"system": …, "known_titles": …}`) and reads the content budget from the
  plan; the answer reserve and the safety margin are paid by default, and
  content is capped at `compile.llm.request_utilization` of usable. Every
  count uses the shared ratio in `kompend.core.text.density`, tightened by
  the run's own measured density wherever samples exist
  (`calibrated_density_for`) — the planner, the compaction stack and the
  request-fit guard must not differ: the stack and the guard price a request
  with the harness estimate (`estimate_context_tokens`), anchored on the
  provider's own input count and priced with the run's calibrated density.
  The guard does not count the serialized messages: that repeated the
  instructions on every turn and counted metadata the provider never sees,
  so it refused a request the compactor had measured as fitting (run
  3c7c9c7a). A threaded conversation travels on every request, so the
  payload budget prices it with the shared history estimator
  (`agents.context.estimate_history_tokens`): incremental batches shrink by the thread
  (`_extract_payload_budget`), the generation guard adds a resumed transcript
  to the content before `require()` (`_priced_request_tokens`). A request
  that cannot fit raises
  `LLMOutputError` naming the components —
  content is never cropped to fit. `two_phase` re-exports
  `context_safety_tokens` / `tokens_to_chars` / `chars_to_tokens` from the
  planner; do not define a second safety margin or conversion here.
- **The generation source is paged, and a history overflow resets — not splits.**
  `read_segment(offset)` serves `source_window_chars` (a third of the
  request's content budget) and names the next offset; the source is never
  pasted whole into the first request. A `history` or `tool_round` overflow
  re-queues the same segment under a fresh transcript prefix and puts its
  fetched-but-unpaged concepts back; only a payload overflow halves the
  segment. The harness adds neither a second compaction stack nor a
  truncating clamp — the configured base capability is the one stack.
  `fetch_concepts` and `read_segment` are that pass's working set: the clear
  tier skips them (`protected_tool_results`). After a fold or a sliding trim
  only the batch comes back — it is served once and advances the broker's
  cursor — while a window stays folded, because `read_segment(offset)` can be
  re-issued for the same text. Restoring the windows too kept the history
  above its trigger and cost the summary (run c34f72d5). A cleared batch sent the model hunting through
  `search_conversation_history` and re-reading the segment until its request
  budget was gone (run f5ac3c38), and a summarized one did the same (run
  ddbe3efc); the search tool therefore returns three hits with one context
  line, since its ten-hit default rendered ~45k chars in one tool pair the
  clamp could not drop.
- **Corpus-wide research is bounded per pass** (`flows/generation/`,
  `gen_tools.py`). `search_sources` and `read_source_window` find material
  outside the segment, and a model that keeps searching spends the whole pass
  on it: in run bc53b419 every pass that researched past three quarters of its
  request budget wrote nothing (15 passes, 61 requests each), and none that
  wrote pages needed more than two thirds. The flow arms each pass with a
  fresh `ResearchBudget` of `compile.budget.generation_research_share` times
  the agent's own request plan (`request_budget_for`). A turn is charged once
  however many research calls it makes, and once the share is spent both
  tools answer from `generation_research_spent.md.j2` instead of searching,
  so the requests that remain go into the pages. `read_segment` is not
  research; `0` leaves research unbounded.
- **One account for the compile's LLM spend** (`two_phase/compiler.py`): the
  phase lines and the compile summary read the shared `UsageTracker`
  (`kompend.llm.usage`) that every agent of the run records into, and the
  compiler keeps no counter of its own. A phase line reports the calls that
  phase made (the tracker's delta over the phase); the summary reports the
  run's totals. A second counter would drift from the provider's numbers.
- **A provider that rejects an oversized request lowers the window**
  (`TwoPhaseCompiler._clamp_window` → `EffectiveWindow.clamp`), and the stage
  re-plans against it - the source is re-batched, the segments are re-computed,
  an agentic section is split into windows, and the content is never cropped.
  The provider's own number (`kompend.llm.errors.stated_context_size`) is
  the only thing that may lower the window; a limit kompend cannot read leaves
  the failure loud. Lowering is one-way for the run, so generation re-plans
  against every rejection that names a _lower_ limit (`_MAX_CONTEXT_CLAMPS`
  bounds how many) and a repeated limit raises: nothing is left to re-plan.
  The extraction re-plan keeps the batches already extracted and works on the
  source's _texts_ for the rest, windowing every pending text against the
  payload budget before it packs (`_fit_texts`) so a joined batch never has to
  be re-sent whole and no text is extracted twice. A limit the window cannot
  move to halves the payload (`_shrink_extract_budget`), failing text included;
  only the chunk floor ends the run.
- **A request the model cannot answer inside its timeout lowers the batch.**
  A `TRANSIENT` (timeout) or `EMPTY_ANSWER` failure at a size the window
  allows is a size signal, not a broken batch: `_shrink_extract_budget` halves
  `_extract_char_cap`, and the remaining texts are re-split and retried - no
  text is dropped and nothing is counted as failed until the cap reaches
  `chunk_size_min`. The cap is relearned per source, so one transient timeout
  cannot halve every later request in the run. Without this, a 3.7B model at
  ~1.4 tokens/s was sent 49k-token batches against a 120 s timeout and failed
  18 of 35 batches at the same size (run 04cf73fc, 2026-11-18).
- **The incremental extraction thread carries a digest, never the previous
  batch's prompt** (`flows/extraction/units.py`): a cache hit and a cache
  miss append the same `_synthetic_history_response` digest, so the thread
  shape does not depend on which batches were cached, and the raw
  `(request, response)` pair is never reused. The digest's bound comes from
  `_digest_thread_tokens` (the smaller of `RequestBudget.history_target` and
  the planner's slack `available_tokens - content_tokens`), one oversized digest is
  dropped whole — never cropped — and `_extract_payload_budget` prices the
  thread that will actually ride along before packing the next batch. Without
  it the planner sized a batch for an empty thread, the compaction trigger
  fired on every following batch, and the clamp removed the request being
  answered (run 594a0c4d).
- **Generation is page-level and evidence-first** (`flows/generation/`):
  `save_page()` validates and stores one page per call (rejected placeholders
  raise `ModelRetry` without losing sibling pages; saved pages replay from the
  step-store transcript via `extract_saved_pages`), while `fetch_concepts()`
  carries a deterministic compact evidence pack (`evidence.py`: definition,
  related briefs, source-attributed passages) instead of reading whole segments.
  `read_segment` remains a bounded fallback. A per-page cache (`generate_page`
  layer, keyed by the concept's own source-text hash + concept payload + pinned
  facts + model + prompt/template identity, with an order-independent concept
  identity) is resolved before unit planning:
  cached concepts are absorbed first and never open a session, and the remaining
  concepts are packed across source segments by `_coalesce_units` (concept cap
  `concepts_per_segment`; whole material when it fits, otherwise per-concept
  evidence windows, with SourceIndex tools still reaching every full source).
  Units with an existing step-store transcript stay separate so recovery
  replays; unit transcripts remain the within-unit resume record. Independent extraction sources run
  through a shared thread-safe concurrency limiter (`ThreadSafeConcurrencyLimiter`
  implements pydantic-ai's `AbstractConcurrencyLimiter`; pydantic-ai's own
  anyio-based limiter is loop-bound and cannot be shared across per-thread event
  loops). Scheduling is bounded and stop-aware: a tripped batch-failure tracker
  prevents queued sources from starting. The limit is `compile.llm.max_concurrency`
  clipped by provider `max_connections`; per-stage usage (incl. cache/reasoning
  tokens) is recorded in `UsageTracker.per_stage`, and `reasoning_by_stage`
  resolves through the agent base when call sites pass the `llm` config group
  instead of an explicit effort.
- **The progress bar reports the units the flow works in** — the sections of
  a document (agentic extraction), its batches (the other strategies), the
  concepts of a generation segment. `ProgressFn` (`two_phase/state.py`) is
  `(units done, units total, activity)`; the flows pass it down so a long
  document moves the bar instead of freezing it. The bar counts characters,
  so a document's share is paid out as its units complete
  (`_source_progress` in `flows/extraction/flow.py`). Extraction also counts the
  units of every source up front — the chunk tier built every tree before the
  loop — so the line carries the run-wide counter next to the document's
  (`(12/234 · 2450/9800 sections)`); the position in the whole run stays
  readable in the unit the flow works in. The _activity_ names the running
  call (e.g. `consolidating context`). `rate_suffix` is the single source of
  truth for the throughput suffix. A re-plan changes the unit count a source
  works in: the bar's weights and the corpus-wide counter follow the new
  count (`_source_progress`) instead of reporting a total the bar cannot
  reach.
- **The loop caches what it paid for** (`probe`, `wicer-eval`, `reference`):
  a probe keys on its text + prompt + model; a judgement also on the wiki
  segment, so a changed wiki re-judges but never re-probes. Read before the
  call, write after; the model drops from the key with `cache_ignore_model`.
  A reference **section** is cached as one unit next to its windows: the
  window is derived from the model's budget, so a re-split would miss every
  window hash even though the reference text is unchanged (run 5e1af15a
  re-read 426 windows an earlier 538-window run had parsed).
- **A skip verdict ends the attempt, not the segment** (`flows/generation/`).
  `_failure_action` returns a `FailureVerdict` — the action and who decided
  it — because the two skips mean different things: the decision model's
  skip says "do not spend more passes here", the deterministic fallback's
  only says "repeating this identical request cannot help". A model skip
  spends one pass and the segment asks again (the next pass carries the
  concepts the broker still holds); a fallback skip keeps the old
  behaviour. The tail alone decides the run outcome: a segment that stays
  empty because the model skipped it is a recorded hole — the warning
  names the verdict, the pass count and the cap, and the run continues —
  while a segment whose request died still fails the compile. A run that
  produced no page at all still fails (`Generation failed: 0 of …`). A model
  `RETRY` is honoured for every kind (`_retry_advised`), not only for a
  transport failure — a wasted session is not a dead request (run ca5ed259
  answered "try again" and the flow ended the compile anyway). A model `SKIP`
  is a hole unless the request itself died (`_DEAD_REQUEST_KINDS`: transport,
  provider refusal), because a segment the provider never answered is not a
  deliberate stop.
- **A concept is a topic; its aspects are sections** (`compile.llm.extraction_granularity`).
  At `aspect` (default) extraction emits one concept per aspect of a mechanism,
  so every aspect gets a page. At `topic` it emits the subject once with its
  aspects in `Concept.aspects`, `ExtractionSet.concept_pages()` unions those
  across mentions, and the generation prompt covers each as its own `##`
  section — the wiki reads per topic while no aspect is lost. The granularity
  is part of the extraction cache key (`CacheDeps.CONCEPT_GRANULARITY`), so a
  switch re-extracts on purpose: an aspect-era entry has no aspects and must
  never replay into a topic run. Measured on one 130 KB specification
  (`tools/spike_granularity_batch`): 75–80 % of topic concepts carried aspects
  and every aspect became a section. The page budget scales with the aspect
  count (an overview plus one 150–400-word section per aspect), so a seven-aspect
  topic measured 8,016 characters at ~190 words per section — depth is kept at
  ~1.5 requests and ~2.6× the wall time of the compressed version. One run still
  produced a catch-all topic whose aspects spanned unrelated subjects: the shape
  is a breadth/depth trade, and a page whose aspects do not belong together is a
  wrong page, not a broad one. The extraction system template declares
  `concept_granularity` and carries both branches; the agent supplies the
  configured value through `_prompt_vars` (no prompt text in code). Do not
  emulate topic pages with `concept_merge_threshold`: that merges neighbouring
  tools into one wrong page (measured at 0.90).
- **Concepts are owned by the segment that contains them**
  (`flows/generation/flow.py::_plan_units`). A round-robin slice handed a
  concept to whichever unit owned its index, so ~40 % of concepts sat in a
  segment that never mentions them and were paged from definitions alone
  (measured: 62 % present for successful units, 59 % for burned ones). The
  planner now scores each concept's distinctive name tokens against every
  source segment's vocabulary, breaks ties toward the segment of the
  concept's own source and then toward the least-loaded segment, and caps
  each unit at `budget.concepts_per_segment` (a source segment holding more
  is served by several units over the same text). Every concept is assigned
  exactly once; nothing is excluded.
- **A spent session request budget halves the batch, not the source**
  (`flows/generation/`). Pydantic-ai's per-run request budget is arithmetic,
  not a model judgment, so `_failure_action` retries without consulting the
  decision tier and `_shrink_and_requeue` re-queues the unit as two `.../ca`,
  `.../cb` sub-units that share its source text and split its concepts in
  half — the batch, not the material, was too large for one session (run
  ddbe3efc: a 12-concept unit spent 63 requests on research and wrote no
  page). A batch at `_MIN_CONCEPT_BATCH` or a unit at the split budget cannot
  halve: it asks the decision model once (`_judge_budget_floor`) whether the
  loop is worth one more pass — `SKIP` records the hole immediately and saves
  the pass, `ABORT` fails the run, and `RETRY`/`NOT_CONFIGURED`/`UNAVAILABLE`
  keep the deterministic policy, one pass with a fresh budget
  (`_MAX_SPENT_BUDGET_PASSES`) and then a hole. A spent budget is never sent
  to the tier at full batch size — halving is arithmetic; only the floor is a
  judgment. The hole is `budget_exhausted_segments` in the wiki metadata plus a
  WARNING naming the unit and its uncovered concepts, and the run continues.
  The concepts stay named, so lint reports the gap and a re-run resumes just
  this unit; a run that produced no page at all still fails.
  `requests_per_concept` counts the fetch/read/title/write rounds so a
  12-concept segment does not start at the implicit 50-request cap.
- **A decision model that never answered is a hole, not a run-ending error**
  (`flows/generation/`, `llm/decision.py`): the sidecar has three states —
  `answered`, `not_configured`, `unavailable` — and a caller that cannot
  tell the last two apart cannot tell a clean deterministic run from an
  outage. An unjudged segment spends its remaining passes on the
  deterministic path; when the budget is spent the segment is a recorded
  hole and the run continues degraded — the summary names the state and the
  hole count, and the lint gap analysis names the holes
  (`decision_unjudged_segments`). Only a segment whose _request died_ still
  fails the compile. A quota-dead sidecar fails over to
  `compile.llm.fallback_chain` first; a config error does not.
- **A bar line carries counters, not labels** — `extraction_detail`
  (`flows/extraction/`) and `generation_detail` (`flows/generation/flow.py`)
  build them. A counter without its denominator ("segment 2" — out of how
  many?) is noise, and so is a second unit beside the main one ("4/12
  concepts covered" next to a page counter). A sub-counter in another unit
  names that unit ("12/234 sections"); a sub-counter in the main counter's
  own unit needs no word ("(4/12)"). A note ("recovered") names a state
  and stands on its own.

### Page kinds (category taxonomy)

Every generated page carries a `kind` (OKF `type`): the **mandatory taxonomy**
(`concept`, `entity`, `summary`, `comparison` - `MANDATORY_KINDS` in
`core/keys.py`) is always allowed and cannot be deactivated; extra
kinds come from `compile.extraction.categories`. The LLM assigns `kind` per
page in `generation_agentic_prompt.md.j2`; `_allowed_kind` in `flows/generation/writer.py`
validates it at node creation — anything outside the allowed set falls back
to `concept` (permissive-consumption model, never a hard failure).
Exception: extracted entities become pages — `ExtractionSet.entity_pages()`
merges them with a pre-assigned `kind: entity`, and `_resolve_page_kind` in `flows/generation/writer.py`
overrides the LLM's label for those entries. Only entities spanning at least
`compile.budget.entity_min_sources` distinct sources (or the
`entity_min_sources_by_type` override for their type) get a standalone page;
the rest stay folded into their source summary pages, so no mention is lost.
Entity specs colliding with an existing concept key are dropped to avoid duplicate pages.

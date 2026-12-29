# Decision Log

All architectural, tooling, and design decisions for kompend. Each entry includes the decision, the context, and the rationale.

## Naming

### Decision: Project name is "kompend"

**Date:** Jun 5, 2026  
**Context:** Need a pronounceable, memorable name for the compiled LLM-wiki system. Must avoid collision with existing tools ("llm-wiki", "sage-wiki", "llmwiki" all taken).  
**Options considered:**

- KOMPEND (Knowledge-Oriented Markdown Processing and ENtity Distillation) — concise, mnemonic
- KITE (Knowledge Ingestion & Transformation Engine) — light, fast
- WIKEN (Wiki Knowledge ENgine) — clear intent
- KARBY (KARpathy Better knowledge sYstem) — playful nod
- WISE (Wiki-Ingestion System for Enhanced documents) — professional

**Decision:** kompend. Short, pronounceable, implies a secure/organized knowledge vault.
**Consequences:** Slug is `kompend`, repo at `github.com/jr2804/kompend`.

## Stack

### Decision: Python backend with uv

**Date:** Jun 5, 2026  
**Context:** Need fast iteration, rich ML/NLP ecosystem, easy agent integration. Go (sage-wiki) is fast but lacks the Python ML/NLP ecosystem (docling, pydantic-ai). Rust is too slow for prototyping.  
**Decision:** Python 3.12+, uv for packaging, mise for task running.
**Consequences:** Cannot produce a single static binary. Distribution via PyPI, installed with `uv tool install` or `uv add`.

### Decision: Use copier-uv-plus template

**Date:** Jun 6, 2026  
**Context:** Need project scaffolding with modern Python tooling (ruff, ty, mise tasks, AGENTS.md, skills).  
**Decision:** `codeberg.org/jr2804/copier-uv-plus` v1.3.0.
**Consequences:** Template provides `.config/mise/`, `ruff.toml`, `ty.toml`, `.pre-commit-config.yaml`. Must be properly instantiated via copier (not manual). Initially botched — template had Jinja ext dependencies; fixed by installing `copier-template-extensions`.

### Decision: AGPL-3.0 license

**Date:** Jun 5, 2026  
**Context:** Open-source from day 1, but private until first release. Want copyleft to protect the commons.  
**Decision:** AGPL-3.0. Strong copyleft, viral, protects against proprietary forks.
**Consequences:** Some enterprises may avoid. Acceptable for research/academic tool.

## Architecture

### Decision: 5-tier pipeline with decoupled parsing

**Date:** Jun 5, 2026  
**Context:** Existing tools (sage-wiki, llmwiki) bake weak parsers into the compiler. This causes the "flattening problem".  
**Decision:** Decouple parsing (Tier 1) from compilation (Tier 4). Parsers produce `ParsedDocument` with structured JSON sidecar. Compilers consume structured data, not flat markdown.
**Consequences:** More code, more interfaces. But each tier independently replaceable and testable.

### Decision: Hybrid chunking (custom + Chonkie)

**Date:** Jun 6, 2026  
**Context:** Chonkie operates on text/markdown strings. kompend's parser produces typed `DocumentElement` objects. Feeding typed objects into Chonkie means serialization → lossy.  
**Decision:** Custom structure-aware chunker for atomic elements (tables, figures, display equations and code never split) + Chonkie for text-heavy sections.
**Consequences:** Two code paths. Must maintain consistency between custom chunker and Chonkie token counting.

### Decision: WiCER iterative compilation loop

**Date:** Jun 6, 2026  
**Context:** WiCER paper (arXiv:2605.07068v1) shows blind compilation over-compresses 2–3× beyond targets. Quality loss is catastrophic, not gradual.  
**Decision:** Implement CEGAR-style loop: compile → evaluate probe Q&A → diagnose failures → refine with pinned facts → repeat.
**Consequences:** Compilation is 2–3× slower than one-shot. But quality recovered to ~80% of full-context baseline. Acceptable tradeoff.

## Parsing

### Decision: parsecraft as the ingestion backend

**Date:** Oct 9, 2026  
**Context:** Benchmark winner is opendataloader-pdf (0.907), but a single engine per corpus cannot serve a born-digital page and a scanned, table-heavy page in the same document — and kompend-side adapters for docling, liteparse and pandoc duplicated what parsecraft already does.  
**Decision:** parsecraft is the only parser path — the `[ingest] parser` selector was retired. `[ingest]` keeps only what is kompend's own: how much of the host a heavy parse may use (`parsecraft_docling_threads`, `parse_min_free_commit_mb`, `max_concurrent_heavy_parses`) and where figures land. Routing itself — `preference`, `allow_ocr`, `engines`, `preferred_backend`, `only_backend`, `backend_options`, and the judge (`[judge] model`) — is parsecraft's configuration and is read from parsecraft's own files (`~/.config/parsecraft/config.toml`, `<wiki>/.kompend/parsecraft.toml`, `./parsecraft.toml`, `PARSECRAFT_CONFIG_*`); the six routing keys and the judge pair kompend used to mirror were retired into `REMOVED_KEYS`. The adapter hands every source to `pipeline.execute()`. parsecraft is a core dependency, so the sub-backends and the judge tier's SDK (no extra since parsecraft 2026.10.5) arrive with it; the default backend set is `parsecraft[pymupdf,word,docling,web]` — PyMuPDF (AGPL-3.0 or commercial), word, docling and web — and only the heavy stacks, `kompend[mineru]` and `kompend[ocr]`, stay opt-in.
**Consequences:** Routing, fallback and OCR escalation are parsecraft's to decide; the kompend-side docling/liteparse/pandoc/glm-ocr/web/marker/mineru adapters are deleted — mineru returns as the `kompend[mineru]` sub-backend extra, marker is parsecraft's bring-your-own. One external dependency with a minimum parsecraft release.

### Decision: Format-native parsing, not PDF-first

**Date:** Jun 6, 2026  
**Context:** "Convert anything to PDF first" simplifies the pipeline but loses native structure from DOCX/XLSX.  
**Decision:** Route by page type rather than flattening to PDF: parsecraft sends each page to a sub-backend that preserves its native structure (PDF text layer or OCR, DOCX styles → headings, XLSX → tables).
**Consequences:** Structure survives from the source format. The split happens per page inside parsecraft, so kompend carries no per-format parser modules.

### Decision: Image extraction mode configurable

**Date:** Jun 5, 2026  
**Context:** Extracted images can be embedded as base64 (self-contained) or saved as files (smaller JSON, referenced by path).  
**Decision:** Configurable `image_mode`: `"base64"` (embedded, portable) or `"file"` (external, smaller). Default `"file"`.
**Consequences:** Base64 produces large JSON sidecars. File mode requires path management.

### Decision: Parse memory budget follows the routing plan

**Date:** Nov 9, 2026  
**Context:** The heavy-parse guard classified by file suffix, so every PDF was held to docling's budget even when liteparse read it. On a host with ~5 GB free commit charge and the then-default 10240 MB, a liteparse-only vault skipped all 33 of its PDFs with no setting that could have let them through. The same message also lost its config keys (Rich markup ate `[ingest]`), and the budget itself came from a docling-rs 2.55.4 measurement (8.0 GB) that 2.65.1 does not support (1830 MB at four threads).  
**Decision:** The headroom check moved into the parsecraft adapter, the only layer that holds a routing plan: `ParserOptions.parse_min_free_commit_mb` reaches it as bytes and `_ensure_headroom` budgets the *chosen* pass — a native page lists docling as a fallback candidate even when liteparse wins, so budgeting candidates would refuse files for an engine they never run. The suffix-based `HeavyParseGuard` keeps the concurrency cap only. Default lowered to 4096 MB; the refusal names the planned engine, and the terminal handler now runs with `markup=False` so `[ingest]` reaches the user as the config table it is instead of vanishing as a Rich style tag.  
**Consequences:** A PDF routed to liteparse is never refused for docling's budget; a fallback pass can still load an engine after the chosen pass produced nothing, which the concurrency cap serializes and the per-file failure path contains. `kompend parse` and the MCP parse tools are guarded too, because the check lives in the parser instead of the pipeline stage.

### Decision: The parse memory budget follows the engine version

**Date:** Nov 11, 2026  
**Context:** The 1830 MB figure behind the headroom budget came from docling-rs 2.65.1; the host now runs 2.80.0. Re-measured on Windows with the same 8-page PDF and one 113-page PDF: 2921–3042 MB at four threads, 3851 MB at the engine's own thread count, 2577 MB at one thread, 3697 MB for the 113-page document. The peak grows with the document, so "one pass costs the same whatever the length" was wrong.  
**Decision:** `MEASURED_ENGINE_COMMIT_MB` holds the worst measurement (3700 MB), not the average, and `ingest.parse_min_free_commit_mb` defaults to 5120 MB. A guard that under-estimates lets the host die mid-parse; a budget taken from a measurement that no longer exists skips every heavy source.  
**Consequences:** The threshold rises by a gigabyte, so a host with 4–5 GB free commit charge now refuses a docling pass it used to attempt. Measure the peak before moving the default again, and never measure on a host that cannot spare the memory.

### Decision: A blank answer is resampled once, and the window is not a content budget

**Date:** Nov 9, 2026  
**Context:** A 4-bit local model skipped whole sources with `empty_answer after 1 request(s)`. The Ollama server log showed the request was complete (`n_tokens = 43118, truncated = 0`, `n_ctx = 65536`) and the model returned a single EOS token (`eval time = 0.00 ms / 1 tokens`). Six identical probes produced five blanks and one clean answer, so a blank is sampling noise, not a prompt the model cannot satisfy — while a 40K-token prompt makes it far more likely. Raising `compile.llm.context_window` from 32768 to 64000 made every request heavier instead of better, because the extraction budget grew from 21691 to 50424 tokens of source per request.  
**Decision:** `ModelRuntimeHooks` resamples a blank structured chat response once before raising `EmptyAnswerError`, and the retry budget stays unspent because its feedback cannot change a blank answer. `compile.llm.content_window_tokens` sets how much content one request carries, independent of the window; discovery stamps it on `ContextWindow.content_window_tokens`, so `RequestBudget` sizes every payload by it.  
**Consequences:** A stage whose payload exceeds that window splits it — extraction into more batches, generation into more segments, WiCER probes into more windows — so the cost of a smaller value is more requests, never less content. The value is unset by default (the window decides), so nothing changes for models that handle long prompts well; a local model gets a window that reflects what it can actually answer from.

### Decision: The generation agent searches the run's sources instead of being handed them

**Date:** Nov 9, 2026  
**Context:** Generation runs per segment: the agent sees its own segment content and the concepts assigned to it, and had no way to reach a source outside that segment. A concept that is central to one source but only mentioned there produced a thin page, and the agent could not tell whether the corpus held more. Handing every source to every segment is impossible (the corpus does not fit one window) and a pre-built embedding index over sources does not exist — the vector store indexes compiled wiki pages, and it is built in `post_compile`, after generation.  
**Decision:** `compilation/source_search.SourceIndex` indexes the run's segments (BM25 over the tokens of each source) and the generation toolset gains `search_sources(query, k)` plus `read_source_window(stem, offset)`. When `[embedding] model` is configured, the best lexical candidates are re-scored by cosine against their matched snippet, cached per string — the same two-tier split `_CoverageCredit` uses for page titles.  
**Consequences:** The agent's reach is the whole run without paying for the corpus up front: a hit is a source, an offset and a 400-character preview, and reading costs one window per call (`SOURCE_WINDOW_CHARS`, with the next offset named) — the source is paged, never shortened. A dead embedding provider degrades to the lexical ranking instead of failing the segment. Extraction stays single-pass over its own source: the same tool there would need an agentic extraction pass, which the single-shot decision has not been reopened for.

## Splitting

### Decision: A source is split before it is chunked, and a split fails closed

**Date:** Nov 10, 2026  
**Context:** One source file can hold several documents — a PDF that bundles a dozen standards, a deck that carries an appendix. kompend parsed one document per source file and chunked that document as a whole, so a wiki page ended up covering unrelated documents and every citation pointed at the bundle. Cutting a source apart is only safe when the cut is exact: every element lands in exactly one child, the parent stays intact, and a judge that cannot decide leaves the source alone.  
**Decision:** Splitting is a parse-stage seam (`src/kompend/preprocessing/splitting/`), between parsing and chunking. A `SplitJudge` returns a `SplitPlan` of page ranges, and the plan is validated before anything is cut: an empty, inverted, out-of-range, gapped, overlapped or too-short plan is rejected, never repaired. The partition is a pure read — children own copies of the parent's elements (`dataclasses.replace` with deep-copied metadata) and the parent keeps its own. Every decline fails CLOSED: a failed judge, a document without page structure, and an invalid plan all leave the source whole and record why (a degraded judge, no boundary, too few pages, unpaged content, an oversized page, an invalid plan). Children are virtual sources named `<parent>#p005-009` — the range sits before the suffix so `stem` and `safe_stem` keep it — and each carries its parent (`_split_parent_stem`, `_split_parent_source`), its pages, its category, its decider and the digest of the rules it was cut by. Splitting is off by default: without a splitter the stage writes no ledger row and returns the single tree unchanged.  
**Consequences:** A source can now yield several documents, each with its own chunk tree, cache entry and ledger row, and the child resolves back to its parent through `_split_parent_stem`. "Every page exactly once" is necessary but not sufficient: a partition that mutates elements in place satisfies that invariant while the parent ends up citing pages it no longer owns, so the contract is "children own copies, the parent keeps its own" and it is asserted at the object level. A split is never silent — it is a ledger row — because a run that quietly multiplies its documents changes what the wiki claims to cover.

### Decision: Page-range splitting stays off until the judge stops over-splitting

**Date:** Nov 11, 2026  
**Context:** The seam was measured against the reference corpus (all 102 cached documents, rebuilt from the parse cache so nothing was re-parsed) and against a synthetic packet built for the purpose (three real ITU-T standards concatenated into one 38-page PDF). On that corpus splitting is INERT: 70 documents decline `too_few_pages` before any judge call, the 28 that reach the judge all answer "no boundary" (every file is one standard), and the remaining 4 cannot be asked at all — the verdict model asks one boolean per page transition and the decision service refuses more than 64 questions ("questions must contain 1–64 fields"), so a source of 65+ pages is permanently unsplittable (the four longest sources: 113, 82, 80 and 76 pages). On a real packet the judge over-splits: the true boundaries of the three standards are at pages 9 and 21, and the judge cut at 7, 8, 9, 10, 11, 19, 21 and 22 — nine segments, five of them single pages. The A/B then shows what that costs: split = 23 `.md`, 11 concept pages, 8 entity pages, 1 summary; the same three standards whole = 20 `.md`, 10 concept pages, 4 entity pages, 3 summaries. The split lost the five coherent P.800.1 concepts (conversational-quality, listening-quality, mos-lqo, subjective-score-under-prediction, wideband-extension) and gained four noisy ones (internet-of-things-iot, network-planning-model, open-system-communications, monotic-vs-diotic-recording), because every fragment becomes its own source and the concepts are extracted per fragment. The seam itself works — the children's chunks survive the export, and every figure lands in the PARENT's attachment directory under the parent's name ("attachments stay with packet"), one parent summary instead of nine.  
**Decision:** Splitting stays off (the shipped default) until the judge stops over-splitting: a cut must be allowed only where it names a category, or a minimum segment length must bound a cut, and the 64-question ceiling must be handled so that a long source is not silently unsplittable. Until then the feature is opt-in for a corpus that holds real packets, not for a corpus of single documents.  
**Consequences:** Enabling the feature on a corpus of single documents changes nothing and costs one judge request per source (0.66–7.84 s, median ~2.4 s on the reference corpus). Enabling it on packets of several documents makes the wiki louder and less focused until the judge is bounded. The cost of the fix is a question the decision service cannot answer today — a per-boundary verdict plus a minimum length — so the boundary between "one document" and "several" stays a model's judgement, and the ledger row is the only record of what it decided.

### Decision: A cut must leave a document on both sides, and a long packet is judged in windows

**Date:** Nov 11, 2026  
**Context:** The two blockers the previous decision named were both measured. Over-splitting: a 38-page packet of three real ITU-T standards (true boundaries at pages 9 and 21) was cut at 7, 8, 9, 10, 11, 19, 21 and 22 — nine segments, five of them single pages — and those fragments cost five coherent concepts while adding four noisy ones. Silence: `boundary_verdict_model` asks one boolean per page transition and the decision service answers a request above 64 questions with `questions must contain 1–64 fields`, so the reference corpus's four longest sources (113, 82, 80, 76 pages) could never be judged and their declines were recorded as `judge_failed` with no visible cause.  
**Decision:** A cut is bounded by `splitting.min_segment_pages` (default 3, `DEFAULT_MIN_SEGMENT_PAGES`), enforced twice: `plan_from_answers` refuses an individual cut that would leave either side below the floor — the floor bounds a cut, not the plan, so the judge's other boundaries still apply — and `validate_plan` raises `SegmentTooShortError` for any plan that arrives fragmenting, which `SourceSplitter.decide` records as `SplitReason.SEGMENT_TOO_SHORT`. A one-segment plan is the whole document and is not held to the floor. A category requirement is not used: the verdict grammar carries one boolean per transition and collapses string options, so a per-cut category cannot be asked honestly until the grammar changes. The 64-question ceiling is handled by judging in windows: `question_windows` splits the transitions into contiguous runs of at most `MAX_QUESTIONS_PER_REQUEST`, each window asks only its own transitions (field names carry the global index) and is sent exactly the pages those transitions sit between, in full; the prompt's `whole` flag tells the model its first and last page are not boundaries; a failed window raises `SplitWindowFailed` naming the window and page range.  
**Consequences:** No fragment is constructible any more: replaying the observed answers through the floor turns the nine sources (five of them single pages) into five sources of 7, 3, 9, 3 and 16 pages, with the two true boundaries still inside segments 3 and 5. That is fewer documents and no short tails, but it is still five documents where the packet holds three — the floor bounds a cut, it does not make a model a better judge, so the remaining over-split is a prompt-quality question and the feature stays opt-in. Long sources become splittable instead of silently unsplittable, at the cost of one request per 64 transitions and a judgement made per window rather than per packet. Windows partition questions, never pages: no page is cropped to fit a request. `kompend doctor`'s decision-schema check now validates both the narrowest verdict and the widest window, so the service ceiling is proven to sit under the endpoint's cap rather than assumed.

## Chunking

### Decision: Structure-aware chunking: atomic elements never split

**Date:** Jun 6, 2026  
**Context:** Splitting a table or figure across chunks destroys queryability. "What was the performance requirement in Section 3.2?" requires the full table.  
**Decision:** Tables, figures, display equations and code blocks are atomic - never split. Only text sections get chunked. A single-line formula is an inline symbol: it joins the text run rather than becoming a one-symbol chunk.
**Consequences:** Some chunks may exceed token budget if a table is very large. Use `TableChunker` for row-wise splitting in that case.

### Decision: Model token limit auto-detection

**Date:** Jun 6, 2026  
**Context:** Different models have different context windows (4K, 8K, 32K, 128K, 1M). Manual configuration is error-prone.  
**Decision:** Auto-detect the context window — provider override, then pydantic-ai's native model profile (Ollama served `num_ctx` included) — instead of a hand-set value. Hold back a safety margin for system prompts (8% of the window, minimum 512 tokens).
**Consequences:** Depends on the provider or catalog reporting the model. An unknown model falls back to the configured `fallback_max_input`/`fallback_max_output` (32K/4K by default); with neither set, discovery raises instead of guessing.

## Resolution

### Decision: One-shot default, multi-turn opt-in

**Date:** Jun 5, 2026  
**Context:** Multi-turn resolution (abbreviation expansion, cross-reference validation) is powerful but slow (seconds per document).  
**Decision:** Default: one-shot ingestion (fast). Per-document opt-in: `--resolve` flag enables multi-turn.
**Consequences:** Most documents compile fast. Complex papers get extra attention on demand.

### Decision: VLM for figure captioning, not native parser

**Date:** Jun 6, 2026  
**Context:** Docling has vision fallback for figures, but caption quality is poor. Standalone VLM (GPT-4V, Claude 3, Gemini) produces better captions.  
**Decision:** Use parser for figure extraction (PNG + bbox + surrounding text). Send to VLM for captioning during resolution tier.
**Consequences:** Requires VLM API or local model. Adds latency. But captions are queryable.

## Compilation

### Decision: pydantic-ai for provider abstraction

**Date:** Jun 5, 2026  
**Context:** Need to support Ollama (local), OpenRouter, DeepSeek, Anthropic, OpenAI without hard-coding each.  
**Decision:** pydantic-ai — one `provider/model` string per backend, translated to native provider models (`kompend.llm.models.build_model`). Custom OpenAI-compatible endpoints are declared under `[providers.<id>]`.
**Consequences:** One dependency in the LLM path; provider-specific code is confined to model construction. A custom endpoint needs a `[providers.<id>]` entry rather than a model-string convention alone.

### Decision: Local-first model strategy

**Date:** Jun 6, 2026  
**Context:** Running everything via API is expensive and slow. Local models on BunStation (Ollama) are fast and free.  
**Decision:** Default to local Ollama models for pre-processing (chunking heuristics) and WiCER evaluation (LLM-as-judge). Fallback to remote for compilation synthesis if quality insufficient.
**Consequences:** Requires Ollama running. But dramatically reduces cost.

### Decision: The source-search judge ranks candidates, it does not filter them

**Date:** Nov 10, 2026  
**Context:** The generation agent searches the run's sources, and the lexical tier ranks them. A lexical rank cannot tell a document that answers the query from one that merely shares its vocabulary: on the measured corpus, the documents a human judge accepted were often ranked 11th to 20th by BM25, and one query whose BM25 top-5 contained no acceptable document at all had three acceptable documents in that tail. The obvious fix — ask a model which candidates are relevant — shipped broken: the decision-model grammar refuses a list of verdict objects ("a list must be of two or more string options"), so every request failed and the tier silently degraded to plain BM25. The unit test passed because it stubbed the judge and never asked the grammar.  
**Decision:** One candidate per request, one typed boolean per answer (`CandidateVerdict`), judged concurrently (a thread pool of eight, one agent per worker thread because the agent base keeps per-run state). The decision grammar cannot express a list of verdicts, so batching is out; what replaces it is rank fusion: the judged candidates that came back relevant are placed first, the rest keep their BM25 order behind them, and an unjudged candidate keeps its BM25 rank. Nothing is filtered out of the result set, and no probability is compared against a threshold — the probability scale moves with the request shape while the ordering holds, so the order is what is fused. A verdict is per candidate: a failure judges that candidate unjudged rather than failing the search, and only a total failure falls through to the semantic tier, with the cause logged. Without a configured decision model no agent is built, no pool is created, and no request is made.  
**Consequences:** The tier costs one request per candidate (~600 input tokens each, no output tokens) against the twenty best lexical candidates, and it is only as good as the prompt: the shipped strict instruction accepts markedly less than a loose one on the same candidates, so the judge is conservative by construction and the fusion leaves the order untouched when nothing discriminates — an unchanged order is a verdict outcome, not a fallback. The first request in a fresh process pays the provider's cold start (tens of seconds for a cloud-hosted model), which is a provider property rather than a kompend one and is reported rather than hidden. A schema the decision grammar refuses is now a doctor finding instead of a silent degradation.

### Decision: A skip verdict ends the attempt, not the segment

**Date:** Nov 11, 2026  
**Context:** The agentic generation asks the decision model what to do with a failed pass, and the model answers retry, skip or abort. A skip ended the segment: the pass loop broke out, the segment produced no page, and the compile raised. In a reference corpus compile (run 8bc669f5) the model answered "skip" on the first attempt for eleven of the thirty-seven segments — the pass cap was thirteen, so thirteen passes of budget were never spent on a segment that might well have produced its pages on the second try — and the run ended with exit 1 on a segment that legitimately had nothing to say.  
**Decision:** A skip verdict belongs to the attempt, not to the segment: it spends one pass and the segment asks again, because the next pass carries different material (the concepts the broker still holds and a fresh prompt). The verdict therefore has to say who decided it: `_failure_action` returns a `FailureVerdict` (the action plus whether the decision model or the deterministic fallback chose it), because the two skips mean different things — the model's skip says "do not spend more passes here", the fallback's only says "repeating this identical request cannot help". The tail alone decides the run outcome: a segment that stays empty because the model skipped it becomes a recorded hole (a warning names the verdict, the pass count and the cap, and the run continues), a segment whose request died still fails the compile, and a run that produced no page at all still fails. The failure message keeps `passes=N, cap=M` and adds the verdict, so a reader can answer "why only one of thirteen" from the log alone.  
**Consequences:** The pass cap is a budget the run actually spends, and a skipped segment costs its page rather than the whole compile — the wiki can be missing a page, and the log says which segment and why (the transcripts persist, so a re-run retries that segment). The deterministic path is unchanged: without a decision model an empty answer still ends the run loudly, and a request that died is still fatal. The decision model is consulted per failed pass, so a model that always answers skip turns a retry loop into a fast, well-labelled skip instead of a slow, silent one.

### Decision: Concept merge guards bound the merged result locally, not the pool's total reduction

**Date:** Dec 29, 2026  
**Context:** The concept merge bounded the total reduction of the pool with a pool-wide reduction budget and merged oversized clusters pairwise by their share of the remaining budget. That pool-wide arithmetic is non-monotonic and order-dependent on a large pool, and a partial refusal says nothing about what one merged concept may legitimately hold. What does not move with the corpus is the result itself: one concept holds at most a bounded number of sources and a bounded number of concepts, and a clustering where the three largest clusters hold most of the potential reductions means the threshold is matching a domain, not a concept. On the reference corpus (p863) the largest cluster holds 18 concepts/13 sources and must merge whole, and its three largest clusters hold (17+10+8)/447 = 7.8% of the potential reductions.  
**Decision:** The pool-wide reduction budget is removed from the schema, profiles, environment and algorithm. The guards are local: `concept_merge_max_sources` (24) bounds the distinct sources one merged concept may hold and `concept_merge_max_cluster_size` (24) bounds its concept count; a cluster over either cap is merged pairwise via `_top_k_merge` with a cap derived only from the caps, `min(|m|-1, |m| - ceil(S / max_sources), |m| - ceil(|m| / max_cluster_size))`, ignoring disabled (0) caps, and `_may_merge` enforces both. The existing dominant-cluster fallback stays. A collapse check (`concept_merge_collapse_share`, default 0.5) treats a clustering as a domain collapse when the three largest clusters hold more than that share of all potential reductions (sum of `|cluster| - 1` over every multi-member cluster); a stability check (`concept_merge_stability_delta`, default 0.02) re-clusters the adjusted score matrix at `threshold * (1 - delta)` and `threshold * (1 + delta)` and treats the threshold as a cliff when the higher threshold more than halves the reduction or the lower one more than doubles it. Both checks warn with the numbers and skip the embedding merge for the deterministic string/alias merge (`MergeStrategy.GUARD_FALLBACK`, `fallback_reason` `"collapse_share"` or `"stability"`; `"dominant"` remains for the dominant fallback).  
**Consequences:** The old pool budget is superseded and removed; an old vault carrying the removed key has it stripped with a warning and ignored, not rejected. Merged concepts are bounded by what one page may legitimately hold, oversized clusters still collapse their near-duplicates pairwise instead of being refused whole, and a threshold matching a domain is caught by the collapse or stability fallback before it eats the corpus. Guard-limited passes log one summary naming the partial and refused counts and the cluster-size distribution, while fully merged pairwise clusters stay at DEBUG; the threshold remains the one knob that does not scale by itself and is calibrated per embedding model with the dry-run report.

### Decision: Concept merge uses a gated name signal, complete linkage and a dominant-cluster fallback

**Date:** Dec 25, 2026  
**Context:** On the demo wiki 229 of 234 concepts (98 %) clustered into one domain cluster at `concept_merge_threshold = 0.82`: the name+definition embedding was dominated by shared domain definitions, the guard refused the wholesale merge and the pairwise top-k merged only an arbitrary partial set of pairs. A warning advised raising the threshold, but calibration was manual and the partial result was hard to predict.  
**Decision:** The merge score separates the signals: `name_weight * name_similarity + (1 - name_weight) * full_similarity` with a name gate (`name_min_similarity`) and an acronym guard, so a shared definition cannot merge distinct names. Deterministic aliases (normalized keys, reordered tokens, explicit `aliases`, parenthetical acronyms, acronym/initials expansions) merge before embeddings, and entries of different types merge only through an explicit alias. Clustering is complete-linkage (every pair clears the threshold) and deterministic; a cluster larger than `concept_merge_dominant_share` of a pool (pools of at least 8) skips the embedding merge and falls back to the deterministic string/alias merge instead of a partial top-k. Pairs in a bounded band below the threshold may be adjudicated by the configured decision model: one pair per request, bounded concurrency, cached in the `decision` layer, accepted merges, rejected or unavailable stays separate (fail closed), and no model call is made outside the band. `diagnose_concept_merge` / `diagnose_concepts_for_budget` return the nearest-neighbor distribution, candidate pairs, guard/top-k outcomes, decisions and review queue, and a threshold sweep; `concept_merge_profiles` stores per-embedding-model calibration.  
**Consequences:** This supersedes the centroid-linkage grouping of the Nov 20, 2026 decision while keeping its corpus-relative guards. The demo-wiki 98 % warning is replaced by a clear skipped-embedding log and the pool does not collapse, while genuine duplicates still collapse deterministically. The threshold remains a per-model calibration knob, with the dry-run report as the measurement tool and profiles as the storage; without a decision model the deterministic path is unchanged except that borderline pairs below the threshold are never promoted. Decision adjudication costs at most `concept_merge_decision_max_pairs` cached calls per merge and a dead sidecar degrades to separate concepts rather than a wrong merge.

### Decision: A concept is either one aspect or one topic, and the default stays per-aspect

**Date:** Dec 14, 2026  
**Context:** A reference corpus of two specifications extracted ~930 concepts into ~810 pages, ~11 % of them name-level duplicates, and the result read as a term index rather than a wiki: `Spread Coherence Coding`, `… Decoding` and `… Panning` were three pages that each repeated the same context. Merging could not fix it — at `concept_merge_threshold = 0.90` the merge groups neighbouring tools (`VBAP`/`SPAR`/`AllRAD`) into one page, which is a wrong page rather than a broader one — so the question was not how much to merge but what a concept is.  
**Decision:** `compile.llm.extraction_granularity` has two values. `aspect` (the default) keeps one concept per aspect, so every aspect gets its own page. `topic` emits the subject once with the aspects it covers in `Concept.aspects`; `ExtractionSet.concept_pages()` unions those across mentions, and the generation prompt renders each aspect as its own `##` section whose budget scales with the aspect count (an overview plus 150–400 words per aspect). The granularity is part of the extraction cache key (`CacheDeps.CONCEPT_GRANULARITY`), because an aspect-era extraction carries no aspects and must never replay into a topic run; the generation prompt branches on it and treats an aspects list as bookkeeping at `aspect` granularity, where each aspect is already a page. The default stays `aspect`.  
**Consequences:** Measured on one 130 KB specification (`tools/spike_granularity_batch`, four runs): topic mode grouped 75–80 % of concepts with a mean 4.0–4.3 aspects, and every named aspect became a section — a seven-aspect page came out at 8,016 characters (~190 words per section) where the compressed rule had given each aspect ~450 characters. It costs 2.6–6× the generation time per page and 1.5+ requests per page, because the page is two to three times the text; aspect pages stayed at ~2,600 characters and 19–32 s per page. Topic mode also covered subjects the aspect run missed on the same document, and one of four topic pages was a catch-all whose aspects belonged to different subjects — an extraction-variance failure tracked separately. That trade is why the default does not move: aspect mode is cheaper per page, deeper per subject and has no catch-all failure mode, while topic mode is the operator's choice for a specification corpus that is read by subject. Switching either way is a deliberate full re-extraction, and generation starts fresh because the unit keys are built from the extracted concepts.

### Decision: The WiCER budget is a derived pass cap, not a whole-pass clock

**Date:** Nov 21, 2026
**Context:** `wicer_max_seconds` (default 1800) read as a whole-pass wall clock: one absolute number for every corpus, charged from the loop start. The blind compile ate the refinement budget (run bc35f97e spent 20199.5 s in the blind compile against an 1800 s budget, so the loop stopped before its first probe), and a hung probe/eval batch could silently consume the whole pass. One absolute budget cannot serve a ten-source vault on a fast model and a thousand-source vault on a 1.4 tok/s local model — and the slow local model is exactly where refinement matters most.
**Decision:** The refinement clock starts after the blind compile, and each pass prices itself from the corpus and the measured throughput: planned requests (one per probe batch and eval segment, plus the diagnosis) times the fit-priced seconds per request, with headroom for pass-level spread, plus the measured blind-compile time as the recompile allowance (a refinement re-runs the same base compiler over the same corpus). The fit comes from the run's shared usage tracker once it holds enough samples; before that the request ceiling prices the pass. `wicer_max_seconds` stays, but only as a ceiling on the derived cap (`0` leaves the derived budget unbounded). Each probe/eval/diagnose batch additionally runs under its own deadline — the agent's fitted per-request timeout tightened by a per-batch session deadline — so a hung batch stops at its own deadline instead of consuming the pass. Every pass logs its derivation (units, per-request seconds and their source, blind time, derived and effective caps); the stop warning and the wiki metadata (`wicer_pass_*`) carry the same terms.
**Consequences:** A small corpus on a fast model derives a small cap and stops a hung batch early; a large corpus on a slow model derives a large cap instead of timing out work that was priced correctly. The first calls learn the fit and run at the ceiling, so a vault on a slow local model that cannot afford refinement should use the plain compiler; a vault's config lives outside this repo, so switching that vault off WiCER is an operator action, not a change made here.

## Context management

### Decision: The request being answered is never dropped; the planner owns its size

**Date:** Nov 25, 2026  
**Context:** A run `594a0c4d` ended after 5 h 15 m with no pages, and the first thing to go wrong was a request that vanished. The extraction planner sized a batch to 45 238 tokens — the whole usable window of a 64 000-token model — while the compaction's per-message cap forbade any message above twice the answer reserve (16 384). The clamp dropped the batch's own prompt as an oversized part, and pydantic-ai refused what was left ("Processed history must end with a `ModelRequest`"); 24 such drops killed 22 extraction units and 6 of 11 batches of a source. Two budgets were answering the same question ("how large may one request be") with different answers, and the loser was decided silently. The thread made it worse: the incremental path carried the previous batch's raw 45k-token prompt into every request, so the compaction trigger fired on every batch after the first.  
**Decision:** The request being answered is never dropped — a history without it answers a different question — so the clamp and the escalation share one protection set (`_protected_message_indexes`: the pinned parts, both halves of every tool call/return pair, the tail's last message, and the request itself). A request that alone exceeds the *request-fit* trigger is not a history problem at all: it becomes the typed `context_overflow` the stage re-plans from, never a framework history-shape error. Each bound gets one owner and answers its own question: `RequestBudget` owns the request being sent, and the per-message cap governs retained history only. The extraction thread stops carrying the previous batch's raw prompt: a cache hit and a cache miss append the same digest, bounded by the smaller of the window's history budget and the planner's content budget, and the planner prices the thread that will actually ride along.  
**Consequences:** A batch that fits the window is no longer at the mercy of a bound meant for history, and a batch that does not fit is re-planned instead of dying as a framework error. The digest thread is lossy by construction — a batch's raw prompt is not carried forward — so cross-batch context is the summary, not the text; an oversized digest is dropped whole rather than cropped. The per-message cap still governs history, which means a very large *retained* message is dropped as before: the difference is that the request is no longer mistaken for one.

### Decision: A dead model or a dead sidecar degrades the run; it does not end it

**Date:** Nov 25, 2026  
**Context:** The same run died twice more for reasons that were not the model's fault. A cloud model answered `429 you have reached your weekly usage limit` at 00:18 and stayed unavailable for the rest of the run: 3516 lines of `429`, 54 minutes of retries for one figure gate, and the decision sidecar dead by 05:29 — where one failed generation segment ended the compile with `status=error` and 37 segments never attempted. The WiCER judge then failed twice on its structured verdict, returned no results, and the loop read that as "every probe failed": 80 minutes recompiling a corpus behind no evaluation at all. Three states were collapsed into one — "the decision model did not answer", "no decision model is configured" and "the decision model answered" — and a run that lost its sidecar looked exactly like a run that never had one.  
**Decision:** A quota refusal is classified once (`llm/errors.py`: 429 whose body names a spent allowance — the one place a body is read, because only the provider knows a quota from a throttle) and is passed through unchanged (`ModelQuotaExceededError`): stages re-raise it so every caller stops at once instead of each burning its own retry budget, and the figures whose relevance gate could not run are counted in the ledger rather than warned one by one. The decision sidecar now reports three states (`answered` / `not_configured` / `unavailable`) and a quota-dead primary fails over to the configured chain first. An unjudged segment spends its remaining passes on the deterministic path; when the budget is spent it is a recorded hole and the run continues degraded — the summary names the state and the hole count, the lint gap analysis names the holes — instead of failing with no pages. A WiCER evaluation that judged nothing is `unavailable`, not `N probes failed`: it ends the pass with no diagnose and no recompile.  
**Consequences:** A run that loses a model degrades visibly instead of failing opaquely: the wiki says which segments went unjudged, and a re-run resumes only those (the transcripts persist). A breaker is per run and per model, so a transient 5xx still retries exactly as before — only a spent allowance is terminal. An unavailable evaluation means the pass learns nothing rather than learning something false, so the next run's probes are not shaped by a verdict that was never given.

### Decision: Compaction trims on tokens, pins the task, and logs every trim

**Date:** Nov 10, 2026  
**Context:** The agentic path keeps a compaction stack in front of the model, and the presets choose how much history survives. The `sliding` preset built the harness' message-count trigger and nothing else, so it fired on the number of messages (a hundred) and not on the size of the request. A measured run reached 381 % of the model window — 244 140 of 64 000 tokens — and the provider refused it (`request (90154 tokens) exceeds the available context size (65536)`); twelve runs reported zero compactions and zero trims while the history was overrunning. The trims that did happen were silent, so a run that was quietly losing its history looked identical to one that was not.  
**Decision:** Every preset trims on tokens. The `sliding` preset gets a token trigger (a fraction of the request's window, resolved per request from the model, with the message cap kept as a coarser second bound) instead of the message count alone, pins the first user turn so the task statement cannot be trimmed away, keeps a token-bounded tail, and logs each trim with the messages dropped and the estimated tokens before and after. The other presets keep their existing tiers and thresholds — they are byte-identical — and the tier chain is gated on growth, so an unchanged history is not trimmed again.  
**Consequences:** The estimator the harness uses is a characters-per-token heuristic that under-counts dense content, so the sliding threshold sits below the point where an estimate is trusted rather than at it; a trim that reclaims nothing is reported as such rather than passed off as a successful trim. Trimming is lossy by construction and the pin is what keeps the loss bounded: the task survives, the middle of the history does not.

### Decision: One chars-per-token heuristic sizes every request

**Date:** Nov 11, 2026  
**Context:** A request is sized in characters and paid for in tokens, so every stage that plans content needs one ratio. Two were in play: the compilation planner sized a segment with the nominal corpus median (3.85 chars per token) while the request-fit guard counted the same segment with the pessimistic density floor (2.5). A segment planned at 3.85 therefore arrived roughly 54 % over the window — a corpus compile (run 2fe130fb, 2026-11-11) died on the provider's answer "prompt too long; exceeded max context length by 2853 tokens" after minutes of upstream work, and the guard's refusal came too late to save the run.  
**Decision:** One heuristic, owned by `kompend.core.text.density` (`CONSERVATIVE_CHARS_PER_TOKEN`, `conservative_tokens`). The planner, the request-fit guard, the extraction/reference/WiCER budgets and the compaction estimator all count with it, and `compile.llm.default_chars_per_token` (now defaulting to the same 2.5) is the single knob. The floor was measured on 733 request tails of a reference corpus (p01 2.65, median 3.86 chars per token); at the harness's 4 the estimate under-counts 560 of those tails, worst by 2.02x, while at 2.5 it covers 726 of 733.  
**Consequences:** A planned request cannot arrive over the window, and the cost of the margin is a smaller batch — a segment holds about 35 % fewer characters, so the work splits across more requests and no content is cropped. The margin also covers the fixed overhead of an agentic turn (system prompt, tool framing, titles window), so a window too small to host that overhead beside a minimum segment is refused in the planner with a named breakdown instead of sending a request that cannot fit — in practice the agentic tier needs a window of roughly 16K tokens. A vault that raises the ratio no longer opts out of the guarantee:
`sizing_density` clamps the configured value to the floor, so an optimistic
override can only be ignored, never trusted. A vault that lowers it buys a
wider margin at the cost of more requests.

## Output

### Decision: Markdown emission escapes prose pipes (generation contract)

**Date:** Oct 18, 2026  
**Context:** A kompend-distilled page containing math absolute-value notation (`|delay[i] - delay[i-2]|`) as unescaped pipes in list-item paragraph continuations sent docling's markdown backend into an infinite CPU spin (>1 h ingest hang; upstream issue docling#5108 — `Table.match` probing per paragraph line never terminates). The file was kompend's own output, so kompend must never emit this input class again.  
**Decision:** Every raw-string markdown emission site escapes prose pipes via `kompend.core.text.pipes.escape_prose_pipes` (self-verifying, idempotent; fences, genuine GFM tables, code spans, math, and wikilink aliases untouched). AST-built pages were already covered by wenmode's text-node escaping. Escaping is meaning-preserving: `\|` renders as `|` in every CommonMark renderer.  
**Consequences:** The generated corpus can no longer re-trigger GFM table-probing pathologies on re-ingest. Escaping is also what keeps a `|` in prose from silently becoming a table cell, so the rule is not contingent on any backend. Legacy pages stay unescaped and rely on ingestion tolerance. parsecraft 2026.10.14 removed the hazard at the routing level as well — docling withdrew its `text/markdown` and `text/plain` claims, so markdown never reaches its `Table.match` patch — which is defence in depth, not a replacement for the emission rule. rumdl post-format sweeps preserve `\|` (verified empirically).

### Decision: No custom GUI. Use Open-WebUI

**Date:** Jun 6, 2026  
**Context:** Building a web UI is time-consuming and not core value. Existing tools (Open-WebUI) already solve this.  
**Decision:** kompend exposes CLI + MCP + Python SDK. Open-WebUI connects via API/MCP.
**Consequences:** Users who want a web UI need separate Open-WebUI install. But zero UI dev effort.

### Decision: Markdown + JSON dual output

**Date:** Jun 6, 2026  
**Context:** Markdown for humans (Obsidian), JSON for machines (graph queries, MCP tools).  
**Decision:** Always produce both. Markdown is primary human-readable. JSON is primary machine-readable.
**Consequences:** Double disk usage. Acceptable.

## Integration

### Decision: MCP server = thin CLI wrapper

**Date:** Jun 5, 2026  
**Context:** Some tools duplicate business logic between CLI and MCP. This causes drift.  
**Decision:** MCP server calls CLI commands. Zero logic in MCP layer.
**Consequences:** MCP is slower (fork/exec overhead). But no drift.
**Superseded (2026-11):** MCP tools now call the same library layer as the CLI
instead of forking subprocesses. Parity is enforced mechanically:
`scripts/checks/check_mcp_parity.py` gates tool names and the snapshot in
`scripts/checks/snapshots/mcp_tool_surface.json` gates input/output shapes. See
[MCP Server](../guides/mcp.md).

### Decision: Hermes skill wraps CLI, not MCP

**Date:** Jun 5, 2026  
**Context:** Hermes can call either MCP tools or CLI commands. Which is better?  
**Decision:** Hermes skill calls CLI (`kompend compile`, `kompend parse`). Simpler, no MCP server required.
**Consequences:** Hermes must have kompend installed. But no separate MCP process to manage.

## Testing

### Decision: Use listening-effort corpus for local dev

**Date:** Jun 5, 2026  
**Context:** Need real-world scientific papers for testing. ETSI standards, AES papers as benchmark.  
**Decision:** Use `Worky/research/listening-effort/` corpus. Never commit to upstream repo.
**Consequences:** Local testing only. CI cannot replicate without corpus.

## References

- Worky's research: `Worky/research/llm-wiki/` (Obsidian vault)
- WiCER paper: <https://arxiv.org/pdf/2605.07068v1>
- Karpathy's Gist: <https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f>

## Chunking (2026-06)

### Decision: Replace flat chunk list with hierarchical chunk tree

**Date:** Jun 22, 2026  
**Context:** The original HybridChunker produced a flat `list[Chunk]` — heading hierarchy was stored as a string (`heading_context = "Chapter 1 / Section 1.2"`), not navigable. Tables, equations, and figures were stringified to text during chunking, losing their structure. Retrieval was context-window-blind (fixed top_k, no adaptive depth). Resolution processed each chunk independently with no cross-section reasoning.

**Alternatives considered:**

1. **Keep flat chunks, add RAG-style retrieval improvements** — rejected: doesn't solve structured content loss or cross-reference reasoning.
2. **RAPTOR-style recursive summarization only** — rejected: summarization is lossy for tables/equations. Only suitable for prose; structured content needs structured extraction.
3. **Keep flat chunks, add separate structured store** — rejected: separates content from its document context, complicates resolution and compilation.

**Decision:** Replace HybridChunker with HierarchicalChunker producing `ChunkTree` — a tree of `ChunkNode` objects with parent/child relationships, heading paths, and typed structured data (StructuredTable, StructuredEquation, StructuredFigure). No backward compatibility — the old flat path is deleted entirely.

**Consequences:**

- ChunkTree replaces `list[Chunk]` throughout the pipeline (no backward compat).
- Structured data (tables/equations/figures) preserved as typed records, not stringified.
- Entity registry enables programmatic cross-reference checking at data level.
- Adaptive retrieval can zoom in/out based on available context budget.
- Same analytical pattern (fractal) applies at document and wiki levels.
- 5-phase implementation: data structures (Phase 0) → chunker (Phase 1) → extraction + summaries (Phase 2) → entity registry + xref (Phase 3) → adaptive retrieval (Phase 4) → multi-resolution compilation (Phase 5).

**Related:** kompend-evmg, kompend-ctwe, kompend-hhf5, kompend-rves, kompend-96qo, kompend-ne47

## Extraction Retry & Failure Detection (2026-03)

### Decision: Layered retry with circuit breaker and model pre-check

**Date:** Mar 19, 2026  
**Context:** Small (<3B param) or unsuitable models fail extraction by returning empty strings or structurally invalid JSON. PydanticAI's built-in retry loops exhaust attempts (default 4 retries = 5 attempts) without producing valid output, leading to confusing "Exceeded maximum output retries" errors. The circuit breaker (BatchFailureTracker) was designed to stop early but its defaults (50% failure, minimum 5 batches) masked the problem for small source sets.

**Failure cascade (captured during investigation of gemma4:e2b on 3 PDFs):**

```mermaid
flowchart LR
    A["Source text"] --> B["Model call<br/>(pydantic-ai)"]
    B --> C{"Valid JSON?"}
    C -- Yes --> D["Pydantic<br/>validation"]
    D --> E{"Valid?"}
    E -- Yes --> F["✅ Extraction<br/>output"]
    E -- No --> G["Delta-retry<br/>hook fires"]
    G --> H["Build correction<br/>message"]
    H --> I["ModelRetry<br/>raised"]
    I --> J["PydanticAI<br/>retry loop"]
    J --> B
    C -- No --> K["PydanticAI<br/>validation error<br/>→ UserPrompt"]
    K --> J
    F --> L["BatchFailureTracker<br/>.record(failed=False)"]
    L --> M{"should_stop()?"}
    M -- No --> N["Continue next<br/>batch"]
    B --> O["Empty string<br/>or timeout"]
    O --> P["LLMOutputError"]
    P --> Q["BatchFailureTracker<br/>.record(failed=True)"]
    Q --> M
    M -- Yes --> R["⏹️ Stop: model<br/>unsuitable for<br/>structured JSON"]
    N --> S["All batches<br/>done"]
    S --> T["Merge extractions<br/>(naive or LLM)"]
    T --> U["Compiled wiki"]
```

**Key parameters added/standardized (all configurable in `[compile.llm]`):**

| Parameter                       | Default | Purpose                                                   |
| ------------------------------- | ------- | --------------------------------------------------------- |
| `output_retries`                | 2       | PydanticAI retry count (N attempts = N+1 total)           |
| `output_retries_enabled`        | true    | Master switch for all retries                             |
| `delta_retry_enabled`           | true    | Enable delta-retry (fix partial output vs regenerate)     |
| `batch_failure_threshold_ratio` | 0.5     | Stop when >50% batches fail                               |
| `batch_failure_threshold_min`   | 5       | Minimum batches before stopping (lower for small corpora) |
| `batch_retry_attempts`          | 3       | Extra per-batch retries before counting as failed         |
| `slug_max_length`               | 80      | Max concept-page slug length                              |
| `min_segment_tokens`            | 512     | Min tokens per generation segment                         |
| `default_chars_per_token`       | 2.5     | Token budget heuristic; values above 2.5 are clamped      |

**Rationale:** Rather than increasing retries (which makes the problem worse for unsuitable models), we detect unsuitability early, fail fast, and expose every threshold to user configuration. The doctor command now includes a structured-output pre-check that probes for model capability before compilation begins.

**Consequences:**

- User must configure thresholds for their corpus size and model
- Doctor pre-check catches "empty string" failure before compile
- Delta-retry hint directs users to disable for small models
- POLICIES.md now requires all magic numbers to be config fields

**Related:** Investigation session (2026-03-19, gemma4:e2b on listening-effort corpus)

## Agentic vs Single-Shot (2026-09)

### Decision: Which LLM actions stay single-shot by design

**Date:** Sep 24, 2026

**Context:** The "migrate all LLM-based actions to agentic multi-turn workflows"
epic (`kompend-0iv2`) proposed converting every LLM call into a tool-using agent.
A read-only code audit (`.agents/history/2026-09-24-kompend-0iv2-audit.md`) found
that several actions are single-shot by design, that proposed agentic variants
were built but never wired (then removed, or reachable only from tests), and
that two areas are satisfied by a different design. This entry records the
decisions so they are not re-opened as "missing agentic conversions".

**Decision:** The actions below are deliberately single-shot. A proposal to
convert one must argue against the stated rationale, not merely assert that a
tool-using agent is more capable.

| Action | Agent | Why single-shot by design |
| --- | --- | --- |
| Reference extraction | `ReferenceExtractionAgent` | Bounded extraction over one document's reference list; the input is already in context, so no tools are needed. |
| Reference resolution | `ReferenceResolverAgent` | Resolves a fixed batch of extracted references; no on-demand fetching and no cross-item state. |
| Source categorization | `CategorizeAgent` | One call returns the whole category tree from a fixed source list; iterating with tools adds turns without adding information. |
| Capture | `CaptureAgent` | One call turns a block of conversation text into structured items; the block *is* the context. |
| Lint rules | `LintRuleAgent` | Each rule is one focused judgement over a rendered page/prompt; rules are independent and need no shared session. |
| WiCER probe / evaluate / diagnose | `WicerProbeAgent` / `WicerEvaluateAgent` / `WicerDiagnoseAgent` | The WiCER CEGAR loop *is* the multi-turn orchestrator; each sub-call is a bounded single-turn task by design. |
| VLM captioning | `VlmAgent` | Vision calls dominate cost and latency; multi-turn captioning adds no cross-item state. |
| Doctor ping | `DoctorAgent` | Connectivity probe returning a short status string; no tools, no memory. |
| Query expansion / CRAG grading / HyDE | `QueryExpansionAgent` / `CragGradeAgent` / `HydeAgent` | One-shot transforms inside an already multi-stage retrieval pipeline; each runs independently per query. |

**Satisfied by a different design (not missing):**

- **Extraction.** The `AGENTIC` extraction strategy
  (`compile.llm.extraction_strategy`) uses the ordinary `ExtractionAgent` with
  a compaction-managed memory digest (`compilation/flows/agentic.py`), not a
  distinct tool agent. Cross-chunk context is carried in the digest rather
  than by retrieving chunks on demand.
- **Capture.** Single-shot `CaptureAgent` by design (see the table); the
  planned agentic capture was never built.

The legacy template `GenerationAgent` and its `generate_all_pages()` loop were
removed in `kompend-0iv2.12`. An `Agentic*` class file existing on disk is **not**
evidence that an agentic path is wired — wiring status is tracked in
`kompend-0iv2`.

**Consequences:**

- New proposals to make a listed action agentic must reference this decision
  and the tracker, and show a concrete failure of the single-shot form.
- Agentic remains the chosen design where work genuinely benefits from
  on-demand fetching or cross-item synthesis in one session (remediation,
  verification, write, distill, generation, overview).

**Related:** `kompend-0iv2`, `kompend-0iv2.7`, `kompend-0iv2.8`, `kompend-0iv2.9`, `kompend-0iv2.11`, `kompend-0iv2.13`, `kompend-0iv2.14`

## Incremental generation sessions (2026-12)

### Decision: Resolve the page cache before planning and pack remaining concepts into bounded sessions

**Date:** Dec 27, 2026

**Context:** Cached pages are keyed per concept, but generation used to plan one session per source-segment concept pool before consulting the cache. A generation session has a large fixed cost (many sequential agent turns, tens of minutes even for one or two concepts), so adding two documents that invalidated only a small fraction of pages still ran a session for nearly every unit. Cache reuse saved page writes, not sessions.

**Decision:** Resolve the per-page cache before `_plan_units`: absorb cached pages first, remove those concepts from the pool, and plan and broker only the remaining concepts. Then coalesce fresh natural units across source segments with `_coalesce_units` into chunks of at most `compile.budget.concepts_per_segment`, so sessions approach `ceil(remaining concept count / concepts_per_segment)`. A natural unit with an existing step-store transcript stays separate so recovery still replays it. A single-source chunk keeps its full material; a mixed-source chunk keeps all source pairs when the rendered block fits the content budget, otherwise it gets one relevant evidence window per concept with full sources still reachable through the run-wide SourceIndex tools (`search_sources` / `read_source_window`). Concept page-cache identity remains the concept payload (normalized as an order-independent identity for list fields) plus the concept's own source texts, so packing or extraction-list reordering cannot invalidate cached pages; raw-hash entries from the first source-local release migrate on hit.

**Consequences:** Fully cached runs open zero generation sessions; a small change among a large corpus opens only as many sessions as the remaining concepts and material budget require. The raw pool still keeps its deterministic merge order; new raw concepts joining an existing cluster legitimately change that cluster's payload and regenerate its page.

### Decision: Concept-merge clusters are reviewed by the decision model before they merge

**Date:** Dec 29, 2026

**Context:** The pool-wide reduction budget is gone (superseded by local caps and the collapse-share / stability fallbacks), and what remains is the question similarity alone cannot answer: a complete-linkage cluster groups entries by embedding similarity, but similarity does not separate a rename family from neighbouring concepts in the same domain - and a wrong merge destroys a page while a missed duplicate leaves two. The user decisions behind the layer: decision-model calls are cheap and fast (30+ per compile are fine), fewer/coarser categories are preferred, and no hidden calibration state is kept.

**Decision:** An A1 judge layer sits between the fallback checks and the merge plan. When `[decision]` is configured (a resolved model) and `concept_merge_review_clusters` is not opted out, every cluster with at least `concept_merge_review_min_size` concepts - largest first, up to `concept_merge_review_max_clusters` - is asked by `decide_concept_cluster` (dedicated `ConceptClusterDecision.one_page` question) whether its entries, each with name, type and FULL definition, should share one coarse page as one topic family - alternative names, acronyms and expansions, synonyms, renames, or closely related variants and aspects of the same concept; fewer, coarser categories are preferred and the answer is no only for clearly different topics (the pairwise identity question made the decision model reject every topical cluster). An accepted cluster merges as usual; the local caps may still split it pairwise. A rejected cluster's members stay separate (`vetoed`, guard `decision_model`); an unavailable verdict fails closed exactly like a rejection, with one aggregated WARNING naming the count. Verdicts are cached in the `decision` layer under the cluster's own prompt identity - accepted and rejected alike - and one INFO per pass reports the judged/accepted/rejected/unavailable counts. The review runs only on the embedding path, after borderline-pair adjudication and after the collapse-share/stability checks: a fallback pass already said the threshold misfired, and there is nothing to judge there.

**Consequences:** One call covers a whole cluster instead of every pair inside it, and the grammar carries one narrow answer per request. Clearly different topics go to "no" and closely related entries are grouped under the coarse-category policy; the failure mode of the judge is at worst one over-coarse page, never silent loss (originals stay in the step store). A run without a decision model is unchanged: the review is skipped and the caps and fallbacks decide. The verdicts are durable data - a re-run over the same pool pays nothing, and an edited prompt misses.

## Periodic progress snapshots during generation (2026-12)

### Decision: Write a partial progress snapshot on a unit/time cadence; resume remains step-store-only

**Date:** Dec 29, 2026

**Context:** Generation assembles `CompiledWiki` in memory and writes the `compiled` snapshot only after every unit finishes. A crash or kill during a long run therefore left no loadable graph on disk - only step-store transcripts for replay - so there was no way to inspect how far the run got or open the pages produced so far without resuming.

**Decision:** Generation writes a partial `progress` snapshot (`WIKI_SNAPSHOT_PROGRESS` in `.kompend/kompend.db`, a distinct `wiki_snapshot.kind` so the `last` and `compiled` readers are unchanged) from `ProgressSnapshotter` in `compilation/flows/generation/snapshots.py`, called synchronously from the generation loop when a unit resolves. Cadence is `compile.budget.progress_snapshot_units` completed units or `compile.budget.progress_snapshot_minutes` since the last write, checked at unit completion; each trigger can be `0` to disable it and both `0` disable periodic snapshots. Metadata uses dedicated `MetadataField` keys: partial marker, units completed/total (completed plus still pending), pages done, and write timestamp. The cadence and O(pages) JSON serialization cost are logged once at INFO per run. A write failure (`OSError`/`sqlite3.Error`) logs one WARNING and disables further progress snapshots for that run; it never fails generation. The snapshot is inspection/crash-recovery observability only: resume continues to use the step-store transcripts, and the `compiled` snapshot remains the single complete tier-handoff artifact.

**Consequences:** A crash leaves a loadable partial wiki that names its progress without changing resume authority or final-output equivalence; resuming still replays finished units from the step store and produces the same final wiki as an uninterrupted run. Snapshot writes add an O(pages) serialization per trigger on the generation thread; the default cadence (5 units / 5 minutes) bounds that cost. Only `last` and `compiled` remain load inputs; nothing seeds generation from `progress`.

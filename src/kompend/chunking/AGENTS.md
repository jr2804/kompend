# DOX — kompend.chunking

<!-- on entry: loaded when agent enters src/kompend/chunking -->
<!-- parent: ../../../AGENTS.md | .agents/POLICIES.md, .agents/CODE.md, .agents/FILES.md, .agents/CHECKS.md -->

## Purpose

Tier 2 chunking — split parsed documents into sized ``ChunkTree`` based on
each model's auto-detected context window. Atomic elements are never split.

## Ownership

- ``src/kompend/chunking/`` — chunk tree construction, extractors, contextual enrichment

## Modules

| Module | Contents |
|--------|----------|
| ``hierarchical.py`` | ``ChunkTreeBuilder`` — hierarchical chunking from ``ParsedDocument`` |
| ``errors.py`` | ``ChunkingError`` — the splitter could not split a section |
| ``extractors.py`` | ``ContentExtractors`` — per-element-type extraction helpers |
| ``summarizer.py`` | ``NodeSummarizer`` — bottom-up node summaries via ``SummarizerAgent`` or the agentic summarizer session; adaptive request-window sizing plus per-node/session-rate progress; ``SummarizerSessionPolicy`` (batch size, stall retries), ``SummarizerContentPolicy`` (content chars, window chars, target chars, skip-single-child); optional planning stage (``TraversalMode.AUTO`` + ``TraversalPlanner``: plan top-down per level, summarize the planned set, SKIP branches inherit the nearest ancestor summary) |
| ``contextual.py`` | ``ContextualEnricher`` — prepend situating context to chunks before embedding |
| ``outline.py`` | ``OutlineNode`` / ``build_outline`` — LLM-free structural outline (sizes, kinds, preview) for decision-model traversal planning; ``outline_to_prompt`` renders it with exact ``len`` accounting |

## Rules

- Import: ``from kompend.chunking.hierarchical import ChunkTreeBuilder``.
- Chunk boundaries respect element types: heading-delimited sections and
  ``ATOMIC_TYPES`` (tables, code blocks, display equations) are never split.
  A single-line formula is an inline symbol, not a display equation: it joins
  the text run instead of flushing the buffer into a one-symbol chunk (run
  8c05bd11: 11 926 formula elements turned one docx into 26 886 nodes,
  25 642 leaves at a median of 28 characters and a 28.7 MB chunk cache;
  joining them gave 3 639 nodes, 2 395 leaves at a median of 461 characters
  and 6.1 MB). Only a multi-line or ``\begin{...}`` formula keeps its atomic
  leaf and its ``StructuredEquation``.
- The chunk cache identity carries ``CHUNKER_RULE`` from
  ``src/kompend/chunking/hierarchical.py`` next to the source hash and the
  effective chunk size. Bump it whenever a change alters the tree a given
  document produces, or the old trees are served against the new rule.
- A section the splitter cannot split raises ``ChunkingError`` naming the
  tokenizer and chunk size, with the splitter's own error as ``__cause__``.
  It is never returned unsplit: an oversized section would then be embedded
  and searched as if chunking had worked. An *empty* result from a successful
  split is a different case and still yields the section unchanged.
- Context-window size comes from ``discover_context_window()`` — not hardcoded.
- Tags from ``ParsedDocument.metadata["tags"]`` propagate through ``ChunkTree``.
- ``NodeSummarizer`` runs agentic summaries in bounded batches
  (``SummarizerSessionPolicy`` from ``budget.summary_session_batch_size``,
  ``budget.summary_session_stall_retries`` and
  ``budget.summary_recovery_sessions``). A session that exhausts its request
  budget or records nothing for its own payload defers only its batch: the rest
  of the tree continues, stalled batches are retried per the policy, and
  summaries written for ids outside the payload never count as progress.
- Node content is **windowed, never truncated**: content longer than the
  payload window ``budget.summary_window_chars`` is summarised in several
  windows inside one session. The default ``0`` derives the window from the
  same model-safe payload budget used by the session; a positive value remains
  an explicit override, clamped to that budget because one window has to fit
  one request. The per-node summary is the join of its window
  summaries; window ids carry a ``#wN`` suffix, a single-window node keeps its
  plain id.
- An agentic payload carries at most ``SummarizerSessionPolicy.payload_chars``
  characters of node content (from ``ContextWindow.input_budget``). Windows that
  do not fit stay pending, so the next session asks them - the bound splits a
  request, it never drops a window.
- A derived window (``compile.budget.summary_window_chars = 0``) is half the
  payload budget, so a request keeps room for reasoning and for the answer.
  A window that fills the whole request leaves the model nothing but the
  prompt (run 9df83a8a: ~74k tokens of content in a 90k window, 25-35
  minutes per request, nothing returned).
- A session that runs out of turns while the batch is already one node shrinks
  the **window** instead of the batch (`policy.window_chars`, halving toward
  ``payload_chars // 8``). A node larger than what the model can usefully hold
  makes every request fight its own history - run da2070aa spent 16 turns in
  17 s per node with no summary. The shrink is skipped when the payload cannot
  be re-split (it would be re-asked byte for byte); at the floor the node is
  left unsummarized and the tail warning names it. A provider rejection for
  the answer's length counts as oversize, so it takes the same shrink path;
  the log names the answer window as the cause instead of claiming the
  payload exceeded the input window.
- A halved batch limit is restored after ``budget.summary_recovery_sessions``
  consecutive successful sessions (default 3; ``0`` keeps it halved): it
  climbs one step per recovery, up to the configured limit. A failed session
  resets the count. The payload budget stays where the provider pushed it - a
  refusal is about bytes. A limit that only shrinks makes one oversized node
  the run's speed for the rest of the tree (run 9df83a8a: 246 of 942 nodes in
  5h 30m).
- At the split floor the chain of ``compile.llm.fallback_chain`` is asked for
  the payload once, in the configured order, before a node is given up on.
  The agent's own failover does not cover this case: it fails over on a
  failed model call, while a refused payload is raised after the response
  (run 9df83a8a: 11 nodes dropped at 25-35 minutes each). A summary a
  fallback model wrote is stored under that model, and the cache lookup
  spans the whole chain, so the work is not asked twice.
- The nodes without a summary are a ledger row, not a log line:
  ``ReasonCode.UNSUMMARIZED_NODES`` with the node ids in the detail, so the
  gap can be listed and a later run pointed at exactly those nodes.
- The pipeline builds the **direct** summarizer
  (`make_summarizer_agent(direct=True)` -> `DirectSummarizerAgent`): every
  payload window is one request whose prompt already carries the section, and
  the answer is that window's summary. No tool protocol, no per-node turn
  budget, one summary per request. Measured on a reference tree (a local 35B model,
  same 7 128-character window): 33 s / 679 summary characters against 145 s /
  411 characters of acknowledgement through `next_node`/`summarize_node`
  (run 47ecb878: 109 tool sessions, 8 nodes left unsummarized). A window that
  still fails returns its failure to the same split path, and the windows the
  batch already answered are kept. The direct agent carries no notebook
  capability: `compile.llm.agent_memory` and `memory_store` no longer reach
  the pipeline's summarizer, only the tool session.
- The tool session (`make_summarizer_agent(...)` without `direct=True`)
  remains for probes and models that batch well. A one-window payload hands
  its content over in the prompt and accepts the answer: the model either
  calls ``summarize_node()`` or replies in prose, and the prose becomes that
  window's summary. This is the floor's last resort -
  run e14d5525 lost nine nodes there to models that kept calling
  ``next_node()`` for a window they already had. ``next_node()`` therefore
  serves each window once per session, stops the unnamed walk once everything
  is delivered, and accepts the optional ``node_id`` a model passes by analogy
  with ``summarize_node()`` (three rejected calls fail the run with "exceeded
  max retries").
- A session that dies on an agent error is retried once with a fresh
  conversation before its payload loses a stall strike (run 2026-11-29:
  ``Tool 'write_memory' exceeded max retries count of 3`` killed ten-node
  batches). A budget or size failure is a property of the payload and is
  returned at once; only a second error reaches the usual strike. The system
  prompt names ``next_node``/``summarize_node`` as the only tools the task
  uses, so the notebook tools the harness registers stay out of the way.
- Progress is counted by eligible summary nodes, not by documents or agent
  turns. ``NodeSummarizer.on_progress`` reports completed/total nodes, how
  many of them the cache answered, and measured sessions/min; the pipeline
  aggregates offsets across trees so a large tree contributes
  proportionally more of the bar. The cached share keeps a mostly-cached
  phase from reading as a full re-run.
- The summarizer's numbers live in ``compile.budget`` only:
  ``SummarizerContentPolicy.from_config(budget, payload_chars=...)`` and
  ``SummarizerSessionPolicy`` carry them into the summarizer. Never repeat a
  budget number as a default in this module — a default there silently
  overrides the config.
- A budget-exhausted session names its loop: every tool call increments
  ``SummarizerDeps.turns``, and a session that burns its turns in under
  ``_FAST_BUDGET_EXHAUSTION_S`` (30 s) logs the histogram — a fast burn is a
  repeated call, not a long generation (run da2070aa: 16 turns, 17 s, one
  node, no summary).
- Traversal planning consults only summarizable children: leaves inline
  into their parent, single-child wrappers are descended through without
  a verdict (bead ``knox-hh2u``). The consulted set equals the summarizable
  set.

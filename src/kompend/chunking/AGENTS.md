# DOX — kompend.chunking

<!-- on entry: loaded when agent enters src/kompend/chunking -->
<!-- parent: ../../../AGENTS.md | .agents/POLICIES.md, .agents/CODE.md, .agents/FILES.md, .agents/CHECKS.md -->

## Purpose

Tier 2 chunking — split parsed documents into sized ``ChunkTree`` based on
each model's auto-detected context window. Atomic elements are never split.

## Ownership

- ``src/kompend/chunking/`` — chunk tree construction, extractors

## Modules

| Module | Contents |
|--------|----------|
| ``hierarchical.py`` | ``ChunkTreeBuilder`` — hierarchical chunking from ``ParsedDocument`` |
| ``errors.py`` | ``ChunkingError`` — the splitter could not split a section |
| ``extractors.py`` | ``ContentExtractors`` — per-element-type extraction helpers |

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
  document produces (or its serialized shape), or the old trees are served
  against the new rule. ``CHUNK_TREE_CACHE_VERSION`` (``core/models/trees.py``)
  is 3; a version mismatch raises in ``ChunkTree.from_dict``.
- A section the splitter cannot split raises ``ChunkingError`` naming the
  tokenizer and chunk size, with the splitter's own error as ``__cause__``.
  It is never returned unsplit: an oversized section would then be embedded
  and searched as if chunking had worked. An *empty* result from a successful
  split is a different case and still yields the section unchanged.
- Context-window size comes from ``discover_context_window()`` — not hardcoded.
- Tags from ``ParsedDocument.metadata["tags"]`` propagate through ``ChunkTree``.
- Leaves carry content (prose ``chunk`` or ``structured``); internal nodes
  group headings and carry no content of their own. Extraction input is built
  from the leaves (``build_tree_texts`` in
  ``compilation/flows/assembly.py``) — there is no tree summarization stack
  and no chunk-tree strategy field.

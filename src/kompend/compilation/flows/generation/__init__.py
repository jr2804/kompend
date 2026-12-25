"""Generation flow package for the two-phase compiler.

``flow`` owns the orchestration and the pass loop; the sibling modules own
segment planning, request accounting, prompt assembly and page writing.
"""

from __future__ import annotations

from kompend.compilation.flows.generation.budget import (
    _agentic_budget,
    _known_titles_windows,
)
from kompend.compilation.flows.generation.flow import (
    gen_cache_deps,
    generate_all_pages_agentic,
    generation_detail,
    prepare_concepts,
    run_generation,
    run_generation_resumable,
)
from kompend.compilation.flows.generation.prompt import (
    _categories_block,
    build_known_titles,
)
from kompend.compilation.flows.generation.segments import (
    _consult_loop2,
    _format_uncovered_concepts,
    _SegmentUnit,
    prepare_source_segments,
)
from kompend.compilation.flows.generation.writer import (
    _allowed_kind,
    _resolve_page_kind,
    _sanitize_entity_type,
    assemble_wiki,
    drop_placeholder_pages,
    drop_unnameable_concepts,
    learn_wikilink_aliases,
)
from kompend.compilation.page_gate import PlaceholderMarker, PlaceholderPageError, _placeholder_reasons

__all__ = [
    "PlaceholderMarker",
    "PlaceholderPageError",
    "_SegmentUnit",
    "_agentic_budget",
    "_allowed_kind",
    "_categories_block",
    "_consult_loop2",
    "_format_uncovered_concepts",
    "_known_titles_windows",
    "_placeholder_reasons",
    "_resolve_page_kind",
    "_sanitize_entity_type",
    "assemble_wiki",
    "build_known_titles",
    "drop_placeholder_pages",
    "drop_unnameable_concepts",
    "gen_cache_deps",
    "generate_all_pages_agentic",
    "generation_detail",
    "learn_wikilink_aliases",
    "prepare_concepts",
    "prepare_source_segments",
    "run_generation",
    "run_generation_resumable",
]

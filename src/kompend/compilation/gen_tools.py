"""PydanticAI Tool factories for agentic generation.

Provides ``build_gen_tools()`` which returns the tools an agentic
generation agent needs:

- ``read_segment(offset)`` — returns one window of the source segment content on demand.
- ``search_sources(query)`` — names the sources of this run that mention a
  query, with the offset of the match inside each one.
- ``read_source_window(stem, offset)`` — serves any source in windows that
  name the next offset, so a source named by a search is read in full.
- ``fetch_concepts(limit)`` — returns the next batch of unassigned concepts
  for this caller from the shared :class:`ConceptBroker`.
- ``list_known_titles(offset)`` — returns the next window of canonical page
  titles the model may link to; the list grows with the corpus, so it is
  served in windows rather than cut down to the head.

All tools access their data through ``RunContext[ToolGenerationDeps]`` so
no closure-captured state is needed.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any, Final

from pydantic_ai import ModelRetry, RunContext, Tool
from pydantic_ai.messages import ModelMessage, ModelResponse

from kompend.agents.types import ResearchRefusal, ToolGenerationDeps
from kompend.compilation.concept_keys import normalize_concept_key
from kompend.compilation.page_gate import _placeholder_reasons
from kompend.compilation.schema import GenerationPage
from kompend.core.config._configs import LlmDataFormat
from kompend.core.templates import get_template_loader
from kompend.llm.format import encode_for_llm
from kompend.logging import get_logger

#: Search hits one ``search_sources()`` reply carries. A hit is a preview plus
#: an offset, so the cap bounds the reply, not the reachable text.
MAX_SEARCH_HITS: int = 20
#: Stems named in an "unknown source" reply before the count replaces the list.
_LISTED_STEMS: Final[int] = 20

#: What a research tool answers once the pass's research budget is spent.
_RESEARCH_SPENT_TEMPLATE: Final[str] = "compilation/generation_research_spent.md.j2"
#: What it answers when the turn already made its research call.
_RESEARCH_TURN_TEMPLATE: Final[str] = "compilation/generation_research_turn_limit.md.j2"
#: save_page replies and validation retries (model-facing text lives in templates).
_PAGE_MISSING_TITLE_TEMPLATE: Final[str] = "compilation/generation_save_page_missing_title.md.j2"
_PAGE_REJECTED_TEMPLATE: Final[str] = "compilation/generation_save_page_rejected.md.j2"
_PAGE_UPDATED_TEMPLATE: Final[str] = "compilation/generation_save_page_updated.md.j2"
_PAGE_SAVED_TEMPLATE: Final[str] = "compilation/generation_save_page_saved.md.j2"

_loader = get_template_loader()
logger = get_logger(__name__)


def build_gen_tools() -> list[Tool[ToolGenerationDeps]]:
    """Return the list of PydanticAI Tool objects for agentic generation."""
    return [
        Tool(read_segment),
        Tool(save_page),
        Tool(search_sources),
        Tool(read_source_window),
        Tool(fetch_concepts),
        Tool(list_known_titles),
    ]


async def read_segment(ctx: RunContext[ToolGenerationDeps], offset: int = 0) -> str:
    """Return one window of the source segment content.

    Args:
        ctx: Runtime context providing the source content via deps.
        offset: Character offset to start the window at; omit for the first.

    The segment is longer than one request may carry, so it is served in
    windows: the reply names the next offset. Read the windows you need;
    the full text stays reachable, nothing is dropped.
    """
    text = ctx.deps.source_content
    limit = ctx.deps.source_window_chars
    if limit <= 0 or len(text) <= limit:
        return text
    start = max(0, offset)
    if start >= len(text):
        return ""
    window = text[start : start + limit]
    # Carry the nearest source heading so a later window still says which
    # source it belongs to; the heading is not counted in the offset.
    heading = _segment_heading(text, start)
    body = f"{heading}\n{window}" if heading else window
    next_offset = start + len(window)
    if next_offset >= len(text):
        return body
    return f"{body}\n\n[end of window — {next_offset} of {len(text)} characters read; call read_segment(offset={next_offset}) for the rest]"


def _segment_heading(text: str, start: int) -> str:
    """The nearest ``### source`` line before *start*, or an empty string."""
    if start <= 0:
        return ""
    index = text.rfind("### ", 0, start)
    if index < 0:
        return ""
    end = text.find("\n", index)
    return text[index:end] if end >= 0 else ""


async def save_page(
    ctx: RunContext[ToolGenerationDeps],
    title: str,
    content: str,
    provenance: list[str] | None = None,
    related: list[str] | None = None,
    kind: str = "concept",
    slug: str = "",
) -> str:
    """Submit one finished wiki page immediately.

    A page is validated as soon as it is submitted: empty provenance, filler
    body text or an unusable title raises ModelRetry for this page only, while
    pages already saved in the session remain valid. Call once per page; the
    final result can be {"pages": []} after all pages are saved.
    """
    page = GenerationPage(
        title=title.strip(),
        slug=slug.strip(),
        content=content,
        provenance=[str(p).strip() for p in (provenance or []) if str(p).strip()],
        related=[str(r).strip() for r in (related or []) if str(r).strip()],
        kind=kind or "concept",
    )
    if not page.title:
        raise ModelRetry(_loader.render(_PAGE_MISSING_TITLE_TEMPLATE))
    reasons = _placeholder_reasons(page)
    if reasons:
        raise ModelRetry(_loader.render(_PAGE_REJECTED_TEMPLATE, title=page.title, reasons="; ".join(reasons)))
    key = normalize_concept_key(page.title)
    for idx, existing in enumerate(ctx.deps.saved_pages):
        if normalize_concept_key(existing.title) == key:
            ctx.deps.saved_pages[idx] = page
            return _loader.render(_PAGE_UPDATED_TEMPLATE, title=page.title)
    ctx.deps.saved_pages.append(page)
    return _loader.render(
        _PAGE_SAVED_TEMPLATE,
        title=page.title,
        chars=len(page.content),
    )


async def search_sources(
    ctx: RunContext[ToolGenerationDeps],
    query: str,
    k: int = 6,
) -> str:
    """Find the sources of this run that mention *query*.

    Args:
        ctx: Runtime context providing the source index via deps.
        query: Words to look for — names, acronyms, technical terms.
        k: Maximum number of sources to return (default 6, max 20).

    Each hit names a source, the offset where its preview starts, and the
    preview itself. Read on from there with **read_source_window(stem,
    offset)** — the preview is a window into the match, not the whole of it.
    Use this when a concept's page needs material from a source outside your
    segment; the segment content stays the primary source of truth. Research
    is bounded: once this pass has spent its research budget, the tool says
    so instead of searching.
    """
    redirect = _charge_research(ctx)
    if redirect is not None:
        return redirect
    index = ctx.deps.source_index
    if index is None:
        return "Source search is not available in this run — work from the segment content."
    # search() is synchronous and may call an embedding or judge endpoint;
    # hopping to a worker thread keeps that off the event loop driving the
    # generation agent (and lets the judge's sync entry point run legally).
    hits = await asyncio.to_thread(index.search, query, k=max(1, min(k, MAX_SEARCH_HITS)))
    if not hits:
        return f"No source of this run mentions {query!r}."
    lines = [f"{len(hits)} source(s) match {query!r}:"]
    for hit in hits:
        lines.append(f"- {hit.stem} — preview at offset {hit.offset} of {hit.total_chars} characters (score {hit.score:.2f}):\n  {hit.snippet}")
    lines.append("Call read_source_window(stem, offset) to read any of them in full.")
    return "\n".join(lines)


async def read_source_window(
    ctx: RunContext[ToolGenerationDeps],
    stem: str,
    offset: int = 0,
) -> str:
    """Return a window of the source named *stem*.

    Args:
        ctx: Runtime context providing the source index via deps.
        stem: Source label, as named by ``search_sources()``.
        offset: Character offset to start from (the reply names the next one).

    A source is longer than one call may carry, so it is served in windows
    of one segment window — the size the flow derives from the request
    budget for ``read_segment``, not a fixed character count — and the reply
    names the offset of the next window; read it to get the rest. Nothing is
    dropped: the size of a window shortens one reply, never the source.
    Reading another source is research, bounded per pass like
    ``search_sources()``.
    """
    redirect = _charge_research(ctx)
    if redirect is not None:
        return redirect
    index = ctx.deps.source_index
    if index is None:
        return "Source reading is not available in this run — work from the segment content."
    window_chars = ctx.deps.source_window_chars or None
    window, next_offset = index.read_window(stem, max(0, offset), limit=window_chars)
    if not window:
        known = index.stems()
        listing = ", ".join(known) if len(known) <= _LISTED_STEMS else f"{len(known)} sources — call search_sources(query) to find one"
        return f"Unknown source {stem!r} (or the offset is past its end). Sources: {listing}"
    total = index.total_chars(stem)
    if next_offset >= total:
        return window
    return f'{window}\n\n[end of window — {next_offset} of {total} characters read; call read_source_window(stem="{stem}", offset={next_offset}) for the rest]'


def _charge_research(ctx: RunContext[ToolGenerationDeps]) -> str | None:
    """Charge this turn's corpus-wide research; the redirect once it is spent.

    Research is how a page finds material outside its segment, and also how a
    pass dies with no page: a model that keeps searching spends its whole
    request budget on it (run bc53b419 — every pass that researched past
    three quarters of its budget wrote nothing, and the 15 such passes cost
    61 requests each). The pass's budget is a share of its request budget
    (``compile.budget.generation_research_share``), armed by the flow, and a
    turn is charged once however many research calls it makes. Once it is
    spent the tool answers with the redirect instead of searching, so the
    requests that remain go into the pages.
    """
    budget = ctx.deps.research_budget
    if budget is None:
        return None
    refusal = budget.charge(_turn_index(ctx.messages))
    if refusal is None:
        return None
    if refusal is ResearchRefusal.TURN_CALLS:
        # Not a log line of its own: the turn already got its window, and the
        # model reads the redirect in the tool result.
        return _loader.render(_RESEARCH_TURN_TEMPLATE, calls=budget.calls_per_turn)
    # Once per pass at INFO - it is the line an operator tunes the share by -
    # and at DEBUG for a model that keeps asking afterwards.
    log = logger.info if budget.refused_turns == 1 else logger.debug
    log(
        "Generation research budget spent after %d turn(s) - search_sources and read_source_window now redirect to writing",
        budget.limit,
    )
    return _loader.render(_RESEARCH_SPENT_TEMPLATE, limit=budget.limit)


def _turn_index(messages: Sequence[ModelMessage]) -> int:
    """How many model responses the conversation holds: the turn a call belongs to."""
    return sum(1 for message in messages if isinstance(message, ModelResponse))


async def list_known_titles(
    ctx: RunContext[ToolGenerationDeps],
    offset: int = 0,
) -> str:
    """Return a window of the canonical page titles you may link to.

    Args:
        ctx: Runtime context providing the title list via deps.
        offset: Index of the first title to return (the reply names the
            offset of the next window).

    The list grows with the corpus — every concept name plus the previous
    compile's learned aliases — so it is served in windows of
    ``deps.known_titles_page_chars`` characters. Nothing is dropped: the
    prompt inlines only the head, and this tool reaches the rest.
    """
    titles = ctx.deps.known_titles
    total = len(titles)
    if not total:
        return "No canonical page titles are known for this compile."
    start = max(0, min(offset, total))
    if start >= total:
        return f"[end of known titles — all {total} titles have been listed]"
    limit = ctx.deps.known_titles_page_chars
    window: list[str] = []
    used = 0
    for title in titles[start:]:
        line = f"- {title}\n"
        if window and limit > 0 and used + len(line) > limit:
            break
        window.append(line)
        used += len(line)
    end = start + len(window)
    body = f"Canonical page titles ({start + 1}-{end} of {total}):\n{''.join(window)}"
    if end >= total:
        return body
    return f"{body}[end of window — call list_known_titles(offset={end}) for the next {total - end}]"


async def fetch_concepts(
    ctx: RunContext[ToolGenerationDeps],
    limit: int = 10,
) -> str:
    """Fetch the next batch of unassigned concepts for this agent.

    Args:
        ctx: Runtime context providing the concept broker via deps.
        limit: Maximum number of concepts to return (default 10, max 20).

    Returns:
        A JSON-encoded list of concept dicts, or ``[]`` when all
        concepts for this segment have been exhausted.
    """
    broker = ctx.deps.concept_broker
    if broker is None:
        return "[]"
    batch: list[dict[str, Any]] = broker.fetch(ctx.deps.source_id, limit=max(limit, 1))
    if not batch:
        return "[]"
    if ctx.deps.evidence_by_concept:
        enriched: list[dict[str, Any]] = []
        for concept in batch:
            context = ctx.deps.evidence_by_concept.get(normalize_concept_key(str(concept.get("name", ""))))
            enriched.append({**concept, "context": context} if context else concept)
        return encode_for_llm(enriched, LlmDataFormat.JSON)
    return encode_for_llm(batch, LlmDataFormat.JSON)

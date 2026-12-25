"""Leaf-node dependency types for kompend PydanticAI agents.

These types are kept in a separate module to break circular imports
between the agents package and the compilation pipeline.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, NotRequired, Protocol, TypedDict

from kompend.compilation.schema import GenerationPage
from kompend.core.config._configs import LlmDataFormat
from kompend.core.models import ImageRef


class ResearchRefusal(StrEnum):
    """Why a research call was answered with a redirect instead of running."""

    #: The pass spent its research turns.
    TURN_BUDGET = "turn-budget"
    #: The turn already made as many calls as one turn may make.
    TURN_CALLS = "turn-calls"


@dataclass
class PipelineAgentDeps:
    """Runtime context shared by all pipeline agents.

    Attributes:
        text: The source content the agent is operating on. For
            extraction this is the raw chunk text; for generation it
            would be the concept batch; etc. Each agent decides how
            to use it.
        source_id: Stable identifier for the source (file path stem,
            URL, etc.) used for provenance and logging. Does not need
            to be a Path — plain string is fine.
        extra_context: Optional structured context string injected
            as a system message before the user prompt (used by the
            AGENTIC extraction strategy to inject the memory digest).
            Empty by default; ignored by non-agentic strategies.
    """

    text: str
    source_id: str
    extra_context: str = ""


@dataclass
class BaseGenerationDeps:
    """Shared base for all generation-stage runtime contexts.

    Attributes:
        source_id: Provenance / log label for the batch.
        pinned_facts: Facts that must appear in the output (WiCER
            refinement input). Empty list when unused.
        known_titles: Canonical page titles the LLM should use verbatim in
            ``[[wikilinks]]``. Empty list when unknown. The complete list:
            it is never shortened — the prompt inlines only its head
            (``known_titles_prompt``) and the rest is served by the
            ``list_known_titles()`` tool.
        known_titles_prompt: The prefix of ``known_titles`` that fits the
            prompt's share of the window. Its length is the offset that
            loads the next window through ``list_known_titles()``.
    """

    source_id: str
    pinned_facts: list[str] = field(default_factory=list)
    known_titles: list[str] = field(default_factory=list)
    known_titles_prompt: list[str] = field(default_factory=list)


@dataclass
class ResearchBudget:
    """Corpus-wide research one generation pass may spend, counted in turns.

    A *turn* is one model response, however many ``search_sources`` /
    ``read_source_window`` calls it makes: parallel reads in one turn cost
    one, so the bound measures what actually spends the request budget. A
    pass is identified by its position in the conversation (how many model
    responses precede the call), so a compaction that shortens the history
    reads as a new turn and is charged, never refunded. The generation flow
    arms a fresh budget per pass from the pass's request budget times
    ``compile.budget.generation_research_share``.

    ``calls_per_turn`` bounds one turn separately, because a turn's results
    arrive as ONE message: a model batching five windows creates a ~41k-token
    message that compaction can never shrink below the window (run
    8b200b50). A model that wants more than one window per turn spends more
    turns, which the turn allowance already bounds.
    """

    limit: int
    calls_per_turn: int = 1
    _charged: int = 0
    _refused: int = 0
    _turn: int | None = None
    _turn_calls: int = 0
    _allowed: bool = True

    def charge(self, turn: int) -> ResearchRefusal | None:
        """Charge one research call in *turn*; the refusal, or ``None``.

        Every call of one turn sees the same turn verdict, so the second
        research call of an exhausted pass is refused too instead of slipping
        through because its turn was already seen.
        """
        if turn != self._turn:
            self._turn = turn
            self._turn_calls = 0
            self._allowed = self._charged < self.limit
            if self._allowed:
                self._charged += 1
            else:
                self._refused += 1
        if not self._allowed:
            return ResearchRefusal.TURN_BUDGET
        self._turn_calls += 1
        if self._turn_calls > self.calls_per_turn:
            return ResearchRefusal.TURN_CALLS
        return None

    @property
    def spent(self) -> int:
        """Turns charged so far."""
        return self._charged

    @property
    def refused_turns(self) -> int:
        """Turns that asked for research after the allowance was spent."""
        return self._refused


@dataclass
class ToolGenerationDeps(BaseGenerationDeps):
    """Runtime context for the agentic generation stage.

    Supports tool-based generation: the agent calls ``fetch_concepts()``
    and ``read_segment()`` tools to discover its work queue.

    Attributes:
        source_content: Full source segment content, loaded via
            the ``read_segment()`` tool on demand.
        known_titles_page_chars: Characters of the ``known_titles`` list
            served per ``list_known_titles()`` call. 0 serves the whole
            list. The agent pages through the titles by passing the offset
            the reply names — no title is dropped.
        source_index: Search over every source of this run, served through
            ``search_sources()`` and ``read_source_window()``. ``None``
            leaves the segment closed — the agent then works from the
            segment content and the concept batches alone.
    """

    source_content: str = ""
    #: Characters served per ``read_segment()`` call. 0 serves the whole
    #: segment; the generation flow sets a window so one tool result never
    #: fills the request on its own.
    source_window_chars: int = 0
    categories: str = ""  # rendered extra-category instructions
    concept_broker: ConceptBrokerProtocol | None = None
    known_titles_page_chars: int = 0
    source_index: SourceSearchProtocol | None = None
    #: Corpus-wide research this pass may still do (``None``: unbounded).
    #: ``search_sources()`` and ``read_source_window()`` charge it and answer
    #: with a redirect once it is spent; ``read_segment()`` never does.
    research_budget: ResearchBudget | None = None
    #: Pages submitted one at a time through ``save_page()``. The flow absorbs
    #: them together with any final-result pages; valid saved pages survive a
    #: later failure/retry.
    saved_pages: list[GenerationPage] = field(default_factory=list)
    #: Normalized concept name -> compact evidence pack (definition + relevant
    #: source passages) built deterministically by the generation flow.
    evidence_by_concept: dict[str, str] = field(default_factory=dict)


@dataclass
class RemediationPageResult:
    """A generated wiki page returned by the agentic remediation agent.

    Submitted via ``deps.pages.append()`` by the ``save_page`` tool.
    """

    name: str
    content: str


@dataclass
class RemediationDeps:
    """Runtime context for the agentic remediation agent.

    The agent discovers its work queue via the ``fetch_gaps()`` tool and
    submits finished pages via ``save_page()`` (collected on ``pages``)
    or declines a gap via ``mark_unfixable(name, reason)``.

    Attributes:
        gaps: Broker over coverage-gap concepts matched to cached
            extraction buckets.
        source_id: Provenance / log label for the remediation run.
        dry_run: When ``True``, the caller records would-be actions
            instead of writing nodes.
        pages: Pages submitted via ``save_page()`` — populated by the
            tools during the run; the caller applies them afterwards.
    """

    gaps: GapBrokerProtocol
    source_id: str = "remediation"
    dry_run: bool = False
    pages: list[RemediationPageResult] = field(default_factory=list)


@dataclass
class OverviewDeps:
    """Runtime context for the agentic overview-synthesis agent.

    The agent lists pages via ``list_pages()``, reads full content via
    ``read_page()``, and submits the final overview via ``save_overview()``.

    Attributes:
        pages: Ordered list of page summaries (slug, title, content).
        source_id: Provenance / log label for the overview run.
        overview: The submitted overview text, populated by the
            ``save_overview`` tool.
    """

    pages: list[OverviewPage]
    source_id: str = "overview"
    overview: str = ""


@dataclass
class OverviewPage:
    """A single wiki page available to the overview agent."""

    slug: str
    title: str
    content: str


@dataclass
class VerificationVerdict:
    """A single verdict recorded by the agentic verification agent."""

    claim_id: int
    verdict: str  # "supported" | "contradicted" | "unverifiable"
    evidence: str
    sources: list[str] = field(default_factory=list)


@dataclass
class VerificationDeps:
    """Runtime context for the agentic verification agent.

    The agent fetches claims via ``get_claim()``, searches sources via
    ``search_sources()`` and ``read_page()``, and records verdicts via
    ``mark_verified()`` / ``mark_contradicted()`` / ``mark_unverifiable()``.

    Attributes:
        claims: List of claim records (id + text).
        sources: List of source snippet records (slug + text).
        pages: List of wiki page records (slug + content).
        results: Collected verdicts, populated by the mark_* tools.
    """

    claims: list[VerificationClaim]
    sources: list[VerificationSource] = field(default_factory=list)
    pages: list[VerificationPage] = field(default_factory=list)
    results: list[VerificationVerdict] = field(default_factory=list)
    source_id: str = "verification"


@dataclass
class WriteDeps:
    """Runtime context for the agentic write agent.

    The agent pulls source texts on demand via ``read_source()`` /
    ``list_sources()``, retrieves related titles via ``read_related()``,
    and submits the final page via ``save_page()``.

    Attributes:
        page_title: The page title to write.
        source_texts: List of (stem, text) tuples — the full source texts.
        related_titles: List of related wiki page titles.
        page_content: The agent's submitted page content.
        source_char_max: Characters served per ``read_source()`` call.
            0 serves the whole source. The agent pages through a source by
            passing the offset of the next window — no content is dropped.
    """

    page_title: str
    source_texts: list[tuple[str, str]]  # (stem, text)
    related_titles: list[str] = field(default_factory=list)
    page_content: str = ""
    source_id: str = "write"
    source_char_max: int = 0


@dataclass
class ContextChunkDeps:
    """Runtime context for the agentic context-chunk enrichment agent.

    The agent iterates over chunks and enriches each with situating context.
    Final context strings are collected in ``results`` keyed by chunk_id.

    Attributes:
        doc_title: The document title.
        doc_summary: Brief summary of the document (for context injection).
        chunks: List of chunk records (id, heading path, text).
        results: Collected context strings keyed by chunk_id.
        source_id: Identifier for the document being chunked.
    """

    doc_title: str
    doc_summary: str
    chunks: list[ContextChunk]
    results: dict[int, str] = field(default_factory=dict)
    source_id: str = "context_chunk"
    current_chunk: ContextChunk | None = None


@dataclass
class SummarizerDeps:
    """Runtime context for the agentic summarizer agent.

    The agent iterates over internal chunk nodes and writes a summary for each.

    Attributes:
        nodes: List of node records (id, heading path, content).
        results: Collected summaries keyed by node id.
        source_id: Identifier for the tree being summarized.
    """

    nodes: list[SummaryNode]
    results: dict[str, str] = field(default_factory=dict)
    source_id: str = "summarizer"
    current_node: SummaryNode | None = None
    #: Node ids whose content window this conversation already carried.
    #: ``next_node`` hands each window over once; a repeat answers with a
    #: pointer, so a model that peeks through a batch cannot grow the
    #: conversation by a window per request.
    delivered: set[str] = field(default_factory=set)
    #: Tool calls this session has made, by tool name. Diagnostic only: a
    #: session that spends its whole turn budget in seconds is looping, and
    #: the histogram names the call it looped on.
    turns: dict[str, int] = field(default_factory=dict)


@dataclass
class DistillAgentDeps:
    """Runtime context for the agentic distill agent.

    The agent processes multiple tag groups, distilling each into a page.

    Attributes:
        groups: List of group records (tag, notes).
        pages: Collected page records keyed by group tag.
        source_id: Identifier for tracking.
        data_format: Format the group notes are encoded in when a tool
            hands them to the model (``compile.llm.data_format``).
    """

    groups: list[DistillGroup]
    pages: dict[str, DistillPage] = field(default_factory=dict)
    source_id: str = "distill"
    current_group: DistillGroup | None = None
    data_format: LlmDataFormat = LlmDataFormat.JSON


@dataclass
class QueryAgentDeps:
    """Runtime context for the query agent.

    The agent answers from the pre-retrieved ``context`` handed to it in
    the first turn; when the context is insufficient it may investigate
    further via its tools (``search_wiki`` / ``read_page`` / …), which
    operate on ``retriever``. A zero-tool session is one request.

    Attributes:
        question: The original question to answer.
        retriever: Raw wiki retrieval surface the tools call. ``None``
            (no store / store-less caller) means no tools are registered
            and the agent answers from the context alone.
        context: Pre-formatted context block (one entry per search
            result, with title, source, and snippet), rendered into the
            system prompt.
        verbosity: Synthesis verbosity (``brief``, ``standard``,
            ``comprehensive``). Controls answer length.
        sub_questions: List of pre-supplied sub-questions (usually empty —
            the system prompt has the agent decompose the question itself;
            ``results`` is keyed by whatever index ``add_finding`` uses).
        max_sub_questions: Upper bound declared to the model in the prompt.
        tag_groups: Tag filters as an OR-of-ANDs (DNF); empty means no tag
            filter. Pushed down through the retriever by ``search_wiki``.
        attr_filters: Attribute filters as ``(key, value)`` pairs (``value``
            ``None`` = key-presence); all must hold. Pushed down likewise.
        results: Collected answer fragments keyed by sub-question index.
        source_id: Identifier for tracking.
        current_sub_question: The sub-question the agent is currently on.
    """

    question: str
    retriever: QuerySearchProtocol | None = None
    context: str = ""
    verbosity: str = "standard"
    sub_questions: list[str] = field(default_factory=list)
    max_sub_questions: int = 5
    tag_groups: list[list[str]] = field(default_factory=list)
    attr_filters: list[tuple[str, str | None]] = field(default_factory=list)
    results: dict[int, str] = field(default_factory=dict)
    source_id: str = "query"
    current_sub_question: str | None = None


class VerificationClaim(TypedDict):
    """One claim the agentic verification agent may verify."""

    id: int
    text: str


class VerificationSource(TypedDict):
    """One cited source snippet offered as evidence."""

    slug: str
    text: str


class VerificationPage(TypedDict):
    """One wiki page the verifier may read in full."""

    slug: str
    content: str


class ContextChunk(TypedDict):
    """One leaf chunk the agentic context-chunk agent may situate.

    ``id`` is the identity of the live ``ChunkNode`` (``id(leaf)``), so the
    summarizer side and the result mapping agree on the key.
    """

    id: int
    heading_chain: list[str]
    text: str


class SummaryNode(TypedDict):
    """One internal chunk node the agentic summarizer may summarize."""

    id: str
    heading_chain: str
    content: str
    focus: NotRequired[str]


class DistillNote(TypedDict):
    """One captured note inside a distill group."""

    title: str
    content: str
    source: str


class DistillGroup(TypedDict):
    """One tag group the agentic distill agent may distill."""

    tag: str
    notes: list[DistillNote]


class DistillPage(TypedDict, total=False):
    """A distilled page as returned by the model's ``save_page`` call.

    Untrusted model output: every key is optional and only ``title``,
    ``content`` and ``tags`` are read (defensively) by the caller.
    """

    title: str
    content: str
    tags: list[str]


class WikiHitProtocol(Protocol):
    """Minimal wiki-search hit surface.

    Structurally satisfied by :class:`kompend.search.retriever.SearchResult`.
    Declared locally so this leaf module stays free of ``kompend.search``
    imports (importing that package re-enters the agent import cycle).
    """

    article_id: str
    title: str
    content: str
    figures: list[ImageRef]
    """The figures the page shows — the published link plus the caption."""


class QuerySearchProtocol(Protocol):
    """Raw wiki retrieval used by the agentic query tools.

    Implementations return raw hits and raw page bodies; they must NOT
    synthesise answers — that would re-enter the query agent.
    """

    def search(
        self,
        query: str,
        top_k: int,
        *,
        tags_all: Sequence[str] | None = None,
        tags_dnf: Sequence[Sequence[str]] | None = None,
        attributes_all: Sequence[str] | None = None,
        attribute_keys: Sequence[str] | None = None,
    ) -> Sequence[WikiHitProtocol]: ...

    def read_page(self, slug: str) -> str | None: ...


class ConceptBrokerProtocol(Protocol):
    """Minimal broker surface used by the agentic generation tools.

    Declared locally (instead of importing the concrete
    :class:`kompend.compilation.concept_broker.ConceptBroker`) so this leaf
    module keeps zero ``kompend.compilation`` imports — importing any
    submodule of that package triggers ``compilation/__init__``, which
    pulls in ``agents.base`` and re-enters the import cycle.
    """

    def fetch(self, caller_id: str, limit: int = 5) -> list[dict[str, Any]]: ...

    def remaining(self, caller_id: str) -> int: ...


class SourceHitProtocol(Protocol):
    """One source a :class:`SourceSearchProtocol` matched."""

    @property
    def stem(self) -> str: ...

    @property
    def offset(self) -> int: ...

    @property
    def total_chars(self) -> int: ...

    @property
    def score(self) -> float: ...

    @property
    def snippet(self) -> str: ...


class SourceSearchProtocol(Protocol):
    """Minimal source-search surface used by the agentic generation tools.

    Declared locally for the same import-cycle reason as
    :class:`ConceptBrokerProtocol`; the concrete implementation is
    :class:`kompend.compilation.source_search.SourceIndex`.
    """

    def search(self, query: str, k: int = 6) -> Sequence[SourceHitProtocol]: ...

    def read_window(self, stem: str, offset: int = 0, *, limit: int | None = None) -> tuple[str, int]: ...

    def stems(self) -> list[str]: ...

    def total_chars(self, stem: str) -> int: ...


class GapConcept(TypedDict, total=False):
    """One coverage-gap concept bucket handed to the remediation agent.

    The shape :meth:`~kompend.compilation.two_phase.state.ExtractionSet.concept_pages`
    produces, narrowed: a canonical ``name``, the ``sources`` that mention it,
    one ``definition`` per mention, and the ``summaries`` of those sources.
    Every key is optional because a concept extracted from a single source may
    carry no definition or summary yet.
    """

    name: str
    sources: list[str]
    definitions: list[str]
    summaries: list[str]


class GapBrokerProtocol(Protocol):
    """Minimal broker surface used by the agentic remediation tools.

    Mirrors :class:`ConceptBrokerProtocol`'s local-Protocol approach so
    ``agents.types`` stays a zero-``kompend.lint``-import leaf module.
    """

    def fetch(self, caller_id: str, limit: int = 5) -> list[GapConcept]: ...

    def remaining(self) -> int: ...

    def mark_done(self, name: str) -> None: ...

    def mark_unfixable(self, name: str, reason: str) -> None: ...

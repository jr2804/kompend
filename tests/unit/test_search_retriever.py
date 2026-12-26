"""Tests for the search retriever and snippet extraction."""

from __future__ import annotations

import inspect
import logging
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from kompend.agents.query import QueryAgent
from kompend.core.config import DEFAULTS
from kompend.core.models import CompiledWiki, WikiNode
from kompend.core.models.enums import NodeType
from kompend.core.vocab import Verbosity
from kompend.llm.context_window import ContextSource, ContextWindow
from kompend.search.retriever import HybridRetriever, KeywordRetriever, SearchResult, extract_snippet, synthesize_results


class TestExtractSnippet:
    """Snippet extraction picks the window richest in query tokens."""

    def test_finds_query_rich_window(self) -> None:
        # Place the query-rich region after the 60-word fixed window so the
        # algorithm must move best_start forward rather than stay at zero.
        content = "filler " * 70 + "the quick brown fox jumps over the lazy dog. " + "trailing " * 20
        query_tokens = {"fox", "dog", "jumps"}
        snippet = extract_snippet(content, query_tokens, max_chars=200)
        assert "fox" in snippet.lower()
        assert "dog" in snippet.lower()
        assert not snippet.startswith("filler")
        assert snippet.endswith("...")

    def test_fallback_when_no_query_tokens_match(self) -> None:
        content = "Alpha beta gamma delta epsilon."
        snippet = extract_snippet(content, {"xyz", "zzz"}, max_chars=20)
        assert snippet.startswith("Alpha")
        assert snippet.endswith("...")

    def test_respects_max_chars(self) -> None:
        content = "word " * 200
        snippet = extract_snippet(content, {"word"}, max_chars=50)
        assert len(snippet) <= 55  # allow for trailing ellipsis and rsplit
        assert "word" in snippet.lower()


class _FakeVectorStore:
    """In-memory stand-in for ZvecWikiStore in retriever tests."""

    def __init__(self, hits: list[dict[str, Any]] | None = None) -> None:
        self._hits = hits or []
        self.available = True

    def search(
        self,
        query: str,
        top_k: int = 5,
        *,
        tags_all: object = None,
        tags_dnf: object = None,
        attributes_all: object = None,
        attribute_keys: object = None,
    ) -> list[dict[str, Any]]:  # noqa: ARG002
        return self._hits[:top_k]


class TestHybridRetriever:
    """HybridRetriever performs vector-only semantic search."""

    def test_search_wiki_returns_empty_without_vector_store(self) -> None:
        wiki = self._make_wiki()
        retriever = HybridRetriever(wiki)
        results = retriever.search_wiki("alpha", top_k=5)
        assert results == []

    def test_search_wiki_uses_vector_store(self) -> None:
        wiki = self._make_wiki()
        fake = _FakeVectorStore(hits=[{"id": "beta", "score": 0.99, "source_file": "beta.pdf"}])
        retriever = HybridRetriever(wiki, vector_store=fake)
        results = retriever.search_wiki("beta", top_k=5)
        beta = next((r for r in results if r.article_id == "beta"), None)
        assert beta is not None
        assert beta.source_file == "beta.pdf"
        assert "beta" in beta.snippet.lower()

    def test_search_wiki_empty_query_returns_empty(self) -> None:
        wiki = self._make_wiki()
        retriever = HybridRetriever(wiki)
        assert retriever.search_wiki("", top_k=5) == []

    def test_search_wiki_stale_vector_hit_skipped(self) -> None:
        """Issue #24 follow-up: a vector hit whose id is absent from the wiki
        (stale index after recompile/rename) is skipped — the loaded wiki
        is authoritative, stale store state never surfaces.
        """
        wiki = self._make_wiki()
        fake = _FakeVectorStore(hits=[{"id": "removed-page", "score": 0.9}, {"id": "beta", "score": 0.8}])
        retriever = HybridRetriever(wiki, vector_store=fake)
        results = retriever.search_wiki("anything", top_k=5)
        assert [r.article_id for r in results] == ["beta"]

    def test_search_hybrid_vector_only(self) -> None:
        """Verify hybrid search returns vector results."""
        wiki = self._make_wiki()
        fake_vector = _FakeVectorStore(hits=[{"id": "beta", "score": 0.95, "source_file": "beta.pdf"}])
        retriever = HybridRetriever(wiki, vector_store=fake_vector)
        results = retriever.search_hybrid("beta", top_k=5)

        assert any(r.article_id == "beta" for r in results)

    def test_graph_expansion_adds_related_nodes(self) -> None:
        """Verify graph expansion follows edges and adds related nodes with decayed score."""
        wiki = self._make_wiki_with_edges()
        fake_vector = _FakeVectorStore(hits=[{"id": "alpha", "score": 1.0}])
        retriever = HybridRetriever(wiki, vector_store=fake_vector)
        results = retriever.search_hybrid("alpha", top_k=5, expand_graph=True)

        assert any(r.article_id == "alpha" for r in results)
        assert any(r.article_id == "gamma" for r in results)

        alpha_result = next(r for r in results if r.article_id == "alpha")
        gamma_result = next(r for r in results if r.article_id == "gamma")
        assert gamma_result.score <= alpha_result.score * 0.5

    def _make_wiki(self) -> CompiledWiki:
        return CompiledWiki(
            nodes=[
                WikiNode(id="alpha", title="Alpha Page", content="alpha content here", node_type=NodeType.SECTION),
                WikiNode(id="beta", title="Beta Page", content="beta content here", node_type=NodeType.SECTION),
            ],
            edges=[],
            toc=[],
        )

    def _make_wiki_with_edges(self) -> CompiledWiki:
        return CompiledWiki(
            nodes=[
                WikiNode(id="alpha", title="Alpha Page", content="alpha content here", node_type=NodeType.SECTION),
                WikiNode(id="beta", title="Beta Page", content="beta content here", node_type=NodeType.SECTION),
                WikiNode(id="gamma", title="Gamma Page", content="gamma related content", node_type=NodeType.SECTION),
            ],
            edges=[
                {"source": "alpha", "target": "gamma", "type": "related_to"},
                {"source": "beta", "target": "alpha", "type": "depends_on"},
            ],
            toc=[],
        )


class _FakeLLMClient:
    """Captures complete() kwargs for synthesis tests."""

    def __init__(self, max_output: int = 4096) -> None:
        self.default_model = "test-model"
        self.context_window = ContextWindow(max_input=8192, max_output=max_output, source=ContextSource.FALLBACK)
        self.last_kwargs: dict[str, Any] = {}
        self.last_messages: list[dict[str, Any]] = []

    def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> MagicMock:  # noqa: ANN401
        self.last_messages = messages
        self.last_kwargs = kwargs
        return MagicMock(
            content="synthesized answer",
            json_data=None,
        )


class _BrokenVectorStore:
    """Vector store whose search always fails."""

    available = True

    def search(self, query: str, top_k: int = 5, **kwargs: Any) -> list[dict[str, Any]]:  # noqa: ANN401, ARG002
        msg = "vector store offline"
        raise RuntimeError(msg)


class TestSearchDegradationFailures:
    """A degraded search stage records its failure instead of hiding it."""

    def test_vector_search_failure_is_recorded_and_returns_no_hits(self, caplog: pytest.LogCaptureFixture) -> None:
        wiki = CompiledWiki(
            nodes=[WikiNode(id="alpha", title="Alpha Page", content="alpha content here", node_type=NodeType.SECTION)],
            edges=[],
            toc=[],
        )
        retriever = HybridRetriever(wiki, vector_store=_BrokenVectorStore())
        with caplog.at_level(logging.WARNING):
            assert retriever.search_wiki("alpha", top_k=5) == []
        assert "search.vector-search" in caplog.text
        assert "other" in caplog.text

    def test_synthesis_failure_is_recorded_and_raises(self, caplog: pytest.LogCaptureFixture) -> None:
        """An empty answer would read like an answer - the failure must raise."""
        agent = MagicMock()
        agent.run.side_effect = RuntimeError("boom")
        results = [SearchResult(article_id="alpha", title="Alpha", snippet="snip", score=1.0)]
        with (
            caplog.at_level(logging.WARNING),
            pytest.raises(RuntimeError, match="boom"),
        ):
            synthesize_results("alpha", results, model="test-model", query_agent=agent)
        assert "search.synthesis" in caplog.text
        assert "other" in caplog.text


class TestSynthesizeVerbosity:
    """Query synthesis routes through the PydanticAI QueryAgent."""

    def test_routes_to_query_agent(self) -> None:
        result, agent = self._synthesize("standard")
        assert result.answer == "answer (standard)"
        agent.run.assert_called_once()

    def test_passes_verbosity_in_deps(self) -> None:
        _, agent = self._synthesize("brief")
        deps = agent.run.call_args.args[0]
        assert deps.verbosity == "brief"
        assert deps.question == "q"

    def test_brief_verbosity_renders_brief_instruction(self) -> None:
        agent = QueryAgent(model_string="model")
        deps = MagicMock()
        deps.question = "q"
        deps.context = "[1] Some context"
        deps.verbosity = "brief"
        deps.source_id = "query"
        system = agent.render_system_prompt(deps)
        assert "concise" in system.lower()

    def test_comprehensive_verbosity_renders_comprehensive_instruction(self) -> None:
        agent = QueryAgent(model_string="model")
        deps = MagicMock()
        deps.question = "q"
        deps.context = "[1] Some context"
        deps.verbosity = "comprehensive"
        deps.source_id = "query"
        system = agent.render_system_prompt(deps)
        assert "comprehensive" in system.lower()

    def test_standard_verbosity_renders_balanced_instruction(self) -> None:
        agent = QueryAgent(model_string="model")
        deps = MagicMock()
        deps.question = "q"
        deps.context = "[1] Some context"
        deps.verbosity = "standard"
        deps.source_id = "query"
        system = agent.render_system_prompt(deps)
        assert "balanced" in system.lower()

    def _synthesize(self, verbosity: str) -> tuple[Any, Any]:
        fake = _FakeLLMClient()
        mock_agent = MagicMock()
        mock_agent.run = MagicMock(return_value=f"answer ({verbosity})")
        with patch("kompend.search.retrieval.synthesis.make_query_agent", return_value=mock_agent):
            result = synthesize_results("q", [], model=fake.default_model, verbosity=verbosity)
        return result, mock_agent


class TestPageFigures:
    """A search result carries the figures its page shows."""

    def test_a_page_with_a_figure_reports_its_caption_and_path(self) -> None:
        wiki = self._wiki("Prose.\n\n![Fig. 1. Overview](attachments/fig1.png)\n")
        results = KeywordRetriever(wiki).search("overview", top_k=5)
        assert len(results) == 1
        figures = results[0].figures
        assert len(figures) == 1
        assert figures[0]["caption"] == "Fig. 1. Overview"
        assert figures[0]["path"] == "attachments/fig1.png"
        assert figures[0]["element_type"] == "image"

    def test_a_page_without_a_figure_reports_none(self) -> None:
        wiki = self._wiki("Only prose here.")
        results = KeywordRetriever(wiki).search("prose", top_k=5)
        assert results[0].figures == []

    def test_a_figure_without_a_caption_still_reaches_the_result(self) -> None:
        wiki = self._wiki("![](/abs/path/img.png)")
        results = KeywordRetriever(wiki).search("img", top_k=5)
        assert results[0].figures[0]["caption"] == ""
        assert results[0].figures[0]["path"] == "/abs/path/img.png"

    def _wiki(self, content: str) -> CompiledWiki:
        return CompiledWiki(
            nodes=[WikiNode(id="alpha", title="Alpha Page", content=content, node_type=NodeType.SECTION)],
            edges=[],
            toc=[],
        )


class TestSynthesizeContextBudget:
    """The first query turn is a window; tools serve the pages beyond it."""

    def test_a_page_beyond_the_upfront_budget_is_left_to_read_page(self) -> None:
        agent = MagicMock()
        agent.run.return_value = "answer"
        result = SearchResult(
            article_id="long",
            title="Long",
            content="x" * 20_000,
            snippet="snip",
            score=1.0,
        )

        synthesize_results(
            "q",
            [result],
            model="m",
            query_agent=agent,
            retriever=MagicMock(),
            context_window=1_000,
        )

        deps = agent.run.call_args.args[0]
        assert "x" * 1_000 not in deps.context
        assert "read_page(article_id='long')" in deps.context

    def test_the_retriever_is_handed_to_the_query_deps(self) -> None:
        agent = MagicMock()
        agent.run.return_value = "answer"
        retriever = MagicMock()
        result = SearchResult(
            article_id="alpha",
            title="Alpha",
            content="body",
            snippet="snip",
            score=1.0,
        )

        synthesize_results("q", [result], model="m", query_agent=agent, retriever=retriever)

        deps = agent.run.call_args.args[0]
        assert deps.retriever is retriever

    def test_without_tools_the_whole_body_stays_inline(self) -> None:
        agent = MagicMock()
        agent.run.return_value = "answer"
        result = SearchResult(
            article_id="long",
            title="Long",
            content="x" * 20_000,
            snippet="snip",
            score=1.0,
        )

        synthesize_results(
            "q",
            [result],
            model="m",
            query_agent=agent,
            context_window=1_000,
        )

        deps = agent.run.call_args.args[0]
        assert "x" * 19_000 in deps.context


class TestSynthesisDefaults:
    """Parameter defaults must track the typed config, not re-declare it."""

    def test_verbosity_default_is_the_enum_member(self) -> None:
        default = inspect.signature(synthesize_results).parameters["verbosity"].default
        assert default is Verbosity.STANDARD
        assert DEFAULTS["search"]["synthesis"]["verbosity"] == Verbosity.STANDARD

    def test_retriever_synthesize_verbosity_default_is_the_enum_member(self) -> None:
        default = inspect.signature(HybridRetriever.synthesize).parameters["verbosity"].default
        assert default is Verbosity.STANDARD

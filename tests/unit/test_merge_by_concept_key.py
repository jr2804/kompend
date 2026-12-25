"""Tests for ``BaseCompiler.merge_by_concept_key`` — deterministic duplicate merge.

Regression: a wiki roundup (2026-09-10) showed three near-duplicate
"Absolute Category Rating" pages survived all dedup layers. Root cause:
the deterministic ``normalize_concept_key`` merge only ran at the
extraction stage, never at the node stage. ``merge_by_concept_key``
force-merges on key collision regardless of provider availability, with
no embedding call — it is the node-stage dedup layer (the discarded
post-generation embedding merge was removed, knox-m83i.1).
"""

from __future__ import annotations

import pytest

from kompend.compilation.base import BaseCompiler
from kompend.compilation.flows.generation import assemble_wiki
from kompend.compilation.graph import GraphCompiler
from kompend.compilation.two_phase import ExtractionSet, TwoPhaseCompiler, upsert_node
from kompend.core.config import EmbeddingConfig, LLMConfig
from kompend.core.models import WikiNode
from kompend.core.models.enums import NodeType
from kompend.core.pipeline.config import PipelineConfig
from kompend.llm.context_window import ContextSource, ContextWindow
from tests.conftest import make_tmp_vault


class TestMergeByConceptKey:
    def test_collapses_two_parens_variants(self) -> None:
        """'Absolute Category Rating' and 'Absolute Category Rating (ACR)'
        share a concept key — must collapse.
        """
        a = _node("Absolute Category Rating", "body A")
        b = _node("Absolute Category Rating (ACR)", "body B")
        merged = BaseCompiler.merge_by_concept_key([a, b])
        assert len(merged) == 1
        # Longest title wins (preserves descriptive form).
        assert merged[0].title == "Absolute Category Rating (ACR)"
        # Content sections unioned (section-aware dedup in merge_node).
        assert "body A" in merged[0].content or "body B" in merged[0].content

    def test_keeps_distinct_concepts(self) -> None:
        """Different keys stay separate."""
        a = _node("Absolute Category Rating", "A")
        b = _node("Degradation Category Rating", "B")
        c = _node("Comparison Category Rating", "C")
        merged = BaseCompiler.merge_by_concept_key([a, b, c])
        assert len(merged) == 3
        titles = {n.title for n in merged}
        assert titles == {"Absolute Category Rating", "Degradation Category Rating", "Comparison Category Rating"}

    def test_preserves_order_of_unmerged_nodes(self) -> None:
        """Nodes not involved in merges keep their relative order."""
        a = _node("Alpha", "A")
        b = _node("Beta (B)", "B1")
        b2 = _node("Beta", "B2")  # same key as b → collides
        c = _node("Gamma", "C")
        merged = BaseCompiler.merge_by_concept_key([a, b, b2, c])
        assert [n.title for n in merged] == ["Alpha", "Beta (B)", "Gamma"]
        assert len(merged) == 3

    def test_passes_through_non_concept_nodes(self) -> None:
        """Entities / summaries / overviews are NOT merged here."""
        e = WikiNode(
            id="entity-x",
            title="Entity X",
            content="x",
            node_type=NodeType.ENTITY,
            source_chunks=[],
            metadata={},
        )
        s = WikiNode(
            id="summary-y",
            title="Summary Y",
            content="y",
            node_type=NodeType.SUMMARY,
            source_chunks=[],
            metadata={},
        )
        merged = BaseCompiler.merge_by_concept_key([e, s])
        assert merged == [e, s]

    def test_does_not_mutate_input_list(self) -> None:
        """Original list is left alone (merge returns a new list)."""
        a = _node("X", "A")
        b = _node("X (extra)", "B")
        original = [a, b]
        merged = BaseCompiler.merge_by_concept_key(original)
        assert merged is not original
        assert len(original) == 2  # input untouched

    def test_handles_empty_input(self) -> None:
        assert BaseCompiler.merge_by_concept_key([]) == []

    def test_handles_single_node(self) -> None:
        a = _node("Only", "x")
        merged = BaseCompiler.merge_by_concept_key([a])
        assert merged == [a]


class TestUpsertNodeHardensSourceChunks:
    """Regression: a wiki had ``source_chunks=None`` on one duplicate node."""

    def test_source_chunks_none_coerced_to_empty_list(self) -> None:
        node = WikiNode(
            id="x",
            title="X",
            content="x",
            node_type=NodeType.CONCEPT,
            source_chunks=None,  # type: ignore[arg-type]
            metadata={},
        )
        nodes: list[WikiNode] = []
        slug_idx: dict[str, int] = {}
        upsert_node(node, nodes, slug_idx)
        assert nodes[0].source_chunks == []


class TestAssembleWikiNodeSet:
    """Writer regression (knox-m83i.1): removing the discarded post-generation
    embedding merge leaves the node set and dedup behavior unchanged —
    ``merge_by_concept_key`` still runs and no embedding provider is consulted.
    """

    def test_assemble_wiki_keeps_the_dedup_layers_without_embedding(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def _no_embedding(*_args: object, **_kwargs: object) -> object:
            raise AssertionError("assemble_wiki must not consult an embedding provider")

        monkeypatch.setattr("kompend.rag.embedding_pydantic.make_provider", _no_embedding)
        compiler = _assemble_compiler()
        nodes = [
            _node("Absolute Category Rating", "body A"),
            _node("Absolute Category Rating (ACR)", "body B"),
            _node("Alpha", "same body"),
            _node("Beta", "same body"),
            _node("Gamma", "## Gamma\n"),
        ]
        wiki = assemble_wiki(
            compiler,
            nodes,
            {},
            [],
            ExtractionSet(),
            concepts=[{"name": "Absolute Category Rating"}, {"name": "Alpha"}, {"name": "Beta"}],
            pinned_clean=[],
        )
        titles = [n.title for n in wiki.nodes]
        # merge_by_concept_key collapsed the concept-key pair (longest title wins)
        assert "Absolute Category Rating (ACR)" in titles
        assert "Absolute Category Rating" not in titles
        # dedup_content_duplicate_nodes collapsed the identical bodies
        assert len({"Alpha", "Beta"} & set(titles)) == 1
        # filter_empty_nodes dropped the heading-only page
        assert "Gamma" not in titles
        assert len(wiki.nodes) == 2


def _node(title: str, content: str = "body", chunks: list[str] | None = None) -> WikiNode:
    return WikiNode(
        id=title.lower().replace(" ", "-"),
        title=title,
        content=content,
        node_type=NodeType.CONCEPT,
        source_chunks=chunks or [],
        metadata={},
    )


def _assemble_compiler() -> TwoPhaseCompiler:
    config = PipelineConfig(
        source_dir=make_tmp_vault(),
        output_dir=make_tmp_vault(),
        llm=LLMConfig(default_model="ollama/test", vlm_model="vlm"),
        embedding=EmbeddingConfig(model="ollama/test-embed"),
    )
    config.no_cache = True
    return TwoPhaseCompiler(
        config=config,
        base=GraphCompiler("model"),
        context_window=ContextWindow(max_input=128000, max_output=32768, source=ContextSource.FALLBACK),
    )

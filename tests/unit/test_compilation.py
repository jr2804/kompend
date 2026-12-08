"""Tests for kompend Tier 4 compilers — GraphCompiler and WiCERCompiler."""

from __future__ import annotations

import json
from collections.abc import Generator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from pydantic_ai.models.test import TestModel

from kompend.agents.base import models as agent_models
from kompend.agents.wicer import WicerDiagnoseAgent, WicerEvaluateAgent, WicerProbeAgent
from kompend.cli.workflow.post_compile import print_compile_summary
from kompend.compilation import GraphCompiler, WiCERCompiler
from kompend.compilation.base import BaseCompiler
from kompend.compilation.schema import (
    Concept,
    Entity,
    LLMOutputError,
    WicerDiagnoseOutput,
    WicerEvaluateOutput,
    WicerProbeOutput,
)
from kompend.compilation.two_phase import (
    BatchFailureTracker,
    Extraction,
    ExtractionSet,
    TwoPhaseCompiler,
    extract_images_from_chunks,
    merge_node,
    slugify,
)
from kompend.compilation.two_phase.compiler import _write_decision_metadata
from kompend.compilation.two_phase.core import _SLUG_MAX_LENGTH
from kompend.compilation.two_phase.state import _FAILURE_THRESHOLD_MIN
from kompend.compilation.wicer import EvalOutcome, WicerEvalStatus
from kompend.core.cache.store import CacheStore
from kompend.core.config import EmbeddingConfig, LLMConfig
from kompend.core.models import Chunk, ChunkTree, CompiledWiki, ElementType, MetadataField, ResolvedChunk, WikiNode
from kompend.core.models.enums import NodeType
from kompend.core.models.metadata import meta_dict, meta_str, meta_str_list
from kompend.core.pipeline.config import PipelineConfig
from kompend.llm.breaker import BreakerOpenError
from kompend.llm.context_window import ContextSource, ContextWindow
from tests.conftest import make_tmp_vault

# ===========================================================================
#  GraphCompiler
# ===========================================================================


class TestGraphCompiler:
    """GraphCompiler behaviour."""

    def test_empty_input_returns_empty_wiki(self) -> None:
        compiler = GraphCompiler("model")
        wiki = compiler.compile([])
        assert isinstance(wiki, CompiledWiki)
        assert wiki.nodes == []
        assert wiki.edges == []
        assert wiki.toc == []
        assert wiki.metadata["chunk_count"] == 0
        assert wiki.metadata["source_count"] == 0
        assert wiki.metadata["source_names"] == []

    def test_heading_groups_form_nodes(self) -> None:
        chunks = _make_chunks(count=4, heading="Section A")
        compiler = GraphCompiler("model")
        wiki = compiler.compile(chunks)
        # All chunks under same heading → one node
        assert len(wiki.nodes) == 1
        assert wiki.nodes[0].title == "Section A"
        assert len(wiki.nodes[0].source_chunks or []) == 4  # all 4 merged

    def test_multiple_headings_multiple_nodes(self) -> None:
        chunks = _make_chunks(count=4, heading="Section A")
        # Add one chunk with a different heading
        c = _chunk(
            text="Different section.",
            heading="Section B",
            chunk_id="chunk_extra",
        )
        chunks.append(ResolvedChunk(chunk=c))
        compiler = GraphCompiler("model")
        wiki = compiler.compile(chunks)
        assert len(wiki.nodes) == 2
        titles = {n.title for n in wiki.nodes}
        assert titles == {"Section A", "Section B"}

    def test_root_heading_becomes_overview(self) -> None:
        c = _chunk(
            text="No heading context.",
            heading="",
            chunk_id="chunk_root",
        )
        chunks = [ResolvedChunk(chunk=c)]
        compiler = GraphCompiler("model")
        wiki = compiler.compile(chunks)
        assert len(wiki.nodes) == 1
        assert wiki.nodes[0].title == "Overview"

    def test_content_is_merged(self) -> None:
        chunks = _make_chunks(count=3, heading="Intro")
        compiler = GraphCompiler("model")
        wiki = compiler.compile(chunks)
        assert len(wiki.nodes) == 1
        # All three texts merged with double newlines
        assert "Content for chunk 0" in wiki.nodes[0].content
        assert "Content for chunk 1" in wiki.nodes[0].content
        assert "Content for chunk 2" in wiki.nodes[0].content

    def testmerge_node_dict_valued_provenance_no_crash(self) -> None:
        """Regression: merge_node must not crash when provenance/related hold
        dicts (malformed LLM output). Previously raised 'unhashable type: dict'.
        """
        a = WikiNode(
            id="neural-net",
            title="Neural Net",
            content="c1",
            node_type=NodeType.CONCEPT,
            source_chunks=[],
            metadata={"provenance": [{"chunk": "c1", "quote": "x"}], "related": [{"id": "r1"}]},
        )
        b = WikiNode(
            id="neural-net",
            title="Neural Net",
            content="c2",
            node_type=NodeType.CONCEPT,
            source_chunks=[],
            metadata={"provenance": [{"chunk": "c2"}, {"chunk": "c1", "quote": "x"}]},
        )
        merged = merge_node(a, b)  # must not raise
        # dedup: c1 in both -> 2 unique (merge stringifies dict entries)
        assert len(meta_str_list(merged.metadata.get("provenance"))) == 2
        assert len(meta_str_list(merged.metadata.get("related"))) == 1

    def test_entities_create_cross_section_edges(self) -> None:
        chunks = _make_diverse_chunks()
        compiler = GraphCompiler("model")
        wiki = compiler.compile(chunks)
        # All sections mention kompend and WiCER — expect edges between them
        assert len(wiki.edges) > 0
        # Each edge should have source, target, type, entity
        for edge in wiki.edges:
            assert "source" in edge
            assert "target" in edge
            assert edge["type"] == "entity_reference"
            assert "entity" in edge

    def test_toc_from_headings(self) -> None:
        chunks = _make_diverse_chunks()
        compiler = GraphCompiler("model")
        wiki = compiler.compile(chunks)
        assert len(wiki.toc) == len(wiki.nodes)
        for entry in wiki.toc:
            assert "title" in entry
            assert "id" in entry
            assert "level" in entry

    def test_metadata_contains_counts(self) -> None:
        chunks = _make_chunks(count=5)
        compiler = GraphCompiler("model")
        wiki = compiler.compile(chunks)
        assert wiki.metadata["chunk_count"] == 5
        assert wiki.metadata["node_count"] == 1  # all same heading
        assert "model" in wiki.metadata

    def test_source_count_and_names_from_chunks(self) -> None:
        chunks = [
            ResolvedChunk(chunk=_chunk(text="A", heading="Sec", chunk_id="c1", source_file=Path("paper1.pdf"))),
            ResolvedChunk(chunk=_chunk(text="B", heading="Sec", chunk_id="c2", source_file=Path("paper1.pdf"))),
            ResolvedChunk(chunk=_chunk(text="C", heading="Sec", chunk_id="c3", source_file=Path("paper2.pdf"))),
        ]
        compiler = GraphCompiler("model")
        wiki = compiler.compile(chunks)
        assert wiki.metadata["source_count"] == 2
        assert wiki.metadata["source_names"] == ["paper1.pdf", "paper2.pdf"]

    def test_no_entities_no_edges(self) -> None:
        c = _chunk(text="Simple text.", heading="Docs")
        rc = ResolvedChunk(chunk=c, entities=[])
        compiler = GraphCompiler("model")
        wiki = compiler.compile([rc])
        assert wiki.edges == []

    def test_typed_relations_create_edges(self) -> None:
        c1 = _chunk(text="kompend overview.", heading="Overview", chunk_id="c1")
        c2 = _chunk(text="WiCER details.", heading="Methods", chunk_id="c2")
        rc1 = ResolvedChunk(
            chunk=c1,
            entities=[{"name": "kompend", "type": "project"}],
            relations=[{"source": "kompend", "target": "WiCER", "type": "uses", "confidence": 0.85}],
        )
        rc2 = ResolvedChunk(
            chunk=c2,
            entities=[{"name": "WiCER", "type": "method"}],
            relations=[],
        )
        compiler = GraphCompiler("model")
        wiki = compiler.compile([rc1, rc2])
        typed = [e for e in wiki.edges if e.get("type") == "uses"]
        assert len(typed) == 1
        assert typed[0]["source"] != typed[0]["target"]
        assert typed[0]["confidence"] == pytest.approx(0.85)

    def test_typed_relations_skip_missing_entities(self) -> None:
        c1 = _chunk(text="kompend overview.", heading="Overview", chunk_id="c1")
        rc1 = ResolvedChunk(
            chunk=c1,
            entities=[{"name": "kompend", "type": "project"}],
            relations=[{"source": "kompend", "target": "Missing", "type": "uses", "confidence": 0.9}],
        )
        compiler = GraphCompiler("model")
        wiki = compiler.compile([rc1])
        assert wiki.edges == []

    def test_overview_kind_inferred(self) -> None:
        c = _chunk(text="Overview content.", heading="", chunk_id="c1")
        rc = ResolvedChunk(chunk=c)
        wiki = GraphCompiler("model").compile([rc])
        assert wiki.nodes[0].node_type == NodeType.OVERVIEW
        assert meta_str(meta_dict(wiki.nodes[0].metadata.get("frontmatter")).get("kind")) == "overview"

    def test_comparison_kind_inferred(self) -> None:
        c = _chunk(text="Comparison text.", heading="Comparison of Methods", chunk_id="c1")
        rc = ResolvedChunk(chunk=c)
        wiki = GraphCompiler("model").compile([rc])
        assert wiki.nodes[0].node_type == NodeType.COMPARISON

    def test_entity_kind_inferred_when_title_matches_entity(self) -> None:
        c = _chunk(text="kompend details.", heading="kompend", chunk_id="c1")
        rc = ResolvedChunk(chunk=c, entities=[{"name": "kompend", "type": "project"}])
        wiki = GraphCompiler("model").compile([rc])
        assert wiki.nodes[0].node_type == NodeType.ENTITY

    def test_concept_kind_default(self) -> None:
        c = _chunk(text="Some concept.", heading="Signal Theory", chunk_id="c1")
        rc = ResolvedChunk(chunk=c, entities=[{"name": "kompend", "type": "project"}])
        wiki = GraphCompiler("model").compile([rc])
        assert wiki.nodes[0].node_type == NodeType.CONCEPT

    def test_kind_distribution_in_metadata(self) -> None:
        chunks = [
            ResolvedChunk(chunk=_chunk(text="Overview.", heading="", chunk_id="c1")),
            ResolvedChunk(chunk=_chunk(text="Comparison.", heading="Comparison", chunk_id="c2")),
        ]
        wiki = GraphCompiler("model").compile(chunks)
        assert wiki.metadata["kinds"] == {"overview": 1, "comparison": 1}

    def test_duplicate_titles_disambiguated(self) -> None:
        """knox-wgt.5: headings differing only in case get disambiguated."""
        chunks = [
            ResolvedChunk(chunk=_chunk(text="Refs A.", heading="References", chunk_id="c1", source_file=Path("paper-a.pdf"))),
            ResolvedChunk(chunk=_chunk(text="Refs B.", heading="REFERENCES", chunk_id="c2", source_file=Path("paper-b.pdf"))),
        ]
        compiler = GraphCompiler("model")
        wiki = compiler.compile(chunks)
        titles = {n.title for n in wiki.nodes}
        assert len(titles) == 2, f"Expected 2 unique titles, got {titles}"
        # Both should have source context in the title
        assert any("paper-a" in t for t in titles)
        assert any("paper-b" in t for t in titles)

    def test_duplicate_titles_same_source_get_counter(self) -> None:
        """Duplicates from the same source get a numeric counter."""
        chunks = [
            ResolvedChunk(chunk=_chunk(text="Refs.", heading="References", chunk_id="c1", source_file=Path("paper.pdf"))),
            ResolvedChunk(chunk=_chunk(text="More refs.", heading="REFERENCES", chunk_id="c2", source_file=Path("paper.pdf"))),
        ]
        wiki = GraphCompiler("model").compile(chunks)
        titles = {n.title for n in wiki.nodes}
        assert len(titles) == 2

    def test_unique_titles_not_modified(self) -> None:
        """Nodes with unique titles are not renamed."""
        chunks = [
            ResolvedChunk(chunk=_chunk(text="Intro.", heading="Introduction", chunk_id="c1")),
            ResolvedChunk(chunk=_chunk(text="Methods.", heading="Methods", chunk_id="c2")),
        ]
        wiki = GraphCompiler("model").compile(chunks)
        titles = {n.title for n in wiki.nodes}
        assert titles == {"Introduction", "Methods"}

    def test_disambiguated_titles_in_toc(self) -> None:
        """TOC entries reflect the disambiguated titles."""
        chunks = [
            ResolvedChunk(chunk=_chunk(text="Refs A.", heading="References", chunk_id="c1", source_file=Path("paper-a.pdf"))),
            ResolvedChunk(chunk=_chunk(text="Refs B.", heading="REFERENCES", chunk_id="c2", source_file=Path("paper-b.pdf"))),
        ]
        wiki = GraphCompiler("model").compile(chunks)
        toc_titles = {entry["title"] for entry in wiki.toc}
        node_titles = {n.title for n in wiki.nodes}
        assert toc_titles == node_titles


class TestCrossDocumentSeparation:
    """Ensure generic headings from different sources don't mix."""

    def test_same_heading_different_sources_creates_separate_nodes(self) -> None:
        """Two papers with 'Introduction' headings produce two nodes."""
        chunks = [
            ResolvedChunk(
                chunk=_chunk(
                    text="Introduction from paper A.",
                    heading="Introduction",
                    chunk_id="c1",
                    source_file=Path("paper-a.pdf"),
                ),
            ),
            ResolvedChunk(
                chunk=_chunk(
                    text="Introduction from paper B.",
                    heading="Introduction",
                    chunk_id="c2",
                    source_file=Path("paper-b.pdf"),
                ),
            ),
        ]
        wiki = GraphCompiler("model").compile(chunks)
        assert len(wiki.nodes) == 2
        contents = {n.content for n in wiki.nodes}
        assert "Introduction from paper A." in contents
        assert "Introduction from paper B." in contents

    def test_same_heading_same_source_keeps_single_node(self) -> None:
        """Two chunks from the same source and heading merge into one node."""
        chunks = [
            ResolvedChunk(
                chunk=_chunk(
                    text="Part one.",
                    heading="Methods",
                    chunk_id="c1",
                    source_file=Path("paper-a.pdf"),
                ),
            ),
            ResolvedChunk(
                chunk=_chunk(
                    text="Part two.",
                    heading="Methods",
                    chunk_id="c2",
                    source_file=Path("paper-a.pdf"),
                ),
            ),
        ]
        wiki = GraphCompiler("model").compile(chunks)
        assert len(wiki.nodes) == 1
        assert "Part one." in wiki.nodes[0].content
        assert "Part two." in wiki.nodes[0].content

    def test_node_metadata_stores_source_file(self) -> None:
        """Each node records which source file it came from."""
        chunks = [
            ResolvedChunk(
                chunk=_chunk(
                    text="Content.",
                    heading="Results",
                    chunk_id="c1",
                    source_file=Path("paper-x.pdf"),
                ),
            ),
        ]
        wiki = GraphCompiler("model").compile(chunks)
        assert wiki.nodes[0].metadata["source_file"] == str(Path("paper-x.pdf"))

    def test_no_source_file_chunks_group_together(self) -> None:
        """Chunks without source_file still group by heading alone."""
        chunks = [
            ResolvedChunk(
                chunk=_chunk(text="Text A.", heading="Abstract", chunk_id="c1"),
            ),
            ResolvedChunk(
                chunk=_chunk(text="Text B.", heading="Abstract", chunk_id="c2"),
            ),
        ]
        wiki = GraphCompiler("model").compile(chunks)
        assert len(wiki.nodes) == 1


class TestSiblingEdges:
    """Cross-linking via same-source sibling edges (knox-wgt.8)."""

    def test_multi_section_source_gets_sibling_edges(self) -> None:
        """Consecutive same-source nodes are linked bidirectionally."""
        chunks = [
            ResolvedChunk(
                chunk=_chunk(
                    text=f"Section {i} body content here.",
                    heading=f"Section {i}",
                    chunk_id=f"c{i}",
                    source_file=Path("paper.pdf"),
                ),
            )
            for i in range(1, 4)
        ]
        wiki = GraphCompiler("model").compile(chunks)
        assert len(wiki.nodes) == 3
        sibling_edges = [e for e in wiki.edges if e.get("type") == "sibling"]
        # 2 consecutive pairs × 2 directions = 4 edges
        assert len(sibling_edges) == 4
        targets = {e["target"] for e in sibling_edges}
        sources = {e["source"] for e in sibling_edges}
        # Every node should appear as both source and target
        for node in wiki.nodes:
            assert node.id in targets
            assert node.id in sources

    def test_single_section_source_no_sibling_edges(self) -> None:
        """A source with only one section gets no sibling edges."""
        chunks = [
            ResolvedChunk(
                chunk=_chunk(
                    text="Only section.",
                    heading="Intro",
                    chunk_id="c1",
                    source_file=Path("paper.pdf"),
                ),
            ),
        ]
        wiki = GraphCompiler("model").compile(chunks)
        sibling_edges = [e for e in wiki.edges if e.get("type") == "sibling"]
        assert len(sibling_edges) == 0

    def test_no_source_file_no_sibling_edges(self) -> None:
        """Nodes without source_file do not get sibling edges."""
        chunks = _make_chunks(3, heading="Shared")
        wiki = GraphCompiler("model").compile(chunks)
        sibling_edges = [e for e in wiki.edges if e.get("type") == "sibling"]
        assert len(sibling_edges) == 0

    def test_sibling_edges_dedup_with_entity_edges(self) -> None:
        """Sibling edges are not duplicated if an entity edge already exists."""
        chunks = [
            ResolvedChunk(
                chunk=_chunk(
                    text="Section 1 references Foo.",
                    heading="Section 1",
                    chunk_id="c1",
                    source_file=Path("paper.pdf"),
                ),
                entities=[{"name": "Foo", "type": "CONCEPT"}],
            ),
            ResolvedChunk(
                chunk=_chunk(
                    text="Section 2 also mentions Foo.",
                    heading="Section 2",
                    chunk_id="c2",
                    source_file=Path("paper.pdf"),
                ),
                entities=[{"name": "Foo", "type": "CONCEPT"}],
            ),
        ]
        wiki = GraphCompiler("model").compile(chunks)
        # Entity edge creates one direction; sibling fills the other
        pair_edges = [e for e in wiki.edges if {e["source"], e["target"]} == {"node_0", "node_1"}]
        # Should have entity_reference + sibling in both directions = 3 max
        assert len(pair_edges) <= 3


class TestConceptPages:
    """Cross-cutting concept page generation (knox-wgt.7)."""

    def test_concept_page_created_for_cross_source_entity(self) -> None:
        """Entity in 2+ source documents gets a concept page."""
        chunks = [
            ResolvedChunk(
                chunk=_chunk(
                    text="The MTD metric is widely used for evaluation.",
                    heading="Methods",
                    chunk_id="c1",
                    source_file=Path("paper-a.pdf"),
                ),
                entities=[{"name": "MTD", "type": "METRIC"}],
            ),
            ResolvedChunk(
                chunk=_chunk(
                    text="We employed MTD as our primary measure.",
                    heading="Results",
                    chunk_id="c2",
                    source_file=Path("paper-b.pdf"),
                ),
                entities=[{"name": "MTD", "type": "METRIC"}],
            ),
        ]
        compiler = GraphCompiler("model", min_concept_sources=2, max_concept_pages=50)
        wiki = compiler.compile(chunks)
        concepts = self._generated_concepts(wiki)
        assert len(concepts) == 1
        assert concepts[0].title == "MTD"
        assert concepts[0].metadata.get("source_count") == 2

    def test_no_concept_page_for_single_source_entity(self) -> None:
        """Entity in only 1 source does not get a concept page."""
        chunks = [
            ResolvedChunk(
                chunk=_chunk(
                    text="The MTD metric.",
                    heading="Methods",
                    chunk_id="c1",
                    source_file=Path("paper-a.pdf"),
                ),
                entities=[{"name": "MTD", "type": "METRIC"}],
            ),
            ResolvedChunk(
                chunk=_chunk(
                    text="Also MTD.",
                    heading="Results",
                    chunk_id="c2",
                    source_file=Path("paper-a.pdf"),
                ),
                entities=[{"name": "MTD", "type": "METRIC"}],
            ),
        ]
        compiler = GraphCompiler("model", min_concept_sources=2, max_concept_pages=50)
        wiki = compiler.compile(chunks)
        assert len(self._generated_concepts(wiki)) == 0

    def test_concept_page_has_bidirectional_edges(self) -> None:
        """Concept page links to and from source sections."""
        chunks = [
            ResolvedChunk(
                chunk=_chunk(
                    text="STOI is a standard metric.",
                    heading="Intro",
                    chunk_id="c1",
                    source_file=Path("paper-a.pdf"),
                ),
                entities=[{"name": "STOI", "type": "METRIC"}],
            ),
            ResolvedChunk(
                chunk=_chunk(
                    text="We compare against STOI.",
                    heading="Methods",
                    chunk_id="c2",
                    source_file=Path("paper-b.pdf"),
                ),
                entities=[{"name": "STOI", "type": "METRIC"}],
            ),
        ]
        compiler = GraphCompiler("model", min_concept_sources=2, max_concept_pages=50)
        wiki = compiler.compile(chunks)
        concept = next(n for n in wiki.nodes if n.metadata.get("cross_cutting"))
        concept_edges = [e for e in wiki.edges if e.get("type") == "concept_reference"]
        outgoing = [e for e in concept_edges if e["source"] == concept.id]
        incoming = [e for e in concept_edges if e["target"] == concept.id]
        assert len(outgoing) == 2
        assert len(incoming) == 2

    def test_concept_pages_disabled_by_default(self) -> None:
        """Without min_concept_sources config, no concept pages."""
        chunks = [
            ResolvedChunk(
                chunk=_chunk(
                    text="Entity A.",
                    heading="S1",
                    chunk_id="c1",
                    source_file=Path("a.pdf"),
                ),
                entities=[{"name": "EntityA", "type": "X"}],
            ),
            ResolvedChunk(
                chunk=_chunk(
                    text="Entity A again.",
                    heading="S2",
                    chunk_id="c2",
                    source_file=Path("b.pdf"),
                ),
                entities=[{"name": "EntityA", "type": "X"}],
            ),
        ]
        wiki = GraphCompiler("model").compile(chunks)
        assert not any(n.metadata.get("cross_cutting") for n in wiki.nodes)

    def test_max_concept_pages_is_a_warning_threshold(self) -> None:
        """max_concept_pages never excludes a candidate — all of them are compiled."""
        chunks: list[ResolvedChunk] = []
        for i in range(5):
            chunks.append(
                ResolvedChunk(
                    chunk=_chunk(
                        text=f"Concept {i} is discussed here.",
                        heading=f"Section {i}",
                        chunk_id=f"c{i}a",
                        source_file=Path(f"paper-{i}.pdf"),
                    ),
                    entities=[{"name": f"Concept{i}", "type": "X"}],
                ),
            )
            chunks.append(
                ResolvedChunk(
                    chunk=_chunk(
                        text=f"Concept {i} appears again.",
                        heading="Other",
                        chunk_id=f"c{i}b",
                        source_file=Path("shared.pdf"),
                    ),
                    entities=[{"name": f"Concept{i}", "type": "X"}],
                ),
            )
        compiler = GraphCompiler("model", min_concept_sources=2, max_concept_pages=2)
        wiki = compiler.compile(chunks)
        assert len(self._generated_concepts(wiki)) == 5

    @staticmethod
    def _generated_concepts(wiki: CompiledWiki) -> list[WikiNode]:
        return [n for n in wiki.nodes if n.metadata.get("cross_cutting")]


# ===========================================================================
#  WiCERCompiler
# ===========================================================================


class TestWiCERCompilerUnavailable:
    """WiCERCompiler behaviour when the LLM is unavailable.

    Without an LLM client, WiCER skips probe generation and evaluation
    entirely — no heuristic fallbacks. The base compiler output is
    returned as-is with zero WiCER iterations.
    """

    def test_empty_input(self) -> None:
        config = PipelineConfig(
            source_dir=make_tmp_vault(), output_dir=make_tmp_vault(), llm=LLMConfig(default_model="", vlm_model="vlm"), embedding=EmbeddingConfig(model="model")
        )
        config.budget.wicer_max_iterations = 3
        compiler = WiCERCompiler(config=config)
        wiki = compiler.compile([])
        assert isinstance(wiki, CompiledWiki)
        assert wiki.nodes == []
        assert wiki.metadata["source_count"] == 0
        assert wiki.metadata["source_names"] == []
        assert wiki.metadata["wicer_iterations"] == 0

    def test_no_llm_skips_wicer(self) -> None:
        """Without LLM, WiCER skips — base compiler output only, 0 iterations."""
        chunks = _make_chunks(count=2, heading="Test Section")
        config = PipelineConfig(
            source_dir=make_tmp_vault(), output_dir=make_tmp_vault(), llm=LLMConfig(default_model="", vlm_model="vlm"), embedding=EmbeddingConfig(model="model")
        )
        config.budget.wicer_max_iterations = 3
        compiler = WiCERCompiler(config=config)
        wiki = compiler.compile(chunks)
        assert len(wiki.nodes) == 1
        assert wiki.nodes[0].title == "Test Section"
        assert wiki.metadata["wicer_iterations"] == 0

    def test_no_llm_no_probes(self) -> None:
        """Without LLM, no probes are generated (no heuristic fallback)."""
        chunks = _make_chunks(count=2, heading="Test")
        config = PipelineConfig(
            source_dir=make_tmp_vault(), output_dir=make_tmp_vault(), llm=LLMConfig(default_model="", vlm_model="vlm"), embedding=EmbeddingConfig(model="model")
        )
        config.budget.wicer_max_iterations = 1
        compiler = WiCERCompiler(config=config)
        wiki = compiler.compile(chunks)
        assert isinstance(wiki, CompiledWiki)
        assert wiki.metadata["wicer_iterations"] == 0

    def test_no_crash_on_empty_chunks(self) -> None:
        config = PipelineConfig(
            source_dir=make_tmp_vault(), output_dir=make_tmp_vault(), llm=LLMConfig(default_model="", vlm_model="vlm"), embedding=EmbeddingConfig(model="model")
        )
        config.budget.wicer_max_iterations = 3
        compiler = WiCERCompiler(config=config)
        wiki = compiler.compile([])
        assert wiki.metadata["chunk_count"] == 0

    def test_refine_recompiles_with_pinned_facts(self) -> None:
        """Refinement calls the base compiler with the cumulative pin set.

        Per Algorithm 1 of arXiv:2605.07068v1, refinement is a full
        re-compile of the source with the dropped facts injected as a
        hard preservation constraint — not a post-hoc node append.
        """

        class _RecordingCompiler(BaseCompiler):
            def __init__(self) -> None:
                self.calls: list[list[str] | None] = []

            def compile(
                self,
                chunks: list[ResolvedChunk],
                *,
                trees: list[ChunkTree] | None = None,
                pinned_facts: list[str] | None = None,
            ) -> CompiledWiki:
                del chunks, trees
                self.calls.append(list(pinned_facts) if pinned_facts else None)
                return CompiledWiki(
                    nodes=[WikiNode(id="n0", title="N", content="X", node_type=NodeType.SECTION)],
                    edges=[],
                    toc=[{"title": "N", "id": "n0", "level": 1}],
                    metadata={"chunk_count": 1},
                )

        chunks = _make_chunks(count=1, heading="Test")
        config = PipelineConfig(
            source_dir=make_tmp_vault(), output_dir=make_tmp_vault(), llm=LLMConfig(default_model="", vlm_model="vlm"), embedding=EmbeddingConfig(model="model")
        )
        config.budget.wicer_max_iterations = 0
        rec = _RecordingCompiler()
        compiler = WiCERCompiler(config=config, base_compiler=rec)

        # Seed pinned facts as a public-API caller would, so we exercise
        # the same flow the loop uses on iteration 1+.
        wiki = compiler.compile(chunks, pinned_facts=["kompend is a knowledge base project.", "WiCER is iterative."])

        assert rec.calls == [["kompend is a knowledge base project.", "WiCER is iterative."]]
        # No stray "Pinned Refinement Facts" node — refinement happens
        # via re-compile, not by appending to the wiki.
        assert all(n.id != "node_refinement_pinned_facts" for n in wiki.nodes)
        assert wiki.metadata["wicer_pinned_facts"] == 2

    def test_refine_accumulates_pinned_facts_monotonically(self) -> None:
        """F_cumulative grows across iterations; dedup preserves order."""

        class _RecordingCompiler(BaseCompiler):
            def __init__(self) -> None:
                self.calls: list[list[str] | None] = []

            def compile(
                self,
                chunks: list[ResolvedChunk],
                *,
                trees: list[ChunkTree] | None = None,
                pinned_facts: list[str] | None = None,
            ) -> CompiledWiki:
                del chunks, trees
                self.calls.append(list(pinned_facts) if pinned_facts else None)
                return CompiledWiki(
                    nodes=[WikiNode(id="n0", title="N", content="X", node_type=NodeType.SECTION)],
                    edges=[],
                    toc=[{"title": "N", "id": "n0", "level": 1}],
                    metadata={"chunk_count": 1},
                )

        chunks = _make_chunks(count=1, heading="Test")
        config = PipelineConfig(
            source_dir=make_tmp_vault(), output_dir=make_tmp_vault(), llm=LLMConfig(default_model="", vlm_model="vlm"), embedding=EmbeddingConfig(model="model")
        )
        config.budget.wicer_max_iterations = 0
        compiler = WiCERCompiler(config=config, base_compiler=_RecordingCompiler())

        # Seed F_cumulative; with max_iterations=0 the loop body does not
        # run, so we observe only the seed-dedup behavior of the initial
        # blind compile call.
        wiki = compiler.compile(chunks, pinned_facts=["Fact one.", "Fact one.", "Fact two."])

        # Dedup (preserve order) on the seed.
        assert wiki.metadata["wicer_pinned_facts"] == 2
        recording = compiler._compiler
        assert isinstance(recording, _RecordingCompiler)
        assert recording.calls == [["Fact one.", "Fact two."]]

    @pytest.fixture(autouse=True)
    def _no_llm(self) -> None:  # noqa: ANN202 — generator fixture
        return


class TestWiCERCompilerWithMock:
    """WiCERCompiler with a mocked LLM client for full loop coverage."""

    @pytest.fixture(autouse=True)
    def mock_llm(self) -> Generator[MagicMock]:
        """Patch the three WiCER PydanticAI agents used by WiCERCompiler."""
        controller = MagicMock()
        controller.probe = MagicMock(return_value=self._probe_output([]))
        controller.evaluate = MagicMock(return_value=self._evaluate_output([]))
        controller.diagnose = MagicMock(return_value=self._diagnose_output([]))
        with (
            patch.object(WicerProbeAgent, "run", controller.probe),
            patch.object(WicerEvaluateAgent, "run", controller.evaluate),
            patch.object(WicerDiagnoseAgent, "run", controller.diagnose),
        ):
            yield controller

    def test_llm_generated_probes_used(self, mock_llm: MagicMock) -> None:
        """When the LLM agents return probes, they are used for evaluation."""
        mock_llm.probe.return_value = self._probe_output(
            [
                {"question": "What is kompend?", "answer": "A knowledge base project."},
                {"question": "What is WiCER?", "answer": "An iterative compilation loop."},
            ]
        )
        mock_llm.evaluate.return_value = self._evaluate_output(
            [
                {
                    "question": "What is kompend?",
                    "expected_answer": "A knowledge base project.",
                    "found_answer": "A knowledge base project.",
                    "correct": True,
                },
                {
                    "question": "What is WiCER?",
                    "expected_answer": "An iterative compilation loop.",
                    "found_answer": "An iterative compilation loop.",
                    "correct": True,
                },
            ]
        )
        mock_llm.diagnose.return_value = self._diagnose_output([])
        chunks = _make_chunks(count=2, heading="Test")
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="ollama/test", vlm_model="vlm"),
            embedding=EmbeddingConfig(model="model"),
        )
        config.budget.wicer_max_iterations = 1
        compiler = WiCERCompiler(config=config, context_window=_make_test_cw())
        compiler._has_llm = True
        wiki = compiler.compile(chunks)
        assert wiki.metadata["wicer_probes_generated"] == 2

    def test_a_breaker_refusal_ends_the_loop(self, mock_llm: MagicMock) -> None:
        """A tripped model fails the loop instead of "converging" on zero probes."""
        mock_llm.probe.side_effect = BreakerOpenError("Model 'ollama/test' is circuit-broken for this run (empty answer)")
        chunks = _make_chunks(count=1, heading="Test")
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="ollama/test", vlm_model="vlm"),
            embedding=EmbeddingConfig(model="model"),
        )
        config.budget.wicer_max_iterations = 1
        compiler = WiCERCompiler(config=config, context_window=_make_test_cw())
        compiler._has_llm = True
        with pytest.raises(BreakerOpenError, match="circuit-broken"):
            compiler.compile(chunks)

    def test_llm_evaluation_detects_failures(self, mock_llm: MagicMock) -> None:
        """When evaluation says probes fail, refinement happens."""
        mock_llm.probe.return_value = self._probe_output([{"question": "What is kompend?", "answer": "A knowledge base project."}])
        mock_llm.evaluate.return_value = self._evaluate_output(
            [{"question": "What is kompend?", "expected_answer": "A knowledge base project.", "found_answer": "", "correct": False}]
        )
        mock_llm.diagnose.return_value = self._diagnose_output(["kompend is a knowledge base project."])
        chunks = _make_chunks(count=1, heading="Test")
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="ollama/test", vlm_model="vlm"),
            embedding=EmbeddingConfig(model="model"),
        )
        config.budget.wicer_max_iterations = 1
        config.budget.min_content_length = 0
        compiler = WiCERCompiler(config=config, context_window=_make_test_cw())
        compiler._has_llm = True
        wiki = compiler.compile(chunks)
        assert wiki.metadata["wicer_refinements"] == 1

    def test_all_probes_pass_loop_ends(self, mock_llm: MagicMock) -> None:
        """When all probes pass, the loop ends early."""
        mock_llm.probe.return_value = self._probe_output([{"question": "Q1?", "answer": "A1."}])
        mock_llm.evaluate.return_value = self._evaluate_output([{"question": "Q1?", "expected_answer": "A1.", "found_answer": "A1.", "correct": True}])
        mock_llm.diagnose.return_value = self._diagnose_output([])
        chunks = _make_chunks(count=1, heading="Test")
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="ollama/test", vlm_model="vlm"),
            embedding=EmbeddingConfig(model="model"),
        )
        config.budget.wicer_max_iterations = 3
        compiler = WiCERCompiler(config=config, context_window=_make_test_cw())
        compiler._has_llm = True
        wiki = compiler.compile(chunks)
        assert wiki.metadata["wicer_iterations"] == 1
        assert wiki.metadata["wicer_refinements"] == 0

    def test_llm_failure_skips_wicer(self) -> None:
        """When the WiCER agents fail, WiCER skips (0 iterations)."""
        chunks = _make_chunks(count=2, heading="Fallback")
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="ollama/test", vlm_model="vlm"),
            embedding=EmbeddingConfig(model="model"),
        )
        config.budget.wicer_max_iterations = 2
        compiler = WiCERCompiler(config=config, context_window=_make_test_cw())
        with (
            patch("kompend.compilation.wicer.WicerProbeAgent.run", side_effect=LLMOutputError("boom")),
            patch("kompend.compilation.wicer.WicerEvaluateAgent.run", side_effect=LLMOutputError("boom")),
            patch("kompend.compilation.wicer.WicerDiagnoseAgent.run", side_effect=LLMOutputError("boom")),
        ):
            wiki = compiler.compile(chunks)
        assert len(wiki.nodes) >= 1
        assert wiki.metadata["wicer_iterations"] == 0

    def test_unlimited_iterations_stop_when_no_new_facts(self, mock_llm: MagicMock) -> None:
        """wicer_max_iterations=0 means 'until convergence' — the loop stops on its own."""
        mock_llm.probe.return_value = self._probe_output([{"question": "Q1?", "answer": "A1."}])
        mock_llm.evaluate.return_value = self._evaluate_output([{"question": "Q1?", "expected_answer": "A1.", "found_answer": "", "correct": False}])
        mock_llm.diagnose.return_value = self._diagnose_output(["the same fact"])
        chunks = _make_chunks(count=1, heading="Test")
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="ollama/test", vlm_model="vlm"),
            embedding=EmbeddingConfig(model="model"),
        )
        config.budget.wicer_max_iterations = 0
        config.budget.min_content_length = 0
        compiler = WiCERCompiler(config=config, context_window=_make_test_cw())
        compiler._has_llm = True
        wiki = compiler.compile(chunks)
        # Iteration 1 pins the fact, iteration 2 finds nothing new → stop.
        assert wiki.metadata["wicer_iterations"] == 2
        assert wiki.metadata["wicer_refinements"] == 1

    def test_wall_clock_budget_stops_the_loop(self, mock_llm: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
        """The wall-clock budget is a timeout-class stop, not a size cap."""
        mock_llm.probe.return_value = self._probe_output([{"question": "Q1?", "answer": "A1."}])
        mock_llm.evaluate.return_value = self._evaluate_output([{"question": "Q1?", "expected_answer": "A1.", "found_answer": "", "correct": False}])
        mock_llm.diagnose.return_value = self._diagnose_output(["a fact"])
        chunks = _make_chunks(count=1, heading="Test")
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="ollama/test", vlm_model="vlm"),
            embedding=EmbeddingConfig(model="model"),
        )
        config.budget.wicer_max_iterations = 0
        config.budget.wicer_max_seconds = 1
        config.budget.min_content_length = 0
        compiler = WiCERCompiler(config=config, context_window=_make_test_cw())
        compiler._has_llm = True
        clock = {"t": 0.0}

        def fake_monotonic() -> float:
            return clock["t"]

        def fake_diagnose(failures: list[Any]) -> list[str]:
            clock["t"] = 10_000.0  # the wall-clock budget is spent after iteration 1
            return ["a fact"]

        monkeypatch.setattr(compiler, "_diagnose", fake_diagnose)
        with patch("kompend.compilation.wicer.time.monotonic", side_effect=fake_monotonic):
            wiki = compiler.compile(chunks)
        # The budget is spent after the first iteration → the loop stops.
        assert wiki.metadata["wicer_iterations"] == 1
        assert wiki.metadata["wicer_refinements"] == 1

    def test_slow_blind_compile_does_not_eat_the_refinement_budget(self, mock_llm: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
        """The refinement clock starts after the blind compile.

        A blind compile slower than the budget must still leave iteration 1
        reachable: run bc35f97e spent 20199.5s in the blind compile against an
        1800s budget, so the loop stopped before its first probe.
        """
        mock_llm.probe.return_value = self._probe_output([{"question": "Q1?", "answer": "A1."}])
        mock_llm.evaluate.return_value = self._evaluate_output([{"question": "Q1?", "expected_answer": "A1.", "found_answer": "", "correct": False}])
        mock_llm.diagnose.return_value = self._diagnose_output(["a fact"])
        chunks = _make_chunks(count=1, heading="Test")
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="ollama/test", vlm_model="vlm"),
            embedding=EmbeddingConfig(model="model"),
        )
        config.budget.wicer_max_iterations = 0
        config.budget.wicer_max_seconds = 1800
        config.budget.min_content_length = 0
        compiler = WiCERCompiler(config=config, context_window=_make_test_cw())
        compiler._has_llm = True
        clock = {"t": 0.0}

        def fake_monotonic() -> float:
            return clock["t"]

        def slow_blind_compile(chunks: list[ResolvedChunk], *, trees: list[ChunkTree] | None = None, pinned_facts: list[str] | None = None) -> CompiledWiki:
            del trees, pinned_facts
            clock["t"] = 20_199.5
            return CompiledWiki(
                nodes=[WikiNode(id="n0", title="N", content="X", node_type=NodeType.SECTION)],
                edges=[],
                toc=[{"title": "N", "id": "n0", "level": 1}],
                metadata={"chunk_count": 1},
            )

        monkeypatch.setattr(compiler, "_blind_compile", slow_blind_compile)
        with patch("kompend.compilation.wicer.time.monotonic", side_effect=fake_monotonic):
            wiki = compiler.compile(chunks)
        assert wiki.metadata["wicer_iterations"] >= 1
        assert wiki.metadata["wicer_refinements"] >= 1

    def test_budget_stop_names_the_blind_compile_duration(self, mock_llm: MagicMock, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
        """The stop warning states the blind-compile time and the derived pass budget."""
        mock_llm.probe.return_value = self._probe_output([{"question": "Q1?", "answer": "A1."}])
        mock_llm.evaluate.return_value = self._evaluate_output([{"question": "Q1?", "expected_answer": "A1.", "found_answer": "", "correct": False}])
        mock_llm.diagnose.return_value = self._diagnose_output(["a fact"])
        chunks = _make_chunks(count=1, heading="Test")
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="ollama/test", vlm_model="vlm"),
            embedding=EmbeddingConfig(model="model"),
        )
        config.budget.wicer_max_iterations = 0
        config.budget.wicer_max_seconds = 1800
        config.budget.min_content_length = 0
        compiler = WiCERCompiler(config=config, context_window=_make_test_cw())
        compiler._has_llm = True
        clock = {"t": 0.0}

        def fake_monotonic() -> float:
            return clock["t"]

        def slow_blind_compile(chunks: list[ResolvedChunk], *, trees: list[ChunkTree] | None = None, pinned_facts: list[str] | None = None) -> CompiledWiki:
            del trees, pinned_facts
            if clock["t"] == 0.0:
                clock["t"] = 20_199.5
            return CompiledWiki(
                nodes=[WikiNode(id="n0", title="N", content="X", node_type=NodeType.SECTION)],
                edges=[],
                toc=[{"title": "N", "id": "n0", "level": 1}],
                metadata={"chunk_count": 1},
            )

        def fake_diagnose(failures: list[Any]) -> list[str]:
            del failures
            clock["t"] = 22_000.5
            return ["a fact"]

        monkeypatch.setattr(compiler, "_blind_compile", slow_blind_compile)
        monkeypatch.setattr(compiler, "_diagnose", fake_diagnose)
        with patch("kompend.compilation.wicer.time.monotonic", side_effect=fake_monotonic), caplog.at_level("WARNING"):
            wiki = compiler.compile(chunks)
        assert wiki.metadata["wicer_iterations"] == 1
        assert "20199.5" in caplog.text
        # The stop names the derived pass budget: corpus units, the measured
        # blind-compile recompile allowance, and the effective cap.
        assert "probe batches" in caplog.text
        assert "derived" in caplog.text
        assert "effective 1800s" in caplog.text

    def test_derived_cap_grows_with_slow_model_and_large_corpus(self) -> None:
        """The pass cap derives from corpus units x measured throughput.

        A slow corpus on a slow model derives a larger cap than a small
        corpus on a fast model, and the derivation's terms are reported —
        a bare constant could say neither.
        """
        fast = self._budget_compiler()
        for prompt_tokens, completion_tokens, elapsed_s in ((2000, 100, 2.0), (2000, 400, 3.5), (8000, 100, 6.5)):
            fast._usage_tracker.record(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, model="ollama/test", elapsed_s=elapsed_s)
        slow = self._budget_compiler()
        for prompt_tokens, completion_tokens, elapsed_s in ((2000, 100, 80.0), (2000, 400, 290.0), (8000, 100, 110.0)):
            slow._usage_tracker.record(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, model="ollama/test", elapsed_s=elapsed_s)
        small_chunks = [ResolvedChunk(chunk=_chunk(text="x" * 100, heading="S", chunk_id=f"small_{i}")) for i in range(2)]
        large_chunks = [ResolvedChunk(chunk=_chunk(text="y" * 8000, heading="L", chunk_id=f"large_{i}")) for i in range(30)]
        small_wiki = CompiledWiki(
            nodes=[WikiNode(id="s", title="S", content="short wiki", node_type=NodeType.SECTION)],
            edges=[],
            toc=[{"title": "S", "id": "s", "level": 1}],
            metadata={},
        )
        large_wiki = CompiledWiki(
            nodes=[WikiNode(id="l", title="L", content="y" * 200_000, node_type=NodeType.SECTION)],
            edges=[],
            toc=[{"title": "L", "id": "l", "level": 1}],
            metadata={},
        )
        fast_budget = fast._derive_pass_budget(small_chunks, small_wiki, blind_s=30.0)
        slow_budget = slow._derive_pass_budget(large_chunks, large_wiki, blind_s=30.0)
        assert slow_budget.probe_batches > fast_budget.probe_batches
        assert slow_budget.pass_cap_s > fast_budget.pass_cap_s
        assert slow_budget.priced_by == "fit"
        assert slow_budget.fit_samples == 3
        report = slow_budget.report()
        for term in ("probe batches", "eval segments", "requests", "s/req", "blind", "derived", "effective"):
            assert term in report

    def test_pass_budget_without_fit_prices_from_ceiling(self) -> None:
        """Before the tracker holds enough samples the ceiling prices the pass.

        The first calls are how the fit is learned, so they must not be
        starved by it — and a tiny corpus derives a cap far under the
        configured one, never the configured number itself.
        """
        compiler = self._budget_compiler()
        chunks = _make_chunks(count=1, heading="Test")
        wiki = CompiledWiki(
            nodes=[WikiNode(id="n", title="N", content="X", node_type=NodeType.SECTION)],
            edges=[],
            toc=[{"title": "N", "id": "n", "level": 1}],
            metadata={},
        )
        budget = compiler._derive_pass_budget(chunks, wiki, blind_s=5.0)
        assert budget.priced_by == "ceiling"
        assert budget.fit_samples == 0
        assert budget.turn_s == compiler._config.llm.request_ceiling_s
        assert budget.effective_s == budget.pass_cap_s
        assert budget.pass_cap_s < compiler._max_seconds

    def test_pass_budget_stop_reports_the_derivation(self, mock_llm: MagicMock, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
        """A hung batch cannot silently consume the whole pass.

        The loop stops at the derived cap (not the configured constant),
        and the warning names the derivation's inputs.
        """
        mock_llm.probe.return_value = self._probe_output([{"question": "Q1?", "answer": "A1."}])
        mock_llm.diagnose.return_value = self._diagnose_output(["a fact"])
        chunks = _make_chunks(count=1, heading="Test")
        compiler = self._budget_compiler()
        clock = {"t": 0.0}

        def fake_monotonic() -> float:
            return clock["t"]

        def fast_blind_compile(chunks: list[ResolvedChunk], *, trees: list[ChunkTree] | None = None, pinned_facts: list[str] | None = None) -> CompiledWiki:
            del chunks, trees, pinned_facts
            return CompiledWiki(
                nodes=[WikiNode(id="n0", title="N", content="X", node_type=NodeType.SECTION)],
                edges=[],
                toc=[{"title": "N", "id": "n0", "level": 1}],
                metadata={"chunk_count": 1},
            )

        def hung_evaluate(wiki: CompiledWiki, probes: list[dict]) -> EvalOutcome:
            del wiki
            clock["t"] = 10_000.0  # the eval batch hangs: the pass budget is spent
            judged = [{"question": p.get("question", ""), "expected_answer": p.get("answer", ""), "found_answer": "", "correct": False} for p in probes]
            return EvalOutcome(results=judged, status=WicerEvalStatus.EVALUATED, unevaluated=0)

        monkeypatch.setattr(compiler, "_blind_compile", fast_blind_compile)
        monkeypatch.setattr(compiler, "_evaluate", hung_evaluate)
        with patch("kompend.compilation.wicer.time.monotonic", side_effect=fake_monotonic), caplog.at_level("INFO"):
            wiki = compiler.compile(chunks)
        assert wiki.metadata["wicer_iterations"] == 1
        assert "refinement budget spent" in caplog.text
        assert "probe batches" in caplog.text
        assert "blind" in caplog.text
        assert wiki.metadata["wicer_pass_units"] >= 2
        assert wiki.metadata["wicer_pass_derived_s"] > 0

    def test_custom_base_compiler(self) -> None:
        """A custom BaseCompiler can be injected."""

        class DummyCompiler(BaseCompiler):
            def compile(
                self,
                chunks: list[ResolvedChunk],
                *,
                trees: list[ChunkTree] | None = None,
                pinned_facts: list[str] | None = None,
            ) -> CompiledWiki:
                del chunks, trees, pinned_facts
                return CompiledWiki(
                    nodes=[WikiNode(id="dummy", title="Dummy", content="X", node_type=NodeType.SECTION)],
                    edges=[],
                    toc=[{"title": "Dummy", "id": "dummy", "level": 1}],
                    metadata={"custom": True},
                )

        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="ollama/test", vlm_model="vlm"),
            embedding=EmbeddingConfig(model="model"),
        )
        config.budget.wicer_max_iterations = 3
        compiler = WiCERCompiler(config=config, base_compiler=DummyCompiler())
        c = _chunk(text="test", heading="H")
        wiki = compiler.compile([ResolvedChunk(chunk=c)])
        assert len(wiki.nodes) == 1
        assert wiki.nodes[0].id == "dummy"
        assert wiki.metadata.get("custom") is True

    def _probe_output(self, items: list[dict]) -> WicerProbeOutput:
        return WicerProbeOutput(probes=list(items))

    def _evaluate_output(self, items: list[dict]) -> WicerEvaluateOutput:
        return WicerEvaluateOutput(results=list(items))

    def _diagnose_output(self, facts: list[str]) -> WicerDiagnoseOutput:
        return WicerDiagnoseOutput(critical_facts=list(facts))

    @staticmethod
    def _budget_compiler() -> WiCERCompiler:
        """A loop-ready compiler with an explicit window (no discovery)."""
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="ollama/test", vlm_model="vlm"),
            embedding=EmbeddingConfig(model="model"),
        )
        config.budget.wicer_max_iterations = 0
        config.budget.min_content_length = 0
        compiler = WiCERCompiler(config=config, context_window=_make_test_cw())
        compiler._has_llm = True
        return compiler

    @staticmethod
    def _llm_result(payload: dict | list, content: str = "") -> MagicMock:
        """Build a fake LLMResult with json_data=payload."""
        result = MagicMock()
        if isinstance(payload, dict):
            result.json_data = payload
            result.content = content or json.dumps(payload)
        else:
            # When the LLM returns a bare list, json_data is None and the
            # client falls back to parsing content as JSON.
            result.json_data = None
            result.content = json.dumps(payload)
        return result


class TestWicerEvalUnavailable:
    """An evaluation with no results ends the pass: no diagnose, no recompile."""

    def test_judge_failure_twice_means_no_diagnose_no_recompile(self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
        """A judge that fails twice produces no diagnose call and no recompile.

        The old code returned ``correct: False`` for every probe, so the
        loop diagnosed and recompiled (two blind compiles). The new code
        ends the pass after the first compile and reports unavailable.
        """
        compiler = self._unavailable_compiler()
        blind_calls: list[None] = []

        def fake_blind_compile(
            chunks: list[ResolvedChunk],
            *,
            trees: list[ChunkTree] | None = None,
            pinned_facts: list[str] | None = None,
        ) -> CompiledWiki:
            del chunks, trees, pinned_facts
            blind_calls.append(None)
            return CompiledWiki(
                nodes=[WikiNode(id="n0", title="N", content="X", node_type=NodeType.SECTION)],
                edges=[],
                toc=[{"title": "N", "id": "n0", "level": 1}],
                metadata={"chunk_count": 1},
            )

        diagnose = MagicMock(return_value=WicerDiagnoseOutput(critical_facts=["a fact"]))
        monkeypatch.setattr(compiler, "_blind_compile", fake_blind_compile)
        with (
            patch.object(WicerProbeAgent, "run", return_value=WicerProbeOutput(probes=[{"question": "Q?", "answer": "A."}])),
            patch.object(WicerEvaluateAgent, "run", side_effect=LLMOutputError("boom")),
            patch.object(WicerDiagnoseAgent, "run", diagnose),
            caplog.at_level("WARNING"),
        ):
            wiki = compiler.compile(_make_chunks(count=1, heading="Test"))
        diagnose.assert_not_called()
        assert len(blind_calls) == 1
        assert wiki.metadata["wicer_evaluation_unavailable"] is True
        assert wiki.metadata["wicer_probes_unevaluated"] == 1
        assert wiki.metadata["wicer_probes_passed"] == 0
        assert wiki.metadata["wicer_refinements"] == 0
        assert "other" in caplog.text

    def test_partly_evaluated_probe_set_counts_only_evaluated(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Probes no judge call covered are absent from the outcome, never wrong."""
        compiler = self._unavailable_compiler()
        monkeypatch.setattr(compiler, "_eval_probe_batches", lambda segment, probes: [[(0, probes[0])], [(1, probes[1])]])
        judge = MagicMock(
            side_effect=[
                WicerEvaluateOutput(results=[{"question": "Q0?", "expected_answer": "A0.", "found_answer": "A0.", "correct": True}]),
                LLMOutputError("boom"),
            ]
        )
        diagnose = MagicMock(return_value=WicerDiagnoseOutput(critical_facts=[]))
        with (
            patch.object(
                WicerProbeAgent,
                "run",
                return_value=WicerProbeOutput(probes=[{"question": "Q0?", "answer": "A0."}, {"question": "Q1?", "answer": "A1."}]),
            ),
            patch.object(WicerEvaluateAgent, "run", judge),
            patch.object(WicerDiagnoseAgent, "run", diagnose),
        ):
            wiki = compiler.compile(_make_chunks(count=1, heading="Test"))
        assert wiki.metadata["wicer_probes_passed"] == 1
        assert wiki.metadata["wicer_probes_unevaluated"] == 1
        assert wiki.metadata["wicer_evaluation_unavailable"] is False
        assert wiki.metadata["wicer_refinements"] == 0
        diagnose.assert_not_called()

    def test_failed_batch_is_retried_once_smaller(self) -> None:
        """A failed judge batch is retried once at half size before giving up."""
        compiler = self._unavailable_compiler()
        answered = WicerEvaluateOutput(results=[{"question": "Q?", "expected_answer": "A.", "found_answer": "A.", "correct": True}])
        judge = MagicMock(side_effect=[LLMOutputError("boom"), answered, answered])
        with (
            patch.object(
                WicerProbeAgent,
                "run",
                return_value=WicerProbeOutput(probes=[{"question": "Q0?", "answer": "A0."}, {"question": "Q1?", "answer": "A1."}]),
            ),
            patch.object(WicerEvaluateAgent, "run", judge),
        ):
            wiki = compiler.compile(_make_chunks(count=1, heading="Test"))
        assert judge.call_count == 3
        assert wiki.metadata["wicer_probes_passed"] == 2
        assert wiki.metadata["wicer_probes_unevaluated"] == 0
        assert wiki.metadata["wicer_evaluation_unavailable"] is False

    def test_judge_batches_split_under_a_slow_fit(self) -> None:
        """One verdict per probe: a slow model judges fewer probes per request."""
        compiler = self._unavailable_compiler()
        for prompt_tokens, completion_tokens, elapsed_s in ((2000, 100, 80.0), (2000, 400, 290.0), (8000, 100, 110.0)):
            compiler._usage_tracker.record(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, model="ollama/test", elapsed_s=elapsed_s)
        probes = [{"question": f"Q{i}?", "answer": "y" * 2000} for i in range(10)]
        batches = compiler._eval_probe_batches("short segment", probes)
        assert len(batches) > 1
        assert [index for batch in batches for index, _ in batch] == list(range(10))

    def test_no_fit_judges_everything_in_one_request(self) -> None:
        """Before the tracker holds a fit the judge is not starved by sizing."""
        compiler = self._unavailable_compiler()
        probes = [{"question": f"Q{i}?", "answer": "y" * 2000} for i in range(10)]
        batches = compiler._eval_probe_batches("short segment", probes)
        assert len(batches) == 1
        assert [index for index, _ in batches[0]] == list(range(10))

    def test_summary_says_evaluation_unavailable(self, capsys: pytest.CaptureFixture[str]) -> None:
        """The run summary says the evaluation was unavailable, never N failed."""
        wiki = CompiledWiki(
            nodes=[WikiNode(id="n0", title="N", content="X", node_type=NodeType.SECTION)],
            edges=[],
            toc=[],
            metadata={
                "wicer_iterations": 1,
                "wicer_refinements": 0,
                "wicer_evaluation_unavailable": True,
                "wicer_probes_unevaluated": 3,
                "compile_duration_s": 5.0,
            },
        )
        print_compile_summary(wiki)
        out = " ".join(capsys.readouterr().out.split())
        assert "evaluation unavailable" in out
        assert "3 probe(s) unevaluated" in out
        assert "failed" not in out

    def test_summary_names_an_unavailable_decision_model(self, capsys: pytest.CaptureFixture[str]) -> None:
        """An outage reads as unavailable with a degraded count — never as model verdicts."""
        print_compile_summary(self._decision_wiki("unavailable", degraded=2))
        out, err = capsys.readouterr()
        assert "decision model unavailable" in out
        assert "2 segment(s) kept the deterministic path" in err
        assert "failed" not in out

    def test_summary_names_a_quiet_sidecar(self, capsys: pytest.CaptureFixture[str]) -> None:
        """Not configured is a clean deterministic run, not an outage: no warning."""
        print_compile_summary(self._decision_wiki("not_configured"))
        out, err = capsys.readouterr()
        assert "decision model not_configured" in out
        assert err == ""

    def test_summary_names_an_answering_sidecar(self, capsys: pytest.CaptureFixture[str]) -> None:
        print_compile_summary(self._decision_wiki("answered"))
        out, err = capsys.readouterr()
        assert "decision model answered" in out
        assert err == ""

    def test_summary_without_sidecar_evidence_says_nothing(self, capsys: pytest.CaptureFixture[str]) -> None:
        """Runs predating the metadata keys print no decision line at all."""
        wiki = CompiledWiki(
            nodes=[WikiNode(id="n0", title="N", content="X", node_type=NodeType.SECTION)],
            edges=[],
            toc=[],
            metadata={},
        )
        print_compile_summary(wiki)
        out = capsys.readouterr().out
        assert "decision model" not in out
        assert "figures skipped" not in out

    @staticmethod
    def _decision_wiki(state: str, degraded: int = 0) -> CompiledWiki:
        return CompiledWiki(
            nodes=[WikiNode(id="n0", title="N", content="X", node_type=NodeType.SECTION)],
            edges=[],
            toc=[],
            metadata={
                "decision_model_state": state,
                "decision_degraded_segments": degraded,
            },
        )

    @staticmethod
    def _unavailable_compiler() -> WiCERCompiler:
        """A loop-ready compiler with an explicit window (no discovery)."""
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="ollama/test", vlm_model="vlm"),
            embedding=EmbeddingConfig(model="model"),
        )
        config.budget.wicer_max_iterations = 1
        config.budget.min_content_length = 0
        compiler = WiCERCompiler(config=config, context_window=_make_test_cw())
        compiler._has_llm = True
        return compiler


class TestWiCERUsageAccounting:
    """WiCER's usage accounting through the shared tracker."""

    def test_done_line_counts_the_agents_calls(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The done line reports the calls the three WiCER agents made.

        The aggregation read attributes that were never set (the agents are
        locals of their step methods), so every run reported 0 calls and
        0 tokens.
        """
        monkeypatch.setattr(agent_models, "build_model", lambda *_args, **_kwargs: TestModel())
        chunks = _make_chunks(count=1, heading="Test")
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="ollama/test", vlm_model="vlm"),
            embedding=EmbeddingConfig(model="model"),
        )
        config.budget.wicer_max_iterations = 1
        config.budget.min_content_length = 0
        compiler = WiCERCompiler(config=config, context_window=_make_test_cw())
        wiki = compiler.compile(chunks)
        assert wiki.metadata["wicer_llm_calls"] >= 1
        assert wiki.metadata["wicer_llm_prompt_tokens"] > 0


# ===========================================================================
#  Integration: WiCER with real GraphCompiler
# ===========================================================================


class TestWiCERWithGraphCompiler:
    """WiCERCompiler wrapping a real GraphCompiler."""

    def test_compiles_multi_section_doc(self) -> None:
        chunks = _make_diverse_chunks()
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="ollama/test", vlm_model="vlm"),
            embedding=EmbeddingConfig(model="model"),
        )
        config.budget.wicer_max_iterations = 1
        compiler = WiCERCompiler(config=config, context_window=_make_test_cw())
        wiki = compiler.compile(chunks)
        assert len(wiki.nodes) == 4  # 4 sections
        assert "kompend" in str(wiki.edges)
        assert wiki.metadata["chunk_count"] == 8

    def test_default_initializer(self) -> None:
        """WiCERCompiler() creates a GraphCompiler internally."""
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="ollama/test", vlm_model="vlm"),
            embedding=EmbeddingConfig(model="model"),
        )
        config.budget.wicer_max_iterations = 3
        compiler = WiCERCompiler(config=config, context_window=_make_test_cw())
        assert compiler._compiler is not None
        assert isinstance(compiler._compiler, GraphCompiler)

    @pytest.fixture(autouse=True)
    def _no_llm(self) -> None:  # noqa: ANN202 — generator fixture
        return


# ===========================================================================
#  Empty-node filtering (knox-wgt.4)
# ===========================================================================


class TestEmptyNodeFiltering:
    """Title-only / heading-only pages are filtered by min_content_length."""

    def test_effective_content_length_strips_headings(self) -> None:
        assert BaseCompiler.effective_content_length("# Title\nBody text here.") == len("Body text here.")
        assert BaseCompiler.effective_content_length("# Title") == 0

    def test_filter_empty_groups_keeps_root_and_nonempty(self) -> None:
        groups = {
            "_root": [ResolvedChunk(chunk=_chunk("Overview text.", heading="", chunk_id="r"))],
            "Title Only": [ResolvedChunk(chunk=_chunk("# Title Only", heading="Title Only", chunk_id="t"))],
            "Has Body": [ResolvedChunk(chunk=_chunk("# Has Body\nSome useful content here.", heading="Has Body", chunk_id="b"))],
        }
        filtered = BaseCompiler.filter_empty_groups(groups, min_content_length=10)
        assert "_root" in filtered
        assert "Has Body" in filtered
        assert "Title Only" not in filtered

    def test_filter_empty_groups_drops_only_empty_content(self) -> None:
        """min_content_length is a warning threshold — it never keeps empty content alive."""
        groups = {"Title Only": [ResolvedChunk(chunk=_chunk("# Title Only", heading="Title Only", chunk_id="t"))]}
        assert BaseCompiler.filter_empty_groups(groups, min_content_length=0) == {}

    def test_filter_empty_groups_keeps_short_content(self) -> None:
        """Content shorter than the warning threshold is kept — size never excludes."""
        groups = {"Short": [ResolvedChunk(chunk=_chunk("# Short\nTiny.", heading="Short", chunk_id="s"))]}
        assert "Short" in BaseCompiler.filter_empty_groups(groups, min_content_length=500)

    def test_filter_empty_nodes_keeps_overview(self) -> None:
        nodes = [
            WikiNode(id="n1", title="Overview", content="Brief.", node_type=NodeType.OVERVIEW),
            WikiNode(id="n2", title="Stub", content="# Stub", node_type=NodeType.CONCEPT),
        ]
        filtered = BaseCompiler.filter_empty_nodes(nodes, min_content_length=10)
        assert len(filtered) == 1
        assert filtered[0].id == "n1"

    def test_filter_empty_nodes_keeps_short_content(self) -> None:
        """A short concept node is kept — only nodes without body text are dropped."""
        nodes = [WikiNode(id="n1", title="Short", content="Tiny.", node_type=NodeType.CONCEPT)]
        filtered = BaseCompiler.filter_empty_nodes(nodes, min_content_length=500)
        assert len(filtered) == 1

    def test_graph_compiler_filters_heading_only_nodes(self) -> None:
        chunks = [
            ResolvedChunk(chunk=_chunk("# Title Only", heading="Title Only", chunk_id="c1")),
            ResolvedChunk(chunk=_chunk("This section has enough body text to remain." * 3, heading="Real Section", chunk_id="c2")),
        ]
        compiler = GraphCompiler("model", min_content_length=20)
        wiki = compiler.compile(chunks)
        assert len(wiki.nodes) == 1
        assert wiki.nodes[0].title == "Real Section"

    def test_dedup_content_duplicate_nodes_drops_identical_body(self) -> None:
        """knox-h7bm: singular/plural pages with identical content collapse to one."""
        body = "Phoneme posteriorgrams are dense representations of phoneme probabilities."
        nodes = [
            WikiNode(id="phoneme-posteriorgram", title="Phoneme Posteriorgram", content=body, node_type=NodeType.CONCEPT),
            WikiNode(id="phoneme-posteriorgrams", title="Phoneme Posteriorgrams", content=body, node_type=NodeType.CONCEPT),
        ]
        kept = BaseCompiler.dedup_content_duplicate_nodes(nodes)
        assert len(kept) == 1

    def test_dedup_content_duplicate_nodes_keeps_distinct_bodies(self) -> None:
        nodes = [
            WikiNode(id="a", title="A", content="Alpha concept body.", node_type=NodeType.CONCEPT),
            WikiNode(id="b", title="B", content="Beta concept body.", node_type=NodeType.CONCEPT),
        ]
        kept = BaseCompiler.dedup_content_duplicate_nodes(nodes)
        assert len(kept) == 2


class TestDeduplication:
    def test_repeated_heading_prefix_collapsed(self) -> None:
        c1 = _chunk(
            text="[2. Methods] First paragraph about methods.",
            heading="2. Methods",
            chunk_id="c1",
        )
        c2 = _chunk(
            text="[2. Methods] Second paragraph with more detail.",
            heading="2. Methods",
            chunk_id="c2",
        )
        rc1 = ResolvedChunk(chunk=c1)
        rc2 = ResolvedChunk(chunk=c2)
        wiki = GraphCompiler("model").compile([rc1, rc2])
        assert len(wiki.nodes) == 1
        content = wiki.nodes[0].content
        assert "[2. Methods]" not in content
        assert "First paragraph" in content
        assert "Second paragraph" in content

    def test_duplicate_paragraph_removed(self) -> None:
        para = "Posteriorgrams are used in the M-Measure."
        c1 = _chunk(text=para, heading="Methods", chunk_id="c1")
        c2 = _chunk(text=para, heading="Methods", chunk_id="c2")
        rc1 = ResolvedChunk(chunk=c1)
        rc2 = ResolvedChunk(chunk=c2)
        wiki = GraphCompiler("model").compile([rc1, rc2])
        assert wiki.nodes[0].content.count(para) == 1

    def test_reference_prefix_stripped(self) -> None:
        c1 = _chunk(
            text="[7. References] Smith, J. (2020). Important paper.",
            heading="7. References",
            chunk_id="c1",
        )
        c2 = _chunk(
            text="[7. References] Doe, A. (2021). Another study.",
            heading="7. References",
            chunk_id="c2",
        )
        rc1 = ResolvedChunk(chunk=c1)
        rc2 = ResolvedChunk(chunk=c2)
        wiki = GraphCompiler("model").compile([rc1, rc2])
        content = wiki.nodes[0].content
        assert "[7. References]" not in content
        assert "Smith, J. (2020)" in content
        assert "Doe, A. (2021)" in content

    def test_similar_but_different_paragraphs_kept(self) -> None:
        c1 = _chunk(text="The model was trained on data A.", heading="Training", chunk_id="c1")
        c2 = _chunk(text="The model was tested on data B.", heading="Training", chunk_id="c2")
        rc1 = ResolvedChunk(chunk=c1)
        rc2 = ResolvedChunk(chunk=c2)
        wiki = GraphCompiler("model").compile([rc1, rc2])
        content = wiki.nodes[0].content
        assert "trained on data A" in content
        assert "tested on data B" in content

    def test_deduplicate_group_text_empty(self) -> None:
        assert BaseCompiler.deduplicate_group_text([]) == ""


class TestTwoPhaseConceptSalvage:
    """knox-nbbx (concept-name salvage) + generation failure handling."""

    def test_concept_pages_skips_empty_names_without_silent_empty_result(self) -> None:
        """knox-nbbx regression: a bad extraction must not yield zero concept pages.

        Name salvage for ``concept``/``title`` drift keys now happens at
        PydanticAI validation (``schema.Concept.name`` is required), so
        ``Extraction.concepts`` only ever holds validated models. The remaining
        invariant: empty-name concepts are skipped, valid ones still produce
        pages (was: empty -> silent error).
        """
        ext_set = ExtractionSet()
        ext_set.add(
            Extraction(
                source="src.pdf",
                concepts=[
                    Concept(name="Phoneme Posteriorgram", definition="A dense representation."),
                    Concept(name="", definition="Attending to the better ear."),
                ],
            )
        )
        pages = ext_set.concept_pages()
        names = {p["name"] for p in pages}
        assert "Phoneme Posteriorgram" in names
        assert all(p.get("definitions") for p in pages)

    def test_entity_pages_merge_and_dedup(self) -> None:
        """Entities merge by normalized key with kind='entity' pre-assigned."""
        ext_set = ExtractionSet()
        ext_set.add(
            Extraction(
                source="a.pdf",
                entities=[
                    Entity(name="ITU-T", type="Organization", context="Published P.863."),
                    Entity(name="itu-t", type="Organization"),
                    Entity(name="", type="Organization"),
                ],
            )
        )
        ext_set.add(
            Extraction(
                source="b.pdf",
                entities=[Entity(name="ITU-T", type="", context="Standards body.")],
            )
        )
        pages = ext_set.entity_pages()
        assert len(pages) == 1
        page = pages[0]
        assert page["kind"] == "entity"
        assert page["name"] == "ITU-T"
        assert page["type"] == "Organization"
        assert sorted(page["sources"]) == ["a.pdf", "b.pdf"]
        assert page["definitions"] == ["Published P.863.", "Standards body."]

    def test_generation_failure_raises(self) -> None:
        """When generation LLM calls all fail, compile raises LLMOutputError — no silent empty wiki."""
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="ollama/test", vlm_model="vlm"),
            embedding=EmbeddingConfig(model="hash"),
        )
        config.no_cache = True
        compiler = TwoPhaseCompiler(config=config, base=GraphCompiler("model"))
        ext_set = ExtractionSet()
        ext_set.add(
            Extraction(
                source="src.pdf",
                concepts=[Concept(name="Listening Effort", definition="The effort to understand speech.")],
            )
        )
        chunks = _make_chunks(count=3, heading="Some Heading")
        # Extraction succeeds, generation fails on every pass (all calls fail).
        failing_agent = MagicMock()
        failing_agent.run.side_effect = LLMOutputError("generation failed")
        with (
            patch.object(compiler, "extract", return_value=ext_set),
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=failing_agent),
            pytest.raises(LLMOutputError, match=r"produced no page\(s\) for any of its 1 assigned concept\(s\)"),
        ):
            compiler.compile(chunks)

    def test_failure_before_the_first_fetch_does_not_blame_tool_calling(self) -> None:
        """A dead request with zero fetches must read as a sizing problem, not "never called"."""
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="ollama/test", vlm_model="vlm"),
            embedding=EmbeddingConfig(model="hash"),
        )
        config.no_cache = True
        compiler = TwoPhaseCompiler(config=config, base=GraphCompiler("model"))
        ext_set = ExtractionSet()
        ext_set.add(
            Extraction(
                source="src.pdf",
                concepts=[Concept(name="Listening Effort", definition="The effort to understand speech.")],
            )
        )
        failing_agent = MagicMock()
        failing_agent.run.side_effect = LLMOutputError("Tool 'final_result' exceeded max retries count of 1")
        with (
            patch.object(compiler, "extract", return_value=ext_set),
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=failing_agent),
            pytest.raises(LLMOutputError) as excinfo,
        ):
            compiler.compile(_make_chunks(count=3, heading="Some Heading"))

        message = str(excinfo.value)
        assert "the request failed before it called fetch_concepts" in message
        assert "never called the fetch_concepts tool" not in message
        assert "context window" in message


class TestVlmArtifactFiltering:
    """knox-ary0: vlm_filtered/vlm_skipped must never become concept pages."""

    def test_vlm_markers_not_in_graph_concept_pages(self) -> None:
        compiler = GraphCompiler("model", min_concept_sources=2, max_concept_pages=50)
        wiki = compiler.compile(self._make_vlm_chunks())
        concept_titles = {n.title for n in wiki.nodes if n.metadata.get("cross_cutting")}
        assert "vlm_filtered" not in concept_titles
        assert "vlm_skipped" not in concept_titles
        assert "Real Entity" in concept_titles

    def test_vlm_markers_not_in_extraction_concept_pages(self) -> None:
        ext_set = ExtractionSet()
        ext_set.add(
            Extraction(
                source="src.pdf",
                concepts=[
                    Concept(name="vlm_filtered", definition="Internal marker."),
                    Concept(name="vlm_skipped", definition="Internal marker."),
                    Concept(name="Listening Effort", definition="Real concept."),
                ],
            )
        )
        pages = ext_set.concept_pages()
        names = {p["name"] for p in pages}
        assert "vlm_filtered" not in names
        assert "vlm_skipped" not in names
        assert "Listening Effort" in names

    def _make_vlm_chunks(self) -> list[ResolvedChunk]:
        """Two chunks from different sources both carrying vlm_filtered entity."""
        c1 = ResolvedChunk(
            chunk=_chunk("Some text.", heading="Intro", chunk_id="c1", source_file=Path("a.pdf")),
            entities=[{"name": "vlm_filtered", "type": "Term"}, {"name": "Real Entity", "type": "Term"}],
        )
        c2 = ResolvedChunk(
            chunk=_chunk("More text.", heading="Intro", chunk_id="c2", source_file=Path("b.pdf")),
            entities=[{"name": "vlm_skipped", "type": "Term"}, {"name": "Real Entity", "type": "Term"}],
        )
        return [c1, c2]


class TestBatchFailureTracker:
    """_BatchFailureTracker: per-batch retry failure accounting → stop threshold."""

    def test_below_minimum_does_not_stop(self) -> None:
        tracker = BatchFailureTracker()
        # All fail but below the minimum sample size — must not stop (small compile)
        for _ in range(_FAILURE_THRESHOLD_MIN - 1):
            tracker.record(failed=True)
        assert tracker.should_stop() is False

    def test_clears_threshold_at_high_failure_rate(self) -> None:
        tracker = BatchFailureTracker()
        # 6 batches, 4 failed (>50%) → stop
        for failed in [True, True, False, True, True, False]:
            tracker.record(failed=failed)
        assert tracker.total == 6
        assert tracker.failed == 4
        assert tracker.should_stop() is True

    def test_low_failure_rate_does_not_stop(self) -> None:
        tracker = BatchFailureTracker()
        # 6 batches, 2 failed (33%) → under 50%, keep going
        for failed in [True, True, False, False, False, False]:
            tracker.record(failed=failed)
        assert tracker.should_stop() is False


class TestSlugifyLengthCap:
    """_slugify caps overly-long titles to stay within filesystem limits.

    Regression: the LLM sometimes emits a full sentence as a concept title,
    which slugified to 300+ chars and crashed write_text with
    ``OSError: [Errno 22] Invalid argument`` on Windows (255-char component limit).
    """

    def test_short_title_unchanged(self) -> None:
        assert slugify("Stochastic Gradient Descent") == "stochastic-gradient-descent"

    def test_long_title_is_capped(self) -> None:
        sentence = (
            "The training was performed in up to 20 epochs, stopping when the "
            "relative improvement was lower than 0.001. The starting learning "
            "rate was 0.008, halving it every time the relative improvement was "
            "lower than 0.01. These changes were the only modifications to an "
            "otherwise vanilla stochastic gradient descent optimizer."
        )
        slug = slugify(sentence)
        assert len(slug) <= _SLUG_MAX_LENGTH
        assert len(slug) > 0

    def test_distinct_long_titles_get_distinct_slugs(self) -> None:
        base = "word " * 50  # well over the cap
        a = slugify(base + " alpha ending")
        b = slugify(base + " beta ending")
        # Same prefix, different long titles → different hash suffixes
        assert a != b


class TestDecisionMetadataWriter:
    """The compiler owns the canonical decision-tier metadata keys.

    The flow reports provisional facts; the writer turns them into the
    ``decision_model_state`` / ``decision_degraded_segments`` contract the
    summary and the run report read.
    """

    def test_holes_mean_unavailable(self) -> None:
        wiki = self._wiki()
        _write_decision_metadata(wiki, decision_enabled=True, engaged=True, unjudged=["seg_1", "seg_0"])
        assert wiki.metadata["decision_model_state"] == "unavailable"
        assert wiki.metadata["decision_degraded_segments"] == 2
        assert wiki.metadata["decision_unjudged_segments"] == ["seg_0", "seg_1"]

    def test_clean_engagement_means_answered(self) -> None:
        wiki = self._wiki()
        _write_decision_metadata(wiki, decision_enabled=True, engaged=True, unjudged=[])
        assert wiki.metadata["decision_model_state"] == "answered"
        assert wiki.metadata["decision_degraded_segments"] == 0
        assert "decision_unjudged_segments" not in wiki.metadata

    def test_disabled_sidecar_means_not_configured(self) -> None:
        wiki = self._wiki()
        _write_decision_metadata(wiki, decision_enabled=False, engaged=False, unjudged=[])
        assert wiki.metadata["decision_model_state"] == "not_configured"
        assert wiki.metadata["decision_degraded_segments"] == 0

    def test_enabled_but_idle_writes_no_state(self) -> None:
        """A run that never needed the tier prints no decision line."""
        wiki = self._wiki()
        _write_decision_metadata(wiki, decision_enabled=True, engaged=False, unjudged=[])
        assert "decision_model_state" not in wiki.metadata
        assert wiki.metadata["decision_degraded_segments"] == 0

    @staticmethod
    def _wiki() -> CompiledWiki:
        return CompiledWiki(nodes=[], edges=[], toc=[], metadata={})


class _CachingBaseCompiler(BaseCompiler):
    """A base compiler that exposes a real cache store to the loop."""

    def __init__(self, store: CacheStore) -> None:
        super().__init__()
        self._cache_store = store

    def compile(
        self,
        chunks: list[ResolvedChunk],
        *,
        trees: list[ChunkTree] | None = None,
        pinned_facts: list[str] | None = None,
    ) -> CompiledWiki:
        del chunks, trees, pinned_facts
        return CompiledWiki(nodes=[], edges=[], toc=[], metadata={})


class TestWiCERCaching:
    """Probes and judgements persist, so a cancelled refinement pass keeps its work."""

    def test_a_probe_batch_is_served_from_the_cache(self, tmp_path: Path) -> None:
        """The same batch text costs one probe call, however often it is asked."""
        compiler = self._compiler(tmp_path)
        probes = [{"question": "What is WiCER?", "answer": "An iterative loop."}]

        with patch.object(WicerProbeAgent, "run", return_value=WicerProbeOutput(probes=probes)) as probe_run:
            first = compiler._probe_batch("source text")
            second = compiler._probe_batch("source text")

        assert first == probes
        assert second == probes
        assert probe_run.call_count == 1

    def test_a_judgement_is_cached_per_segment(self, tmp_path: Path) -> None:
        """A judge call is replayed for the same wiki text, re-asked for new text."""
        compiler = self._compiler(tmp_path)
        probes = [{"question": "What is WiCER?", "answer": "An iterative loop."}]
        batch = [(0, probes[0])]
        judged = [{"question": "What is WiCER?", "expected_answer": "An iterative loop.", "found_answer": "An iterative loop.", "correct": True}]

        with patch.object(WicerEvaluateAgent, "run", return_value=WicerEvaluateOutput(results=judged)) as judge_run:
            first = compiler._run_judge("the wiki text", batch, {})
            second = compiler._run_judge("the wiki text", batch, {})
            compiler._run_judge("a changed wiki text", batch, {})

        assert first == {0: judged[0]}
        assert second == first
        # Two calls: the changed segment is a new question, the repeat is a hit.
        assert judge_run.call_count == 2

    @staticmethod
    def _compiler(tmp_path: Path) -> WiCERCompiler:
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="ollama/test", vlm_model="vlm"),
            embedding=EmbeddingConfig(model="model"),
        )
        config.budget.wicer_max_iterations = 0
        store = CacheStore(tmp_path / ".kompend" / "kompend.db", tmp_path)
        compiler = WiCERCompiler(
            config=config,
            context_window=_make_test_cw(),
            base_compiler=_CachingBaseCompiler(store),
        )
        compiler._has_llm = True
        return compiler


# ===========================================================================
#  Helpers
# ===========================================================================


def _make_test_cw() -> ContextWindow:
    """Build a minimal ContextWindow for tests (no real LLM calls)."""
    return ContextWindow(max_input=128000, max_output=32768, source=ContextSource.FALLBACK)


def _make_chunks(
    count: int = 3,
    heading: str = "Section 1",
) -> list[ResolvedChunk]:
    """Create a list of ResolvedChunks with optional entities."""
    chunks: list[ResolvedChunk] = []
    for i in range(count):
        c = _chunk(
            text=f"Content for chunk {i}. Entity reference to kompend.",
            heading=heading,
            chunk_id=f"chunk_{i:03d}",
        )
        rc = ResolvedChunk(
            chunk=c,
            entities=[Entity(name="kompend", type="PROJECT", context="knowledge base").model_dump()] if i == 0 else [],
        )
        chunks.append(rc)
    return chunks


def _make_diverse_chunks() -> list[ResolvedChunk]:
    """Chunks across multiple headings for cross-section edge testing."""
    chunks: list[ResolvedChunk] = []
    for section in ["Introduction", "Methods", "Results", "Conclusion"]:
        for i in range(2):
            c = _chunk(
                text=f"{section} content paragraph {i}.",
                heading=section,
                chunk_id=f"chunk_{section.lower()}_{i}",
            )
            rc = ResolvedChunk(
                chunk=c,
                entities=[
                    {"name": "kompend", "type": "PROJECT", "context": "knowledge base"},
                    {"name": "WiCER", "type": "METHOD", "context": "compilation loop"},
                ],
            )
            chunks.append(rc)
    return chunks


def test_a_split_childs_figure_names_the_parent_that_owns_it(tmp_path: Path) -> None:
    """The extraction stamps the owner so the writer can pick the parent's directory.

    The chunk carries the split provenance (stamped by the parse stage), the
    child is the attribution (``source_file``), and the parent — resolved
    through the splitting package, not by a literal key — is the owner.
    """
    child = tmp_path / "sources" / "packet#p005-009.pdf"
    parent = tmp_path / "sources" / "packet.pdf"
    rc = _image_chunk(
        child,
        metadata={
            MetadataField.SPLIT_PARENT_STEM.value: "packet",
            MetadataField.SPLIT_PARENT_SOURCE.value: parent.as_posix(),
            MetadataField.SPLIT_PAGES.value: "p005-009",
        },
    )

    (image,) = extract_images_from_chunks([rc])

    assert image["source_file"] == str(child)
    assert image["attachment_owner"] == parent.as_posix()


def test_an_ordinary_sources_figure_carries_no_owner(tmp_path: Path) -> None:
    """No split provenance → no owner key; the source owns its own figures."""
    source = tmp_path / "sources" / "report.pdf"
    (image,) = extract_images_from_chunks([_image_chunk(source)])

    assert image["source_file"] == str(source)
    assert "attachment_owner" not in image


def _image_chunk(source_file: Path, *, metadata: dict[str, Any] | None = None) -> ResolvedChunk:
    """A resolved image chunk, with the element metadata a parser would set."""
    image_path = ".kompend/cache/images/fig.png"
    return ResolvedChunk(
        chunk=Chunk(
            id="chunk_image",
            text="",
            element_types=[ElementType.IMAGE],
            source_elements=[0],
            source_file=source_file,
            metadata={MetadataField.IMAGE_FILE.value: image_path, **(metadata or {})},
        ),
    )


def _chunk(
    text: str = "Sample text.",
    heading: str = "",
    chunk_id: str = "chunk_001",
    source_file: Path | None = None,
) -> Chunk:
    return Chunk(
        id=chunk_id,
        text=text,
        element_types=[ElementType.TEXT],
        source_elements=[0],
        heading_context=heading,
        source_file=source_file,
    )

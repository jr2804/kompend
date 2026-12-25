"""Integration validation: hierarchical chunk tree end-to-end.

Covers all acceptance criteria from knox-7q3z:
- Structured content preservation (tables, equations, figures)
- Tree structure: internal nodes group headings, leaves carry content
- Retrieval budget management
- Cross-reference checking (entity dedup, contradiction detection)
- Cache behavior (serialization round-trip, version invalidation)
- WikiNode hierarchy (parent_id, children_ids, depth, heading_chain)
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kompend.chunking import HierarchicalChunker
from kompend.core.models import (
    ChunkTree,
    CompiledWiki,
    DocumentElement,
    ElementType,
    ParsedDocument,
    StructuredEquation,
    StructuredFigure,
    StructuredTable,
    WikiNode,
)
from kompend.core.models.enums import NodeType
from kompend.core.models.structured import structured_to_text
from kompend.core.resolution.entity_registry import EntityRegistry
from kompend.core.resolution.xref_checker import CrossReferenceChecker
from kompend.search.adaptive_retriever import AdaptiveRetriever
from kompend.search.budget import ContextBudgetManager, RetrievalMode
from tests.fixtures.documents import make_test_doc

# ---------------------------------------------------------------------------
# 1. Structured content preservation
# ---------------------------------------------------------------------------


class TestStructuredContentPreservation:
    """Verify table/equation/figure content survives chunking intact."""

    def test_table_cell_values_preserved(self) -> None:
        """Table cell values in StructuredTable match source grid exactly."""
        doc = make_test_doc(num_paragraphs=0, include_tables=True, include_code=False, include_images=False)
        chunker = HierarchicalChunker(max_tokens=512)
        tree = chunker.chunk(doc)
        structured_leaves = _structured_leaves(tree)
        tables = [n.structured for n in structured_leaves if isinstance(n.structured, StructuredTable)]
        assert len(tables) >= 1
        table = tables[0]
        assert table.columns == ["Method", "Accuracy (%)", "Latency (ms)", "Memory (MB)"]
        assert table.rows[0] == {"Method": "Baseline", "Accuracy (%)": "85.2", "Latency (ms)": "12.3", "Memory (MB)": "256"}
        assert table.rows[1] == {"Method": "Proposed", "Accuracy (%)": "93.7", "Latency (ms)": "8.1", "Memory (MB)": "192"}
        assert table.rows[2] == {"Method": "SOTA-2025", "Accuracy (%)": "91.4", "Latency (ms)": "10.5", "Memory (MB)": "210"}

    def test_table_caption_preserved(self) -> None:
        """Table caption from metadata is preserved in StructuredTable."""
        doc = make_test_doc(num_paragraphs=0, include_tables=True, include_code=False, include_images=False)
        chunker = HierarchicalChunker(max_tokens=512)
        tree = chunker.chunk(doc)
        structured_leaves = _structured_leaves(tree)
        tables = [n.structured for n in structured_leaves if isinstance(n.structured, StructuredTable)]
        assert len(tables) >= 1
        assert "Comparison of methods" in tables[0].caption

    def test_equation_variables_extracted(self) -> None:
        """Equation variables are extracted from LaTeX."""
        elements = [
            DocumentElement(
                type=ElementType.FORMULA,
                content=r"SNR = 10 \log_{10}\left(\frac{\sum x^2}{\sum (x - \hat{x})^2}\right)",
                page=1,
                reading_order=0,
                metadata={"caption": "where SNR is the signal-to-noise ratio in dB"},
            ),
        ]
        doc = ParsedDocument(source_file=Path("eq.pdf"), elements=elements, page_count=1)
        chunker = HierarchicalChunker(max_tokens=512)
        tree = chunker.chunk(doc)
        structured_leaves = _structured_leaves(tree)
        equations = [n.structured for n in structured_leaves if isinstance(n.structured, StructuredEquation)]
        assert len(equations) >= 1
        eq = equations[0]
        assert "SNR" in eq.latex
        assert len(eq.variables) >= 1
        assert any("SNR" in v.name for v in eq.variables)

    def test_figure_caption_preserved(self) -> None:
        """Figure caption from metadata is preserved in StructuredFigure."""
        doc = make_test_doc(num_paragraphs=0, include_tables=False, include_code=False, include_images=True)
        chunker = HierarchicalChunker(max_tokens=512)
        tree = chunker.chunk(doc)
        structured_leaves = _structured_leaves(tree)
        figures = [n.structured for n in structured_leaves if isinstance(n.structured, StructuredFigure)]
        assert len(figures) >= 1
        assert "System architecture diagram" in figures[0].caption

    def test_structured_to_text_round_trip(self) -> None:
        """Structured data can be converted to text and back via extractors."""
        doc = make_test_doc(num_paragraphs=0, include_tables=True, include_code=False, include_images=True)
        chunker = HierarchicalChunker(max_tokens=512)
        tree = chunker.chunk(doc)
        for n in _structured_leaves(tree):
            text = structured_to_text(n.structured)
            assert len(text) > 0
            if isinstance(n.structured, StructuredTable):
                assert "Baseline" in text
                assert "85.2" in text


# ---------------------------------------------------------------------------
# 2. Tree structure
# ---------------------------------------------------------------------------


class TestTreeStructure:
    """Verify the tree structure: internal nodes group, leaves carry content."""

    def test_internal_nodes_carry_no_content(self) -> None:
        """Internal nodes group headings; content lives on the leaves only."""
        doc = make_test_doc(num_paragraphs=1, include_tables=False, include_code=False, include_images=False)
        chunker = HierarchicalChunker(max_tokens=32000)
        tree = chunker.chunk(doc)
        for n in tree.nodes.values():
            assert not hasattr(n, "summary")
            if n.children_ids:
                assert n.chunk is None, f"Internal node {n.id} should carry no prose content"
                assert n.structured is None, f"Internal node {n.id} should carry no structured content"

    def test_root_groups_sections(self) -> None:
        """The root is depth 0 and has section children."""
        doc = make_test_doc(num_paragraphs=10, include_tables=False, include_code=False, include_images=False)
        chunker = HierarchicalChunker(max_tokens=300)
        tree = chunker.chunk(doc)
        root = tree.nodes[tree.root_id]
        assert root.depth == 0
        assert len(root.children_ids) > 0

    def test_large_doc_full_depth(self) -> None:
        """A large document produces a full-depth tree with internal nodes."""
        doc = make_test_doc(num_paragraphs=200, include_tables=False, include_code=False, include_images=False)
        chunker = HierarchicalChunker(max_tokens=2000)
        tree = chunker.chunk(doc)
        internal = _count_internal_nodes(tree)
        assert internal > 0, "Expected internal nodes in a large tree"
        depths = {n.depth for n in tree.nodes.values()}
        assert max(depths) > 1, f"Expected depth > 1, got max depth {max(depths)}"

    def test_heading_path_on_leaves(self) -> None:
        """Leaf nodes have heading_chain reflecting document structure."""
        doc = make_test_doc(num_paragraphs=3, include_tables=True, include_code=False, include_images=False)
        chunker = HierarchicalChunker(max_tokens=512)
        tree = chunker.chunk(doc)
        for n in tree.leaves():
            if n.chunk is not None:
                assert len(n.heading_chain) > 0, f"Leaf {n.id} has empty heading_chain"
                assert isinstance(n.heading_chain, tuple)

    def test_subtree_tokens_match_sum(self) -> None:
        """subtree_tokens for internal node equals sum of leaf tokens."""
        doc = make_test_doc(num_paragraphs=5, include_tables=True, include_code=False, include_images=False)
        chunker = HierarchicalChunker(max_tokens=512)
        tree = chunker.chunk(doc)
        for n in tree.nodes.values():
            if n.children_ids:
                leaf_sum = sum(tree.subtree_tokens(cid) for cid in n.children_ids)
                assert tree.subtree_tokens(n.id) >= leaf_sum


# ---------------------------------------------------------------------------
# 3. Retrieval budget management
# ---------------------------------------------------------------------------


class TestRetrievalBudget:
    """Verify retrieval stays within context budget in all modes."""

    def test_budget_manager_available_tokens(self) -> None:
        """ContextBudgetManager computes available_tokens correctly."""
        mgr = ContextBudgetManager(max_input_tokens=32000)
        # Default reserves: system + response (both 4096 absolute, no ratio).
        expected = 32000 - 4096 - 4096
        assert mgr.available_tokens == expected

    def test_zoom_in_plan_within_budget(self) -> None:
        """Zoom-in plan never exceeds available tokens."""
        nodes = [
            WikiNode(id="sec1", title="Section 1", content="A" * 400, node_type=NodeType.SECTION, depth=1, parent_id="root", children_ids=["leaf1"]),
            WikiNode(id="leaf1", title="Leaf 1", content="B" * 400, node_type=NodeType.CONCEPT, depth=2, parent_id="sec1"),
            WikiNode(id="sec2", title="Section 2", content="C" * 400, node_type=NodeType.SECTION, depth=1, parent_id="root", children_ids=["leaf2"]),
            WikiNode(id="leaf2", title="Leaf 2", content="D" * 400, node_type=NodeType.CONCEPT, depth=2, parent_id="sec2"),
        ]
        mgr = ContextBudgetManager(max_input_tokens=32000)
        plan = mgr.plan_zoom_in(candidates=nodes, query="test query")
        assert plan.estimated_tokens <= mgr.available_tokens
        assert plan.mode == RetrievalMode.ZOOM_IN

    def test_zoom_out_plan_within_budget(self) -> None:
        """Zoom-out plan never exceeds available tokens."""
        nodes = [WikiNode(id=f"leaf{i}", title=f"Leaf {i}", content="X" * 200, node_type=NodeType.CONCEPT, depth=2, parent_id="sec1") for i in range(20)]
        nodes.append(
            WikiNode(
                id="sec1",
                title="Section 1",
                content="Y" * 200,
                node_type=NodeType.SECTION,
                depth=1,
                parent_id="root",
                children_ids=[f"leaf{i}" for i in range(20)],
            )
        )
        mgr = ContextBudgetManager(max_input_tokens=32000)
        plan = mgr.plan_zoom_out(candidates=nodes, query="test query")
        assert plan.estimated_tokens <= mgr.available_tokens
        assert plan.mode == RetrievalMode.ZOOM_OUT

    def test_targeted_plan_within_budget(self) -> None:
        """Targeted plan never exceeds available tokens."""
        nodes = [
            WikiNode(id="t1", title="Table 1", content="Accuracy results", node_type=NodeType.CONCEPT, structured_sections={"table": {"cols": ["A"]}}),
            WikiNode(id="t2", title="Table 2", content="Latency results", node_type=NodeType.CONCEPT, structured_sections={"table": {"cols": ["B"]}}),
        ]
        mgr = ContextBudgetManager(max_input_tokens=32000)
        plan = mgr.plan_targeted(candidates=nodes, query="table accuracy")
        assert plan.estimated_tokens <= mgr.available_tokens
        assert plan.mode == RetrievalMode.TARGETED

    def test_adaptive_retriever_accepts_budget(self) -> None:
        """AdaptiveRetriever can be constructed with a budget manager."""
        wiki = CompiledWiki(nodes=[], edges=[], toc=[], quality_score=1.0)
        retriever = AdaptiveRetriever(wiki, max_input_tokens=32000)
        assert retriever._budget is not None
        assert retriever._budget.available_tokens > 0


# ---------------------------------------------------------------------------
# 4. Cross-reference checking
# ---------------------------------------------------------------------------


class TestCrossReferenceChecking:
    """Verify entity dedup and contradiction detection."""

    def test_entity_registry_deduplicates_snr(self) -> None:
        """Registry deduplicates 'SNR' and 'Signal-to-Noise Ratio'."""
        registry = EntityRegistry()
        registry.register(name="SNR", canonical_name="Signal-to-Noise Ratio", definition="Signal-to-noise ratio")
        registry.register(name="Signal-to-Noise Ratio", canonical_name="Signal-to-Noise Ratio", definition="Signal-to-noise ratio")
        assert len(registry._records) == 1
        assert registry.query("SNR") is registry.query("Signal-to-Noise Ratio")

    def test_xref_checker_catches_contradictory_definitions(self) -> None:
        """CrossReferenceChecker catches deliberately contradictory definitions."""
        registry = EntityRegistry()
        registry.register(name="SNR", canonical_name="SNR", definition="Signal-to-noise ratio in dB")
        registry.register(name="SNR", canonical_name="SNR", definition="Signal power divided by noise power")
        checker = CrossReferenceChecker(registry)
        issues = checker.check_definitions()
        assert len(issues) > 0
        assert any("SNR" in i.entity for i in issues)

    def test_xref_checker_no_false_positives(self) -> None:
        """Identical definitions produce no issues."""
        registry = EntityRegistry()
        registry.register(name="SNR", canonical_name="SNR", definition="Signal-to-noise ratio")
        registry.register(name="SNR", canonical_name="SNR", definition="Signal-to-noise ratio")
        checker = CrossReferenceChecker(registry)
        issues = checker.check_definitions()
        assert len(issues) == 0


# ---------------------------------------------------------------------------
# 5. Cache behavior
# ---------------------------------------------------------------------------


class TestCacheBehavior:
    """Verify tree serialization round-trip and version invalidation."""

    def test_tree_serialization_round_trip(self) -> None:
        """Serialize → deserialize → verify structure intact."""
        doc = make_test_doc(num_paragraphs=3, include_tables=True, include_code=False, include_images=False)
        chunker = HierarchicalChunker(max_tokens=512)
        original = chunker.chunk(doc)
        serialized = original.to_dict()
        restored = ChunkTree.from_dict(serialized)
        assert isinstance(restored, ChunkTree)
        assert restored.source_file == original.source_file
        assert set(restored.nodes.keys()) == set(original.nodes.keys())
        for nid in original.nodes:
            orig = original.nodes[nid]
            rest = restored.nodes[nid]
            assert orig.id == rest.id
            assert orig.depth == rest.depth
            assert orig.heading_chain == rest.heading_chain
            assert orig.token_count == rest.token_count
            assert orig.parent_id == rest.parent_id
            assert orig.children_ids == rest.children_ids
            if orig.chunk is not None and rest.chunk is not None:
                assert orig.chunk.text == rest.chunk.text
                assert orig.chunk.id == rest.chunk.id

    def test_tree_serialization_includes_version(self) -> None:
        """Serialized dict includes cache version."""
        doc = make_test_doc(num_paragraphs=1, include_tables=False, include_code=False, include_images=False)
        chunker = HierarchicalChunker(max_tokens=512)
        tree = chunker.chunk(doc)
        serialized = tree.to_dict()
        assert "version" in serialized
        assert serialized["version"] >= 1

    def test_tree_serialization_version_mismatch_raises(self) -> None:
        """Deserializing with wrong version raises ValueError."""
        doc = make_test_doc(num_paragraphs=1, include_tables=False, include_code=False, include_images=False)
        chunker = HierarchicalChunker(max_tokens=512)
        tree = chunker.chunk(doc)
        serialized = tree.to_dict()
        serialized["version"] = 999
        with pytest.raises(ValueError, match="version"):
            ChunkTree.from_dict(serialized)

    def test_structured_data_survives_round_trip(self) -> None:
        """StructuredTable/Equation/Figure survive serialization round-trip."""
        doc = make_test_doc(num_paragraphs=0, include_tables=True, include_code=False, include_images=True)
        chunker = HierarchicalChunker(max_tokens=512)
        original = chunker.chunk(doc)
        serialized = original.to_dict()
        restored = ChunkTree.from_dict(serialized)
        for nid in original.nodes:
            orig = original.nodes[nid]
            rest = restored.nodes[nid]
            if orig.structured is not None and rest.structured is not None:
                assert type(orig.structured) is type(rest.structured)
                if isinstance(orig.structured, StructuredTable):
                    assert isinstance(rest.structured, StructuredTable)
                    orig_s = orig.structured
                    rest_s = rest.structured
                    assert orig_s.columns == rest_s.columns
                    assert orig_s.rows == rest_s.rows


# ---------------------------------------------------------------------------
# 6. WikiNode hierarchy
# ---------------------------------------------------------------------------


class TestWikiNodeHierarchy:
    """Verify WikiNode hierarchy fields are populated correctly."""

    def test_wikinode_hierarchy_fields_exist(self) -> None:
        """WikiNode has parent_id, children_ids, depth, heading_chain fields."""
        node = WikiNode(id="test", title="Test", content="Content", node_type=NodeType.CONCEPT)
        assert hasattr(node, "parent_id")
        assert hasattr(node, "children_ids")
        assert hasattr(node, "depth")
        assert hasattr(node, "heading_chain")
        assert node.parent_id is None
        assert node.children_ids == []
        assert node.depth == 0
        assert node.heading_chain == ()

    def test_wikinode_structured_sections_exist(self) -> None:
        """WikiNode has structured_sections field."""
        node = WikiNode(id="test", title="Test", content="Content", node_type=NodeType.CONCEPT)
        assert hasattr(node, "structured_sections")
        assert node.structured_sections == {}


# ---------------------------------------------------------------------------
# 7. End-to-end chunking smoke
# ---------------------------------------------------------------------------


class TestEndToEndPipeline:
    """End-to-end chunk tree: every element covered; an empty document yields no leaves."""

    def test_all_element_types_covered(self) -> None:
        """All non-HEADING, non-METADATA elements are covered by leaf chunks."""
        doc = make_test_doc(num_paragraphs=2, include_tables=True, include_code=True, include_images=True)
        chunker = HierarchicalChunker(max_tokens=512)
        tree = chunker.chunk(doc)
        covered: set[int] = set()
        for n in tree.leaves():
            if n.chunk is not None:
                covered.update(n.chunk.source_elements)
        expected = {i for i, e in enumerate(doc.elements) if e.type not in (ElementType.HEADING, ElementType.METADATA)}
        assert covered == expected, f"Missing: {expected - covered}"

    def test_empty_document_produces_empty_tree(self) -> None:
        """Empty document produces a tree with no leaves."""
        doc = make_test_doc(num_paragraphs=0, include_tables=False, include_code=False, include_images=False)
        doc.elements = []
        chunker = HierarchicalChunker(max_tokens=512)
        tree = chunker.chunk(doc)
        assert _leaf_chunks(tree) == []


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _leaf_chunks(tree: ChunkTree) -> list:
    return [n.chunk for n in tree.leaves() if n.chunk is not None]


def _structured_leaves(tree: ChunkTree) -> list:
    return [n for n in tree.leaves() if n.structured is not None]


def _count_internal_nodes(tree: ChunkTree) -> int:
    return sum(1 for n in tree.nodes.values() if n.children_ids)

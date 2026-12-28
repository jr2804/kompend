"""Tests for in-text citation → link rewriting (Phase 3).

Covers ``kompend.output.reference_links``:
- ``rewrite_citation_links`` — bracketed numeric, bracketed key, parenthetical author-year
- ``rewrite_source_references`` — convenience wrapper
- ``build_reference_key_index`` — key index construction
- ``format_bibliography_entry`` — bibliography formatting
- Integration with ``MarkdownWriter`` and ``OkfWriter`` (references page generation)
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kompend.core.models import CompiledWiki, WikiNode
from kompend.core.models.enums import NodeType
from kompend.core.models.references import Author, Reference
from kompend.core.pipeline.references import ReferenceStore
from kompend.lint.structural.links import KompendReferenceRule
from kompend.output.markdown import MarkdownWriter
from kompend.output.markdown import MarkdownWriter as OkfWriter
from kompend.output.reference_links import (
    build_reference_key_index,
    format_bibliography_entry,
    rewrite_citation_links,
    rewrite_source_references,
)

# ---------------------------------------------------------------------------
# build_reference_key_index
# ---------------------------------------------------------------------------


class TestBuildReferenceKeyIndex:
    def test_indexes_by_id(self, sample_refs: list[Reference]) -> None:
        index = build_reference_key_index(sample_refs)
        assert "smith2020" in index
        assert index["smith2020"].id == "smith2020"

    def test_indexes_by_label(self, sample_refs: list[Reference]) -> None:
        index = build_reference_key_index(sample_refs)
        # short_label produces "Smith 2020" → key "smith2020"
        assert "smith2020" in index

    def test_indexes_by_author_year(self, sample_refs: list[Reference]) -> None:
        index = build_reference_key_index(sample_refs)
        assert "smith2020" in index
        assert "jones2019" in index

    def test_indexes_by_doi(self) -> None:
        ref = _ref(doi="10.1234/test")
        index = build_reference_key_index([ref])
        assert "doi:10.1234/test" in index

    def test_empty_list(self) -> None:
        index = build_reference_key_index([])
        assert index == {}


# ---------------------------------------------------------------------------
# rewrite_citation_links — bracketed numeric
# ---------------------------------------------------------------------------


class TestRewriteBracketNumeric:
    def test_single_numeric(self, sample_refs: list[Reference]) -> None:
        text = "Some claim [1] is important."
        result = rewrite_citation_links(text, sample_refs).text
        assert "[1]" not in result
        assert "#smith2020" in result or "#smith-2020" in result

    def test_multiple_numeric(self, sample_refs: list[Reference]) -> None:
        text = "See [1, 2] for details."
        result = rewrite_citation_links(text, sample_refs).text
        assert "[1, 2]" not in result
        assert "smith2020" in result or "smith-2020" in result
        assert "jones2019" in result or "jones-2019" in result

    def test_numeric_range(self, sample_refs: list[Reference]) -> None:
        text = "As shown [1-3]."
        result = rewrite_citation_links(text, sample_refs).text
        assert "[1-3]" not in result
        assert "smith2020" in result or "smith-2020" in result
        assert "brown2021" in result or "brown-2021" in result

    def test_out_of_range_number_left_untouched(self, sample_refs: list[Reference]) -> None:
        text = "Rare ref [99]."
        result = rewrite_citation_links(text, sample_refs).text
        assert result == text

    def test_no_refs_returns_unchanged(self) -> None:
        text = "No citations here [1]."
        result = rewrite_citation_links(text, []).text
        assert result == text


# ---------------------------------------------------------------------------
# rewrite_citation_links — bracketed key
# ---------------------------------------------------------------------------


class TestRewriteBracketKey:
    def test_key_match(self, sample_refs: list[Reference]) -> None:
        text = "See [smith2020] for more."
        result = rewrite_citation_links(text, sample_refs).text
        # Marker is rewritten into a Markdown link pointing at the anchor.
        assert "[smith2020]" not in result.split("(")[0] or "#smith2020" in result
        assert "#smith2020" in result or "#smith-2020" in result

    def test_key_with_page_number(self, sample_refs: list[Reference]) -> None:
        text = "See [smith2020, p. 42]."
        result = rewrite_citation_links(text, sample_refs).text
        assert "[smith2020, p. 42]" not in result
        assert "#smith2020" in result or "#smith-2020" in result

    def test_unknown_key_left_untouched(self, sample_refs: list[Reference]) -> None:
        text = "See [unknown2025]."
        result = rewrite_citation_links(text, sample_refs).text
        assert result == text


# ---------------------------------------------------------------------------
# rewrite_citation_links — parenthetical author-year
# ---------------------------------------------------------------------------


class TestRewriteParenAuthorYear:
    def test_simple_author_year(self, sample_refs: list[Reference]) -> None:
        text = "As noted (Smith, 2020)."
        result = rewrite_citation_links(text, sample_refs).text
        assert "(Smith, 2020)" not in result
        assert "#smith2020" in result or "#smith-2020" in result

    def test_unknown_author_year_left_untouched(self, sample_refs: list[Reference]) -> None:
        text = "As noted (Nobody, 1999)."
        result = rewrite_citation_links(text, sample_refs).text
        assert result == text


# ---------------------------------------------------------------------------
# rewrite_citation_links — edge cases
# ---------------------------------------------------------------------------


class TestRewriteEdgeCases:
    def test_empty_text(self, sample_refs: list[Reference]) -> None:
        assert rewrite_citation_links("", sample_refs).text == ""

    def test_mixed_citations(self, sample_refs: list[Reference]) -> None:
        text = "Both [1] and (Jones, 2019) agree."
        result = rewrite_citation_links(text, sample_refs).text
        assert "[1]" not in result
        assert "(Jones, 2019)" not in result

    def test_non_citation_brackets_untouched(self, sample_refs: list[Reference]) -> None:
        text = "The array [0, 1] is binary."
        result = rewrite_citation_links(text, sample_refs).text
        # [0] is out of range (1-indexed), so should be left alone
        assert "[0, 1]" in result

    def test_numeric_replacement_is_not_rewritten_a_second_time(self, sample_refs: list[Reference]) -> None:
        result = rewrite_citation_links("See [1].", sample_refs)
        assert result.text == "See [smith2020](references.md#smith2020)."

    def test_resolved_markers_are_reported_per_reference(self, sample_refs: list[Reference]) -> None:
        result = rewrite_citation_links("See [1, 3].", sample_refs)
        assert result.keys_by_id() == {"smith2020": {"[1, 3]"}, "brown2021": {"[1, 3]"}}

    def test_numeric_markers_can_be_left_to_a_shared_bibliography(self, sample_refs: list[Reference]) -> None:
        result = rewrite_citation_links("See [1].", sample_refs, allow_numeric=False)
        assert result.text == "See [1]."
        assert result.keys_by_id() == {}


# ---------------------------------------------------------------------------
# rewrite_source_references
# ---------------------------------------------------------------------------


class TestRewriteSourceReferences:
    def test_wrapper_loads_and_rewrites(
        self,
        ref_store: ReferenceStore,
    ) -> None:
        text = "See [1] for details."
        result = rewrite_source_references(text, "sources/paper.pdf", ref_store).text
        assert "[1]" not in result

    def test_no_refs_for_source_returns_unchanged(
        self,
        ref_store: ReferenceStore,
    ) -> None:
        text = "See [1] for details."
        result = rewrite_source_references(text, "sources/nonexistent.pdf", ref_store).text
        assert result == text

    def test_wrapper_reports_the_reference_ids_it_linked(
        self,
        ref_store: ReferenceStore,
    ) -> None:
        result = rewrite_source_references("See [1].", "sources/paper.pdf", ref_store)
        assert result.keys_by_id() == {"smith2020": {"[1]"}}


# ---------------------------------------------------------------------------
# format_bibliography_entry
# ---------------------------------------------------------------------------


class TestFormatBibliographyEntry:
    def test_basic_entry(self) -> None:
        ref = _ref(id="smith2020", title="Test Paper", family="Smith", issued="2020")
        entry = format_bibliography_entry(ref, number=1)
        assert "1." in entry
        assert "Smith" in entry
        assert "2020" in entry
        assert "Test Paper" in entry

    def test_entry_with_doi(self) -> None:
        ref = _ref(doi="10.1234/test")
        entry = format_bibliography_entry(ref, number=2)
        assert "10.1234/test" in entry
        assert "doi.org/10.1234/test" in entry

    def test_entry_without_number(self) -> None:
        ref = _ref(id="smith2020")
        entry = format_bibliography_entry(ref)
        assert "1." not in entry.split("###")[0] if "###" in entry else True

    def test_anchor_present(self) -> None:
        ref = _ref(id="smith2020")
        entry = format_bibliography_entry(ref)
        assert 'id="' in entry


class TestPageRelativeFragmentLinks:
    """Citation deep links are page-relative to references.md at every depth."""

    def test_golden_pages_at_both_folder_depths(self, tmp_path: Path) -> None:
        """Concept pages link ../references.md, root pages link references.md."""
        ref_file = tmp_path / ".kompend" / "references.json"
        ref_file.parent.mkdir(parents=True)
        store = ReferenceStore(ref_file)
        store.add_source("sources/paper.pdf", [_ref(id="smith2020")])
        store.save()
        wiki = CompiledWiki(
            nodes=[
                WikiNode(
                    id="deep-concept",
                    title="Deep Concept",
                    content="This cites [1].",
                    node_type=NodeType.CONCEPT,
                    metadata={"frontmatter": {"sources": ["paper"]}, "provenance": ["sources/paper.pdf"]},
                ),
                WikiNode(
                    id="root-page",
                    title="Root Page",
                    content="Root cites [1].",
                    node_type=NodeType.OVERVIEW,
                    metadata={"frontmatter": {"sources": ["paper"]}, "provenance": ["sources/paper.pdf"]},
                ),
            ],
            edges=[],
            toc=[],
            metadata={"title": "Test Wiki"},
        )
        output_dir = tmp_path / "wiki"
        MarkdownWriter(vault_mode=True, references_file=ref_file).write(wiki, output_dir)

        concept_page = (output_dir / "concepts" / "deep-concept.md").read_text(encoding="utf-8")
        root_page = (output_dir / "root-page.md").read_text(encoding="utf-8")
        assert "[smith2020](../references.md#smith2020)" in concept_page
        assert "[smith2020](references.md#smith2020)" in root_page
        assert "[smith2020](../references.md#smith2020)" in wiki.nodes[0].content
        assert "[smith2020](references.md#smith2020)" in wiki.nodes[1].content

    def test_dangling_fragment_link_is_flagged(self, tmp_path: Path) -> None:
        """A references.md#missing fragment fails the kompend-reference rule."""
        ref_file = tmp_path / ".kompend" / "references.json"
        ref_file.parent.mkdir(parents=True)
        store = ReferenceStore(ref_file)
        store.add_source("sources/paper.pdf", [_ref(id="smith2020")])
        store.save()
        wiki = _make_wiki()
        MarkdownWriter(vault_mode=True, references_file=ref_file).write(wiki, tmp_path / "wiki")
        wiki.nodes[0].content += "\nSee [missing](../references.md#missing)."

        results = KompendReferenceRule().check(wiki, sources_dir=str(tmp_path / "sources"))
        failures = [r for r in results if r.outcome.value == "fail"]
        assert len(failures) == 1
        assert failures[0].details["target"] == "../references.md#missing"
        assert "missing" in failures[0].message

    def test_valid_fragment_link_passes(self, tmp_path: Path) -> None:
        """A link to an anchor emitted on references.md resolves."""
        ref_file = tmp_path / ".kompend" / "references.json"
        ref_file.parent.mkdir(parents=True)
        store = ReferenceStore(ref_file)
        store.add_source("sources/paper.pdf", [_ref(id="smith2020")])
        store.save()
        wiki = _make_wiki()
        MarkdownWriter(vault_mode=True, references_file=ref_file).write(wiki, tmp_path / "wiki")

        results = KompendReferenceRule().check(wiki)
        assert all(r.outcome.value == "pass" for r in results)


class TestMarkdownWriterReferencesPage:
    def test_generates_references_md(self, tmp_path: Path) -> None:
        """MarkdownWriter should generate references.md when store has entries."""
        ref_file = tmp_path / ".kompend" / "references.json"
        ref_file.parent.mkdir(parents=True)
        store = ReferenceStore(ref_file)
        store.add_source("sources/paper.pdf", [_ref()])
        store.save()

        wiki = _make_wiki()
        output_dir = tmp_path / "wiki"
        writer = MarkdownWriter(vault_mode=True, references_file=ref_file)
        writer.write(wiki, output_dir)

        assert (output_dir / "references.md").exists()
        content = (output_dir / "references.md").read_text()
        assert "Smith" in content
        assert "Deep Learning" in content

    def test_no_references_page_written_with_placeholder(self, tmp_path: Path) -> None:
        """references.md is always generated — an empty store yields the
        two-section skeleton with placeholders, not a missing file.
        """
        ref_file = tmp_path / ".kompend" / "references.json"
        wiki = _make_wiki()
        output_dir = tmp_path / "wiki"
        writer = MarkdownWriter(vault_mode=True, references_file=ref_file)
        writer.write(wiki, output_dir)
        page = output_dir / "references.md"
        assert page.exists()
        content = page.read_text(encoding="utf-8")
        assert "## Corpus sources" in content
        assert "## Cited works not in corpus" in content
        assert "_(none extracted yet)_" in content

    def test_no_ref_file_page_still_written(self, tmp_path: Path) -> None:
        """references.md is always generated, even with no references_file."""
        wiki = _make_wiki()
        output_dir = tmp_path / "wiki"
        writer = MarkdownWriter(vault_mode=True)
        writer.write(wiki, output_dir)
        page = output_dir / "references.md"
        assert page.exists()
        assert "_(none extracted yet)_" in page.read_text(encoding="utf-8")

    def test_single_source_page_records_the_markers_it_linked(self, tmp_path: Path) -> None:
        ref_file = tmp_path / ".kompend" / "references.json"
        ref_file.parent.mkdir(parents=True)
        store = ReferenceStore(ref_file)
        store.add_source("sources/paper.pdf", [_ref()])
        store.save()

        writer = MarkdownWriter(vault_mode=True, references_file=ref_file)
        writer.write(_make_wiki(), tmp_path / "wiki")

        reloaded = ReferenceStore(ref_file)
        assert reloaded.get_source("sources/paper.pdf")[0].in_text_keys == ["[1]"]

    def test_multi_source_page_leaves_numeric_markers_alone(self, tmp_path: Path) -> None:
        ref_file = tmp_path / ".kompend" / "references.json"
        ref_file.parent.mkdir(parents=True)
        store = ReferenceStore(ref_file)
        store.add_source("sources/paper.pdf", [_ref(id="smith2020")])
        store.add_source("sources/other.pdf", [_ref(id="jones2019", family="Jones", issued="2019")])
        store.save()

        wiki = CompiledWiki(
            nodes=[
                WikiNode(
                    id="combined-page",
                    title="Combined Page",
                    content="Cites [1] and [Smith2020].",
                    node_type=NodeType.CONCEPT,
                    source_chunks=["c1"],
                    metadata={
                        "heading_level": 1,
                        "frontmatter": {"sources": ["paper", "other"]},
                        "provenance": ["sources/paper.pdf", "sources/other.pdf"],
                    },
                ),
            ],
            edges=[],
            toc=[],
            metadata={"title": "Test Wiki"},
        )
        writer = MarkdownWriter(vault_mode=True, references_file=ref_file)
        writer.write(wiki, tmp_path / "wiki")

        page = (tmp_path / "wiki" / "concepts" / "combined-page.md").read_text()
        assert "Cites [1]" in page
        assert "#smith2020" in page


class TestOkfWriterReferencesPage:
    def test_generates_references_md(self, tmp_path: Path) -> None:
        """OkfWriter should generate references.md with OKF frontmatter."""
        ref_file = tmp_path / ".kompend" / "references.json"
        ref_file.parent.mkdir(parents=True)
        store = ReferenceStore(ref_file)
        store.add_source("sources/paper.pdf", [_ref()])
        store.save()

        wiki = _make_wiki()
        output_dir = tmp_path / "wiki"
        writer = OkfWriter(references_file=ref_file)
        writer.write(wiki, output_dir)

        assert (output_dir / "references.md").exists()
        content = (output_dir / "references.md").read_text()
        assert "Smith" in content
        assert 'type: "Reference"' in content or "type: Reference" in content

    def test_citation_rewritten_in_page(self, tmp_path: Path) -> None:
        """Citation [1] should be rewritten in the generated page."""
        ref_file = tmp_path / ".kompend" / "references.json"
        ref_file.parent.mkdir(parents=True)
        store = ReferenceStore(ref_file)
        store.add_source("sources/paper.pdf", [_ref()])
        store.save()

        wiki = _make_wiki()
        output_dir = tmp_path / "wiki"
        writer = OkfWriter(references_file=ref_file)
        writer.write(wiki, output_dir)

        # Concept pages go to concepts/ subfolder
        page = (output_dir / "concepts" / "test-page.md").read_text()
        # The body (after the frontmatter) must have the citation rewritten.
        # The frontmatter ``description`` and the ``# Citations`` provenance
        # section legitimately contain the raw marker and are not rewritten.
        body = page.split("---", 2)[-1]
        assert "This cites [1] something." not in body
        assert "smith2020" in page or "smith-2020" in page


@pytest.fixture
def ref_store(tmp_path: Path, sample_refs: list[Reference]) -> ReferenceStore:
    """A ReferenceStore with one source."""
    store = ReferenceStore(tmp_path / "references.json")
    store.add_source("sources/paper.pdf", sample_refs)
    return store


@pytest.fixture
def sample_refs() -> list[Reference]:
    """Three references for testing."""
    return [
        _ref(id="smith2020", title="Deep Learning for NLP", family="Smith", issued="2020"),
        _ref(id="jones2019", title="Graph Neural Networks", family="Jones", issued="2019"),
        _ref(id="brown2021", title="Transformer Architectures", family="Brown", issued="2021"),
    ]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _ref(  # noqa: PLR0913, PLR0917
    id: str = "smith2020",
    title: str = "Deep Learning for NLP",
    family: str = "Smith",
    issued: str = "2020",
    doi: str = "",
    container_title: str = "Journal of AI",
) -> Reference:
    return Reference(
        id=id,
        type="article-journal",
        title=title,
        author=[Author(family=family)],
        issued=issued,
        container_title=container_title,
        doi=doi,
        raw=f"{family}, J. ({issued}). {title}.",
    )


# ---------------------------------------------------------------------------
# Integration: MarkdownWriter references page
# ---------------------------------------------------------------------------


def _make_wiki() -> CompiledWiki:
    """Minimal wiki for output testing."""
    return CompiledWiki(
        nodes=[
            WikiNode(
                id="test-page",
                title="Test Page",
                content="This cites [1] something.",
                node_type=NodeType.CONCEPT,
                source_chunks=["c1"],
                metadata={
                    "heading_level": 1,
                    "frontmatter": {"sources": ["paper"]},
                    "provenance": ["sources/paper.pdf"],
                },
            ),
        ],
        edges=[],
        toc=[],
        metadata={"title": "Test Wiki"},
    )

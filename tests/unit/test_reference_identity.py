"""Tests for canonical reference identity (DOI, URL, title/year/creator)."""

from __future__ import annotations

from pathlib import Path

from kompend.core.models.references import Author, Reference
from kompend.core.pipeline.reference_identity import (
    SourceIdentity,
    group_references,
    match_sources,
    normalize_doi,
    normalize_url,
    reference_identity_keys,
)
from kompend.core.pipeline.references import ReferenceStore


class TestNormalization:
    def test_doi_spellings_fold_together(self) -> None:
        assert normalize_doi("https://doi.org/10.1000/ABC") == "10.1000/abc"
        assert normalize_doi("doi:10.1000/abc") == "10.1000/abc"
        assert normalize_doi("  10.1000/abc.  ") == "10.1000/abc"

    def test_url_folds_scheme_host_tracking_and_fragment(self) -> None:
        left = normalize_url("HTTPS://www.Example.org/Path/?utm_source=x&b=2&a=1#frag")
        right = normalize_url("http://example.org/Path?a=1&b=2")
        assert left == right == "example.org/Path?a=1&b=2"

    def test_url_keeps_path_case(self) -> None:
        assert normalize_url("https://example.org/CaseSensitive") != normalize_url("https://example.org/casesensitive")

    def test_a_non_url_is_not_a_key(self) -> None:
        assert normalize_url("just some prose") == ""


class TestGrouping:
    def test_a_doi_url_merges_with_the_bare_doi(self) -> None:
        refs = [
            _ref(ref_id="a", doi="10.1000/abc", source="s1.pdf"),
            _ref(ref_id="b", url="https://doi.org/10.1000/ABC", source="s2.pdf"),
        ]
        groups = group_references(refs)
        assert len(groups) == 1
        assert [ref.id for ref in groups[0]] == ["a", "b"]

    def test_a_tracked_url_merges_with_its_clean_spelling(self) -> None:
        refs = [
            _ref(ref_id="a", url="https://example.org/report", source="s1.pdf"),
            _ref(ref_id="b", url="http://www.example.org/report/?utm_campaign=spring", source="s2.pdf"),
        ]
        assert len(group_references(refs)) == 1

    def test_an_internal_guideline_merges_on_title_year_and_issuer(self) -> None:
        refs = [
            _ref(ref_id="a", title="Accessibility Guidelines", family="", publisher="ACME", issued="2021"),
            _ref(ref_id="b", title="accessibility   guidelines", family="", publisher="ACME", issued="2021"),
        ]
        assert len(group_references(refs)) == 1

    def test_a_different_year_keeps_the_same_title_apart(self) -> None:
        refs = [
            _ref(ref_id="a", title="Annual Report", family="ACME", issued="2020"),
            _ref(ref_id="b", title="Annual Report", family="ACME", issued="2021"),
        ]
        assert len(group_references(refs)) == 2

    def test_conflicting_dois_under_one_title_stay_apart(self) -> None:
        refs = [
            _ref(ref_id="a", title="Overview", doi="10.1000/a"),
            _ref(ref_id="b", title="Overview", doi="10.1000/b"),
        ]
        assert len(group_references(refs)) == 2

    def test_a_weak_copy_joins_its_identifier_bearing_copy(self) -> None:
        refs = [
            _ref(ref_id="a", title="Overview", doi="10.1000/a"),
            _ref(ref_id="b", title="overview", issued="2020", family="Smith"),
        ]
        groups = group_references(refs)
        assert len(groups) == 1

    def test_a_bare_title_never_identifies_a_work(self) -> None:
        refs = [
            _ref(ref_id="a", title="Overview", family="", issued=""),
            _ref(ref_id="b", title="Overview", family="", issued=""),
        ]
        assert len(group_references(refs)) == 2

    def test_input_order_is_preserved(self) -> None:
        refs = [_ref(ref_id=name, family=name, issued="2020") for name in ("c", "a", "b")]
        groups = group_references(refs)
        assert [[ref.id for ref in group] for group in groups] == [["c"], ["a"], ["b"]]


class TestSourceMatching:
    def test_a_reference_matches_a_source_on_title_year_and_author(self) -> None:
        reference = _ref(title="Accessibility Guidelines", family="ACME", issued="2021")
        sources = [
            SourceIdentity(key="sources/guidelines.pdf", title="Accessibility Guidelines", author="ACME", issued="2021"),
            SourceIdentity(key="sources/other.pdf", title="Something Else", author="ACME", issued="2021"),
        ]
        assert [source.key for source in match_sources(reference, sources)] == ["sources/guidelines.pdf"]

    def test_an_unknown_reference_matches_nothing(self) -> None:
        reference = _ref(title="Never Seen", family="Nobody", issued="1999")
        sources = [SourceIdentity(key="sources/a.pdf", title="A", author="B", issued="2020")]
        assert match_sources(reference, sources) == []

    def test_a_source_without_metadata_matches_nothing(self) -> None:
        reference = _ref()
        assert match_sources(reference, [SourceIdentity(key="sources/unnamed.pdf")]) == []

    def test_identity_keys_name_doi_url_and_work(self) -> None:
        keys = reference_identity_keys(_ref(doi="10.1000/ABC", url="https://doi.org/10.1000/ABC"))
        assert keys[0] == "doi:10.1000/abc"
        assert "url:doi.org/10.1000/ABC" in keys
        assert "work:a paper|2020|smith" in keys


class TestStoreGrouping:
    def test_two_works_with_the_same_display_label_stay_apart(self, tmp_path: Path) -> None:
        store = ReferenceStore(tmp_path / "refs.json")
        store.add_source("a.pdf", [_ref(ref_id="r1", title="Paper A", family="Smith", issued="2020")])
        store.add_source("b.pdf", [_ref(ref_id="r2", title="Paper B", family="Smith", issued="2020")])

        refs = store.all_references()

        assert len(refs) == 2
        assert {ref.title for ref in refs} == {"Paper A", "Paper B"}

    def test_a_copy_in_two_sources_merges_and_keeps_both_citations(self, tmp_path: Path) -> None:
        store = ReferenceStore(tmp_path / "refs.json")
        store.add_source("a.pdf", [_ref(ref_id="r1", doi="10.1000/abc", source="a.pdf")])
        store.add_source("b.pdf", [_ref(ref_id="r2", doi="10.1000/abc", source="b.pdf")])

        refs = store.all_references()

        assert len(refs) == 1
        assert refs[0].citing_source == "a.pdf; b.pdf"


def _ref(
    *,
    ref_id: str = "",
    title: str = "A Paper",
    family: str = "Smith",
    issued: str = "2020",
    publisher: str = "",
    doi: str = "",
    url: str = "",
    source: str = "",
) -> Reference:
    return Reference(
        id=ref_id,
        title=title,
        author=[Author(family=family)] if family else [],
        issued=issued,
        publisher=publisher,
        doi=doi,
        url=url,
        citing_source=source,
    )

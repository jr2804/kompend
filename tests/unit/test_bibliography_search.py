"""Ranking for the query-time bibliography.

The bibliography is small and its entries carry the terms a query uses
(a title, a standard number), so BM25 over the entry text is enough. These
tests pin the properties that keep the list honest: matching entries only,
best first, a bounded length, and no dependency on a model.
"""

from __future__ import annotations

from kompend.core.models.references import Author, Reference
from kompend.search.bibliography import BIBLIOGRAPHY_LIMIT, search_bibliography


def _ref(
    ref_id: str,
    title: str,
    *,
    authors: tuple[str, ...] = (),
    issued: str = "",
    raw: str = "",
    doi: str = "",
    url: str = "",
    container: str = "",
    publisher: str = "",
) -> Reference:
    return Reference(
        id=ref_id,
        title=title,
        author=[Author(family=family) for family in authors],
        issued=issued,
        raw=raw,
        doi=doi,
        url=url,
        container_title=container,
        publisher=publisher,
    )


EVS = _ref(
    "evs",
    "Codec for Enhanced Voice Services (EVS); General Overview",
    authors=("3GPP",),
    issued="2024",
    raw="3GPP TS 26.441",
)
IVAS = _ref(
    "ivas",
    "IVAS codec characterization testing",
    authors=("Smith",),
    issued="2023",
    raw="P.800 DCR",
)
UNRELATED = _ref("unrelated", "Spectrum sharing in low earth orbit", issued="2021")


class TestSearchBibliography:
    def test_a_title_term_finds_its_entry(self) -> None:
        hits = search_bibliography("enhanced voice services", [EVS, IVAS, UNRELATED])

        assert [hit.reference.id for hit in hits] == ["evs"]

    def test_a_standard_number_in_the_raw_string_matches(self) -> None:
        hits = search_bibliography("TS 26.441", [EVS, UNRELATED])

        assert [hit.reference.id for hit in hits] == ["evs"]

    def test_an_unrelated_query_returns_nothing(self) -> None:
        assert search_bibliography("quantum chromodynamics", [EVS, IVAS]) == []

    def test_entries_sharing_no_term_are_omitted(self) -> None:
        hits = search_bibliography("voice", [EVS, IVAS, UNRELATED])

        assert "unrelated" not in [hit.reference.id for hit in hits]

    def test_the_better_overlap_ranks_first(self) -> None:
        hits = search_bibliography("voice services overview", [IVAS, EVS])

        assert hits[0].reference.id == "evs"

    def test_the_limit_bounds_the_list(self) -> None:
        many = [_ref(f"ref-{index}", f"codec study {index}") for index in range(BIBLIOGRAPHY_LIMIT + 3)]

        hits = search_bibliography("codec study", many, limit=2)

        assert len(hits) == 2
        assert all(hit.score > 0 for hit in hits)

    def test_creator_and_year_are_searchable(self) -> None:
        hits = search_bibliography("Smith 2023", [IVAS, UNRELATED])

        assert [hit.reference.id for hit in hits] == ["ivas"]

    def test_empty_inputs_yield_no_hits(self) -> None:
        assert search_bibliography("", [EVS]) == []
        assert search_bibliography("voice", []) == []
        assert search_bibliography("voice", [EVS], limit=0) == []

    def test_a_hit_carries_its_score_and_entry(self) -> None:
        hits = search_bibliography("voice", [EVS])

        assert hits[0].reference is EVS
        assert hits[0].score > 0

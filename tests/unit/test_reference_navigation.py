"""The decision-model navigation that replaces reference-heading regexes.

The judge is stubbed here: these tests pin the navigation contract (what is
judged, in what order, what is cached, what a dead judge does), not the
decision model's quality.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from kompend.compilation.reference_navigation import (
    NavigationQuestion,
    NavigationUnit,
    locate_regions,
)
from kompend.core.cache.store import CacheStore
from kompend.core.models import Chunk, ElementType, ResolvedChunk


class _Judge:
    """Records every question and answers from a rule."""

    def __init__(self, answer: bool | None = False, *, positive_when: str = "") -> None:
        self.calls: list[tuple[str, str, int]] = []
        self._answer = answer
        self._positive_when = positive_when

    def judge(self, question: NavigationQuestion, *, heading_path: str, material: str) -> bool | None:
        self.calls.append((str(question), heading_path, len(material)))
        if self._answer is None:
            return None
        if self._positive_when:
            return self._positive_when in material
        return self._answer


def test_the_heading_path_reaches_the_judge() -> None:
    judge = _Judge(answer=False)
    heading = "2 / References"

    locate_regions(_chunks("body text", heading=heading), judge=judge, material_budget=1_000)

    assert judge.calls
    assert all(call[1] == heading for call in judge.calls)


def test_a_positive_piece_is_returned_as_a_region() -> None:
    judge = _Judge(positive_when="[1]   3GPP TR")
    chunks = _chunks("prose about filters", "[1]   3GPP TR 21.905: Vocabulary.", "more prose")

    regions = locate_regions(chunks, judge=judge, material_budget=1_000)

    assert regions
    assert any("3GPP TR" in region.text for region in regions)
    assert all(isinstance(region, NavigationUnit) for region in regions)


def test_a_negative_document_yields_no_region() -> None:
    judge = _Judge(answer=False)

    regions = locate_regions(_chunks("prose", "more prose"), judge=judge, material_budget=1_000)

    assert regions == []


def test_an_oversized_piece_is_split_never_truncated() -> None:
    """Every character reaches some judge call; no call is over the budget."""
    judge = _Judge(answer=False)
    text = "".join(f"line {i}\n" for i in range(400))
    budget = 500

    locate_regions(_chunks(text), judge=judge, material_budget=budget)

    assert judge.calls
    assert all(size <= budget for _, _, size in judge.calls)
    assert sum(size for _, _, size in judge.calls) >= len(text) - budget


def test_a_cached_verdict_costs_no_judge_call(tmp_path: Path) -> None:
    judge = _Judge(answer=True)
    cache = CacheStore(tmp_path / "cache")
    identity: dict[str, str] = {"prompt": "p1", "model": "m1"}
    chunks = _chunks("material")

    first = locate_regions(chunks, judge=judge, material_budget=1_000, cache=cache, cache_identity=identity)
    calls_after_first = len(judge.calls)
    second = locate_regions(chunks, judge=judge, material_budget=1_000, cache=cache, cache_identity=identity)

    assert first == second
    assert calls_after_first > 0
    assert len(judge.calls) == calls_after_first


def test_a_changed_prompt_misses_the_cache(tmp_path: Path) -> None:
    judge = _Judge(answer=True)
    cache = CacheStore(tmp_path / "cache")
    chunks = _chunks("material")

    locate_regions(chunks, judge=judge, material_budget=1_000, cache=cache, cache_identity={"prompt": "p1"})
    first = len(judge.calls)
    locate_regions(chunks, judge=judge, material_budget=1_000, cache=cache, cache_identity={"prompt": "p2"})

    assert len(judge.calls) > first


def test_the_first_unjudged_piece_stops_the_navigation(caplog: pytest.LogCaptureFixture) -> None:
    """Once a piece is unjudged the source yields nothing, so later sections are not asked."""
    _Judge(answer=True)
    calls = []

    class _Flaky:
        def judge(self, question: NavigationQuestion, *, heading_path: str, material: str) -> bool | None:
            calls.append(heading_path)
            return True if len(calls) == 1 else None

    chunks = [
        *(rc for rc in _chunks("first section", heading="A")),
        *(rc for rc in _chunks("second section", heading="B")),
        *(rc for rc in _chunks("third section", heading="C")),
    ]
    with caplog.at_level(logging.WARNING):
        regions = locate_regions(chunks, judge=_Flaky(), material_budget=1_000)

    assert regions == []
    assert len(calls) == 2, "the third section must not be asked after the first unjudged piece"


def test_an_unavailable_judge_extracts_nothing_and_says_so(caplog: pytest.LogCaptureFixture) -> None:
    judge = _Judge(answer=None)

    with caplog.at_level(logging.WARNING):
        regions = locate_regions(_chunks("material"), judge=judge, material_budget=1_000)

    assert regions == []
    assert "unjudged" in caplog.text.lower()


def _chunks(*texts: str, heading: str = "2 / References") -> list[ResolvedChunk]:
    return [
        ResolvedChunk(
            chunk=Chunk(
                id=f"c{i}",
                text=text,
                element_types=[ElementType.TEXT],
                source_elements=[0],
                heading_context=heading,
                source_file=Path("doc.docx"),
            )
        )
        for i, text in enumerate(texts)
    ]

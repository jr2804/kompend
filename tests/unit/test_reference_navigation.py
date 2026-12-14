"""The decision-model navigation that replaces reference-heading regexes.

The judge is stubbed here: these tests pin the navigation contract (what is
judged, in what order, what is cached, what a dead judge does), not the
decision model's quality.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import pytest

import kompend.agents.decision as decision_module
from kompend.compilation.reference_navigation import (
    _NAVIGATION_CONCURRENCY,
    DecisionModelJudge,
    NavigationQuestion,
    NavigationUnit,
    locate_regions,
)
from kompend.core.cache.store import CacheStore
from kompend.core.config._configs import DecisionConfig
from kompend.core.models import Chunk, ElementType, ResolvedChunk
from kompend.llm.decision import ReferenceListVerdict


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


def test_a_failing_judge_stops_after_one_batch(caplog: pytest.LogCaptureFixture) -> None:
    """A refusal is run-wide: stop submitting, discard the source, warn once."""
    calls: list[str] = []

    class _Refusing:
        def judge(self, question: NavigationQuestion, *, heading_path: str, material: str) -> bool | None:
            del question, material
            calls.append(heading_path)
            return None

    chunks = [_chunks(f"section {index}", heading=f"Section {index}")[0] for index in range(20)]
    with caplog.at_level(logging.WARNING):
        regions = locate_regions(chunks, judge=_Refusing(), material_budget=1_000)

    assert regions == []
    assert "unjudged" in caplog.text.lower()
    assert len(calls) <= _NAVIGATION_CONCURRENCY, "one batch, no replacement after the refusal"
    assert len(calls) < len(chunks), "the document must not be judged to the end after a refusal"


def test_independent_pieces_are_judged_concurrently() -> None:
    """The pool judges more than one piece at once; a serial walk would block."""
    parties = 4
    barrier = threading.Barrier(parties)
    lock = threading.Lock()
    in_flight = 0
    peak = 0

    class _BarrierJudge:
        def judge(self, question: NavigationQuestion, *, heading_path: str, material: str) -> bool | None:
            nonlocal in_flight, peak
            del question, heading_path, material
            with lock:
                in_flight += 1
                peak = max(peak, in_flight)
            try:
                barrier.wait(timeout=2)
            except threading.BrokenBarrierError:
                return False
            finally:
                with lock:
                    in_flight -= 1
            return True

    chunks = [_chunks(f"material {index}", heading=f"Section {index}")[0] for index in range(parties)]
    regions = locate_regions(chunks, judge=_BarrierJudge(), material_budget=1_000)

    assert len(regions) == parties
    assert peak == parties


def test_regions_follow_document_order_not_completion_order() -> None:
    """The first section answers last, so completion order would put it second."""
    release = threading.Event()
    lock = threading.Lock()
    answered = 0

    class _LateFirst:
        def judge(self, question: NavigationQuestion, *, heading_path: str, material: str) -> bool | None:
            nonlocal answered
            del question, heading_path
            if "first" in material:
                return release.wait(timeout=5)
            with lock:
                answered += 1
                if answered == 3:
                    release.set()
            return "second" in material

    chunks = [
        _chunks("first material", heading="A")[0],
        _chunks("second material", heading="B")[0],
        _chunks("third material", heading="C")[0],
        _chunks("fourth material", heading="D")[0],
    ]
    regions = locate_regions(chunks, judge=_LateFirst(), material_budget=1_000)

    assert [region.heading_path for region in regions] == ["A", "B"]


def test_the_judge_reuses_one_agent_per_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    """An agent carries per-run state, so each worker thread gets exactly one."""
    built: list[str] = []

    class _FakeAgent:
        def __init__(self, *, model_string: str, timeout: float, retries: int) -> None:
            del timeout, retries
            built.append(model_string)

        def run(self, deps: object) -> ReferenceListVerdict:
            del deps
            return ReferenceListVerdict(has_list=True)

    monkeypatch.setattr(decision_module, "ReferenceListAgent", _FakeAgent)
    judge = DecisionModelJudge(DecisionConfig(enabled=True, model="ollama/test"))

    assert judge.judge(NavigationQuestion.REFERENCE_LIST, heading_path="", material="one") is True
    assert judge.judge(NavigationQuestion.REFERENCE_LIST, heading_path="", material="two") is True
    assert built == ["ollama/test"]

    def _in_thread() -> None:
        assert judge.judge(NavigationQuestion.REFERENCE_LIST, heading_path="", material="three") is True

    worker = threading.Thread(target=_in_thread)
    worker.start()
    worker.join()

    assert built == ["ollama/test", "ollama/test"]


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

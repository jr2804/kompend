"""Decision-model navigation over a source, replacing reference-heading regexes.

A reference list is not recognisable by spelling: a document's table of
contents repeats the same heading, the list may sit anywhere, and citation
styles differ (numeric, keys, author-year). So the decision model is asked a
typed yes/no question about one *piece* of the document at a time, and only
the pieces it marks are handed to the extraction agent.

The contract:

- **Navigation only.** The judge answers one boolean per piece. It never
  transcribes, counts or reformats entries - the extraction agent produces
  the typed references.
- **Cascade, never truncate.** A piece that fits the judge budget is judged;
  a larger one is split in two and its halves are judged instead. Every
  character is judged, none is cut away to fit.
- **Cached as data.** A verdict is cached under the question, the material,
  its heading path and the caller's identity (prompt, and model unless
  ignored), so a re-run pays nothing and a changed prompt misses.
- **Fail closed, loudly.** A judge that does not answer leaves its piece
  *unjudged*, never negative: the caller is told and extracts nothing from
  that source instead of silently dropping its references.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Protocol

from kompend.agents.decision import decide_citation_presence, decide_reference_list
from kompend.core.cache.store import CacheStore
from kompend.core.config._configs import DecisionConfig
from kompend.core.models import ResolvedChunk
from kompend.core.templates import get_template_loader
from kompend.logging import get_logger

__all__ = [
    "DecisionModelJudge",
    "NavigationQuestion",
    "NavigationUnit",
    "ReferenceJudge",
    "cache_identity",
    "locate_regions",
    "prompt_identity",
]

#: Cache layer of a navigation verdict. Same content, same answer: a re-run
#: replays it, and a changed prompt or model is a different entry.
_DECISION_CACHE_LAYER: Final[str] = "decision"

#: The navigation templates. Their text is part of the cache identity, so an
#: edited prompt cannot replay an answer written for a different question.
_NAVIGATION_TEMPLATES: Final[tuple[str, ...]] = (
    "decision/reference_navigation_list.md.j2",
    "decision/reference_navigation_list_system.md.j2",
    "decision/reference_navigation_citation.md.j2",
    "decision/reference_navigation_citation_system.md.j2",
)

#: Separator between heading segments and between concatenated chunk texts.
_HEADING_SEPARATOR: Final[str] = " / "
_PIECE_SEPARATOR: Final[str] = "\n\n"

logger = get_logger(__name__)


class NavigationQuestion(StrEnum):
    """The typed question a piece of a document is judged with."""

    REFERENCE_LIST = "reference_list"
    CITATION = "citation"


@dataclass(frozen=True)
class NavigationUnit:
    """One located piece of a source: its heading path and its text.

    Compares and hashes by value so a region caches and asserts by content;
    the text is never truncated - the judge only ever saw pieces that fit.
    The repr names the size instead of the text: a failure message should
    not print a whole section.
    """

    heading_path: str
    text: str

    def __repr__(self) -> str:
        return f"NavigationUnit(heading_path={self.heading_path!r}, text=<{len(self.text)} chars>)"


class ReferenceJudge(Protocol):
    """What the navigation asks: one typed question about one piece.

    Returns the verdict, or ``None`` when no decision model answered - the
    navigation treats that as unjudged, never as a negative answer.
    """

    def judge(self, question: NavigationQuestion, *, heading_path: str, material: str) -> bool | None: ...


class DecisionModelJudge:
    """The production judge: one typed question to the configured decision model."""

    def __init__(self, config: DecisionConfig, *, fallback_models: Sequence[str] | None = None) -> None:
        self._config = config
        self._fallback_models = list(fallback_models or [])

    def judge(self, question: NavigationQuestion, *, heading_path: str, material: str) -> bool | None:
        if question is NavigationQuestion.CITATION:
            outcome = decide_citation_presence(self._config, material=material, heading_path=heading_path, fallback_models=self._fallback_models)
        else:
            outcome = decide_reference_list(self._config, material=material, heading_path=heading_path, fallback_models=self._fallback_models)
        return outcome.verdict


def locate_regions(
    chunks: Sequence[ResolvedChunk],
    *,
    judge: ReferenceJudge,
    material_budget: int,
    cache: CacheStore | None = None,
    cache_identity: Mapping[str, str] | None = None,
    question: NavigationQuestion = NavigationQuestion.REFERENCE_LIST,
) -> list[NavigationUnit]:
    """Locate the pieces of *chunks* that the judge answers yes for.

    Consecutive chunks sharing a heading path form one section; a section is
    judged as a whole when it fits *material_budget*, and split in half
    otherwise. The positive pieces come back in document order, ready to be
    parsed by the extraction agent.

    When any piece goes unjudged the source yields **no** region: a partial
    navigation would silently drop the references it never asked about, so
    the failure is reported instead of half-answered.
    """
    pieces: list[tuple[str, str]] = [(rc.chunk.heading_context, rc.chunk.text) for rc in chunks if rc.chunk.text]
    if not pieces:
        return []
    identity = dict(cache_identity or {})
    regions: list[NavigationUnit] = []
    unjudged = 0
    for section in _sections(pieces):
        found, missed = _navigate(section, judge=judge, material_budget=material_budget, cache=cache, identity=identity, question=question)
        regions.extend(found)
        unjudged += missed
        if missed:
            # One unjudged piece already means this source yields nothing;
            # asking the remaining sections would only repeat a failing call.
            break
    if unjudged:
        logger.warning(
            "Reference navigation left %d piece(s) unjudged (no decision model answered) - no references extracted from this source",
            unjudged,
        )
        return []
    return regions


def _sections(pieces: list[tuple[str, str]]) -> list[list[tuple[str, str]]]:
    """Group consecutive pieces that share one heading path."""
    sections: list[list[tuple[str, str]]] = []
    for piece in pieces:
        if sections and sections[-1][0][0] == piece[0]:
            sections[-1].append(piece)
        else:
            sections.append([piece])
    return sections


def _navigate(
    pieces: list[tuple[str, str]],
    *,
    judge: ReferenceJudge,
    material_budget: int,
    cache: CacheStore | None,
    identity: dict[str, str],
    question: NavigationQuestion,
) -> tuple[list[NavigationUnit], int]:
    """Judge one piece, or split it until every part fits. Returns (regions, unjudged)."""
    text = _PIECE_SEPARATOR.join(piece_text for _, piece_text in pieces)
    if not text.strip():
        return [], 0
    heading = _common_heading_path([heading for heading, _ in pieces])
    if len(text) <= material_budget:
        verdict = _verdict(question, heading, text, judge=judge, cache=cache, identity=identity)
        if verdict is None:
            return [], 1
        return ([NavigationUnit(heading_path=heading, text=text)] if verdict else []), 0
    left, right = _halve(pieces)
    if not left or not right:
        # One indivisible piece larger than the budget: it is judged as it is
        # rather than cut, and the caller's budget is the thing to raise.
        verdict = _verdict(question, heading, text, judge=judge, cache=cache, identity=identity)
        if verdict is None:
            return [], 1
        return ([NavigationUnit(heading_path=heading, text=text)] if verdict else []), 0
    left_regions, left_unjudged = _navigate(left, judge=judge, material_budget=material_budget, cache=cache, identity=identity, question=question)
    if left_unjudged:
        return left_regions, left_unjudged
    right_regions, right_unjudged = _navigate(right, judge=judge, material_budget=material_budget, cache=cache, identity=identity, question=question)
    return left_regions + right_regions, left_unjudged + right_unjudged


def _halve(pieces: list[tuple[str, str]]) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Split the pieces at the character midpoint, cutting the piece there."""
    total = sum(len(piece_text) for _, piece_text in pieces)
    target = total // 2
    left: list[tuple[str, str]] = []
    right: list[tuple[str, str]] = []
    running = 0
    for heading, piece_text in pieces:
        start = running
        running += len(piece_text)
        if running <= target:
            left.append((heading, piece_text))
        elif start >= target:
            right.append((heading, piece_text))
        else:
            cut = max(1, target - start)
            left.append((heading, piece_text[:cut]))
            if piece_text[cut:]:
                right.append((heading, piece_text[cut:]))
    return left, right


def _common_heading_path(headings: list[str]) -> str:
    """The leading heading segments every piece shares."""
    if not headings:
        return ""
    split = [heading.split(_HEADING_SEPARATOR) if heading else [] for heading in headings]
    shared: list[str] = []
    for segments in zip(*split, strict=False):
        if len(set(segments)) != 1:
            break
        shared.append(segments[0])
    return _HEADING_SEPARATOR.join(shared)


def _verdict(
    question: NavigationQuestion,
    heading_path: str,
    material: str,
    *,
    judge: ReferenceJudge,
    cache: CacheStore | None,
    identity: dict[str, str],
) -> bool | None:
    """The judge's answer for this piece, from the cache when it is there."""
    deps = {
        "question": str(question),
        "material": _digest(material),
        "heading": _digest(heading_path),
        **identity,
    }
    if cache is not None:
        cached = cache.get_dict(_DECISION_CACHE_LAYER, deps)
        if isinstance(cached, dict) and isinstance(cached.get("verdict"), bool):
            return bool(cached["verdict"])
    verdict = judge.judge(question, heading_path=heading_path, material=material)
    if verdict is not None and cache is not None:
        cache.set(_DECISION_CACHE_LAYER, deps, {"verdict": verdict})
    return verdict


def _digest(text: str) -> str:
    """Short stable identity of one string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def cache_identity(decision: DecisionConfig | None, *, ignore_model: bool) -> dict[str, str]:
    """The non-text half of a verdict's cache key: the prompt, and the model unless ignored."""
    identity = {"prompt": prompt_identity()}
    model = decision.resolved_model() if decision is not None else None
    if model and not ignore_model:
        identity["model"] = model
    return identity


def prompt_identity() -> str:
    """A hash of the navigation templates that decide what the judge reads."""
    loader = get_template_loader()
    parts: list[str] = []
    for template in _NAVIGATION_TEMPLATES:
        try:
            parts.append(loader.get_text(template))
        except FileNotFoundError:
            # Still keyed by name, so the payload cannot masquerade as current.
            parts.append(template)
    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()[:16]

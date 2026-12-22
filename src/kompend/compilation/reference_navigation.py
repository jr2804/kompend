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
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final, Protocol

from kompend.agents.base import KompendAgentBase
from kompend.agents.decision import (
    ReferenceNavigationDeps,
    decide_citation_presence,
    decide_reference_list,
)
from kompend.core.cache.store import CacheStore
from kompend.core.config._configs import DecisionConfig
from kompend.core.models import ResolvedChunk
from kompend.core.models.enums import MetadataField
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

#: How many pieces of one source the judge may price at once. The decision
#: endpoint is the real cap (~0.9 s warm, and it rate-limits under load), so
#: this matches the source-search judge pool instead of being configurable
#: before a measurement asks for it.
_NAVIGATION_CONCURRENCY: Final[int] = 8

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
        #: One built agent per (agent class, model) per worker thread. The base
        #: agent keeps per-run state and builds its inner pydantic-ai agent
        #: lazily, so an instance must not serve two threads; within a thread
        #: it is reused across pieces instead of rebuilt for every call.
        self._agents = threading.local()

    def judge(self, question: NavigationQuestion, *, heading_path: str, material: str) -> bool | None:
        if question is NavigationQuestion.CITATION:
            outcome = decide_citation_presence(
                self._config,
                material=material,
                heading_path=heading_path,
                fallback_models=self._fallback_models,
                agent_factory=self._agent_for,
            )
        else:
            outcome = decide_reference_list(
                self._config,
                material=material,
                heading_path=heading_path,
                fallback_models=self._fallback_models,
                agent_factory=self._agent_for,
            )
        return outcome.verdict

    def _agent_for(
        self,
        agent_cls: type[KompendAgentBase[Any, ReferenceNavigationDeps]],
        model_string: str,
    ) -> KompendAgentBase[Any, ReferenceNavigationDeps]:
        """The agent for this class and model, built once per worker thread."""
        agents: dict[tuple[type[KompendAgentBase[Any, ReferenceNavigationDeps]], str], KompendAgentBase[Any, ReferenceNavigationDeps]] | None = getattr(
            self._agents, "agents", None
        )
        if agents is None:
            agents = {}
            self._agents.agents = agents
        key = (agent_cls, model_string)
        agent = agents.get(key)
        if agent is None:
            agent = agent_cls(model_string=model_string, timeout=self._config.timeout, retries=0)
            agents[key] = agent
        return agent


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
    split in half until each piece fits *material_budget*. The pieces are
    independent, so they are judged concurrently (bounded by
    ``_NAVIGATION_CONCURRENCY``) and reassembled in document order - never
    completion order - ready to be parsed by the extraction agent.

    When any piece goes unjudged the source yields **no** region: a partial
    navigation would silently drop the references it never asked about, so
    the failure is reported instead of half-answered.
    """
    pieces: list[tuple[str, str]] = [(rc.chunk.heading_context, rc.chunk.text) for rc in chunks if rc.chunk.text]
    if not pieces:
        return []
    identity = dict(cache_identity or {})
    leaves: list[tuple[str, str]] = []
    for section in _sections(pieces):
        leaves.extend(_leaves(section, material_budget=material_budget))
    verdicts, unjudged = _judge_leaves(leaves, judge=judge, cache=cache, identity=identity, question=question)
    if verdicts is None:
        logger.warning(
            "Reference navigation left %d piece(s) unjudged (no decision model answered) - no references extracted from this source",
            unjudged,
        )
        return []
    return [NavigationUnit(heading_path=heading, text=text) for (heading, text), keep in zip(leaves, verdicts, strict=True) if keep]


def _sections(pieces: list[tuple[str, str]]) -> list[list[tuple[str, str]]]:
    """Group consecutive pieces that share one heading path."""
    sections: list[list[tuple[str, str]]] = []
    for piece in pieces:
        if sections and sections[-1][0][0] == piece[0]:
            sections[-1].append(piece)
        else:
            sections.append([piece])
    return sections


def _leaves(pieces: list[tuple[str, str]], *, material_budget: int) -> list[tuple[str, str]]:
    """Split a section until every leaf fits the budget, in document order.

    A leaf is what one judge call sees: the section itself when it fits, or
    its halves after as many splits as the budget needs. Nothing is cut - an
    indivisible piece larger than the budget is judged as it is, and the
    caller's budget is the thing to raise.
    """
    text = _PIECE_SEPARATOR.join(piece_text for _, piece_text in pieces)
    if not text.strip():
        return []
    heading = _common_heading_path([heading for heading, _ in pieces])
    if len(text) <= material_budget:
        return [(heading, text)]
    left, right = _halve(pieces)
    if not left or not right:
        return [(heading, text)]
    return _leaves(left, material_budget=material_budget) + _leaves(right, material_budget=material_budget)


def _judge_leaves(
    leaves: list[tuple[str, str]],
    *,
    judge: ReferenceJudge,
    cache: CacheStore | None,
    identity: dict[str, str],
    question: NavigationQuestion,
) -> tuple[list[bool] | None, int]:
    """Judge the leaves concurrently, in document order. Returns (verdicts, unjudged).

    Every leaf is independent, so up to ``_NAVIGATION_CONCURRENCY`` calls run
    at once and a finished piece makes room for the next. On the first
    unjudged piece the pool stops submitting, lets the in-flight calls finish
    and reports the count; the caller then discards the source's regions.
    ``None`` means this source must yield nothing.
    """
    if not leaves:
        return [], 0
    if len(leaves) == 1:
        heading, text = leaves[0]
        verdict = _verdict(question, heading, text, judge=judge, cache=cache, identity=identity)
        return (None, 1) if verdict is None else ([verdict], 0)

    results: list[bool | None] = [None] * len(leaves)
    failed = False
    workers = min(_NAVIGATION_CONCURRENCY, len(leaves))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="reference-navigation") as pool:
        in_flight: dict[Future[bool | None], int] = {}
        next_index = 0

        def submit_next() -> None:
            nonlocal next_index
            heading, text = leaves[next_index]
            future = pool.submit(_verdict, question, heading, text, judge=judge, cache=cache, identity=identity)
            in_flight[future] = next_index
            next_index += 1

        for _ in range(workers):
            submit_next()
        while in_flight and not failed:
            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in done:
                verdict = future.result()
                if verdict is None:
                    failed = True
                    break
                results[in_flight.pop(future)] = verdict
            # A refusal is run-wide state: no new piece is submitted after it,
            # only the calls already in flight are allowed to finish.
            while not failed and len(in_flight) < workers and next_index < len(leaves):
                submit_next()
    if failed:
        return None, sum(1 for verdict in results if verdict is None)
    return [bool(verdict) for verdict in results], 0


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
        identity[MetadataField.MODEL.value] = model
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

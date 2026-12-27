"""Deterministic evidence packs for page-level generation.

The pack replaces whole-segment read-first prompting with compact,
source-attributed passages chosen for each concept. Full source text stays
reachable through read_segment() when a concept needs more; nothing is
silently dropped.
"""

from __future__ import annotations

import re
from typing import Any, Final

from kompend.compilation.concept_keys import normalize_concept_key
from kompend.core.models.enums import ExtractionField

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "into",
        "that",
        "this",
        "these",
        "those",
        "are",
        "was",
        "were",
        "has",
        "have",
        "had",
        "not",
        "but",
        "its",
        "their",
        "which",
        "where",
        "when",
        "what",
        "how",
        "why",
        "than",
        "using",
        "based",
        "method",
        "mode",
        "system",
        "process",
        "approach",
    }
)
_DEFAULT_PASSAGE_CHARS: Final[int] = 1600
_DEFAULT_PASSAGES_PER_CONCEPT: Final[int] = 3
_MAX_RELATED_BRIEFS: Final[int] = 3


def build_evidence_pack(
    concepts: list[dict[str, Any]],
    segment: list[tuple[str, str]],
    *,
    window_chars: int = _DEFAULT_PASSAGE_CHARS,
    max_passages: int = _DEFAULT_PASSAGES_PER_CONCEPT,
) -> dict[str, str]:
    """Return normalized concept name -> compact evidence context.

    Each concept gets its definition plus the highest-overlap source windows
    from its segment, carrying the exact source label and character offset.
    """
    if not concepts or not segment:
        return {}
    chunks = _chunk_segment(segment, window_chars)
    chunk_tokens = [_tokens(text) for _, _, text in chunks]
    briefs: list[tuple[str, str, set[str]]] = []
    for concept in concepts:
        cname = str(concept.get(ExtractionField.NAME, "")).strip()
        if not cname:
            continue
        cdefs = concept.get("definitions") or concept.get(ExtractionField.DEFINITION, "")
        cdef = "; ".join(str(d) for d in cdefs if str(d).strip()) if isinstance(cdefs, list) else str(cdefs or "").strip()
        briefs.append((cname, cdef, _tokens(cname + " " + cdef)))
    pack: dict[str, str] = {}
    for concept in concepts:
        name = str(concept.get(ExtractionField.NAME, "")).strip()
        if not name:
            continue
        key = normalize_concept_key(name)
        if not key:
            continue
        defs = concept.get("definitions") or concept.get(ExtractionField.DEFINITION, "")
        definition = "; ".join(str(d) for d in defs if str(d).strip()) if isinstance(defs, list) else str(defs or "").strip()
        name_tokens = _tokens(name)
        def_tokens = _tokens(definition)
        scored = _scored_chunks(concept, chunks, chunk_tokens, max_passages=max_passages)
        lines = [f"Concept: {name}"]
        if definition:
            lines.append(f"Definition: {definition}")
        kind = str(concept.get("kind", "")).strip()
        if kind:
            lines.append(f"Kind: {kind}")
        aspects = concept.get("aspects") or []
        if aspects:
            lines.append("Aspects: " + "; ".join(str(a) for a in aspects))
        related = [
            (len((name_tokens | def_tokens) & other_tokens), other_name, other_def)
            for other_name, other_def, other_tokens in briefs
            if normalize_concept_key(other_name) != key
        ]
        related.sort(key=lambda item: (-item[0], item[1]))
        if related and related[0][0] > 0:
            lines.append("Related concept briefs (for cross-linking, not full page bodies):")
            for _score, other_name, other_def in related[:_MAX_RELATED_BRIEFS]:
                lines.append(f"- {other_name}: {other_def}" if other_def else f"- {other_name}")
        lines.append("Relevant source passages (cite with [label] using the exact label; call read_segment for more):")
        for _score, idx in scored[:max_passages]:
            label, start, text = chunks[idx]
            snippet = " ".join(text.split())
            lines.append(f"- [{label} @ chars {start}-{start + len(text)}] {snippet}")
        pack[key] = "\n".join(lines)
    return pack


def evidence_windows(
    concepts: list[dict[str, Any]],
    segment: list[tuple[str, str]],
    *,
    window_chars: int = _DEFAULT_PASSAGE_CHARS,
    max_passages: int = _DEFAULT_PASSAGES_PER_CONCEPT,
) -> list[tuple[str, str]]:
    """Return unique source windows (label, text) selected for *concepts*.

    Used to build a compact multi-source segment when a coalesced generation
    session owns concepts from different source segments. Full sources stay
    reachable through the run's SourceIndex tools; this is a window, not a crop.
    """
    if not concepts or not segment:
        return []
    chunks = _chunk_segment(segment, window_chars)
    chunk_tokens = [_tokens(text) for _, _, text in chunks]
    windows: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for concept in concepts:
        if not str(concept.get(ExtractionField.NAME, "")).strip():
            continue
        for _score, idx in _scored_chunks(concept, chunks, chunk_tokens, max_passages=max_passages)[:max_passages]:
            label, _start, text = chunks[idx]
            key = (label, text)
            if key not in seen:
                seen.add(key)
                windows.append((label, text))
    return windows


def _scored_chunks(
    concept: dict[str, Any],
    chunks: list[tuple[str, int, str]],
    chunk_tokens: list[set[str]],
    *,
    max_passages: int,
) -> list[tuple[float, int]]:
    name = str(concept.get(ExtractionField.NAME, "")).strip()
    defs = concept.get("definitions") or concept.get(ExtractionField.DEFINITION, "")
    definition = "; ".join(str(d) for d in defs if str(d).strip()) if isinstance(defs, list) else str(defs or "").strip()
    name_tokens = _tokens(name)
    def_tokens = _tokens(definition)
    sources = [str(s).replace("\\", "/").rsplit("/", 1)[-1] for s in (concept.get("sources") or [])]
    scored: list[tuple[float, int]] = []
    for idx, (label, _start, _text) in enumerate(chunks):
        hits = chunk_tokens[idx]
        name_hits = len(name_tokens & hits)
        def_hits = len(def_tokens & hits)
        score = 2.0 * name_hits + 0.5 * def_hits
        if label in sources or any(label.endswith(src) or label.endswith("/" + src) for src in sources if src):
            score += 0.25
        if score > 0:
            scored.append((score, idx))
    if not scored:
        scored = [(0.0, idx) for idx in range(min(max_passages, len(chunks)))]
    scored.sort(key=lambda item: (-item[0], item[1]))
    return scored


def _tokens(text: str) -> set[str]:
    return {tok for tok in _TOKEN_RE.findall(text.casefold()) if len(tok) >= 3 and tok not in _STOPWORDS}


def _chunk_segment(segment: list[tuple[str, str]], window_chars: int) -> list[tuple[str, int, str]]:
    """Split labelled segment content into deterministic windows with offsets."""
    chunks: list[tuple[str, int, str]] = []
    for label, content in segment:
        start = 0
        length = len(content)
        while start < length:
            end = min(length, start + max(200, window_chars))
            if end < length:
                cut = content.rfind("\n", start + window_chars // 2, end)
                if cut > start:
                    end = cut
            chunks.append((label, start, content[start:end]))
            start = end
    return chunks

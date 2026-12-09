"""Corpus-wide search over the compiled bibliography.

The wiki's pages answer a query from what the corpus says. This module adds
the other half of the picture: the works those pages cite, whether or not the
work itself is in the corpus. A query about a topic should be able to name
the specification or paper behind it even when no page happens to quote the
relevant passage.

Ranking is BM25 over the entry's own text — title, creators, venue, year and
the raw citation string. A bibliography is small and its entries are dense
with the exact terms a query uses (a title, a standard number), so a lexical
ranking is both sufficient and explainable; no model is consulted and no
threshold is guessed. Items that share no term with the query are not
returned at all: an unrelated bibliography entry is worse than none.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Final

from kompend.core.models.references import Reference
from kompend.logging import get_logger

__all__ = ["BIBLIOGRAPHY_LIMIT", "ReferenceHit", "search_bibliography"]

#: How many bibliography entries a query answer may name. The list exists to
#: show the works behind an answer, not to become a second result list.
BIBLIOGRAPHY_LIMIT: Final[int] = 5

# BM25 saturation and length normalisation, the standard values.
_K1: Final[float] = 1.5
_B: Final[float] = 0.75

_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9]+")

#: Tokens shorter than this carry no selection power ("a", "of", "to").
_MIN_TOKEN_CHARS: Final[int] = 2

logger = get_logger(__name__)


@dataclass(frozen=True)
class ReferenceHit:
    """One bibliography entry that matched a query, and its BM25 score."""

    reference: Reference
    score: float


def search_bibliography(
    query: str,
    references: list[Reference],
    *,
    limit: int = BIBLIOGRAPHY_LIMIT,
) -> list[ReferenceHit]:
    """Return up to *limit* bibliography entries that mention *query*.

    Best first. Entries with no matching term are omitted; ties fall back to
    the display label and then the id, so the same corpus and query always
    produce the same list.
    """
    terms = set(_tokens(query))
    if not terms or not references or limit <= 0:
        return []

    counts = [_tokens(_reference_text(ref)) for ref in references]
    lengths = [sum(counts_for_ref.values()) or 1 for counts_for_ref in counts]
    average_length = sum(lengths) / len(lengths)
    document_frequency: Counter[str] = Counter()
    for counts_for_ref in counts:
        document_frequency.update(counts_for_ref.keys())

    total = len(references)
    hits: list[ReferenceHit] = []
    for ref, counts_for_ref, length in zip(references, counts, lengths, strict=True):
        score = 0.0
        for term in terms:
            frequency = counts_for_ref.get(term, 0)
            if not frequency:
                continue
            frequency_in_documents = document_frequency[term]
            inverse_document_frequency = math.log(1.0 + (total - frequency_in_documents + 0.5) / (frequency_in_documents + 0.5))
            denominator = frequency + _K1 * (1.0 - _B + _B * length / average_length)
            score += inverse_document_frequency * frequency * (_K1 + 1.0) / denominator
        if score > 0.0:
            hits.append(ReferenceHit(reference=ref, score=score))

    hits.sort(key=lambda hit: (-hit.score, hit.reference.short_label(), hit.reference.id))
    return hits[:limit]


def _reference_text(ref: Reference) -> str:
    """The searchable text of one entry: what a reader would call the work."""
    fields = (
        ref.title,
        ref.display_authors(),
        ref.container_title,
        ref.publisher,
        ref.issued,
        ref.doi,
        ref.url,
        ref.raw,
    )
    return " ".join(field for field in fields if field)


def _tokens(text: str) -> Counter[str]:
    """Fold text into term counts, dropping terms too short to select."""
    return Counter(token for token in _TOKEN_RE.findall(text.casefold()) if len(token) >= _MIN_TOKEN_CHARS)

"""Stable bibliographic identity for references and ingested sources.

A :class:`~kompend.core.models.references.Reference` may carry a DOI, a URL,
both, or neither: internal guidelines and standards are often published only
as a title and an issuing body. Identity is therefore a set of keys, strongest
first, rather than one field.

- ``doi:`` and ``url:`` group copies that name the same identifier. A doi.org
  URL also yields the DOI key, so the two spellings meet.
- ``work:`` groups copies that carry no identifier at all: normalized title,
  year, and first creator. A title alone never identifies a work (many reports
  are called "Overview"), so at least one of year or creator is required.
- ``raw:`` is the last resort, only when extraction produced no title.

The keys are derived on every call, never stored: they change when the
reference changes, and a stale stored copy would silently regroup the
bibliography.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit

from kompend.core.models.references import Reference

__all__ = [
    "SourceIdentity",
    "group_references",
    "match_sources",
    "normalize_doi",
    "normalize_url",
    "reference_identity_keys",
    "source_identity_keys",
]

_YEAR_RE = re.compile(r"(?<!\d)(1[5-9]\d{2}|2[0-1]\d{2})(?!\d)")
_DOI_PREFIXES = (
    "https://doi.org/",
    "http://doi.org/",
    "https://dx.doi.org/",
    "http://dx.doi.org/",
    "doi:",
)
_DOI_HOSTS = frozenset({"doi.org", "dx.doi.org", "www.doi.org"})
_TRACKING_PARAMS = frozenset({"fbclid", "gclid", "mc_cid", "mc_eid"})
_STRONG_PREFIXES = ("doi:", "url:")


@dataclass(frozen=True)
class SourceIdentity:
    """The bibliographic face of an ingested source.

    ``key`` is what the caller uses to refer to the source (the vault-relative
    path); the remaining fields are what the parser recovered. A source with no
    metadata matches nothing — that is "unknown", not "not in the wiki".
    """

    key: str
    title: str = ""
    author: str = ""
    issued: str = ""
    doi: str = ""
    url: str = ""


def group_references(references: list[Reference]) -> list[list[Reference]]:
    """Group references that name the same work, preserving input order.

    Strong keys group first. A weak-key bucket then joins its members only
    when they do not carry conflicting strong identities: two different DOIs
    under one title are two works, and merging them would lose one. A title
    match with no strong identity at all joins its identifier-bearing copy;
    the identifier wins as the group's base (the caller's merge picks the
    richest member).
    """
    parent = list(range(len(references)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    strong_buckets: dict[str, list[int]] = {}
    weak_buckets: dict[str, list[int]] = {}
    for index, ref in enumerate(references):
        for key in reference_identity_keys(ref):
            bucket = strong_buckets if _is_strong(key) else weak_buckets
            bucket.setdefault(key, []).append(index)

    for members in strong_buckets.values():
        for member in members[1:]:
            union(members[0], member)

    for members in weak_buckets.values():
        identities = {frozenset(key for key in reference_identity_keys(references[i]) if _is_strong(key)) for i in members}
        identities.discard(frozenset())
        if len(identities) <= 1:
            for member in members[1:]:
                union(members[0], member)
            continue
        # Conflicting identifiers share a title: keep each identity apart and
        # leave weak-only copies alone rather than guessing which one they mean.
        by_identity: dict[frozenset[str], list[int]] = {}
        for member in members:
            identity = frozenset(key for key in reference_identity_keys(references[member]) if _is_strong(key))
            if identity:
                by_identity.setdefault(identity, []).append(member)
        for group in by_identity.values():
            for member in group[1:]:
                union(group[0], member)

    groups: dict[int, list[Reference]] = {}
    for index, ref in enumerate(references):
        groups.setdefault(find(index), []).append(ref)
    return list(groups.values())


def match_sources(reference: Reference, sources: Iterable[SourceIdentity]) -> list[SourceIdentity]:
    """Return every source that shares an identity key with *reference*.

    A deterministic exact match: identifier keys first in the reference, then
    the normalized title/year/creator key. Fuzzy title matching is deliberately
    not attempted here — a wrong "already in the wiki" answer is worse than an
    honest miss, and the candidate list belongs in a measured step of its own.
    """
    reference_keys = set(reference_identity_keys(reference))
    if not reference_keys:
        return []
    return [source for source in sources if reference_keys & set(source_identity_keys(source))]


def reference_identity_keys(ref: Reference) -> tuple[str, ...]:
    """Return the identity keys of *ref*, strongest first."""
    creators = _reference_creators(ref)
    return _identity_keys(
        title=ref.title,
        creators=creators,
        issued=ref.issued,
        doi=ref.doi,
        url=ref.url,
        raw=ref.raw,
    )


def source_identity_keys(source: SourceIdentity) -> tuple[str, ...]:
    """Return the identity keys of an ingested *source*, strongest first."""
    return _identity_keys(
        title=source.title,
        creators=[source.author] if source.author else [],
        issued=source.issued,
        doi=source.doi,
        url=source.url,
        raw="",
    )


def _identity_keys(
    *,
    title: str,
    creators: Sequence[str],
    issued: str,
    doi: str,
    url: str,
    raw: str,
) -> tuple[str, ...]:
    keys: list[str] = []
    doi_key = normalize_doi(doi)
    if doi_key:
        keys.append(f"doi:{doi_key}")
    url_key = normalize_url(url)
    if url_key:
        keys.append(f"url:{url_key}")
        url_doi = _doi_from_url(url)
        if url_doi:
            keys.append(f"doi:{url_doi}")
    work_key = _work_key(title, creators, issued)
    if work_key:
        keys.append(f"work:{work_key}")
    elif raw:
        raw_key = _fold(raw)
        if raw_key:
            keys.append(f"raw:{raw_key}")
    return tuple(dict.fromkeys(keys))


def normalize_url(value: str) -> str:
    """Fold a URL for comparison: no scheme, host case, fragment, or tracking.

    The path keeps its case because URLs may be case-sensitive; only the host
    is case-folded. An empty result means the value was not a URL, and the
    caller must not build a key from it.
    """
    text = value.strip()
    if not text or any(char.isspace() for char in text):
        return ""
    if "://" not in text:
        if "." not in text:
            return ""
        text = "https://" + text
    try:
        parts = urlsplit(text)
    except ValueError:
        return ""
    host = parts.netloc.lower()
    if not host:
        return ""
    if host.startswith("www."):
        host = host[4:]
    path = parts.path.rstrip("/")
    query_pairs = [
        (key.lower(), item)
        for key, item in parse_qsl(parts.query, keep_blank_values=True)
        if not key.lower().startswith("utm_") and key.lower() not in _TRACKING_PARAMS
    ]
    query = urlencode(sorted(query_pairs))
    return host + path + (f"?{query}" if query else "")


def _doi_from_url(url: str) -> str:
    text = url.strip()
    if "://" not in text:
        text = "https://" + text
    try:
        parts = urlsplit(text)
    except ValueError:
        return ""
    if parts.netloc.lower() not in _DOI_HOSTS:
        return ""
    return normalize_doi(unquote(parts.path.lstrip("/")))


def normalize_doi(value: str) -> str:
    """Fold a DOI to its bare, case-insensitive form."""
    text = value.strip().lower()
    for prefix in _DOI_PREFIXES:
        if text.startswith(prefix):
            text = text[len(prefix) :]
            break
    return text.strip().rstrip(".,;")


def _is_strong(key: str) -> bool:
    return key.startswith(_STRONG_PREFIXES)


def _reference_creators(ref: Reference) -> list[str]:
    creators: list[str] = []
    for author in ref.author:
        name = author.literal or author.family
        if name:
            creators.append(name)
    if not creators and ref.publisher:
        creators.append(ref.publisher)
    return creators


def _work_key(title: str, creators: Sequence[str], issued: str) -> str:
    title_key = _fold(title)
    if not title_key:
        return ""
    year = _year(issued)
    creator = _fold(creators[0]) if creators else ""
    if not year and not creator:
        return ""
    return f"{title_key}|{year}|{creator}"


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    without_marks = "".join(char for char in decomposed if not unicodedata.combining(char))
    return " ".join(re.findall(r"[a-z0-9]+", without_marks.casefold()))


def _year(issued: str) -> str:
    match = _YEAR_RE.search(issued)
    return match.group(1) if match else ""

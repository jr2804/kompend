"""Rewrite in-text citation markers to reference links.

Given a :class:`~kompend.core.pipeline.references.ReferenceStore`, this module
finds bibliographic citation markers in wiki page content and rewrites
them to links pointing at a ``references`` page.

Supported citation marker patterns:

- **Bracketed numeric**: ``[1]``, ``[2, 3]``, ``[1-3]``
- **Bracketed author-year**: ``[Smith2020]``, ``[Smith2020, p. 42]``
- **Parenthetical author-year**: ``(Smith et al., 2020)``, ``(Smith & Doe, 2019)``
- **Superscript-numeric** (as plain digits): ``\u00b9``, ``\u00b2\u00b3`` (best-effort)

The rewriter is conservative: it only rewrites markers that match a known
reference in the store. Unknown markers are left untouched. It also reports
which markers resolved, so the caller can record them in the reference
store's ``in_text_keys``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from kompend.core.models.references import YEAR_DIGITS, Reference
from kompend.core.paths import REFERENCES_MD
from kompend.core.pipeline.references import ReferenceStore
from kompend.core.text.slug import slugify as _slugify
from kompend.logging import get_logger
from kompend.output.page import relativize

__all__ = [
    "REFERENCE_PAGE_SLUG",
    "REFERENCE_PAGE_TITLE",
    "CitationLink",
    "RewriteResult",
    "build_reference_key_index",
    "format_bibliography_entry",
    "format_reference_line",
    "reference_anchor",
    "rewrite_citation_links",
    "rewrite_source_references",
]

#: Slug and title for the generated references page.
REFERENCE_PAGE_SLUG = "references"
REFERENCE_PAGE_TITLE = "References"


#: Regex patterns for in-text citation markers.
# Bracketed numeric: [1], [2, 3], [1-3], [1, 3-5]
_BRACKET_NUMERIC_RE = re.compile(
    r"\[((?:\d+(?:\s*[-\u2013,]\s*\d+)*))\](?!\()",
)
# Bracketed key: [Smith2020], [smith2020, p. 42]
_BRACKET_KEY_RE = re.compile(
    r"\[([A-Za-z][A-Za-z0-9_]+(?:\s*,\s*p\.\s*\d+)?)\](?!\()",
)
# Parenthetical author-year: (Smith, 2020), (Smith et al., 2020), (Smith & Doe, 2019)
_PAREN_AUTHOR_YEAR_RE = re.compile(
    r"\(([A-Z][A-Za-z]+(?:\s+(?:et al\.?|&|and)\s+[A-Z][A-Za-z]+)?)"
    r",?\s+(\d{4}[a-z]?)\)",
)

#: Maximum characters of a title used for anchor generation.
_ANCHOR_TITLE_MAX = 60

logger = get_logger(__name__)


@dataclass(frozen=True)
class CitationLink:
    """One resolved citation marker and the reference it cites."""

    reference: Reference
    marker: str


@dataclass(frozen=True)
class RewriteResult:
    """Rewritten text plus every marker that resolved to a reference."""

    text: str
    citations: tuple[CitationLink, ...] = ()

    def keys_by_id(self) -> dict[str, set[str]]:
        """Group the used markers by reference id; id-less references are skipped."""
        used: dict[str, set[str]] = {}
        for citation in self.citations:
            if citation.reference.id:
                used.setdefault(citation.reference.id, set()).add(citation.marker)
        return used


def format_bibliography_entry(ref: Reference, number: int = 0) -> str:
    r"""Format a single reference as a multi-line bibliography entry.

    Produces a multi-line Markdown entry with an anchor for link targets::

        <a id="itu-t-p48-1988"></a>9. **ITU-T P.48** (1988)
           *Specification for an intermediate reference system.*
           International Telecommunication Union.
           Cited by: source1.md

    Parameters
    ----------
    ref:
        The reference to format.
    number:
        Optional 1-indexed position in the bibliography. ``0`` = no number.

    Returns:
    -------
    Formatted Markdown string.
    """
    anchor = reference_anchor(ref)
    prefix = f"{number}. " if number else ""

    # -- Identifier line: bold ref.id when present --
    id_part = f"**{ref.id}** " if ref.id else ""

    # -- Author + year --\u2500\u2500\u2500
    author_year = ""
    authors = ref.display_authors()
    if authors and ref.issued:
        author_year = f"{authors}. ({ref.issued})."
    elif authors:
        author_year = f"{authors}."
    elif ref.issued:
        author_year = f"({ref.issued})."

    # -- Title --\u2500\u2500\u2500\u2500\u2500\u2500
    title_line = f"*{ref.title}.*" if ref.title else ""

    # -- Venue (container, volume, pages) --\u2500\u2500
    venue_parts: list[str] = []
    if ref.container_title:
        venue_parts.append(f"*{ref.container_title}*")
    if ref.volume and ref.number:
        venue_parts.append(f"{ref.volume}({ref.number})")
    elif ref.volume:
        venue_parts.append(ref.volume)
    if ref.pages:
        venue_parts.append(ref.pages)
    venue = ", ".join(venue_parts) + "." if venue_parts else ""

    # -- Publisher (suppress when it matches author literal) --
    publisher = ""
    if ref.publisher:
        author_literal = ref.author[0].literal if ref.author and ref.author[0].literal else ""
        if ref.publisher != author_literal:
            publisher = ref.publisher + "."

    # -- DOI / URL --\u2500\u2500\u2500
    link = ""
    if ref.doi:
        link = f"doi:[{ref.doi}](https://doi.org/{ref.doi})"
    elif ref.url:
        link = f"[{ref.url}]({ref.url})"

    # -- Citing sources --\u2500\u2500\u2500\u2500\u2500\u2500
    sources_line = ""
    if ref.citing_source:
        sources = [s.strip() for s in ref.citing_source.split(";") if s.strip()]
        if len(sources) == 1:
            sources_line = f"Cited by: `{sources[0]}`"
        elif len(sources) > 1:
            sources_line = "Cited by: " + ", ".join(f"`{s}`" for s in sources)

    # -- Assemble --\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    body_parts = [p for p in [id_part + author_year, title_line, venue, publisher, link, sources_line] if p]
    body = "\n   ".join(body_parts) if body_parts else ref.raw or ref.id

    return f'<a id="{anchor}"></a>{prefix}{body}\n'


def format_reference_line(ref: Reference) -> str:
    """Format one reference as a single Markdown line for answer output.

    Unlike :func:`format_bibliography_entry`, this carries no anchor and no
    citing sources: it names the work itself, so a query answer can list the
    bibliography behind it without turning into a second references page.
    """
    parts: list[str] = []
    authors = ref.display_authors()
    if authors:
        parts.append(f"{authors}.")
    if ref.title:
        parts.append(f"*{ref.title}*.")
    venue_parts: list[str] = []
    if ref.container_title:
        venue_parts.append(f"*{ref.container_title}*")
    if ref.volume and ref.number:
        venue_parts.append(f"{ref.volume}({ref.number})")
    elif ref.volume:
        venue_parts.append(ref.volume)
    if ref.pages:
        venue_parts.append(ref.pages)
    if venue_parts:
        parts.append(", ".join(venue_parts) + ".")
    if ref.publisher:
        author_literal = ref.author[0].literal if ref.author and ref.author[0].literal else ""
        if ref.publisher != author_literal:
            parts.append(ref.publisher + ".")
    if ref.issued:
        parts.append(f"{ref.issued}.")
    if ref.doi:
        parts.append(f"doi:[{ref.doi}](https://doi.org/{ref.doi})")
    elif ref.url:
        parts.append(f"[{ref.url}]({ref.url})")
    return " ".join(parts).strip() or ref.raw or ref.id


def rewrite_source_references(
    body: str,
    source: str,
    store: ReferenceStore,
    *,
    folder: str = "",
) -> RewriteResult:
    """Rewrite citation markers in *body* using references for *source*.

    Convenience wrapper: loads references for a specific source from the
    store, then calls :func:`rewrite_citation_links`. *folder* is the page's
    folder inside the bundle (for the page-relative references.md path).
    """
    refs = store.get_source(source)
    if not refs:
        return RewriteResult(text=body)
    return rewrite_citation_links(body, refs, folder=folder)


def rewrite_citation_links(
    text: str,
    refs: list[Reference],
    *,
    allow_numeric: bool = True,
    folder: str = "",
) -> RewriteResult:
    r"""Rewrite in-text citation markers in *text* to reference links.

    Parameters
    ----------
    text:
        Wiki page body text (Markdown).
    refs:
        Ordered list of references for this source.
    allow_numeric:
        Resolve ``[1]``-style markers by their position in *refs*. A page
        drawn from several sources has no single numbering, so its caller
        turns this off and numeric markers stay untouched.
    folder:
        The page's folder inside the bundle (empty for a root page). Used to
        make the references.md fragment link page-relative.

    Returns:
    -------
    :class:`RewriteResult` — the text with markers replaced by
    ``[label](<rel>references.md#anchor)`` links, plus the markers that
    resolved. Unknown markers are left untouched.
    """
    if not refs or not text:
        return RewriteResult(text=text)

    references_path = relativize(REFERENCES_MD, folder) if folder else REFERENCES_MD
    key_index = build_reference_key_index(refs)
    citations: list[CitationLink] = []

    def _record(ref: Reference, marker: str) -> None:
        citations.append(CitationLink(reference=ref, marker=marker))

    # -- Pass 1: bracketed key [Smith2020], [smith2020, p. 42] --
    def _replace_bracket_key(m: re.Match[str]) -> str:
        raw = m.group(1)
        # Strip ", p. N" page suffix
        key = re.sub(r"\s*,\s*p\.\s*\d+", "", raw).lower()
        ref = key_index.get(key)
        if ref is None:
            return m.group(0)
        _record(ref, m.group(0))
        return _format_ref_link(ref, references_path)

    text = _BRACKET_KEY_RE.sub(_replace_bracket_key, text)

    # -- Pass 2: parenthetical author-year (Smith, 2020) --
    def _replace_paren_author_year(m: re.Match[str]) -> str:
        author_part = m.group(1)
        year = m.group(2)
        # Build candidate keys: "smith2020", "smith" + year
        first_word = author_part.split()[0].lower() if author_part.split() else ""
        first_word = re.sub(r"[^a-z]", "", first_word)
        for candidate in (f"{first_word}{year}", first_word):
            ref = key_index.get(candidate)
            if ref is not None:
                _record(ref, m.group(0))
                return _format_ref_link(ref, references_path)
        return m.group(0)

    text = _PAREN_AUTHOR_YEAR_RE.sub(_replace_paren_author_year, text)

    # -- Pass 3: bracketed numeric [1], [2, 3], [1-3] --
    # Last, so a label the earlier passes wrote (``[smith2020]``) is
    # never read back as citation syntax.
    def _replace_bracket_numeric(m: re.Match[str]) -> str:
        spec = m.group(1)
        nums = _expand_numeric_range(spec)
        if not nums:
            return m.group(0)
        matched: list[Reference] = []
        for num in nums:
            ref = _find_numeric_ref(num, refs)
            if ref is None:
                return m.group(0)
            matched.append(ref)
        marker = m.group(0)
        for ref in matched:
            _record(ref, marker)
        # One link per reference: nested brackets would put a link inside
        # a link, which Markdown does not allow.
        return ", ".join(_format_ref_link(ref, references_path) for ref in matched)

    if allow_numeric:
        text = _BRACKET_NUMERIC_RE.sub(_replace_bracket_numeric, text)

    return RewriteResult(text=text, citations=tuple(citations))


def build_reference_key_index(
    refs: list[Reference],
) -> dict[str, Reference]:
    """Build a lookup index mapping citation keys to references.

    The index includes:

    - ``ref.id`` (lowercase) \u2014 the canonical slug/id
    - ``ref.short_label()`` (lowercase, no spaces) \u2014 e.g. ``"smith2020"``
    - ``"author+year"`` \u2014 e.g. ``"smith2020"``, ``"smith"`` (first author family + year)
    - ``"doi:..."`` \u2014 for DOI-based lookups
    """
    index: dict[str, Reference] = {}
    for ref in refs:
        if ref.id:
            index[ref.id.lower()] = ref
        label = ref.short_label()
        if label:
            key = label.lower().replace(" ", "")
            index.setdefault(key, ref)
        # author+year from structured fields
        if ref.author and ref.issued:
            a0 = ref.author[0]
            family = (a0.literal or a0.family or "").lower()
            year_digits = "".join(c for c in ref.issued if c.isdigit())[:YEAR_DIGITS]
            if family and year_digits:
                index.setdefault(f"{family}{year_digits}", ref)
        if ref.doi:
            index[f"doi:{ref.doi.lower().strip()}"] = ref
    return index


def _format_ref_link(ref: Reference, references_path: str = REFERENCES_MD) -> str:
    """Format a citation link to the references page."""
    anchor = reference_anchor(ref)
    label = ref.id or ref.short_label()
    return _ref_link(label, anchor, references_path=references_path)


#: Link format for a single reference on the references page.
#: Uses the target page's relative path plus an anchor fragment.
def _ref_link(label: str, anchor: str, *, references_path: str = REFERENCES_MD) -> str:
    """Render a link to one entry of the references page."""
    return f"[{label}]({references_path}#{anchor})"


def reference_anchor(ref: Reference) -> str:
    """Generate the HTML-safe anchor slug for a reference entry.

    Prefers ``ref.id`` when present (e.g. ``itu-t-p48-1988``), falling back
    to ``short_label()`` or title. The bibliography writer and the lint
    anchor check share this function so an emitted anchor always matches.
    """
    label = ref.id or ref.short_label() or ref.title[:_ANCHOR_TITLE_MAX]
    return _slugify(label, default="ref")


def _expand_numeric_range(spec: str) -> list[int]:
    """Expand a numeric citation spec like ``"1, 3-5"`` to ``[1, 3, 4, 5]``."""
    nums: list[int] = []
    for raw_part in spec.split(","):
        part = raw_part.strip()
        range_match = re.match(r"^(\d+)\s*[-\u2013]\s*(\d+)$", part)
        if range_match:
            start, end = int(range_match.group(1)), int(range_match.group(2))
            nums.extend(range(start, end + 1))
        elif part.isdigit():
            nums.append(int(part))
    return nums


def _find_numeric_ref(num: int, refs: list[Reference]) -> Reference | None:
    """Find the Nth reference in reference-list order (1-indexed)."""
    if 1 <= num <= len(refs):
        return refs[num - 1]
    return None

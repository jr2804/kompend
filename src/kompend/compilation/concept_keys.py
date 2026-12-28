"""Shared concept-key helpers used by the compilation backends.

:class:`~kompend.compilation.two_phase.TwoPhaseCompiler` (and the refined
generation flow) need to decide whether a candidate name is a real concept
or a structural artifact pulled out of tables/spreadsheets. Putting the
normalization + structural filter here keeps a single source of truth.

The module is deliberately dependency-free (stdlib only) so it never
creates a circular import.
"""

from __future__ import annotations

import re

from kompend.core.text.matching import WIKILINK_ALIAS_ACCEPTANCE, best_match

# Strips a trailing parenthetical acronym/qualifier, e.g. "Foo (Bar)" → "Foo".
_ACRONYM_RE = re.compile(r"\s*\([^)\d][^)]*\)\s*$")

#: Parenthetical parts inside a link target, e.g. "MOS Listening Quality
#: Objective (MOS-LQO)" → "MOS-LQO".
_PAREN_RE = re.compile(r"\(([^)]+)\)")


# Structural artifacts from spreadsheet/table-heavy sources that the LLM
# frequently mis-extracts as concepts (e.g. "Table Data", "data_id value",
# "Name", "Source Filename"). Matched against the normalized concept key
# (lowercase, hyphens → spaces, stripped of parentheticals). Underscores
# are kept by the normalizer so the regex uses [._ ] to cover both.
_STRUCTURAL_CONCEPT_RE = re.compile(
    r"^(?:"
    r"table[._ ]?data(?:[._ ]?(?:sources?|definitions?|sources? definitions?|definition schema))?s?"
    r"|data[._ ]?(?:id|source|definition)s?"
    r"|data[._ ]?id[._ ]?value(?:[._ ]?source[._ ]?filename)?"
    r"|data"
    r"|name"
    r"|source(?:[._ ]?filename)?"
    r"|value"
    r"|definition"
    r"|source[._ ]?table"
    r")$"
)


# ── Wikilink alias resolution ─────────────────────────────────────────


def is_structural_concept(name: str) -> bool:
    """Return True if *name* is a table/spreadsheet structural artifact.

    These are column headers, field labels, and metadata labels that
    small models extract from table-heavy sources but which never
    warrant a wiki page. The check uses the normalized key so that
    casing, punctuation, and parenthetical acronyms don't bypass it.
    """
    key = normalize_concept_key(name)
    return bool(_STRUCTURAL_CONCEPT_RE.match(key))


def nearest_alias(target: str, alias_index: dict[str, str]) -> str | None:
    """Return the page id most likely intended by *target*.

    Only triggered when *target* has no exact match in *alias_index*.
    Scoring routes through :func:`kompend.core.text.matching.similarity`
    (rapidfuzz — the single source of truth for string similarity), so
    token order, punctuation variants (``P.10/G.100`` ≡ ``P 10 G 100``),
    and parenthetical extras all match without bespoke logic.

    Special case kept here (domain logic, not similarity math):
    parenthetical acronyms in the target ("Full Name (MOS-LQO)") resolve
    directly against page ids/titles — the expansion's tokens are too
    dissimilar from the acronym page for token similarity to connect.

    Returns the matched ``node.id``, or ``None`` when no alias candidate
    is strong enough.
    """
    pair = nearest_alias_pair(target, alias_index)
    return pair[1] if pair else None


def nearest_alias_pair(target: str, alias_index: dict[str, str]) -> tuple[str, str] | None:
    """Like :func:`nearest_alias`, but returns ``(matched_key, matched_value)``.

    The write-time resolver records the matched key together with the
    resolved path - which alias produced the link is part of the record
    (knox-qfg2). Acceptance runs at the shared band
    (:data:`kompend.core.text.matching.WIKILINK_ALIAS_ACCEPTANCE`), the same
    band lint's short-form-alias WARNING uses, so a target the writer
    resolves is never re-flagged by lint as a broken wikilink.
    """
    target_norm = normalize_concept_key(target)
    if not target_norm:
        return None

    for acro in parenthetical_acronyms(target):
        key = acro.lower()
        direct = alias_index.get(key)
        if direct is None:
            key = normalize_concept_key(acro)
            direct = alias_index.get(key)
        if direct is not None:
            return key, direct

    matched = best_match(target_norm, set(alias_index), threshold=WIKILINK_ALIAS_ACCEPTANCE)
    if matched is None:
        return None
    return matched[0], alias_index[matched[0]]


def parenthetical_acronyms(target: str) -> list[str]:
    """Acronym-like parenthetical parts of a wikilink target, in order.

    ``"MOS Listening Quality Objective (MOS-LQO)"`` → ``["MOS-LQO"]``.
    Lowercase/generic parentheticals (``"Echo (in telephony)"``) are
    excluded — only uppercase-dominant, short parts qualify as acronyms.
    """
    out: list[str] = []
    for m in _PAREN_RE.finditer(target):
        part = m.group(1).strip()
        letters = [c for c in part if c.isalpha()]
        if not letters or len(part) > 12:
            continue
        upper_ratio = sum(c.isupper() for c in letters) / len(letters)
        if upper_ratio >= 0.6:
            out.append(part)
    return out


def normalize_concept_key(name: str) -> str:
    """Normalize a concept name for merge-key deduplication.

    Strips parenthetical acronyms, normalizes case/hyphens/whitespace,
    and collapses English plurals on the last word (heuristic).

    Examples::

        "Deep Neural Networks (DNNs)"  → "deep neural network"
        "Short-Time Objective Intelligibility (STOI)" → "short time objective intelligibility"
        "Deep neural network"  → "deep neural network"
        "Phoneme posteriorgrams" → "phoneme posteriorgram"
    """
    text = _ACRONYM_RE.sub("", name)
    text = text.replace("-", " ").lower().strip()
    if not text:
        return ""
    words = text.split()
    last = words[-1]
    if len(last) > 3:
        if last.endswith("ies"):
            words[-1] = last[:-3] + "y"
        elif last.endswith(("ches", "shes", "xes", "zes", "oes")):
            words[-1] = last[:-2]
        elif last.endswith("s") and not last.endswith("ss"):
            words[-1] = last[:-1]
    return " ".join(words).strip()

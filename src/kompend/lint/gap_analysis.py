"""Analyze lint results to identify knowledge gaps and recommend sources.

Extracts actionable signals from a lint report dict (as stored in
``lint_history.jsonl``) and produces prioritized recommendations for
which source documents should be added or improved.

Gap signals by rule:

- ``broken-wikilinks`` → topics referenced but not covered (add sources)
- ``coverage-gap``     → concepts from sources missing in wiki (add/improve sources)
- ``clarity-score``    → pages with poor content quality (check source completeness)
- ``empty-page``       → pages with no content (source parsing may have failed)
- ``orphan-page``      → isolated topics (add related sources to build connections)
- ``contradiction-detection`` → conflicting claims (add authoritative source)
- ``decision_unjudged_segments`` wiki metadata → segments that spent their
  pass budget without a decision-model judgment (make the sidecar reachable
  and re-run; passed explicitly, never scraped from lint results)
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from kompend.core.config._configs import DisplayConfig
from kompend.core.models import load_cached_wiki
from kompend.lint.base import LintReport, LintResult

_CLARITY_LOW_THRESHOLD = 4
_CLARITY_MODERATE_THRESHOLD = 6


class GapPriority(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass
class GapRecommendation:
    """A single actionable recommendation derived from lint findings.

    Attributes:
    ----------
    priority:
        Urgency bucket used to sort the printed report.
    category:
        Short label (e.g. ``"Missing topic"``, ``"Alias mismatch"``).
    finding:
        Human-readable description of the gap (includes counts/qualifiers).
    action:
        What the user should do.
    resolution:
        Classifies the gap so downstream layers (remediation, MCP) can
        offer the right fix. ``"alias"`` means an existing page almost
        certainly matches; ``"missing"`` means the topic is genuinely
        uncovered; ``"weak"`` means manual review is needed.
    """

    priority: GapPriority
    category: str
    finding: str
    action: str
    resolution: str = "missing"


def load_degree_map(base_dir: Path) -> dict[str, int] | None:
    """Page id → edge count from the ``last`` compiled-wiki snapshot.

    Built from the snapshot's ``edges`` by reading the vault store (not a flat
    file); ``None`` when no compiled wiki exists. Used by :func:`analyze_gaps`
    for coverage-weighted gap priority.
    """
    wiki = load_cached_wiki(base_dir)
    if wiki is None:
        return None
    degree: dict[str, int] = {}
    for edge in wiki.edges:
        for endpoint in (edge.get("source"), edge.get("target")):
            if endpoint:
                degree[str(endpoint)] = degree.get(str(endpoint), 0) + 1
    return degree or None


def analyze_gaps(
    report: LintReport,
    degree_map: dict[str, int] | None = None,
    display: DisplayConfig | None = None,
    unjudged_segments: list[str] | None = None,
    budget_exhausted_segments: list[str] | None = None,
) -> list[GapRecommendation]:
    """Extract knowledge-gap recommendations from a typed lint report.

    Accepts a :class:`LintReport` (the ``report`` sub-dict as stored in
    ``lint_history.jsonl``, wrapped by :func:`kompend.lint.remediation.remediate`).
    *degree_map* (page id → edge count, from the compiled wiki graph) enables
    coverage-weighted priority for missing topics.
    *unjudged_segments* names compiled segments that spent their pass budget
    without a decision-model judgment (from the wiki's
    ``decision_unjudged_segments`` metadata via :func:`unjudged_from_cached_wiki`);
    *budget_exhausted_segments* names units whose batch could not be halved
    further and still spent the session's request budget without a page (from
    `budget_exhausted_segments` metadata via
    :func:`budget_exhausted_from_cached_wiki`). Each is a hole the operator
    must see, not a lint finding.
    """
    results: list[LintResult] = report.results
    recs: list[GapRecommendation] = []

    recs.extend(_analyze_broken_wikilinks(results, degree_map))
    recs.extend(_analyze_coverage_gaps(results))
    recs.extend(_analyze_clarity(results, display))
    recs.extend(_analyze_empty_pages(results))
    recs.extend(_analyze_orphans(results))
    recs.extend(_analyze_contradictions(results))
    recs.extend(_analyze_unjudged_segments(unjudged_segments))
    recs.extend(_analyze_budget_exhausted_segments(budget_exhausted_segments))

    priority_order = {GapPriority.HIGH: 0, GapPriority.MEDIUM: 1, GapPriority.LOW: 2}
    recs.sort(key=lambda r: priority_order.get(r.priority, 3))
    return recs


def gaps_to_text(recs: list[GapRecommendation]) -> str:
    """Format recommendations as a human-readable report."""
    if not recs:
        return "No knowledge gaps detected — all lint checks passed."

    lines: list[str] = [f"Source Gap Analysis ({len(recs)} recommendation{'s' if len(recs) != 1 else ''})"]

    current_priority = ""
    for rec in recs:
        if rec.priority != current_priority:
            current_priority = rec.priority
            label = {GapPriority.HIGH: "HIGH", GapPriority.MEDIUM: "MEDIUM", GapPriority.LOW: "LOW"}.get(rec.priority, rec.priority.upper())
            lines.append(f"\n[{label}]")

        lines.append(f"  {rec.category}: {rec.finding}")
        lines.append(f"    -> {rec.action}")

    return "\n".join(lines)


# ── Per-rule analyzers ───────────────────────────────────────────────────


def unjudged_from_cached_wiki(base_dir: Path) -> list[str]:
    """Segment labels that spent their budget without a decision judgment.

    Reads the ``decision_unjudged_segments`` wiki metadata from the last
    compiled-wiki snapshot; empty when no wiki exists or no segment went
    unjudged. Callers with a vault pass this into :func:`analyze_gaps` so
    the gap report names the holes instead of just counting them.
    """
    return _segments_from_cached_wiki(base_dir, "decision_unjudged_segments")


def budget_exhausted_from_cached_wiki(base_dir: Path) -> list[str]:
    """Unit labels whose halved batch still spent the session request budget.

    Reads the ``budget_exhausted_segments`` wiki metadata from the last
    compiled-wiki snapshot; empty when no wiki exists or no unit was holed
    that way. Callers with a vault pass this into :func:`analyze_gaps`.
    """
    return _segments_from_cached_wiki(base_dir, "budget_exhausted_segments")


def _segments_from_cached_wiki(base_dir: Path, metadata_key: str) -> list[str]:
    """Sorted segment labels stored under *metadata_key* in the cached wiki."""
    wiki = load_cached_wiki(base_dir)
    if wiki is None:
        return []
    metadata = wiki.get("metadata") if isinstance(wiki, dict) else getattr(wiki, "metadata", None)
    if not isinstance(metadata, dict):
        return []
    holes = metadata.get(metadata_key, [])
    return sorted({str(label) for label in holes}) if isinstance(holes, list) else []


def _analyze_unjudged_segments(unjudged: list[str] | None) -> list[GapRecommendation]:
    """Name the segments the decision tier never judged.

    A segment that spent its pass budget unjudged contributes no page for
    reasons no source edit can fix — the decision model was unreachable.
    One HIGH recommendation names them all so the operator sees the holes.
    """
    if not unjudged:
        return []
    names = ", ".join(sorted(set(unjudged)))
    count = len(set(unjudged))
    return [
        GapRecommendation(
            priority=GapPriority.HIGH,
            category="Unjudged segment",
            finding=f"{count} segment(s) spent their pass budget without a decision-model judgment: {names}.",
            action="Make the decision model reachable and re-run — the step store kept the transcripts, so only the unjudged segments resume.",
            resolution="missing",
        )
    ]


def _analyze_budget_exhausted_segments(exhausted: list[str] | None) -> list[GapRecommendation]:
    """Name the units that spent their session budget without a page.

    Unlike an unjudged segment, the request did not die: the session ran out
    of turns on a batch that could not be halved further. One HIGH
    recommendation names them all so the operator sees the holes and the
    knob that caused them.
    """
    if not exhausted:
        return []
    names = ", ".join(sorted(set(exhausted)))
    count = len(set(exhausted))
    return [
        GapRecommendation(
            priority=GapPriority.HIGH,
            category="Budget-exhausted segment",
            finding=f"{count} segment(s) spent their session request budget without a page: {names}.",
            action="Re-run the compile — the step store kept the transcripts, so only unfinished segments resume. "
            "If it recurs, lower compile.budget.concepts_per_segment or raise compile.budget.generation_research_share.",
            resolution="missing",
        )
    ]


def _analyze_broken_wikilinks(
    results: list[LintResult],
    degree_map: dict[str, int] | None = None,
) -> list[GapRecommendation]:
    """Broken wikilinks point to topics the wiki doesn't cover yet.

    Also distinguishes *alias mismatches* (the LLM used a short form
    like ``[[P.863]]`` that corresponds to an existing page) from
    *genuinely missing* topics, so the action text differs.

    Missing-topic priority is **coverage-weighted**: a topic referenced by
    many pages, or by a hub page, is a hole in the knowledge core (HIGH);
    a topic referenced once by a leaf page is a dangling fringe term
    (LOW/MEDIUM). *degree_map* maps page id → edge count; ``None``
    degrades to a pure reference-count weighting.
    """
    targets: list[str] = []
    alias_of: dict[str, str] = {}
    referrers: dict[str, list[str]] = {}
    for r in results:
        if r.rule != "broken-wikilinks" or r.outcome != "fail":
            continue
        target = r.details.get("target", "")
        if target and not _is_source_reference(target):
            targets.append(target)
            referrers.setdefault(target, []).append(r.page_id)
            if "alias_of" in r.details:
                alias_of[target] = r.details["alias_of"]

    recs: list[GapRecommendation] = []
    for target, count in Counter(targets).most_common():
        pages = f" (referenced by {count} page{'s' if count != 1 else ''})" if count > 1 else ""
        if target in alias_of:
            # The wikilink is an alias of an existing page — recommend
            # updating the link/alias map instead of adding a source.
            recs.append(
                GapRecommendation(
                    priority=GapPriority.HIGH,
                    category="Alias mismatch",
                    finding=f"'{target}'{pages} → resolves to existing page {alias_of[target]}",
                    action="Update the LLM prompt or alias map so the long-form title is used in wikilinks.",
                    resolution="alias",
                )
            )
        else:
            # Genuinely missing topic — weight by reference count and
            # whether a hub page (knowledge core) references it.
            priority = _missing_topic_priority(referrers.get(target, []), degree_map)
            recs.append(
                GapRecommendation(
                    priority=priority,
                    category="Missing topic",
                    finding=f"'{target}'{pages}",
                    action="Add a source document covering this topic.",
                    resolution="missing",
                )
            )
    return recs


def _missing_topic_priority(
    referrer_ids: list[str],
    degree_map: dict[str, int] | None,
) -> GapPriority:
    """Weight a missing topic by how much it matters to the knowledge core.

    - Referenced by 3+ pages → HIGH (core gap).
    - Referenced by a hub page (edge count above the corpus median) → one
      step up: a single reference from the core outranks fringe references.
    - Single reference from a leaf page → LOW (isolated fringe term).
    """
    count = len(referrer_ids)
    if count >= 3:
        return GapPriority.HIGH
    hub_ref = False
    if degree_map:
        degrees = sorted(degree_map.values())
        median = degrees[len(degrees) // 2] if degrees else 0
        hub_ref = any(degree_map.get(pid, 0) > median for pid in referrer_ids)
    if count == 2:
        return GapPriority.HIGH if hub_ref else GapPriority.MEDIUM
    # count == 1
    return GapPriority.MEDIUM if hub_ref else GapPriority.LOW


def _is_source_reference(target: str) -> bool:
    """Return True if the target is a source-file citation (e.g., sources/foo.pdf)."""
    if target.startswith("sources/"):
        return True
    lower = target.lower()
    return any(lower.endswith(ext) for ext in (".pdf", ".docx", ".doc", ".xlsx", ".pptx"))


def _analyze_coverage_gaps(results: list[LintResult]) -> list[GapRecommendation]:
    """LLM-identified concepts missing from the wiki."""
    recs: list[GapRecommendation] = []
    for r in results:
        if r.rule != "coverage-gap" or r.outcome != "fail":
            continue
        details = r.details
        concept = details.get("concept", r.message)
        reason = details.get("reason", "")
        finding = f"'{concept}'"
        if reason:
            finding += f" — {reason}"
        recs.append(
            GapRecommendation(
                priority=GapPriority.MEDIUM,
                category="Coverage gap",
                finding=finding,
                action="Add or improve source material covering this concept.",
            )
        )
    return recs


def _analyze_clarity(results: list[LintResult], display: DisplayConfig | None = None) -> list[GapRecommendation]:
    """Low clarity scores indicate incomplete or poorly extracted content."""
    recs: list[GapRecommendation] = []
    feedback_chars = (display if display is not None else DisplayConfig()).lint_feedback_chars
    for r in results:
        if r.rule != "clarity-score" or r.outcome != "fail":
            continue
        details = r.details
        score = details.get("score")
        if not isinstance(score, int | float):
            continue
        page_id = r.page_id or "unknown"
        feedback = details.get("feedback", r.message)

        if score < _CLARITY_LOW_THRESHOLD:
            priority = GapPriority.HIGH
            action = "Source may be incomplete or parsing failed — check the original document."
        elif score < _CLARITY_MODERATE_THRESHOLD:
            priority = GapPriority.MEDIUM
            action = "Content lacks depth or clarity — consider adding supplementary sources."
        else:
            continue

        finding = f"Page '{page_id}' scored {score}/10"
        if feedback:
            feedback_limit = feedback_chars
            finding += f": {feedback[:feedback_limit]}"
        recs.append(
            GapRecommendation(
                priority=priority,
                category="Poor content quality",
                finding=finding,
                action=action,
            )
        )
    return recs


def _analyze_empty_pages(results: list[LintResult]) -> list[GapRecommendation]:
    """Empty pages indicate source parsing failures or empty sources."""
    recs: list[GapRecommendation] = []
    for r in results:
        if r.rule != "empty-page" or r.outcome != "fail":
            continue
        page_id = r.page_id or "unknown"
        recs.append(
            GapRecommendation(
                priority=GapPriority.HIGH,
                category="Empty page",
                finding=f"Page '{page_id}' has no content",
                action="Source file may be empty or unparseable — verify and re-ingest.",
            )
        )
    return recs


def _analyze_orphans(results: list[LintResult]) -> list[GapRecommendation]:
    """Orphan pages need related sources to build connections."""
    orphan_ids = [r.page_id for r in results if r.rule == "orphan-page" and r.outcome == "fail"]
    recs: list[GapRecommendation] = []
    for page_id in orphan_ids:
        recs.append(
            GapRecommendation(
                priority=GapPriority.LOW,
                category="Isolated topic",
                finding=f"Page '{page_id}' has no incoming links",
                action="Add sources related to this topic to build cross-references.",
            )
        )
    return recs


def _analyze_contradictions(results: list[LintResult]) -> list[GapRecommendation]:
    """Contradictions may need an authoritative source to resolve."""
    recs: list[GapRecommendation] = []
    for r in results:
        if r.rule != "contradiction-detection" or r.outcome != "fail":
            continue
        details = r.details
        page_a = details.get("page_a_title", r.page_id or "unknown")
        page_b = details.get("page_b_title", "unknown")
        recs.append(
            GapRecommendation(
                priority=GapPriority.MEDIUM,
                category="Unresolved contradiction",
                finding=f"'{page_a}' vs '{page_b}'",
                action="Add an authoritative source to resolve the conflicting claims.",
            )
        )
    return recs

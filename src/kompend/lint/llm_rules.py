"""LLM-powered lint rules — opt-in via ``--llm``.

These rules call an LLM (via :class:`LintRuleAgent`) to detect semantic
quality issues. They are slow and expensive, so they are disabled by
default and only run when the user passes ``--llm``.
"""

from __future__ import annotations

from typing import Any, Final, TypedDict

from pydantic import BaseModel, Field

from kompend.agents.deps import PipelineAgentDeps
from kompend.agents.failure import UnitFailureLog, record_unit_failure
from kompend.agents.lint import LintRuleAgent
from kompend.core.config._configs import LlmDataFormat
from kompend.core.models import CompiledWiki
from kompend.core.templates import get_template_loader
from kompend.core.text.slug import slugify
from kompend.core.utils.exceptions import LLMOutputError
from kompend.lint.base import BaseLintRule, LintResult, LintRuleOutcome, Severity
from kompend.llm.format import encode_payload
from kompend.logging import get_logger

#: Fallbacks for ``compile.llm.batch_failure_threshold_*``; the runner passes
#: the configured values down, these keep a bare rule construction usable.
_DEFAULT_FAILURE_RATIO: Final[float] = 0.5
_DEFAULT_FAILURE_MIN: Final[int] = 5


logger = get_logger(__name__)

_loader = get_template_loader()


class LlmRuleOptions(TypedDict, total=False):
    """The knobs :class:`~kompend.lint.runner.LintRunner` hands every LLM rule.

    Every key names a parameter of :meth:`LlmLintRule.__init__`, so the runner
    forwards the set as ``**options`` and a renamed or dropped parameter fails
    at type-check time instead of being silently swallowed.
    """

    agent: LintRuleAgent | None
    lint_page_budget: int
    data_format: LlmDataFormat
    failure_ratio: float
    failure_min: int


# ── Pydantic output schemas for lint rules ───────────────────────────────


class ClarityScoreOutput(BaseModel):
    """Expected LLM output for the clarity-score rule."""

    score: int = Field(description="Clarity score from 1-10")
    feedback: str = Field(description="Brief feedback on readability, coherence, conciseness")


class FactualIssue(BaseModel):
    """A single factual inconsistency found in a page."""

    claim: str = Field(description="The inconsistent claim")
    reason: str = Field(description="Why it contradicts the source")


class FactualConsistencyOutput(BaseModel):
    """Expected LLM output for the factual-consistency rule."""

    issues: list[FactualIssue] = Field(default_factory=list, description="Factual inconsistencies found")


class CoverageGap(BaseModel):
    """A single coverage gap — concept missing from the wiki."""

    concept: str = Field(description="The missing concept name")
    reason: str = Field(description="Why this concept is important")
    aliases: list[str] = Field(default_factory=list, description="Alternative names for this concept")


class CoverageGapOutput(BaseModel):
    """Expected LLM output for the coverage-gap rule."""

    gaps: list[CoverageGap] = Field(default_factory=list, description="Coverage gaps detected")


class Contradiction(BaseModel):
    """A single contradiction between two wiki pages."""

    page_a: str = Field(description="Title of the first page")
    page_b: str = Field(description="Title of the second page")
    claim_a: str = Field(description="The conflicting claim from page_a")
    claim_b: str = Field(description="The conflicting claim from page_b")
    explanation: str = Field(description="Why the claims contradict")
    confidence: float = Field(default=0.0, description="Confidence 0.0-1.0")


class ContradictionOutput(BaseModel):
    """Expected LLM output for the contradiction-detection rule."""

    contradictions: list[Contradiction] = Field(default_factory=list, description="Contradictions detected")


class LlmLintRule(BaseLintRule):
    """Base class for LLM-powered lint rules.

    Consolidates the shared ``__init__``, ``_call_agent``, ``_failures`` and
    ``_skip_if_no_agent`` logic duplicated across all LLM lint rules.
    Subclasses must set ``name``, ``description``, and implement ``check``.
    """

    def __init__(
        self,
        agent: LintRuleAgent | None = None,
        lint_page_budget: int = 100000,
        data_format: LlmDataFormat = LlmDataFormat.JSON,
        failure_ratio: float = _DEFAULT_FAILURE_RATIO,
        failure_min: int = _DEFAULT_FAILURE_MIN,
    ) -> None:
        self._agent = agent
        self.lint_page_budget = lint_page_budget
        #: Format for the structured payloads injected into the rule prompts
        #: (``compile.llm.data_format``).
        self.data_format = data_format
        #: Stop the rule once more than this share of its units failed. See
        #: :class:`~kompend.agents.failure.UnitFailureLog`.
        self.failure_ratio = failure_ratio
        #: Below this many units the ratio is not trusted (a wiki with three
        #: pages should not abort because one of them failed).
        self.failure_min = failure_min

    def _failures(self) -> UnitFailureLog:
        """A fresh per-run failure log for this rule."""
        return UnitFailureLog(stage=self.name, ratio=self.failure_ratio, min_units=self.failure_min)

    def _call_agent[T: BaseModel](self, template_name: str, *, result_type: type[T], **kwargs: Any) -> T:
        """Call the LintRuleAgent with a rendered template and return its output.

        Raises instead of returning ``None``. A rule that never learns its call
        failed cannot record a SKIP for the page, and a page with no result is
        indistinguishable from a page that passed: the report's denominator
        shrinks, so the health score goes *up* the more the model fails. The
        caller records the exception against the unit it was working on and
        decides what a unit without a result means for that rule.

        Returns:
            The validated ``result_type`` instance.

        Raises:
            LLMOutputError: No agent is configured.
            LLMOutputError: The agent returned a different type.
            Exception: Whatever the agent raised (already classified by
                :func:`kompend.agents.failure.classify_agent_failure`).
        """
        if self._agent is None:
            message = f"{self.name}: no LLM client available"
            raise LLMOutputError(message)
        prompt = _loader.render(template_name, **kwargs)
        deps = PipelineAgentDeps(text=prompt, source_id=f"lint-{self.name}")
        result = self._agent.run(deps, result_type=result_type)
        if not isinstance(result, result_type):
            message = f"{self.name}: expected {result_type.__name__}, got {type(result).__name__}"
            raise LLMOutputError(message)
        return result

    def _skip_if_no_agent(self) -> list[LintResult] | None:
        """Return a SKIP result if no agent is configured, else *None*."""
        if self._agent is None:
            return [
                LintResult(
                    rule=self.name,
                    outcome=LintRuleOutcome.SKIP,
                    message="No LLM client available",
                )
            ]
        return None


# ── Rule 9: factual-consistency ──────────────────────────────────────────


class FactualConsistencyRule(LlmLintRule):
    """Check if claims in a page contradict source material."""

    name = "factual-consistency"
    description = "Claims in page contradict source material"

    def check(self, wiki: CompiledWiki, *, sources_dir: str | None = None) -> list[LintResult]:
        skip = self._skip_if_no_agent()
        if skip is not None:
            return skip

        results: list[LintResult] = []
        failures = self._failures()
        total_pages = len(wiki.nodes)
        for page_index, node in enumerate(wiki.nodes, start=1):
            self.report_progress(page_index, total_pages)
            if not node.content or not node.source_chunks:
                continue
            # Chunk-and-iterate: process content in budget-sized segments.
            content = node.content
            for seg_start in range(0, len(content), self.lint_page_budget):
                segment = content[seg_start : seg_start + self.lint_page_budget]
                _loader.render("lint/factual-consistency.md.j2", title=node.title, content=segment)
                failures.attempted()
                try:
                    llm_result = self._call_agent(
                        "lint/factual-consistency.md.j2",
                        result_type=FactualConsistencyOutput,
                        title=node.title,
                        content=segment,
                    )
                except Exception as exc:
                    failure = failures.record(node.id, exc)
                    results.append(
                        LintResult(
                            rule=self.name,
                            outcome=LintRuleOutcome.SKIP,
                            message=f"No result ({failure.kind.value}): {exc}",
                            page_id=node.id,
                        )
                    )
                    continue

                issues = llm_result.issues
                for issue in issues:
                    results.append(
                        LintResult(
                            rule=self.name,
                            outcome=LintRuleOutcome.FAIL,
                            severity=Severity.ERROR,
                            message=f"Inconsistent claim in '{node.title}': {issue.reason}",
                            page_id=node.id,
                            details={"claim": issue.claim, "reason": issue.reason},
                        )
                    )

        failures.check()
        if not results:
            results.append(LintResult(rule=self.name, outcome=LintRuleOutcome.PASS, message="No factual inconsistencies found"))
        return results


# ── Rule 10: clarity-score ──────────────────────────────────────────────


class ClarityScoreRule(LlmLintRule):
    """Rate readability, coherence, conciseness (1-10)."""

    name = "clarity-score"
    description = "Readability, coherence, conciseness score (1-10)"

    def check(self, wiki: CompiledWiki, *, sources_dir: str | None = None) -> list[LintResult]:
        skip = self._skip_if_no_agent()
        if skip is not None:
            return skip

        results: list[LintResult] = []
        failures = self._failures()
        total_pages = len(wiki.nodes)
        for page_index, node in enumerate(wiki.nodes, start=1):
            self.report_progress(page_index, total_pages)
            if not node.content:
                continue
            # Chunk-and-iterate: process content in budget-sized segments,
            # keeping the best (highest) score.
            content = node.content
            best: LintResult | None = None
            best_score = 0
            page_failed = False
            for seg_start in range(0, len(content), self.lint_page_budget):
                segment = content[seg_start : seg_start + self.lint_page_budget]
                _loader.render("lint/clarity-score.md.j2", title=node.title, content=segment)
                failures.attempted()
                try:
                    llm_result = self._call_agent(
                        "lint/clarity-score.md.j2",
                        result_type=ClarityScoreOutput,
                        title=node.title,
                        content=segment,
                    )
                except Exception as exc:
                    page_failed = True
                    failure = failures.record(node.id, exc)
                    results.append(
                        LintResult(
                            rule=self.name,
                            outcome=LintRuleOutcome.SKIP,
                            message=f"No score ({failure.kind.value}): {exc}",
                            page_id=node.id,
                        )
                    )
                    continue

                score = llm_result.score
                feedback = llm_result.feedback
                if score > best_score or best is None:
                    best_score = score
                    outcome = LintRuleOutcome.PASS if score >= 6 else LintRuleOutcome.FAIL
                    severity = Severity.INFO if score >= 6 else Severity.WARNING
                    best = LintResult(
                        rule=self.name,
                        outcome=outcome,
                        severity=severity,
                        message=f"Clarity score for '{node.title}': {score}/10 — {feedback}",
                        page_id=node.id,
                        details={"score": score, "feedback": feedback},
                    )

            if best is not None:
                results.append(best)
            elif not page_failed:
                # The model answered but scored nothing: still a page without a
                # result, and it must be counted as one.
                results.append(
                    LintResult(
                        rule=self.name,
                        outcome=LintRuleOutcome.SKIP,
                        message="No clarity score returned for this page",
                        page_id=node.id,
                    )
                )

        failures.check()
        if not results:
            results.append(LintResult(rule=self.name, outcome=LintRuleOutcome.SKIP, message="No pages to score"))
        return results


# ── Rule 11: coverage-gap ───────────────────────────────────────────────


class CoverageGapRule(LlmLintRule):
    """Detect important concepts from sources missing in the wiki."""

    name = "coverage-gap"
    description = "Important concepts mentioned in sources but missing from wiki"

    def check(self, wiki: CompiledWiki, *, sources_dir: str | None = None) -> list[LintResult]:
        skip = self._skip_if_no_agent()
        if skip is not None:
            return skip

        if not wiki.nodes:
            return [LintResult(rule=self.name, outcome=LintRuleOutcome.SKIP, message="Empty wiki")]

        # Build wiki summary in batches so all nodes are included.
        # Each batch produces a partial coverage check; gaps from any batch
        # are reported.
        all_gaps: list[dict] = []
        batch_size = max(1, self.lint_page_budget // max(200, len(wiki.nodes)))
        batch_size = min(batch_size, 30)  # cap to keep prompts manageable
        failures = self._failures()
        total_batches = max(1, (len(wiki.nodes) + batch_size - 1) // batch_size)

        for batch_index, batch_start in enumerate(range(0, len(wiki.nodes), batch_size), start=1):
            self.report_progress(batch_index, total_batches)
            batch = wiki.nodes[batch_start : batch_start + batch_size]
            wiki_summary = "\n".join(f"- {n.title}: {n.content or ''}" for n in batch)

            _loader.render("lint/coverage-gap.md.j2", wiki_summary=wiki_summary)

            failures.attempted()
            try:
                llm_result = self._call_agent(
                    "lint/coverage-gap.md.j2",
                    result_type=CoverageGapOutput,
                    wiki_summary=wiki_summary,
                )
            except Exception as exc:
                failures.record(f"batch-{batch_start}", exc)
                continue

            gaps = llm_result.gaps
            if isinstance(gaps, list):
                all_gaps.extend(gap.model_dump() for gap in gaps)

        failures.check()

        # Cross-batch dedup: merge concepts that refer to the same thing
        # under different names (e.g., "ETSI TS 103 558" = "ABLE Model").
        if len(all_gaps) > 1:
            all_gaps = self._dedup_gaps(all_gaps)

        # Suppress false positives: the batched LLM can't see pages outside
        # its own batch, so it flags concepts whose page already exists. Drop
        # any gap matching the full wiki page inventory (deterministic, no LLM).
        if all_gaps:
            all_gaps = self._suppress_existing_gaps(all_gaps, wiki)

        results: list[LintResult] = []
        if all_gaps:
            for gap in all_gaps:
                results.append(
                    LintResult(
                        rule=self.name,
                        outcome=LintRuleOutcome.FAIL,
                        severity=Severity.WARNING,
                        message=f"{gap.get('concept', '')} — {gap.get('reason', '')}",
                        details={
                            "concept": gap.get("concept", ""),
                            "reason": gap.get("reason", ""),
                            "aliases": gap.get("aliases", []),
                        },
                    )
                )
        else:
            results.append(LintResult(rule=self.name, outcome=LintRuleOutcome.PASS, message="No coverage gaps detected"))
        return results

    def _dedup_gaps(self, gaps: list[dict]) -> list[dict]:
        """Merge semantically equivalent concepts via a single LLM pass.

        Falls back to the original list on any error — never loses gaps.
        Chunks if the list exceeds the page budget, then merges chunk results.
        """
        if len(gaps) <= 1:
            return gaps
        payload = encode_payload(gaps, self.data_format)
        if len(payload) <= self.lint_page_budget:
            return self._dedup_gaps_batch(gaps)
        chunk_size = max(10, len(gaps) * self.lint_page_budget // (len(payload) + 1))
        merged: list[dict] = []
        for i in range(0, len(gaps), chunk_size):
            merged.extend(self._dedup_gaps_batch(gaps[i : i + chunk_size]))
        if len(merged) > 1:
            return self._dedup_gaps_batch(merged)
        return merged

    def _dedup_gaps_batch(self, gaps: list[dict]) -> list[dict]:
        """Single LLM call to merge a gap list that fits in the context window.

        A failed dedup returns the input unchanged: deduplication is a
        best-effort enrichment, and losing the gaps would be worse than
        reporting duplicates. The failure is still classified and logged by
        :func:`kompend.agents.failure.record_unit_failure`.
        """
        if len(gaps) <= 1:
            return gaps
        gaps_data = encode_payload(gaps, self.data_format)
        _loader.render("lint/coverage-gap-dedup.md.j2", gaps_data=gaps_data)
        try:
            llm_result = self._call_agent(
                "lint/coverage-gap-dedup.md.j2",
                result_type=CoverageGapOutput,
                gaps_data=gaps_data,
            )
        except Exception as exc:
            record_unit_failure(stage=f"{self.name}:dedup", unit=f"{len(gaps)} gap(s)", exc=exc)
            return gaps
        merged = llm_result.gaps
        return [g.model_dump() for g in merged] if merged else gaps

    @staticmethod
    def _suppress_existing_gaps(gaps: list[dict], wiki: CompiledWiki) -> list[dict]:
        """Drop gaps whose concept already has a wiki page.

        The detection LLM sees only one batch at a time, so it flags any
        concept referenced in batch *N* whose page lives in batch *M*. This
        deterministic pass checks every surviving gap against the full wiki
        inventory — every node id, slugified title, and raw title — and drops
        matches. Gap ``aliases`` are checked too.
        """
        existing: set[str] = set()
        for node in wiki.nodes:
            existing.add(str(node.id).lower().strip())
            title = (getattr(node, "title", "") or "").lower().strip()
            if title:
                existing.add(title)
                existing.add(slugify(title))
        kept: list[dict] = []
        for gap in gaps:
            names = [gap.get("concept", ""), *(gap.get("aliases") or [])]
            if any(n and (slugify(n) in existing or n.lower().strip() in existing) for n in names):
                continue
            kept.append(gap)
        suppressed = len(gaps) - len(kept)
        if suppressed:
            logger.info("coverage-gap suppression dropped %d false positive(s) matching existing pages", suppressed)
        return kept


# ── Rule 12: contradiction-detection ────────────────────────────────────


class ContradictionDetectionRule(LlmLintRule):
    """Detect pairs of wiki pages that make contradictory claims."""

    name = "contradiction-detection"
    description = "Contradictory claims across wiki pages"

    def check(self, wiki: CompiledWiki, *, sources_dir: str | None = None) -> list[LintResult]:
        skip = self._skip_if_no_agent()
        if skip is not None:
            return skip

        if len(wiki.nodes) < 2:
            return [LintResult(rule=self.name, outcome=LintRuleOutcome.PASS, message="Need at least two pages to detect contradictions")]

        results: list[LintResult] = []
        seen_pairs: set[frozenset[str]] = set()
        failures = self._failures()

        # Each batch contains multiple pages so the LLM can compare them.
        batch_size = max(2, self.lint_page_budget // 2000)
        batch_size = min(batch_size, 20)
        total_batches = max(1, (len(wiki.nodes) + batch_size - 1) // batch_size)

        for batch_index, batch_start in enumerate(range(0, len(wiki.nodes), batch_size), start=1):
            self.report_progress(batch_index, total_batches)
            batch = wiki.nodes[batch_start : batch_start + batch_size]
            title_to_node = {n.title.lower(): n for n in batch}
            wiki_summary = "\n\n---\n\n".join(f"Title: {n.title}\n{n.content or ''}" for n in batch)

            _loader.render("lint/contradiction-detection.md.j2", wiki_summary=wiki_summary)
            failures.attempted()
            try:
                llm_result = self._call_agent(
                    "lint/contradiction-detection.md.j2",
                    result_type=ContradictionOutput,
                    wiki_summary=wiki_summary,
                )
            except Exception as exc:
                failure = failures.record(f"batch-{batch_start}", exc)
                results.append(
                    LintResult(
                        rule=self.name,
                        outcome=LintRuleOutcome.SKIP,
                        message=f"No result ({failure.kind.value}): {exc}",
                    )
                )
                continue

            contradictions = llm_result.contradictions
            if not contradictions:
                continue

            for contradiction in contradictions:
                page_a_title = contradiction.page_a
                page_b_title = contradiction.page_b
                node_a = title_to_node.get(page_a_title.lower())
                node_b = title_to_node.get(page_b_title.lower())
                if node_a is None or node_b is None:
                    continue

                severity = Severity.ERROR if contradiction.confidence >= 0.8 else Severity.WARNING

                # Deduplicate: skip if this page pair was already reported.
                pair_key = frozenset({node_a.id, node_b.id})
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)

                results.append(
                    LintResult(
                        rule=self.name,
                        outcome=LintRuleOutcome.FAIL,
                        severity=severity,
                        message=(f"Contradiction between '{node_a.title}' and '{node_b.title}': {contradiction.explanation}"),
                        page_id=node_a.id,
                        details={
                            "page_a_id": node_a.id,
                            "page_a_title": node_a.title,
                            "page_b_id": node_b.id,
                            "page_b_title": node_b.title,
                            "claim_a": contradiction.claim_a,
                            "claim_b": contradiction.claim_b,
                            "explanation": contradiction.explanation,
                            "confidence": contradiction.confidence,
                        },
                    )
                )

        failures.check()
        if not results:
            results.append(LintResult(rule=self.name, outcome=LintRuleOutcome.PASS, message="No contradictions detected"))
        return results


# ── Registry ────────────────────────────────────────────────────────────

LLM_RULES: list[type[LlmLintRule]] = [
    FactualConsistencyRule,
    ClarityScoreRule,
    CoverageGapRule,
    ContradictionDetectionRule,
]

LLM_RULE_BY_NAME: dict[str, type[LlmLintRule]] = {r.name: r for r in LLM_RULES}

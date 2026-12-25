"""Targeted refinement — probe, evaluate, diagnose, and regenerate only the
selected targets, gated by a strict-improvement check.

The supported successor of whole-corpus WiCER (knox-yedl.1). Whole-corpus
WiCER re-runs the base compiler over the entire corpus every refinement
iteration: the pin set is part of the generation unit scope, so new pins
change the conversation id and invalidate every finished transcript.
Targeted refinement instead:

1. loads the compiled baseline wiki (``load_cached_wiki``);
2. selects targets — pages, concepts and/or sources — and generates probes
   only from the source material behind them;
3. evaluates the baseline's target pages against those probes and diagnoses
   the failures into critical facts;
4. regenerates only the units that produce the affected pages, through the
   two-phase generation flow with a narrowed extraction set — the pins ride
   that call alone, so transcripts and cache hits of units outside the
   target scope stay intact;
5. merges the candidate pages into the baseline atomically per page
   (matched by node id or concept key; the replaced page keeps its id,
   hierarchy fields and inbound edges);
6. gates the candidate on the same fixed, cached probe set: accepted only on
   strict improvement; a regression or a tie discards it and stops; the
   decision model adjudicates the marginal band when one is configured.

The probe/evaluate/diagnose steps are the shared refinement probe service's
own - the ``probe`` / ``wicer-eval`` cache layers and the single batching
definitions live in :mod:`kompend.compilation.refinement_probe`; this module
supplies the target scope, the narrowing, the merge and the gate.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from kompend.agents.decision import decide_refinement_gate
from kompend.compilation.concept_keys import normalize_concept_key
from kompend.compilation.flows.generation import gen_cache_deps
from kompend.compilation.refinement_probe import EvalOutcome, RefinementProbeLoop, WicerEvalStatus
from kompend.compilation.two_phase import ExtractionSet, TwoPhaseCompiler
from kompend.core.models import (
    ChunkTree,
    CompiledWiki,
    MetadataField,
    ResolvedChunk,
    TocEntry,
    WikiNode,
    extract_citations,
)
from kompend.core.models.metadata import meta_str
from kompend.core.pipeline.config import PipelineConfig
from kompend.core.utils.exceptions import LLMOutputError
from kompend.llm.context_window import ContextWindow
from kompend.llm.decision import DecisionState
from kompend.logging import get_logger
from kompend.types import MetadataValue

#: A judge score at or below this is a catastrophic failure — the answer is
#: wrong or a critical fact is missing entirely (1 of the 1-5 ladder).
_CATASTROPHIC_SCORE: Final[int] = 1

#: Float tolerance for mean-score / citation-coverage comparisons: the metrics
#: are averages of small integer sets, and an exact comparison would call a
#: floating-point representation difference a regression.
_METRICS_EPS: Final[float] = 1e-9

logger = get_logger(__name__)


@dataclass(frozen=True)
class RefinementTargets:
    """The selected refinement targets: pages, concepts and/or sources.

    Every selector is a display name: a page by its node id or title, a
    concept by its name (matched through the normalized concept key), a
    source by its stem. The targets union — a page matched by any selector
    is in scope, and its concept key joins the regeneration set.
    """

    pages: tuple[str, ...] = ()
    concepts: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (self.pages or self.concepts or self.sources)


@dataclass(frozen=True)
class RefinementMetrics:
    """One wiki's gate metrics over the fixed probe set.

    ``probes`` counts the probes a judge call actually judged — an
    unevaluated probe is absent here and counted on the iteration, never
    read as a failure. ``citation_coverage`` is the fraction of the scoped
    pages carrying at least one ``[source:range]`` citation, ``None`` when
    the scope holds no page.
    """

    probes: int
    probes_passed: int
    catastrophic: int
    mean_score: float
    citation_coverage: float | None

    def as_dict(self) -> dict[str, MetadataValue]:
        return {
            "probes": self.probes,
            "probes_passed": self.probes_passed,
            "catastrophic": self.catastrophic,
            "mean_score": round(self.mean_score, 3),
            "citation_coverage": None if self.citation_coverage is None else round(self.citation_coverage, 3),
        }

    def render(self) -> str:
        """One compact line for the decision-model adjudication payload."""
        coverage = "n/a" if self.citation_coverage is None else f"{self.citation_coverage:.2f}"
        return (
            f"probes judged: {self.probes}, passed: {self.probes_passed}, "
            f"catastrophic (score <= {_CATASTROPHIC_SCORE}): {self.catastrophic}, "
            f"mean score: {self.mean_score:.2f}/5, citation coverage: {coverage}"
        )


@dataclass(frozen=True)
class RefinementIteration:
    """One probe-evaluate-diagnose-regenerate-gate round of one refine run."""

    iteration: int
    probes: int
    baseline: RefinementMetrics
    candidate: RefinementMetrics | None
    accepted: bool
    reason: str
    adjudication: str
    unevaluated: int = 0


@dataclass(frozen=True)
class RefinementReport:
    """What one :meth:`TargetedRefiner.refine` run decided.

    ``accepted`` is true only when at least one candidate passed the gate
    and became the new baseline; the returned wiki then carries the
    refinement metadata, and an unchanged run still records the verdict.
    """

    accepted: bool
    stop_reason: str
    iterations: tuple[RefinementIteration, ...] = ()
    scope_pages: int = 0
    scope_concepts: int = 0
    pinned_facts: int = 0


@dataclass(frozen=True)
class GateDecision:
    """The improvement gate's verdict on one candidate.

    ``reason`` names the rule that spoke: ``strict-improvement`` (no metric
    regressed, at least one improved), ``regression`` (the primary metric —
    probes passed — dropped, or a secondary safety metric regressed with no
    gain), ``no-improvement`` (all metrics equal — the candidate is
    discarded), or one of the ``adjudicated-*`` reasons when the decision
    model spoke on the mixed band.
    """

    accepted: bool
    reason: str
    adjudication: DecisionState = DecisionState.NOT_CONFIGURED


@dataclass(frozen=True)
class _TargetScope:
    """The resolved refinement scope over a baseline wiki and the corpus.

    ``pages`` are the baseline pages the selectors matched; ``page_ids``
    stays the membership answer across replacements (a replaced page keeps
    its id). ``concept_keys`` is the regeneration set: the normalized keys
    of the targeted concepts plus every matched page's title key.
    ``source_stems`` drives node-by-source scoping; ``probe_chunks`` is the
    source material the probes are generated from.
    """

    pages: tuple[WikiNode, ...]
    page_ids: frozenset[str]
    concept_keys: frozenset[str]
    source_stems: frozenset[str]
    probe_chunks: tuple[ResolvedChunk, ...]

    def nodes_in(self, wiki: CompiledWiki) -> list[WikiNode]:
        """The wiki's pages that fall in the target scope.

        Membership is concept-key or source based, never position based: a
        regenerated page keeps its concept key (or its id), so the gate
        evaluates the same slice of the wiki before and after the merge.
        """
        out: list[WikiNode] = []
        for node in wiki.nodes:
            if node.id in self.page_ids:
                out.append(node)
                continue
            key = normalize_concept_key(node.title)
            if key and key in self.concept_keys:
                out.append(node)
                continue
            if self.source_stems:
                stem = _node_source_stem(node)
                if stem and _stem_of(stem) in self.source_stems:
                    out.append(node)
        return out


class TargetedRefiner:
    """Refine selected wiki targets behind an improvement gate.

    Parameters
    ----------
    config:
        Pipeline configuration. The refinement reads ``budget.refine_max_iterations``
        (default 1) and ``budget.refine_max_seconds`` (default 1800, ``0``
        unbounded) and the ``decision`` section for the marginal-band
        adjudication.
    compiler:
        The two-phase compiler whose generation flow regenerates the
        affected units. Its extraction cache serves the narrowed set; its
        generation transcripts persist under the refinement's own
        conversation (the pinned facts are part of the unit scope, so a new
        pin set re-runs the affected units and nothing else).
    """

    def __init__(
        self,
        config: PipelineConfig,
        *,
        compiler: TwoPhaseCompiler,
        context_window: ContextWindow | None = None,
    ) -> None:
        self._config = config
        self._compiler = compiler
        if context_window is None:
            # Reuse the compiler's effective window: a provider clamp during
            # the run must not leave probe batches sized against a window the
            # provider has already rejected.
            context_window = getattr(getattr(compiler, "_window", None), "current", None)
        # The shared probe service owns the probe/evaluate/diagnose steps: one
        # definition of the batching, the cache layers ("probe",
        # "wicer-eval") and the judge calls. The refinement compiler is its
        # base, so the loop's cache is the run's CacheStore - the fixed probe
        # set is paid for once and the gate reuses it. Its compile() is never
        # invoked: refinement loads the baseline instead of blind-compiling.
        self._loop = RefinementProbeLoop(config=config, base_compiler=compiler, context_window=context_window)
        self._max_iterations = max(1, config.budget.refine_max_iterations)
        self._max_seconds = config.budget.refine_max_seconds

    def refine(
        self,
        wiki: CompiledWiki,
        chunks: list[ResolvedChunk],
        *,
        trees: list[ChunkTree] | None = None,
        targets: RefinementTargets,
    ) -> tuple[CompiledWiki, RefinementReport]:
        """Refine *wiki* on *targets*; returns the refined wiki and the report.

        The returned wiki is the baseline unchanged when no candidate passed
        the gate; its metadata carries the verdict either way. A quota
        refusal (``ModelQuotaExceededError``) propagates — the model is dead
        for the run, not per-target — while a generation failure keeps the
        baseline and stops with ``generation-failed``.
        """
        start = time.monotonic()
        if targets.is_empty:
            return wiki, RefinementReport(accepted=False, stop_reason="no-targets")
        if not wiki.nodes:
            logger.warning("refine: the baseline wiki holds no pages — nothing to refine")
            return wiki, RefinementReport(accepted=False, stop_reason="no-targets")

        # Extraction replays from its content-addressed cache on a warm vault
        # (no LLM calls); the narrowing then keeps only the scoped concepts.
        extractions = self._compiler.extract(chunks, trees=trees)
        scope = _resolve_scope(wiki, extractions, chunks, targets)
        if not scope.pages and not scope.concept_keys:
            logger.warning("refine: no page or concept matched the targets — the baseline is unchanged")
            return wiki, RefinementReport(accepted=False, stop_reason="no-targets")

        narrowed = _narrow_extractions(extractions, scope)
        if not narrowed.concept_pages() and not narrowed.entity_pages():
            logger.warning(
                "refine: %d scoped concept key(s) matched no extraction concept — the baseline is unchanged",
                len(scope.concept_keys),
            )
            return wiki, RefinementReport(accepted=False, stop_reason="no-targets")

        logger.info(
            "refine: scope — %d page(s), %d concept key(s), %d source(s), %d probe chunk(s), %d narrowed extraction(s)",
            len(scope.pages),
            len(scope.concept_keys),
            len(scope.source_stems),
            len(scope.probe_chunks),
            len(narrowed.extractions),
        )

        current, iterations, cumulative_facts, stop_reason, accepted_final = self._run_iterations(
            scope=scope,
            narrowed=narrowed,
            chunks=chunks,
            trees=trees,
            wiki=wiki,
            start=start,
        )

        report = RefinementReport(
            accepted=accepted_final,
            stop_reason=stop_reason,
            iterations=tuple(iterations),
            scope_pages=len(scope.pages),
            scope_concepts=len(scope.concept_keys),
            pinned_facts=len(cumulative_facts),
        )
        _record_metadata(current, targets, scope, report, time.monotonic() - start)
        logger.info(
            "refine: done — %s, %d iteration(s), %.1fs",
            "accepted" if accepted_final else "baseline kept",
            len(iterations),
            time.monotonic() - start,
        )
        return current, report

    def _run_iterations(
        self,
        *,
        scope: _TargetScope,
        narrowed: ExtractionSet,
        chunks: list[ResolvedChunk],
        trees: list[ChunkTree] | None,
        wiki: CompiledWiki,
        start: float,
    ) -> tuple[CompiledWiki, list[RefinementIteration], list[str], str, bool]:
        """The probe-evaluate-diagnose-regenerate-gate loop.

        Returns ``(current wiki, iterations, cumulative facts, stop reason,
        accepted)``. The loop stops on convergence, an unavailable
        evaluation, no new facts, a spent budget, a generation failure, or a
        discarded candidate; an accepted candidate seeds the next round.
        """
        current = wiki
        iterations: list[RefinementIteration] = []
        cumulative_facts: list[str] = []
        stop_reason = "iteration-cap"
        accepted_final = False

        for attempt in range(1, self._max_iterations + 1):
            if self._max_seconds > 0 and (time.monotonic() - start) > self._max_seconds:
                logger.warning("refine: refinement budget spent after %d iteration(s) — stopping", attempt - 1)
                stop_reason = "budget"
                break

            label = f"{attempt}/{self._max_iterations}" if self._max_iterations > 1 else str(attempt)
            scope_nodes = scope.nodes_in(current)
            baseline_wiki_view = _scoped_wiki(current, scope_nodes)

            calls_before = self._loop.usage_tracker.call_count
            probes = self._loop._generate_probes(current, list(scope.probe_chunks))
            probe_calls = self._loop.usage_tracker.call_count - calls_before
            if not probes:
                logger.info("refine: iter %s — no probes generated, stopping", label)
                stop_reason = "no-probes"
                break

            baseline_outcome = self._loop._evaluate(baseline_wiki_view, probes)
            if baseline_outcome.status is WicerEvalStatus.UNAVAILABLE:
                logger.warning("refine: iter %s — evaluation unavailable, stopping with no diagnose and no regeneration", label)
                stop_reason = "evaluation-unavailable"
                break
            baseline_metrics = self._metrics(baseline_outcome, scope_nodes)
            failures = [r for r in baseline_outcome.results if not r.get("correct", False)]
            if not failures:
                logger.info(
                    "refine: iter %s — %d probe(s) all passed on the baseline, converged",
                    label,
                    baseline_metrics.probes,
                )
                stop_reason = "converged"
                break

            facts = self._loop._diagnose(failures)
            facts = [f.strip() for f in facts if f and f.strip()]
            new_facts = [f for f in dict.fromkeys(facts) if f not in cumulative_facts]
            if not new_facts:
                logger.info("refine: iter %s — diagnosis produced no new facts, stopping", label)
                stop_reason = "no-facts"
                break
            cumulative_facts = list(dict.fromkeys(cumulative_facts + new_facts))

            try:
                candidate_wiki = self._regenerate(narrowed, chunks, trees=trees, facts=cumulative_facts)
            except LLMOutputError as exc:
                logger.warning(
                    "refine: iter %s — regeneration failed, keeping the baseline (transcripts persisted; re-run to retry): %s",
                    label,
                    exc,
                )
                stop_reason = "generation-failed"
                break

            candidate_merged = _merge_candidate(current, candidate_wiki, self._compiler)
            candidate_nodes = scope.nodes_in(candidate_merged)
            candidate_outcome = self._loop._evaluate(_scoped_wiki(candidate_merged, candidate_nodes), probes)
            if candidate_outcome.status is WicerEvalStatus.UNAVAILABLE:
                logger.warning(
                    "refine: iter %s — candidate evaluation unavailable, discarding the candidate and keeping the baseline",
                    label,
                )
                iterations.append(
                    RefinementIteration(
                        iteration=attempt,
                        probes=len(probes),
                        baseline=baseline_metrics,
                        candidate=None,
                        accepted=False,
                        reason="evaluation-unavailable",
                        adjudication=DecisionState.NOT_CONFIGURED.value,
                        unevaluated=candidate_outcome.unevaluated,
                    )
                )
                stop_reason = "evaluation-unavailable"
                break
            candidate_metrics = self._metrics(candidate_outcome, candidate_nodes)

            gate = self._gate(
                baseline_metrics,
                candidate_metrics,
                context=f"iteration {label}, {len(scope.pages)} scoped page(s), {len(new_facts)} new pinned fact(s)",
            )
            iterations.append(
                RefinementIteration(
                    iteration=attempt,
                    probes=len(probes),
                    baseline=baseline_metrics,
                    candidate=candidate_metrics,
                    accepted=gate.accepted,
                    reason=gate.reason,
                    adjudication=gate.adjudication.value,
                    unevaluated=candidate_outcome.unevaluated,
                )
            )
            logger.info(
                "refine: iter %s — probes=%d, baseline(passed=%d, catastrophic=%d, mean=%.2f), "
                "candidate(passed=%d, catastrophic=%d, mean=%.2f), gate=%s (%s), calls=%d",
                label,
                len(probes),
                baseline_metrics.probes_passed,
                baseline_metrics.catastrophic,
                baseline_metrics.mean_score,
                candidate_metrics.probes_passed,
                candidate_metrics.catastrophic,
                candidate_metrics.mean_score,
                "accepted" if gate.accepted else "discarded",
                gate.reason,
                probe_calls,
            )

            if gate.accepted:
                current = candidate_merged
                accepted_final = True
                if attempt == self._max_iterations:
                    stop_reason = "iteration-cap"
            else:
                stop_reason = "discarded"
                break

        return current, iterations, cumulative_facts, stop_reason, accepted_final

    # ------------------------------------------------------------------
    # Steps
    # ------------------------------------------------------------------

    def _regenerate(self, narrowed: ExtractionSet, chunks: list[ResolvedChunk], *, trees: list[ChunkTree] | None, facts: list[str]) -> CompiledWiki:
        """Regenerate only the narrowed (affected) units with the scoped pins.

        The generation deps are set on the compiler so the transcripts persist
        under this refinement's own conversation: the pinned facts are part
        of the unit scope, so the conversation keys the pin set the affected
        units actually ran with. Units outside the narrowing are not in this
        call at all — their baseline pages and transcripts stay untouched.
        """
        self._compiler._active_gen_deps = gen_cache_deps(self._compiler, narrowed, pinned_facts=facts)
        return self._compiler.generate(narrowed, chunks, trees=trees, pinned_facts=facts)

    def _gate(self, baseline: RefinementMetrics, candidate: RefinementMetrics, *, context: str) -> GateDecision:
        """Accept the candidate only on strict improvement; adjudicate the mixed band.

        The primary metric is probes passed: a drop is a regression, always
        rejected. With the primary held, strict improvement (no metric down,
        at least one up) accepts; a regression on a safety metric (more
        catastrophic answers, lower mean score, worse citation coverage)
        rejects; everything else — mixed signals — goes to the decision model
        when one is configured, and fails closed (baseline kept) when it is
        not or does not answer.
        """
        primary_up = candidate.probes_passed > baseline.probes_passed
        primary_down = candidate.probes_passed < baseline.probes_passed
        coverage_pair = candidate.citation_coverage is not None and baseline.citation_coverage is not None
        secondary_up = (
            candidate.catastrophic < baseline.catastrophic
            or candidate.mean_score > baseline.mean_score + _METRICS_EPS
            or (
                coverage_pair
                and candidate.citation_coverage is not None
                and baseline.citation_coverage is not None
                and candidate.citation_coverage > baseline.citation_coverage + _METRICS_EPS
            )
        )
        secondary_down = (
            candidate.catastrophic > baseline.catastrophic
            or candidate.mean_score < baseline.mean_score - _METRICS_EPS
            or (
                coverage_pair
                and candidate.citation_coverage is not None
                and baseline.citation_coverage is not None
                and candidate.citation_coverage < baseline.citation_coverage - _METRICS_EPS
            )
        )

        if primary_down or (secondary_down and not (primary_up or secondary_up)):
            return GateDecision(accepted=False, reason="regression")
        if primary_up or secondary_up:
            if not secondary_down:
                return GateDecision(accepted=True, reason="strict-improvement")
            outcome = decide_refinement_gate(
                self._config.decision,
                baseline_metrics=baseline.render(),
                candidate_metrics=candidate.render(),
                context=context,
            )
            if outcome.state is DecisionState.ANSWERED and outcome.accept:
                return GateDecision(accepted=True, reason="adjudicated-accept", adjudication=outcome.state)
            if outcome.state is DecisionState.ANSWERED:
                return GateDecision(accepted=False, reason="adjudicated-reject", adjudication=outcome.state)
            return GateDecision(accepted=False, reason="adjudication-unavailable", adjudication=outcome.state)
        return GateDecision(accepted=False, reason="no-improvement")

    @staticmethod
    def _metrics(outcome: EvalOutcome, scope_nodes: list[WikiNode]) -> RefinementMetrics:
        """Gate metrics from one evaluation outcome over the scoped pages."""
        results = outcome.results
        passed = sum(1 for r in results if r.get("correct", False))
        scores = [int(r.get("score", 3)) for r in results]
        catastrophic = sum(1 for s in scores if s <= _CATASTROPHIC_SCORE)
        mean_score = sum(scores) / len(scores) if scores else 0.0
        cited = sum(1 for node in scope_nodes if node.content and extract_citations(node.content))
        coverage = (cited / len(scope_nodes)) if scope_nodes else None
        return RefinementMetrics(
            probes=len(results),
            probes_passed=passed,
            catastrophic=catastrophic,
            mean_score=mean_score,
            citation_coverage=coverage,
        )


def _resolve_scope(
    wiki: CompiledWiki,
    extractions: ExtractionSet,
    chunks: list[ResolvedChunk],
    targets: RefinementTargets,
) -> _TargetScope:
    """Match the selectors against the baseline wiki, extractions and corpus.

    Page selectors match a node id or title; concept selectors match a node
    title through the normalized concept key (the same normalization the
    generation merge uses); source selectors match a node's provenance
    source. Every matched page contributes its title key to the regeneration
    set, so the narrowed generation covers exactly the pages in scope.
    """
    page_names = {p.casefold() for p in targets.pages if p.strip()}
    concept_keys = {key for key in (normalize_concept_key(c) for c in targets.concepts) if key}
    source_stems = {stem for stem in (_stem_of(s) for s in targets.sources) if stem}

    pages: list[WikiNode] = []
    page_ids: set[str] = set()
    for node in wiki.nodes:
        matched = node.id.casefold() in page_names or node.title.casefold() in page_names
        key = normalize_concept_key(node.title)
        if key and key in concept_keys:
            matched = True
        stem = _node_source_stem(node)
        if stem and _stem_of(stem) in source_stems:
            matched = True
        if not matched:
            continue
        pages.append(node)
        page_ids.add(node.id)
        if key:
            concept_keys.add(key)

    probe_stems = set(source_stems)
    for node in pages:
        stem = _node_source_stem(node)
        if stem:
            probe_stems.add(_stem_of(stem))
    probe_chunks = tuple(rc for rc in chunks if rc.chunk.source_file and _stem_of(str(rc.chunk.source_file)) in probe_stems)
    return _TargetScope(
        pages=tuple(pages),
        page_ids=frozenset(page_ids),
        concept_keys=frozenset(concept_keys),
        source_stems=frozenset(source_stems),
        probe_chunks=probe_chunks,
    )


def _stem_of(path_or_stem: str) -> str:
    """The case-folded stem a source target is compared against."""
    return Path(path_or_stem).stem.casefold()


def _node_source_stem(node: WikiNode) -> str:
    """The source a page was generated from, as a vault-relative path."""
    return meta_str(node.metadata.get(MetadataField.SOURCE_FILE))


def _narrow_extractions(extractions: ExtractionSet, scope: _TargetScope) -> ExtractionSet:
    """The extraction set restricted to the scoped concepts and entities.

    Generation is concept-driven, so a narrowed set produces exactly the
    affected units: every concept outside ``scope.concept_keys`` — and every
    unit that works on it — is absent from this call, its page stays the
    baseline's, and its transcript is never touched.
    """
    narrowed = ExtractionSet()
    for ext in extractions.extractions:
        concepts = [c for c in ext.concepts if normalize_concept_key(c.name) in scope.concept_keys]
        entities = [e for e in ext.entities if normalize_concept_key(e.name) in scope.concept_keys]
        if concepts or entities:
            narrowed.add(dataclasses.replace(ext, concepts=concepts, entities=entities))
    return narrowed


def _scoped_wiki(wiki: CompiledWiki, nodes: list[WikiNode]) -> CompiledWiki:
    """A wiki view holding only the scoped pages — the evaluation segmenter reads nodes."""
    return CompiledWiki(nodes=nodes, edges=wiki.edges, toc=wiki.toc)


def _merge_candidate(baseline: CompiledWiki, candidate: CompiledWiki, compiler: TwoPhaseCompiler) -> CompiledWiki:
    """Merge regenerated pages into the baseline, page by page.

    A candidate page replaces the baseline page with the same node id or the
    same concept key; the replacement keeps the baseline page's id, hierarchy
    fields and inbound edges, so the wiki graph stays intact and the writer
    overwrites the same file. Unmatched candidate pages append. Baseline
    edges survive; a candidate edge is added only when both endpoints exist
    in the merged graph (a replaced page's new edges would dangle on ids the
    merge dropped).
    """
    candidate_nodes = compiler.merge_by_concept_key(list(candidate.nodes))
    merged = list(baseline.nodes)
    position_by_id = {node.id: index for index, node in enumerate(merged)}
    position_by_key: dict[str, int] = {}
    for index, node in enumerate(merged):
        key = normalize_concept_key(node.title)
        if key and key not in position_by_key:
            position_by_key[key] = index

    replaced_ids: set[str] = set()
    added: list[WikiNode] = []
    for node in candidate_nodes:
        position = position_by_id.get(node.id)
        if position is None:
            key = normalize_concept_key(node.title)
            if key:
                position = position_by_key.get(key)
        if position is not None:
            old = merged[position]
            merged[position] = dataclasses.replace(
                node,
                id=old.id,
                parent_id=old.parent_id,
                children_ids=list(old.children_ids),
                depth=old.depth,
                heading_chain=old.heading_chain,
            )
            replaced_ids.add(old.id)
        else:
            merged.append(node)
            position_by_id[node.id] = len(merged) - 1
            added.append(node)

    title_by_id = {node.id: node.title for node in merged}
    toc: list[TocEntry] = [TocEntry(title=title_by_id.get(entry["id"], entry["title"]), id=entry["id"], level=entry["level"]) for entry in baseline.toc]
    toc.extend(TocEntry(title=node.title, id=node.id, level=1) for node in added)

    final_ids = {node.id for node in merged}
    seen_edges = {(edge["source"], edge["target"], edge["type"]) for edge in baseline.edges}
    edges = list(baseline.edges)
    for edge in candidate.edges:
        fingerprint = (edge["source"], edge["target"], edge["type"])
        if fingerprint in seen_edges:
            continue
        if edge["source"] in final_ids and edge["target"] in final_ids:
            edges.append(edge)
            seen_edges.add(fingerprint)

    logger.info(
        "refine: merged %d candidate page(s) — %d replaced, %d added",
        len(candidate_nodes),
        len(replaced_ids),
        len(added),
    )
    return CompiledWiki(nodes=merged, edges=edges, toc=toc, quality_score=baseline.quality_score, metadata=dict(baseline.metadata))


def _record_metadata(
    wiki: CompiledWiki,
    targets: RefinementTargets,
    scope: _TargetScope,
    report: RefinementReport,
    elapsed_s: float,
) -> None:
    """Record the verdict and the metrics in the wiki metadata."""
    wiki.metadata["refine_iterations"] = len(report.iterations)
    wiki.metadata["refine_accepted"] = report.accepted
    wiki.metadata["refine_stop_reason"] = report.stop_reason
    wiki.metadata["refine_verdict"] = "accepted" if report.accepted else "unchanged"
    wiki.metadata["refine_targets"] = {
        "pages": list(targets.pages),
        "concepts": list(targets.concepts),
        "sources": list(targets.sources),
    }
    wiki.metadata["refine_scope_pages"] = report.scope_pages
    wiki.metadata["refine_scope_concepts"] = report.scope_concepts
    wiki.metadata["refine_pinned_facts"] = report.pinned_facts
    wiki.metadata["refine_duration_s"] = round(elapsed_s, 1)
    if report.iterations:
        last = report.iterations[-1]
        wiki.metadata["refine_baseline_metrics"] = last.baseline.as_dict()
        if last.candidate is not None:
            wiki.metadata["refine_candidate_metrics"] = last.candidate.as_dict()
        wiki.metadata["refine_gate_reason"] = last.reason
        wiki.metadata["refine_adjudication"] = last.adjudication


__all__ = [
    "GateDecision",
    "RefinementIteration",
    "RefinementMetrics",
    "RefinementReport",
    "RefinementTargets",
    "TargetedRefiner",
]

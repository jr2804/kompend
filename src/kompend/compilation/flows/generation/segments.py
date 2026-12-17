"""Segment planning and adaptation for the generation pass.

The plan phase sizes sources against the context window and decides how a
failed unit shrinks; the pass loop in :mod:`.flow` consumes these units.
"""

from __future__ import annotations

import dataclasses
from collections import defaultdict, deque
from typing import Final, NamedTuple

from kompend.agents.context import ContextAction, ContextCause, ContextSizes, ContextStalled
from kompend.agents.decision import decide_error_action, decide_unit_adaptation
from kompend.agents.failure import AgentFailureKind, classify_agent_failure
from kompend.compilation.adaptation import AdaptationSignal, ShrinkOutcome, plan_adaptation, split_concepts, split_unit
from kompend.compilation.concept_broker import ConceptBroker
from kompend.compilation.flows.generation.context import adapt_generation_context
from kompend.compilation.two_phase import TwoPhaseRuntime, segment_sources, tokens_to_chars
from kompend.core.models import ResolvedChunk
from kompend.core.models.enums import ExtractionField
from kompend.core.paths import safe_stem
from kompend.core.text.matching import best_match, cosine
from kompend.core.utils.exceptions import LLMOutputError
from kompend.llm.decision import DecisionState, ErrorAction, ErrorDecision
from kompend.llm.request_budget import DEFAULT_CHARS_PER_TOKEN, RequestBudget, calibrated_density_for
from kompend.logging import get_logger
from kompend.rag.embedding_pydantic import make_provider

#: rapidfuzz-scale (0–100) threshold for "does a produced page title cover
#: this concept" (T2 string tier).
_COVER_SIMILARITY_THRESHOLD = 85.0

#: Fewest concepts a unit keeps after a batch split. A batch already this
#: small cannot be halved into two units that both hold work, so it is the
#: floor at which a spent budget becomes a recorded hole.
_MIN_CONCEPT_BATCH: Final[int] = 2


#: Failure kinds that end one pass but not the segment. An empty answer, a
#: request the provider refused for size, or a session that spent its own
#: request budget says nothing about the next pass: that pass carries
#: different material — the broker's remaining concepts and a fresh prompt —
#: so the segment keeps asking instead of reporting one spent pass as a
#: failed segment.
_PASS_CONTINUATION_KINDS: Final[frozenset[AgentFailureKind]] = frozenset(
    {AgentFailureKind.EMPTY_ANSWER, AgentFailureKind.CONTEXT_OVERFLOW, AgentFailureKind.REQUEST_BUDGET}
)


#: Cosine threshold for the T3 semantic tier — catches paraphrases and
#: punctuation variants the string tier misses (e.g. "ITU-T P.10/G.100" vs
#: "P.10 G.100 Recommendation"). Conservative: a false *credit* silently
#: drops a concept's page, so the bar sits above lint's topic-vs-chunk 0.55.
_COVER_SEMANTIC_THRESHOLD = 0.65


#: Failure kinds where the request itself died — transport, or a provider that
#: refused the size. A decision-model skip cannot turn those into a hole: the
#: run would otherwise report a segment the provider never answered as a
#: deliberate stop. Every other kind answers, so a model skip there is a
#: judgment and the segment becomes a recorded hole.
_DEAD_REQUEST_KINDS: Final[frozenset[AgentFailureKind]] = frozenset({AgentFailureKind.TRANSIENT, AgentFailureKind.CONTEXT_OVERFLOW})


#: Failure kinds whose remedy is a judgment call: Loop 2 may be consulted
#: when the deterministic policy declines them. Transport failures and
#: provider overflows are arithmetic — the model is never asked about those.
_AMBIGUOUS_KINDS: Final[frozenset[AgentFailureKind]] = frozenset({AgentFailureKind.SCHEMA_MISMATCH, AgentFailureKind.OTHER, AgentFailureKind.EMPTY_ANSWER})

logger = get_logger(__name__)


@dataclasses.dataclass(frozen=True)
class DecisionReport:
    """What the decision tier did across one generation run.

    ``engaged`` is True when any failed pass consulted the tier (or found
    it off); ``unjudged`` names the segment labels that spent their pass
    budget without ever receiving a judgment; ``budget_spent`` names the
    units whose batch could not be halved further and still spent the
    session's request budget without a page. The compiler turns these into
    the ``decision_model_state`` / ``budget_exhausted_segments`` wiki
    metadata; the tuple return keeps the wiki assembly untouched.
    """

    engaged: bool
    unjudged: tuple[str, ...]
    budget_spent: tuple[str, ...] = ()


class _CoverageCredit:
    """Decides whether produced page titles cover fetched concepts.

    T2: rapidfuzz similarity (:func:`kompend.core.text.matching.best_match`).
    T3: embedding cosine via the configured embedding model, embedded
    incrementally and cached per string so repeated passes stay cheap.
    When no embedding provider is available, T2 alone bounds the work —
    callers degrade gracefully.
    """

    def __init__(self, embedding_model: str) -> None:
        self._provider = None
        if embedding_model and embedding_model != "hash":
            try:
                self._provider = make_provider(embedding_model)
            except Exception as exc:
                logger.debug("Coverage semantic tier disabled (no provider): %s", exc)
        self._vectors: dict[str, list[float]] = {}

    def covered(self, concept_name: str, titles: set[str]) -> bool:
        """True when some title in *titles* covers *concept_name*."""
        if not titles:
            return False
        if best_match(concept_name, titles, threshold=_COVER_SIMILARITY_THRESHOLD) is not None:
            return True
        if self._provider is None:
            return False
        cvec = self._vec(concept_name)
        if cvec is None:
            return False
        for title in titles:
            tvec = self._vec(title)
            if tvec is not None and cosine(cvec, tvec) >= _COVER_SEMANTIC_THRESHOLD:
                return True
        return False

    def _vec(self, text: str) -> list[float] | None:
        if self._provider is None:
            return None
        cached = self._vectors.get(text)
        if cached is not None:
            return cached
        try:
            vec = self._provider.embed(text)
        except Exception as exc:
            logger.debug("Coverage embed failed for %r: %s", text, exc)
            self._provider = None  # one failure disables the tier
            return None
        self._vectors[text] = vec
        return vec


class FailureVerdict(NamedTuple):
    """What to do with a failed pass, and who decided it.

    ``from_model`` separates a deliberate decision from the deterministic
    fallback. The two skips mean different things: the decision model's skip
    is "do not spend more passes here", while the fallback's only says
    "repeating this identical request cannot help". Only the first one lets
    the segment end without failing the run.
    """

    action: ErrorAction
    from_model: bool
    decision_state: DecisionState = DecisionState.NOT_CONFIGURED  #: default: flow-internal fallback constructions ask no model.


class _SegmentUnit(NamedTuple):
    """One generation work unit: Loop 1 splits a segment into smaller ones."""

    label: str
    seg_id: str
    segment: list[tuple[str, str]]
    run_prefix: str | None
    seg_idx: int
    depth: int


def prepare_source_segments(
    compiler: TwoPhaseRuntime,
    chunks: list[ResolvedChunk],
    *,
    budget: RequestBudget,
) -> list[list[tuple[str, str]]]:
    """Build source segments sized to the context window.

    *budget* is the fixed per-request conversation cost that is NOT the
    segment content: system prompt + rendered user prompt (template + the
    known_titles head + pinned_facts) + tool-call framing + the
    fetch_concepts result + the safety margin. The caller must pass the
    measured budget, so the segment budget = window - reserved - answer
    reserve, guaranteeing the full request (segment + output) fits.
    Content is preserved: oversized sources are split across more
    segments by :func:`segment_sources` — nothing is cropped.
    """
    by_source: dict[str, str] = defaultdict(str)
    for rc in chunks:
        label = safe_stem(rc.chunk.source_file or "unknown")
        if rc.chunk.text:
            by_source[label] += rc.chunk.text + "\n\n"
    sources: list[tuple[str, str]] = list(by_source.items())

    cw = compiler._context_window
    # The rendered content block is ``"\n\n".join(f"### {label}\n{content}")``
    # — each source adds ``### {label}\n`` plus the ``\n\n`` separator. The
    # request-fit guard measures the *rendered* block, so the sizing must
    # reserve this label/separator overhead or the guard fires on segments
    # that are exactly at the raw-content budget (observed: 27-token
    # overshoot on a 39K-token segment). Conservative: reserve the total
    # across all sources (segments share it, so this over-reserves slightly).
    cpt = calibrated_density_for(compiler._config.llm, compiler._usage_tracker, compiler._model or "")
    label_overhead_tokens = int(sum(len(label) + 7 for label, _ in sources) / cpt)
    # Sizing-feasibility invariant, checked at planning time (before any
    # LLM call): the smallest segment the sizer can emit is
    # min_segment_tokens (the floor in tokens_to_chars below), and its
    # rendered block adds label_overhead on top. If even that cannot fit
    # beside the reservation + answer reserve, every segment would trip
    # the per-segment request-fit guard and the run would abort after all
    # upstream work — fail here instead, naming the components.
    min_floor_tokens = compiler._config.llm.min_segment_tokens
    if budget.available_tokens - label_overhead_tokens < min_floor_tokens:
        raise LLMOutputError(
            f"Segment sizing impossible: {budget.report()} + source labels ({label_overhead_tokens})"
            + f" leaves {budget.available_tokens - label_overhead_tokens} tokens, below the minimum segment "
            + f"({min_floor_tokens}). Reduce the reserved payloads (known_titles is served in windows; check "
            + "pinned_facts/categories) or raise compile.llm.context_window."
        )
    # The rendered block carries the label overhead on top of the segment
    # content, so it is reserved before the content budget is derived.
    content_budget = max(min_floor_tokens, budget.content_tokens - label_overhead_tokens)
    segment_char_size = tokens_to_chars(
        content_budget,
        chars_per_token=cpt,
    )
    logger.info(
        "TwoPhase: segment_char_size=%d chars (%s, labels=%d, answer_reserve=%d)",
        segment_char_size,
        budget.report(),
        label_overhead_tokens,
        cw.answer_reserve,
    )
    source_segments = segment_sources(sources, segment_char_size)
    logger.info(
        "TwoPhase: %d source(s) split into %d segment(s) (total content %d chars)",
        len(sources),
        len(source_segments),
        sum(len(c) for _, c in sources),
    )
    return source_segments


def _shrink_and_requeue(
    broker: ConceptBroker,
    coverage: _CoverageCredit,
    compiler: TwoPhaseRuntime,
    pending: deque[_SegmentUnit],
    unit: _SegmentUnit,
    *,
    start_remaining: int,
    seg_titles: set[str],
    max_splits: int,
    kind: AgentFailureKind,
    err: str,
    cause: ContextCause | None = None,
    sizes: ContextSizes | None = None,
    budget: RequestBudget | None = None,
    chars_per_token: float | None = None,
    prepass: bool = False,
) -> ShrinkOutcome:
    """Shrink a failed unit: Loop 1 decides, Loop 2 gets the ambiguous rest.

    SPLIT means the halves were enqueued — the caller leaves its pass
    loop. DECLINED keeps today's path. SKIP/ABORT carry the decision
    model's verdict for a failure the deterministic policy declined.
    The parent pool is drained on a split, so the tail sees no uncovered
    remainder; the halves carry their own broker pools and transcript
    prefixes.

    SKIP and ABORT are always a model's verdict: Loop 2 only reaches them
    after the decision model answered, and the deterministic path never
    produces them.
    """
    # Fetched-but-unpaged concepts are stranded in the parent pool once it
    # drains — they move to the halves with the unfetched remainder, or the
    # split silently drops work.
    unfinished = [c for c in broker.consumed(unit.seg_id) if not coverage.covered(str(c.get(ExtractionField.NAME, "")), seg_titles)]
    unfinished.extend(broker.remaining_concepts(unit.seg_id))
    tracker = compiler._usage_tracker
    signal = AdaptationSignal(
        seg_id=unit.seg_id,
        kind=kind,
        adaptations_used=unit.depth,
        concepts_assigned=start_remaining,
        concepts_remaining=broker.remaining(unit.seg_id),
        fetches=len(broker.consumed(unit.seg_id)),
        context_tokens=tracker.context_tokens or None,
        context_budget=tracker.context_budget or None,
        answer_tokens=tracker.average_completion_tokens(compiler._model) or None,
        answer_reserve=compiler._context_window.answer_reserve,
        last_error=err,
    )
    if kind is AgentFailureKind.REQUEST_BUDGET:
        return _shrink_concept_batch(
            compiler,
            broker,
            pending,
            unit,
            signal=signal,
            unfinished=unfinished,
            max_splits=max_splits,
            err=err,
        )

    if cause is not None:
        payload = "\n\n".join(f"### {label}\n{content}" for label, content in unit.segment)
        try:
            outcome = adapt_generation_context(
                unit_id=unit.seg_id,
                payload=payload,
                cause=cause,
                sizes=sizes,
                attempt=unit.depth,
                max_adaptations=max_splits,
                budget=budget,
                chars_per_token=chars_per_token or DEFAULT_CHARS_PER_TOKEN,
                prepass=prepass,
            )
        except ContextStalled:
            logger.warning(
                "TwoPhase: agentic %s cannot shrink (%s) — not splitting; the caller decides the failure.",
                unit.label,
                cause.value,
            )
            return ShrinkOutcome.DECLINED
        if outcome.action is ContextAction.RESET:
            return _reset_and_requeue(
                broker,
                coverage,
                pending,
                unit,
                seg_titles=seg_titles,
                err=err,
                start_remaining=start_remaining,
            )
        if outcome.action is ContextAction.SPLIT:
            return _enqueue_split(
                broker,
                pending,
                unit,
                unfinished=unfinished,
                err=err,
                reason=f"{unit.seg_id}: {cause.value} — halving",
            )
        logger.warning(
            "TwoPhase: agentic %s cannot shrink (%s) — not splitting; the caller decides the failure.",
            unit.label,
            cause.value,
        )
        return ShrinkOutcome.DECLINED

    return _split_by_adaptation(
        compiler,
        broker,
        pending,
        unit,
        signal=signal,
        unfinished=unfinished,
        max_splits=max_splits,
        err=err,
    )


def _reset_and_requeue(
    broker: ConceptBroker,
    coverage: _CoverageCredit,
    pending: deque[_SegmentUnit],
    unit: _SegmentUnit,
    *,
    seg_titles: set[str],
    err: str,
    start_remaining: int,
) -> ShrinkOutcome:
    """Re-queue the same unit under a fresh transcript prefix."""
    # A history overflow is not fixed by a smaller payload: the same
    # conversation would fill again. Concepts fetched in the aborted pass
    # are marked consumed; put them back so the fresh pass can page them.
    stranded = [c for c in broker.consumed(unit.seg_id) if not coverage.covered(str(c.get(ExtractionField.NAME, "")), seg_titles)]
    if stranded:
        broker.requeue(unit.seg_id, stranded)
    pending.appendleft(
        _SegmentUnit(
            label=f"{unit.label} (reset)",
            seg_id=unit.seg_id,
            segment=unit.segment,
            run_prefix=f"{unit.run_prefix}/rs{unit.depth + 1}" if unit.run_prefix else None,
            seg_idx=unit.seg_idx,
            depth=unit.depth + 1,
        )
    )
    logger.warning(
        "TwoPhase: agentic %s history overflow (%s) — conversation reset; re-queued (%d concepts).",
        unit.label,
        err,
        start_remaining,
    )
    return ShrinkOutcome.RESET


def _split_by_adaptation(
    compiler: TwoPhaseRuntime,
    broker: ConceptBroker,
    pending: deque[_SegmentUnit],
    unit: _SegmentUnit,
    *,
    signal: AdaptationSignal,
    unfinished: list[dict[str, object]],
    max_splits: int,
    err: str,
) -> ShrinkOutcome:
    """Halve the unit's text and concepts, or carry the verdict that stopped it.

    Loop 1 decides from the adaptation plan; Loop 2 may still earn a declined,
    ambiguous failure one halving (or stop the retries, or fail loudly).
    """
    plan = plan_adaptation(signal, max_adaptations=max_splits, pressure_ratio=compiler._config.llm.request_utilization)
    if plan.split:
        reason = plan.reason
    else:
        # Loop 2: the deterministic policy declined an ambiguous failure.
        # The decision model may still earn it one more halving — or stop
        # the retries, or fail loudly. Anything else keeps today's path.
        decision = _consult_loop2(compiler, unit, signal, max_splits)
        if decision is None:
            return ShrinkOutcome.DECLINED
        if decision.action is ErrorAction.ABORT:
            return ShrinkOutcome.ABORT
        if decision.action is ErrorAction.SKIP:
            return ShrinkOutcome.SKIP
        if not decision.shrink:
            return ShrinkOutcome.DECLINED
        reason = f"{unit.seg_id}: decision model overrode the decline — halving"
    return _enqueue_split(
        broker,
        pending,
        unit,
        unfinished=unfinished,
        err=err,
        reason=reason,
    )


def _enqueue_split(
    broker: ConceptBroker,
    pending: deque[_SegmentUnit],
    unit: _SegmentUnit,
    *,
    unfinished: list[dict[str, object]],
    err: str,
    reason: str,
) -> ShrinkOutcome:
    """Split the unit's text and concepts and queue the two halves."""
    halves = split_unit(unit.segment, unfinished)
    if halves is None:
        return ShrinkOutcome.DECLINED
    (sources_a, concepts_a), (sources_b, concepts_b) = halves
    broker.drain_caller(unit.seg_id)
    # The halves go to the FRONT of the queue, in order: a split exists because
    # this unit failed, so its smaller halves are the next thing worth running,
    # not work for after every untouched segment.
    for sub, sub_sources, sub_concepts in (("b", sources_b, concepts_b), ("a", sources_a, concepts_a)):
        sub_id = f"{unit.seg_id}/s{sub}"
        broker.adopt_caller(sub_id, sub_concepts)
        pending.appendleft(
            _SegmentUnit(
                label=f"{unit.label} (split {unit.depth + 1}{sub})",
                seg_id=sub_id,
                segment=sub_sources,
                run_prefix=f"{unit.run_prefix}/sh{unit.depth + 1}-{sub}" if unit.run_prefix else None,
                seg_idx=unit.seg_idx,
                depth=unit.depth + 1,
            )
        )
    logger.warning(
        "TwoPhase: agentic %s exceeds the window (%s) — %s; re-queued as 2 sub-units (%d/%d concepts).",
        unit.label,
        err,
        reason,
        len(concepts_a),
        len(concepts_b),
    )
    return ShrinkOutcome.SPLIT


def _shrink_concept_batch(
    compiler: TwoPhaseRuntime,
    broker: ConceptBroker,
    pending: deque[_SegmentUnit],
    unit: _SegmentUnit,
    *,
    signal: AdaptationSignal,
    unfinished: list[dict[str, object]],
    max_splits: int,
    err: str,
) -> ShrinkOutcome:
    """Halve a unit's remaining concepts after it spent its session budget.

    A spent session budget is arithmetic, not a judgment about the segment:
    the model never reached its pages, so the source is not what failed - the
    batch it had to compose in one answer is. A smaller batch is the remedy
    the failure names, so the unit hands half its concepts to a sibling that
    reads the same source; the two sub-units then page their concepts from
    material they still share with the parent. A batch already at
    :data:`_MIN_CONCEPT_BATCH`, or a unit at the split budget, is the honest
    "these concepts cannot be paged here" and the caller records the hole
    (run ddbe3efc: a 12-concept unit burned 63 requests on research and never
    returned a page).
    """
    concepts_a, concepts_b = split_concepts(unfinished)
    if not concepts_a or not concepts_b or len(unfinished) < _MIN_CONCEPT_BATCH or unit.depth >= max_splits:
        return _judge_budget_floor(compiler, unit, signal, max_splits=max_splits, err=err, held=len(unfinished))
    broker.drain_caller(unit.seg_id)
    # Front of the queue, in order: the halved batches are the next thing to
    # run, so the run learns whether a smaller batch answers before it spends
    # hours on the untouched segments (run bc53b419 queued 16 halves behind
    # 48 parents).
    for sub, sub_concepts in (("b", concepts_b), ("a", concepts_a)):
        sub_id = f"{unit.seg_id}/c{sub}"
        broker.adopt_caller(sub_id, sub_concepts)
        pending.appendleft(
            _SegmentUnit(
                label=f"{unit.label} (batch {unit.depth + 1}{sub})",
                seg_id=sub_id,
                segment=unit.segment,
                run_prefix=f"{unit.run_prefix}/cb{unit.depth + 1}-{sub}" if unit.run_prefix else None,
                seg_idx=unit.seg_idx,
                depth=unit.depth + 1,
            )
        )
    logger.warning(
        "TwoPhase: agentic %s spent its session request budget (%s) — re-queued as 2 sub-units of %d and %d concept(s).",
        unit.label,
        err,
        len(concepts_a),
        len(concepts_b),
    )
    return ShrinkOutcome.SPLIT


def _judge_budget_floor(
    compiler: TwoPhaseRuntime,
    unit: _SegmentUnit,
    signal: AdaptationSignal,
    *,
    max_splits: int,
    err: str,
    held: int,
) -> ShrinkOutcome:
    """Ask the decision model what a batch it cannot halve is worth.

    A spent budget is arithmetic, so halving is deterministic and never
    consults the tier. Once the batch is at the floor, though, the only
    remaining question is a judgment: was this session's loop a reason to
    spend one more pass on the same small batch, or is the unit a hole? The
    tier reads the compact failure record - the fetches, the remaining
    concepts, the context pressure, the error - and answers SKIP (record the
    hole now, saving a pass), ABORT (fail the run), or RETRY. ``RETRY``,
    ``NOT_CONFIGURED`` and ``UNAVAILABLE`` all keep the deterministic
    one-retry-then-hole policy: a dead sidecar must not make the flow burn
    passes, and a spent budget is never re-sent at full size.
    """
    outcome = decide_unit_adaptation(
        compiler._config.decision,
        signal=signal,
        stage=f"agentic-generation:{unit.seg_id}",
        max_adaptations=max_splits,
        fallback_models=compiler._config.llm.fallback_chain,
    )
    decision = outcome.decision if outcome.state is DecisionState.ANSWERED else None
    if decision is not None and decision.action is ErrorAction.SKIP:
        logger.warning(
            "TwoPhase: agentic %s spent its session request budget (%s) with %d concept(s) left — "
            "the decision model skips it; the segment contributes no page and the run continues.",
            unit.label,
            err,
            held,
        )
        return ShrinkOutcome.SKIP
    if decision is not None and decision.action is ErrorAction.ABORT:
        logger.warning(
            "TwoPhase: agentic %s spent its session request budget (%s) with %d concept(s) left — the decision model aborts the run.",
            unit.label,
            err,
            held,
        )
        return ShrinkOutcome.ABORT
    logger.warning(
        "TwoPhase: agentic %s spent its session request budget (%s) and holds %d concept(s) — "
        "cannot halve further; one pass with a fresh budget, then the hole.",
        unit.label,
        err,
        held,
    )
    return ShrinkOutcome.DECLINED


def _consult_loop2(
    compiler: TwoPhaseRuntime,
    unit: _SegmentUnit,
    signal: AdaptationSignal,
    max_splits: int,
) -> ErrorDecision | None:
    """Ask the decision model about an ambiguous failure Loop 1 declined.

    ``None`` keeps today's path: the kind is not ambiguous, the budget is
    spent, no decision model is configured, or the sidecar call failed.
    """
    if signal.kind not in _AMBIGUOUS_KINDS or signal.adaptations_used >= max_splits:
        return None
    outcome = decide_unit_adaptation(
        compiler._config.decision,
        signal=signal,
        stage=f"agentic-generation:{unit.seg_id}",
        max_adaptations=max_splits,
        fallback_models=compiler._config.llm.fallback_chain,
    )
    return outcome.decision if outcome.state is DecisionState.ANSWERED else None


def _format_uncovered_concepts(
    broker: ConceptBroker,  # noqa: F821 — forward ref
    seg_id: str,
    *,
    limit: int = 10,
) -> str:
    """Build a traceable uncovered-concepts summary for warnings/exceptions.

    Each entry is rendered as ``"<name> [sources: <src1>, <src2>...]"`` so the
    user can grep for the source PDF/section that produced the concept and
    cross-check against the wiki's source tree and the step-store transcripts.

    A trailing ellipsis marks truncation when more than *limit* concepts
    remain. Empty ``sources`` lists fall back to ``"(no-source)"`` so the
    field never silently disappears (memory #149).
    """
    items = broker.remaining_concepts(seg_id)
    if not items:
        return "(none)"
    rendered: list[str] = []
    for concept in items[:limit]:
        name = str(concept.get(ExtractionField.NAME, "?")).strip() or "?"
        sources_raw = concept.get("sources") or []
        if isinstance(sources_raw, str):
            sources: list[str] = [sources_raw]
        else:
            sources = [str(s) for s in sources_raw if s]
        sources_str = ", ".join(sources) if sources else "(no-source)"
        rendered.append(f"{name} [sources: {sources_str}]")
    suffix = "…" if len(items) > limit else ""
    return ", ".join(rendered) + suffix


def _retry_advised(kind: AgentFailureKind, verdict: FailureVerdict) -> bool:
    """Whether a failed pass's verdict asks for another one.

    A transport failure is worth repeating on the deterministic path; for
    every other kind only the decision model's ``RETRY`` earns one. The flow
    used to honour a model ``RETRY`` only for a transport failure, so a model
    that answered "try again" on a tool-retry exhaustion still ended the
    compile after a single pass (run ca5ed259, 14 hours in).
    """
    if verdict.action is not ErrorAction.RETRY:
        return False
    return verdict.from_model or kind is AgentFailureKind.TRANSIENT


def _failure_action(
    compiler: TwoPhaseRuntime,
    exc: BaseException,
    *,
    stage: str,
    attempt: int,
    max_attempts: int,
    transient: bool,
) -> FailureVerdict:
    """Decide what to do with a failed generation call.

    The optional decision model answers this when it is configured. Without it
    the fallback is deterministic: a transport failure is worth repeating, a
    semantic failure is not - repeating it would produce the same output.

    The verdict says who decided, because the two skips mean different
    things: only the model's skip is a deliberate "stop spending passes
    here", and only that one may end a segment without failing the run.
    """
    if classify_agent_failure(exc) is AgentFailureKind.REQUEST_BUDGET:
        # A spent session budget is arithmetic, not a judgment: the decision
        # model would only spend the next pass's budget on the same question.
        return FailureVerdict(action=ErrorAction.RETRY, from_model=False, decision_state=DecisionState.NOT_CONFIGURED)
    decided = decide_error_action(
        compiler._config.decision,
        error=str(exc),
        stage=stage,
        attempt=attempt,
        max_attempts=max_attempts,
        context=f"model={compiler._model or '?'}",
        fallback_models=compiler._config.llm.fallback_chain,
    )
    if decided.state is DecisionState.ANSWERED and decided.action is not None:
        return FailureVerdict(action=decided.action, from_model=True, decision_state=decided.state)
    return FailureVerdict(
        action=ErrorAction.RETRY if transient else ErrorAction.SKIP,
        from_model=False,
        decision_state=decided.state,
    )

"""Extraction units — batch planning, budget, overflow re-planning, and calls.

Unit selection and thresholds, the per-unit LLM call with its retry policy,
and the merge/reduce of per-unit extractions. Pure planning lives here so the
orchestration in :mod:`flow` stays readable.
"""

from __future__ import annotations

import hashlib
from typing import Final

from pydantic_ai.exceptions import ModelQuotaExceededError
from pydantic_ai.messages import ModelMessage

from kompend.agents.context import (
    ContextContract,
    ContextGovernor,
    ContextShape,
    estimate_history_tokens,
)
from kompend.agents.deps import PipelineAgentDeps
from kompend.agents.extraction import ExtractionAgent
from kompend.agents.extraction_reduce import ExtractionReduceAgent
from kompend.agents.failure import (
    AgentFailureKind,
    UnitFailure,
    UnitFailureLog,
    classify_agent_failure,
    is_retry_pointless,
    record_unit_failure,
)
from kompend.compilation.flows.extraction.prompt import (
    _compact_history_inplace,
    _synthetic_history_response,
)
from kompend.compilation.schema import ExtractionOutput
from kompend.compilation.two_phase import (
    Extraction,
    ProgressFn,
    TwoPhaseRuntime,
    merge_extractions,
    try_pydanticai_extraction,
)
from kompend.core.config._configs import ExtractionStrategy
from kompend.core.models.enums import CacheDeps
from kompend.core.text.windows import split_text_windows
from kompend.core.utils.exceptions import LLMContextOverflowError, LLMOutputError
from kompend.llm.format import encode_payload
from kompend.llm.request_budget import calibrated_density_for
from kompend.logging import get_logger

#: Failure kinds that say "this request was too much to answer", not "this
#: model cannot do the task". Both are cured by sending less per request.
_SIZE_REMEDIES: frozenset[AgentFailureKind] = frozenset({AgentFailureKind.TRANSIENT, AgentFailureKind.EMPTY_ANSWER})

#: Failure kinds where the answer itself misbehaved - it ran past the answer
#: reserve, or it could not be shaped into the schema - while the payload was
#: a size this model already answered at. Those are retried once at the same
#: size instead of halved: run ced917d3 halved the cap from 45 238 chars to
#: the 2 048 floor over four such failures and still failed ~17 % of batches
#: at that size (1 452 batches instead of ~145, ETA 39 h), so the size was
#: never the cause - that batch was simply a bad sample.
_ANSWER_RETRIES: frozenset[AgentFailureKind] = frozenset({AgentFailureKind.OUTPUT_LIMIT, AgentFailureKind.SCHEMA_MISMATCH})


#: Answer tokens assumed before the cost model has measured a call. Small on
#: purpose: it is a placeholder for "leave room for an answer", not a target.
#: Cache layer mapping one extracted text to the `extract` row that holds
#: its result. Batches are packed under a budget that calibration and the
#: learned cap may move, so the batch key of a text is not stable across
#: runs; the text itself is (run 38e2b7b9: 339 `extract` rows, one hit).
_EXTRACT_TEXT_LAYER: Final[str] = "extract_text"
#: Dependency names a pointer row may carry — the batch dependency set, no more.
_BATCH_DEP_NAMES: Final[frozenset[str]] = frozenset({CacheDeps.SOURCE_TEXT, CacheDeps.CHUNK_SIZE_MIN, CacheDeps.CHUNK_SIZE_MAX, CacheDeps.MODEL})

logger = get_logger(__name__)


def batch_texts(texts: list[str], char_budget: int) -> list[str]:
    """Group texts into batches that fit within *char_budget* (chars)."""
    return ["\n\n".join(group) for group in _text_groups(texts, char_budget)]


def extract_one(compiler: TwoPhaseRuntime, source: str, combined: str, extraction_system: str) -> Extraction | None:
    """Run a single extraction LLM call with cache."""
    extract_deps = _extract_cache_deps(compiler, combined)
    if not compiler._config.no_cache:
        cached = compiler._cache_store.get_dict("extract", extract_deps)
        if cached is not None:
            logger.info("TwoPhase: extraction cache hit for '%s'", source)
            return Extraction.from_dict(cached)
        logger.info(
            "TwoPhase: extraction cache miss for '%s' (text_hash=%.16s, chunk_min=%s, chunk_max=%s)",
            source,
            extract_deps[CacheDeps.SOURCE_TEXT],
            extract_deps[CacheDeps.CHUNK_SIZE_MIN],
            extract_deps[CacheDeps.CHUNK_SIZE_MAX],
        )

    agent = ExtractionAgent(
        model_string=compiler._model or "",
        timeout=compiler._timeout,
        skills=compiler._config.skills,
        retries=compiler._config.llm.output_retries if compiler._config.llm.output_retries_enabled else 0,
        delta_retry_enabled=compiler._config.llm.delta_retry_enabled,
        reasoning_effort=compiler._config.llm.reasoning_effort,
        context_manager=compiler._config.llm.context_manager,
        context_window=compiler._context_window.max_input,
        usage_tracker=compiler._usage_tracker,
        llm=compiler._config.llm,
    )

    # Per-batch retry: the agent already retries internally (via PydanticAI's
    # ``retries``), but this loop retries at the batch level when the agent
    # returned no result at all. ``compile.llm.batch_retry_attempts`` is
    # configurable — set to 0 to disable. The retry is skipped when repeating
    # the identical request cannot change the answer: an empty answer or a
    # request too large for the window (``is_retry_pointless``).
    batch_retries = compiler._config.llm.batch_retry_attempts
    failures = UnitFailureLog(stage="extraction")
    validated: ExtractionOutput | None = None
    last_failure: UnitFailure | None = None
    for attempt in range(1 + batch_retries):
        before = len(failures.failures)
        validated = try_pydanticai_extraction(
            agent,
            text=combined,
            source_id=source,
            failures=failures,
        )
        if validated is not None:
            break
        if len(failures.failures) > before:
            last_failure = failures.failures[-1]
        if last_failure is not None and is_retry_pointless(last_failure.kind):
            logger.info(
                "TwoPhase: not retrying extraction for '%s' — %s cannot be fixed by repeating the request",
                source,
                last_failure.kind.value,
            )
            break
        if attempt < batch_retries:
            logger.info(
                "TwoPhase: extraction batch retry %d/%d for '%s'",
                attempt + 1,
                batch_retries,
                source,
            )

    compiler._batch_tracker.record(failed=validated is None)
    if validated is None:
        cause = last_failure.describe() if last_failure is not None else "no result"
        logger.warning(
            "TwoPhase: extraction skipped for source '%s' — %s",
            source,
            cause,
        )
        return None
    result = Extraction(
        source=source,
        summary=validated.summary,
        entities=list(validated.entities),
        concepts=list(validated.concepts),
        tags=validated.tags,
    )
    if not compiler._config.no_cache:
        compiler._cache_store.set("extract", extract_deps, result.to_dict())
    return result


def extract_incremental(  # noqa: PLR0915 — batch loop + breaker guard; long by design
    compiler: TwoPhaseRuntime,
    source: str,
    batches_list: list[str],
    extraction_system: str,
    *,
    progress: ProgressFn | None = None,
    texts: list[str] | None = None,
) -> tuple[list[Extraction | None], bool]:
    """Run extraction with message_history threading between batches.

    Texts an earlier run already extracted are never sent again. Each
    finished batch records, per text it covered, the `extract` row that
    holds the result (`_EXTRACT_TEXT_LAYER`); a later run loads those
    results and packs only the uncovered texts. The batch cache stays the
    fast path for a run that packs exactly as the last one did. Only
    uncovered batches are sent to the model, and the message history
    threads between them.

    History threading: consecutive batches share a digest of the results
    already extracted, never the previous batch's raw prompt. Cache hits,
    covered texts and misses append the same one-line digest, so the thread
    shape does not depend on which batches were cached. The digest lives in
    the request planner's own slack (:func:`_digest_thread_tokens`), so the
    batch budget never depends on it. Without this, long documents fill the
    window with echoes and the model returns empty (``finish_reason:
    stop``, no content).

    *texts*, when given, are the source's text blocks the batches were packed
    from. A provider overflow then re-plans only the texts not yet extracted
    against the lowered window: the results and the threaded history so far
    are kept, and no text is sent twice.

    *progress* is called after every finished batch (covered and cached
    ones included) so the bar moves with the work.
    """
    compaction_threshold = _digest_thread_tokens(compiler)
    chars_per_token = _runtime_density(compiler)
    # A size correction is evidence about one source, relearned per document:
    # a single transient timeout must not halve every later request in the run.
    # The starting cap is what the run's measured density allows, held for the
    # whole source so repacking never drifts under its own feet.
    compiler._extract_char_cap = _extract_window_chars(compiler)
    agent: ExtractionAgent | None = None
    pending, results, history = _seed_incremental_state(compiler, source, batches_list, texts, compaction_threshold, chars_per_token)
    #: (text hash, cap) pairs whose answer already misbehaved once; the
    #: second time at the same size the batch is halved. The cap is part of
    #: the key because a halved batch is a different request: it gets its own
    #: same-size retry before it is halved again.
    retried_answers: set[tuple[str, int]] = set()
    while pending:
        # A unit larger than the payload budget is windowed before it is
        # packed: ``_text_groups`` keeps an oversized text whole, and the send
        # path refuses a prompt that does not fit (run c9e2ada9). Without the
        # unbatched texts there is no text grouping to recover: keep the
        # batches the caller already packed.
        pending = _fit_texts(pending, _extract_payload_budget(compiler))
        groups = _text_groups(pending, _extract_payload_budget(compiler)) if texts is not None else [[batch] for batch in pending]
        #: Results that stand before this pass; the pass reports its batches on top of them.
        settled = len(results)
        extracted = 0
        #: Texts still to extract after the batch cap was halved. ``None``
        #: means this pass finished normally.
        replan: list[str] | None = None
        #: Size of the batch the provider refused, so the cap halves below it.
        failed_size: int | None = None
        try:
            for group in groups:
                combined = "\n\n".join(group)
                batch_idx = len(results)
                # Per-batch cache (same key as extract_one).
                extract_deps = _extract_cache_deps(compiler, combined)
                if not compiler._config.no_cache:
                    cached = compiler._cache_store.get_dict("extract", extract_deps)
                    if cached is not None:
                        logger.info("TwoPhase: extraction cache hit for '%s' batch %d", source, batch_idx)
                        extraction = Extraction.from_dict(cached)
                        results.append(extraction)
                        _record_covered_texts(compiler, group, extract_deps)
                        # Inject a synthetic summary of the cached result so the
                        # next uncached batch sees coherent cross-batch context
                        # (otherwise the agent loses the document thread).
                        _append_digest(history, extraction, compiler, chars_per_token)
                        _compact_history_inplace(history, compaction_threshold, chars_per_token=chars_per_token)
                        extracted += len(group)
                        if progress is not None:
                            progress(len(results), settled + len(groups), "")
                        continue
                    logger.info(
                        "TwoPhase: extraction cache miss for '%s' batch %d (text_hash=%.16s)",
                        source,
                        batch_idx,
                        extract_deps[CacheDeps.SOURCE_TEXT],
                    )

                if agent is None:
                    agent = ExtractionAgent(
                        model_string=compiler._model or "",
                        timeout=compiler._timeout,
                        skills=compiler._config.skills,
                        delta_retry_enabled=compiler._config.llm.delta_retry_enabled,
                        reasoning_effort=compiler._config.llm.reasoning_effort,
                        context_manager=compiler._config.llm.context_manager,
                        context_window=compiler._context_window.max_input,
                        usage_tracker=compiler._usage_tracker,
                        llm=compiler._config.llm,
                    )
                deps = PipelineAgentDeps(text=combined, source_id=f"{source}:{batch_idx}")
                try:
                    validated, _ = agent.run_with_messages(
                        deps,
                        message_history=history if history else None,
                    )
                    compiler._batch_tracker.record(failed=False)
                    result = Extraction(
                        source=source,
                        summary=validated.summary,
                        entities=list(validated.entities),
                        concepts=list(validated.concepts),
                        tags=validated.tags,
                    )
                    # The raw request/response pair is NOT threaded: it carries
                    # the previous batch's source text, which compounds across
                    # batches until the next request is all echo and no question.
                    # A cache hit already appends this same digest, so both paths
                    # hand the next batch an identical thread shape.
                    _append_digest(history, result, compiler, chars_per_token)
                    _compact_history_inplace(history, compaction_threshold, chars_per_token=chars_per_token)
                    if not compiler._config.no_cache:
                        compiler._cache_store.set("extract", extract_deps, result.to_dict())
                        _record_covered_texts(compiler, group, extract_deps)
                    results.append(result)
                except LLMContextOverflowError:
                    # The batch did not fit the provider's window. The re-plan
                    # below lowers the window and splits the remaining texts -
                    # the error carries the limit the provider named.
                    failed_size = len(combined)
                    raise
                except ModelQuotaExceededError:
                    # The model is tripped for the rest of this run. The
                    # remaining batches would all be refused before sending,
                    # so stop the source and let the compiler report the cause.
                    raise
                except Exception as exc:  # classified into the failure vocabulary below
                    kind = classify_agent_failure(exc)
                    # A timeout or an empty answer at this size says the request
                    # carried more than the model could answer in time. Halve
                    # the batch and retry the texts this batch and the later
                    # ones carried - nothing is dropped and nothing is
                    # recorded as failed until the cap reaches the floor.
                    if kind in _SIZE_REMEDIES and _shrink_extract_budget(compiler, exc, failing_chars=len(combined)) is not None:
                        replan = pending[extracted:] if texts is not None else [combined, *(g[0] for g in groups[extracted + 1 :])]
                        break
                    # An answer that ran past the bound or missed the schema
                    # is a bad sample, not a size signal: one identical retry
                    # recovers it without shrinking every later batch. A second
                    # identical overrun is evidence about the batch, so the cap
                    # halves and the text is still extracted (run 0c881fc1).
                    batch_hash = extract_deps[CacheDeps.SOURCE_TEXT]
                    retry_key = (batch_hash, _extract_char_budget(compiler))
                    if kind in _ANSWER_RETRIES:
                        replan = _answer_retry_plan(
                            compiler,
                            source=source,
                            batch_idx=batch_idx,
                            exc=exc,
                            batch_hash=batch_hash,
                            retried=retried_answers,
                            texts=texts,
                            pending=pending,
                            extracted=extracted,
                            combined=combined,
                            groups=groups,
                        )
                        if replan is not None:
                            break
                    record_unit_failure(
                        stage="extraction:incremental",
                        unit=f"{source}:{batch_idx}",
                        exc=exc,
                        attempts=2 if retry_key in retried_answers else 1,
                    )
                    compiler._batch_tracker.record(failed=True)
                    results.append(None)
                extracted += len(group)
                if progress is not None:
                    progress(len(results), settled + len(groups), "")
                if compiler._batch_tracker.should_stop():
                    return results, True
        except LLMContextOverflowError as exc:
            # Keep every completed batch and the history it built; re-plan
            # only what this batch and the later ones cover. A joined batch has
            # no text boundaries left, but windowing it keeps every character,
            # so both paths recover.
            pending = _replan_after_overflow(compiler, source, pending[extracted:], exc, history, failing_chars=failed_size)
            continue
        if replan is not None:
            # The cap was halved: re-split what is left so a single text that
            # is still bigger than the new cap is windowed instead of re-sent.
            # The history it threads with is priced in, or the re-split text
            # still overflows once the thread is attached.
            pending = _fit_texts(replan, _extract_payload_budget(compiler))
            continue
        pending = []
    return results, False


def _answer_retry_plan(
    compiler: TwoPhaseRuntime,
    *,
    source: str,
    batch_idx: int,
    exc: BaseException,
    batch_hash: str,
    retried: set[tuple[str, int]],
    texts: list[str] | None,
    pending: list[str],
    extracted: int,
    combined: str,
    groups: list[list[str]],
) -> list[str] | None:
    """Re-run texts after an answer-limit or schema failure; ``None`` = give up.

    The first identical overrun is retried at the same size: a bad sample is
    cheaper to re-ask than to shrink every later batch (run ced917d3). A second
    identical overrun is evidence about the batch, not the sample, so the cap
    halves and the text is extracted at the smaller size instead of being
    recorded lost (run 0c881fc1: batch 34 of a large specification answered 55 234
    characters twice and was dropped, losing that text from the wiki).
    The retry budget is keyed by the text *and* the cap it was sent at, so a
    halved batch gets its own same-size retry instead of inheriting the
    verdict on the size that already failed.

    ``None`` means the cap is already at the chunk floor and the failure is
    real.
    """
    remainder = pending[extracted:] if texts is not None else [combined, *(g[0] for g in groups[extracted + 1 :])]
    retry_key = (batch_hash, _extract_char_budget(compiler))
    if retry_key not in retried:
        retried.add(retry_key)
        logger.info(
            "TwoPhase: retrying '%s' batch %d at the same size - the last answer %s",
            source,
            batch_idx,
            _size_cause(exc, compiler._timeout),
        )
        return remainder
    if _shrink_extract_budget(compiler, exc, failing_chars=len(combined)) is None:
        return None
    logger.info(
        "TwoPhase: '%s' batch %d overran twice at the same size - halving",
        source,
        batch_idx,
    )
    return remainder


def _seed_incremental_state(
    compiler: TwoPhaseRuntime,
    source: str,
    batches_list: list[str],
    texts: list[str] | None,
    compaction_threshold: int,
    chars_per_token: float,
) -> tuple[list[str], list[Extraction | None], list[ModelMessage]]:
    """Load covered texts and seed the digest history for an incremental run."""
    results: list[Extraction | None] = []
    history: list[ModelMessage] = []
    pending: list[str] = list(texts) if texts is not None else list(batches_list)
    if texts is not None and not compiler._config.no_cache:
        pending, covered = _covered_texts(compiler, pending)
        results.extend(covered)
        for extraction in covered:
            _append_digest(history, extraction, compiler, chars_per_token)
        _compact_history_inplace(history, compaction_threshold, chars_per_token=chars_per_token)
        if len(covered) != len(texts):
            logger.info(
                "TwoPhase: %d text(s) of '%s' were extracted by an earlier run — %d left",
                len(texts) - len(pending),
                source,
                len(pending),
            )
    return pending, results, history


def _replan_after_overflow(
    compiler: TwoPhaseRuntime,
    source: str,
    texts: list[str],
    exc: LLMContextOverflowError,
    history: list[ModelMessage] | None = None,
    *,
    failing_chars: int | None = None,
) -> list[str]:
    """Lower the window to the provider's limit and fit *texts* to it.

    Returns the texts that still have to be extracted, each already small
    enough for the re-planned budget - a text larger than the new window is
    split into windows instead of being sent whole again. The caller packs
    them into batches and keeps whatever it already extracted.

    The re-plan works on the source's *texts*, not the batches they were
    packed into: a joined batch has no text boundaries left to split on, so
    re-packing it could only hard-split the middle of a text.

    A provider that named its limit lowers the window (``_clamp_window``); a
    refusal that named none - or one whose limit is the window kompend already
    plans against - halves the batch instead (``_shrink_extract_budget``),
    because re-planning an unchanged budget would resend the identical
    request. ``failing_chars`` is the refused batch's own size, so the new
    cap lands below it rather than at the first text's size. The original
    error is raised only at the chunk floor, where no smaller request exists.
    """
    limit = exc.stated_limit
    clamped = limit is not None and compiler._clamp_window(limit, reason=f"provider enforces {limit} tokens")
    if not clamped and _shrink_extract_budget(compiler, exc, failing_chars=failing_chars) is None:
        raise exc
    # The history the re-planned texts thread with travels on every request,
    # so the windowed texts are fit to the payload that leaves room for it.
    # The batch path threads nothing and passes no history.
    char_budget = _extract_payload_budget(compiler)
    fitted = _fit_texts(texts, char_budget)
    logger.info(
        "TwoPhase: re-planned '%s' into %d text window(s) for the %d-token window",
        source,
        len(fitted),
        compiler._context_window.max_input,
    )
    return fitted


def _fit_texts(texts: list[str], char_budget: int) -> list[str]:
    """Split any text that does not fit *char_budget* into windows.

    Batching can split a source between its texts, but a single text larger
    than the budget can only be split inside itself. ``split_text_windows``
    keeps every character (breaking on line boundaries where it can), so a
    chunk that grew past the window is still extracted in full - and a text
    that fits is passed through untouched.
    """
    fitted: list[str] = []
    for text in texts:
        if len(text) > char_budget:
            fitted.extend(split_text_windows(text, char_budget))
        elif text:
            fitted.append(text)
    return fitted


def _text_groups(texts: list[str], char_budget: int) -> list[list[str]]:
    """Pack *texts* into groups that fit within *char_budget* (chars).

    The groups keep the texts they contain (not the joined strings) so a
    caller that has to re-plan can tell exactly which texts a group covers.
    A text larger than the budget still forms its own group; callers that
    must fit the window split it first (:func:`_fit_texts`).
    """
    groups: list[list[str]] = []
    parts: list[str] = []
    length = 0
    for text in texts:
        if length + len(text) > char_budget and parts:
            groups.append(parts)
            parts = []
            length = 0
        parts.append(text)
        length += len(text)
    if parts:
        groups.append(parts)
    return groups


def _shrink_extract_budget(
    compiler: TwoPhaseRuntime,
    exc: BaseException | None = None,
    *,
    failing_chars: int | None = None,
) -> int | None:
    """Halve the extraction batch cap after a request the model could not answer.

    The model could not turn the batch into output inside
    ``compile.llm.request_ceiling_s``, its answer ran past the answer
    reserve, or it could not structure the batch at all. All three say the
    same thing about size - the request carried more than this model answers
    from - and all three are answered by halving. The cap is kept for the
    rest of the run so the next batches start at a size that works instead
    of re-measuring the same failure.

    ``failing_chars`` is the size of the unit that failed. The new cap never
    exceeds half of it, so a batch smaller than the cap still shrinks.

    Returns the new cap in characters, or ``None`` when the cap is already at
    the chunk floor (the request is as small as a unit of work can be, so the
    failure is real and the caller records it).
    """
    floor = max(1, compiler._budget.chunk_size_min)
    current = _extract_char_budget(compiler)
    if current <= floor:
        return None
    # A cap that stays above the batch that failed changes nothing: halving
    # it would re-send the identical text. Half of what actually failed
    # always shrinks the next attempt.
    new_cap = current // 2
    if failing_chars is not None:
        new_cap = min(new_cap, max(floor, failing_chars // 2))
    new_cap = max(floor, new_cap)
    compiler._extract_char_cap = new_cap
    logger.info(
        "TwoPhase: halving the extraction batch to %d chars - the last request %s",
        new_cap,
        _size_cause(exc, compiler._timeout),
    )
    return new_cap


def _size_cause(exc: BaseException | None, timeout_s: float) -> str:
    """Say which size signal produced the halving, not just that one did."""
    if exc is None:
        return f"exceeded what the model answers in {timeout_s:.0f}s"
    kind = classify_agent_failure(exc)
    if kind is AgentFailureKind.CONTEXT_OVERFLOW:
        return "did not fit the context window"
    if kind is AgentFailureKind.OUTPUT_LIMIT:
        return "ran past the answer reserve or the provider's output limit"
    if kind is AgentFailureKind.SCHEMA_MISMATCH:
        return "could not be structured into the extraction schema"
    return f"exceeded what the model answers in {timeout_s:.0f}s"


def _append_digest(
    history: list[ModelMessage],
    extraction: Extraction,
    compiler: TwoPhaseRuntime,
    chars_per_token: float,
) -> None:
    """Thread one digest, never a single message that eats the whole window.

    An over-large digest is dropped whole, not cropped: it is history, and a
    request whose retained history leaves no room for the question is worse
    than losing one batch's cross-batch context. The extraction result itself
    is kept in ``results`` either way.
    """
    digest = _synthetic_history_response(extraction)
    allowance = _digest_thread_tokens(compiler)
    if estimate_history_tokens([digest], chars_per_token=chars_per_token) > allowance:
        logger.debug(
            "TwoPhase: digest for '%s' exceeds its %d-token allowance - dropping the digest, not cropping it",
            extraction.source,
            allowance,
        )
        return
    history.append(digest)


def _digest_thread_tokens(compiler: TwoPhaseRuntime) -> int:
    """Tokens the digest thread may occupy: the planner's own slack.

    ``compile.llm.request_utilization`` leaves a share of the usable window
    unused on purpose; the retained thread lives exactly there, capped by the
    window's history allowance. The payload is therefore never reduced by the
    thread, which keeps batch boundaries a function of the source and the
    config alone — the cache key of a batch is its text, and a budget that
    moves with the thread re-packs every run (run 38e2b7b9: 339 cached
    extraction rows, one cache hit; payload 113 095 -> 111 553 -> 106 523 ->
    105 745 chars as the thread grew). No absolute token count decides it: a
    larger window gets a larger thread.
    """
    contract = ContextContract(
        stage="extraction:digest",
        shape=ContextShape.SESSION,
        window=compiler._context_window,
        reserved={"system": compiler._extract_system_tokens},
        utilization=compiler._config.llm.request_utilization,
    )
    budget = ContextGovernor().budget_for(contract)
    context_history_tokens = max(1, budget.history_target)
    return min(context_history_tokens, max(0, budget.available_tokens - budget.content_tokens))


def _extract_payload_budget(compiler: TwoPhaseRuntime) -> int:
    """Character budget for one extraction batch, with the thread's room reserved.

    The digest thread is bounded by :func:`_digest_thread_tokens` to the slack
    the request planner already leaves unused, so the payload is the full
    content budget (capped by the learned size) whatever the thread holds.
    The budget must not depend on the live thread: it does depend on the
    run's measured density, because the ``extract`` cache is keyed by the
    batch text and a budget that ignores the measurement would re-pack the
    source into batches that no longer fit the window.
    """
    return _extract_char_budget(compiler)


def _extract_char_budget(compiler: TwoPhaseRuntime) -> int:
    """Character budget for one extraction batch: the window, capped by the learned size."""
    window_chars = _extract_window_chars(compiler)
    cap = compiler._extract_char_cap
    return window_chars if cap is None else min(window_chars, cap)


def _extract_window_chars(compiler: TwoPhaseRuntime) -> int:
    """Content characters the window allows for one request, before the learned cap.

    The per-request cost that is NOT source content: the system template, the
    reserved output, and the shared context safety margin.  Every term is
    measured from the resolved config, never hard-coded, and the arithmetic
    lives in :class:`~kompend.llm.request_budget.RequestBudget` so every
    stage sizes itself the same way.

    A fixed chars-per-token ratio is only an assumption: a model that packs
    fewer characters into a token sends more tokens than the ratio implies,
    so a nominally exact-fit batch overflows the window. The ratio is
    therefore the density the run itself measured
    (:func:`_runtime_density`), which is never looser than the sizing floor
    and tightens as samples accumulate.
    Content is never cropped: a smaller budget splits the source across more
    batches.

    Packing follows that density, so batch boundaries move while the
    measurement converges; the caller holds one density for a whole source
    so repacking never drifts mid-source.
    """
    contract = ContextContract(
        stage="extraction:batch",
        shape=ContextShape.WINDOWED,
        window=compiler._context_window,
        reserved={"system": compiler._extract_system_tokens},
        utilization=compiler._config.llm.request_utilization,
    )
    budget = ContextGovernor().budget_for(contract)
    logger.info("TwoPhase: extract budget (%s)", budget.report())
    return budget.content_chars(_runtime_density(compiler))


def _runtime_density(compiler: TwoPhaseRuntime) -> float:
    """The chars-per-token ratio this run has measured for its model."""
    return calibrated_density_for(
        compiler._config.llm,
        compiler._usage_tracker,
        compiler._model or "",
    )


def _covered_texts(compiler: TwoPhaseRuntime, texts: list[str]) -> tuple[list[str], list[Extraction]]:
    """Split *texts* into the ones still to extract and the results covering the rest.

    A text is covered when an earlier run recorded the batch that extracted
    it and that batch's row still resolves — same model unless
    `cache_ignore_model`, same chunk sizing. The covered results are
    returned once per batch, in text order; a pointer whose batch is gone
    leaves its text pending.
    """
    pending: list[str] = []
    covered: list[Extraction] = []
    seen: set[tuple[tuple[str, str], ...]] = set()
    for text in texts:
        pointer = _as_batch_deps(compiler._cache_store.get_dict(_EXTRACT_TEXT_LAYER, _extract_cache_deps(compiler, text)))
        if pointer is None:
            pending.append(text)
            continue
        key = tuple(sorted(pointer.items()))
        if key in seen:
            continue
        cached = compiler._cache_store.get_dict("extract", pointer)
        if cached is None:
            pending.append(text)
            continue
        seen.add(key)
        covered.append(Extraction.from_dict(cached))
    return pending, covered


def _as_batch_deps(value: object) -> dict[str, str] | None:
    """The batch dependencies a pointer row names, or `None` if it names none."""
    if not isinstance(value, dict) or CacheDeps.SOURCE_TEXT not in value:
        return None
    if not all(name in _BATCH_DEP_NAMES and isinstance(dep, str) for name, dep in value.items()):
        return None
    return {str(name): dep for name, dep in value.items()}


def _record_covered_texts(compiler: TwoPhaseRuntime, texts: list[str], batch_deps: dict[str, str]) -> None:
    """Point every text of a finished batch at the row that holds its result."""
    for text in texts:
        compiler._cache_store.set(_EXTRACT_TEXT_LAYER, _extract_cache_deps(compiler, text), dict(batch_deps))


def _extract_cache_deps(compiler: TwoPhaseRuntime, text: str) -> dict[str, str]:
    """Cache dependencies for one extraction batch.

    Single source of truth for the ``extract`` cache key - used by both
    :func:`extract_one` and :func:`extract_incremental`, which must agree.

    ``CacheDeps.MODEL`` is part of the key because extraction output is
    model-specific (which concepts a model finds, how it names them, how
    verbose the definitions are).  Without it, switching models replays
    the previous model's extractions instead of re-running them.  With
    ``cache_ignore_model`` the model is left out on purpose: the caller
    accepts replaying prior-model output to avoid re-running everything.
    """
    budget = compiler._budget
    deps = {
        CacheDeps.SOURCE_TEXT: hashlib.sha256(text.encode()).hexdigest(),
        CacheDeps.CHUNK_SIZE_MIN: str(budget.chunk_size_min),
        CacheDeps.CHUNK_SIZE_MAX: str(budget.chunk_size_max),
        CacheDeps.CONCEPT_GRANULARITY: str(compiler._config.llm.extraction_granularity),
    }
    if not compiler._config.cache_ignore_model:
        deps[CacheDeps.MODEL] = compiler._model or ""
    return deps


def combine_extractions(compiler: TwoPhaseRuntime, source: str, parts: list[Extraction]) -> Extraction:
    """Combine per-batch extractions into one document-level Extraction."""
    if not parts:
        return Extraction(source=source)
    if len(parts) == 1:
        return parts[0]
    strategy = compiler._config.llm.extraction_strategy
    if strategy == ExtractionStrategy.REDUCE:
        return compiler._reduce_extractions(source, parts)
    return merge_extractions(source, parts)


def reduce_extractions(compiler: TwoPhaseRuntime, source: str, parts: list[Extraction]) -> Extraction:
    """LLM-powered reduce: merge partial extractions into a coherent whole."""
    partial_data = encode_payload([p.to_dict() for p in parts], compiler._config.llm.data_format)
    reduce_deps_key: dict[str, str] = {
        CacheDeps.SOURCE_TEXT: hashlib.sha256(partial_data.encode()).hexdigest(),
        CacheDeps.STAGE: "reduce",
    }
    if not compiler._config.cache_ignore_model:
        reduce_deps_key[CacheDeps.MODEL] = compiler._model
    if not compiler._config.no_cache:
        cached = compiler._cache_store.get_dict("extract", reduce_deps_key)
        if cached is not None:
            return Extraction.from_dict(cached)

    agent = ExtractionReduceAgent(
        model_string=compiler._model or "",
        timeout=compiler._timeout,
        skills=compiler._config.skills,
        reasoning_effort=compiler._config.llm.reasoning_effort,
        context_window=compiler._context_window.max_input,
        usage_tracker=compiler._usage_tracker,
        llm=compiler._config.llm,
    )
    try:
        deps = PipelineAgentDeps(text=partial_data, source_id=f"{source}:reduce")
        validated = agent.run(deps)
    except LLMOutputError as exc:
        # Reducing is best-effort enrichment: the per-batch extractions are
        # already complete, so the merge below loses nothing but dedup.
        failure = record_unit_failure(stage="extraction:reduce", unit=source, exc=exc)
        logger.warning("TwoPhase: reduce failed for '%s' (%s) — falling back to naive merge", source, failure.kind.value)
        return merge_extractions(source, parts)
    result = Extraction(
        source=source,
        summary=validated.summary,
        entities=list(validated.entities),
        concepts=list(validated.concepts),
        tags=validated.tags,
    )
    if not compiler._config.no_cache:
        compiler._cache_store.set("extract", reduce_deps_key, result.to_dict())
    return result

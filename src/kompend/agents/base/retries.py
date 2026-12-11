"""Transient-retry policy, failure mapping and cache-rejection sniffing.

The transient-retry loop (``invoke_agent`` and its helpers) retries transient
transport errors with a linear backoff and delegates the empty-answer
fast-fail (``EmptyAnswerError`` raised by
``kompend.agents.kompend_model._fail_on_empty_answer``) to the stage
unmolested — an empty answer must fail fast, a transient one retries;
do not simplify either half. ``_map_agent_error`` turns everything else
into the exception type the stage reports, and ``_is_cache_rejection``
recognises provider schema mismatches that no retry can fix. The run's
circuit breaker (:mod:`kompend.llm.breaker`) rides the same loop: a quota
refusal trips the model unconditionally and a run of identical failures
trips it past one full retry cycle, after which the loop refuses instead
of sending.

The agent is typed as :class:`~kompend.agents.base.protocols.RetryHost`
rather than :class:`KompendAgentBase`: ``agent.py`` imports this module,
so naming the class at runtime would close the cycle.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Final, Protocol

from pydantic_ai import UsageLimits
from pydantic_ai.messages import ModelMessage, ModelRequest, SystemPromptPart, UserPromptPart

from kompend.agents.base.deps import DepsT
from kompend.agents.base.input_fit import input_fit_refusal
from kompend.agents.base.protocols import RetryHost
from kompend.agents.failure import AgentFailureKind, EmptyAnswerError, classify_agent_failure
from kompend.core.utils.exceptions import (
    LLMContextOverflowError,
    LLMOutputError,
    LLMTransientError,
)
from kompend.llm.breaker import BreakerOpenError, breaker_for_tracker
from kompend.llm.errors import is_quota_refusal, is_transient_error, quota_cause
from kompend.llm.overflow import is_context_overflow, stated_context_size
from kompend.llm.throughput import MIN_TIMEOUT_S, timeout_for
from kompend.llm.usage import UsageTracker

#: Transient retries when no config is handed over (``compile.llm`` unset).
_DEFAULT_TRANSIENT_RETRIES: int = 2
_DEFAULT_TRANSIENT_BACKOFF_SECONDS: float = 5.0


#: Share of the planned turn count the request budget may use - headroom for
#: re-reads, partial turns and the tool retries the plan does not know about.
DEFAULT_HEADROOM_FRAC: Final[float] = 1.1
#: Fixed price of a session: the "no more items" probe and the closing turn.
DEFAULT_SESSION_OVERHEAD: int = 2
#: Failure kinds the caller remedies by re-planning a smaller payload. The
#: remedy logs its own line, so the agent reports these at ``INFO`` instead of
#: a second ``WARNING ... failed`` for the same event.
_SIZE_VERDICTS: Final[frozenset[AgentFailureKind]] = frozenset({AgentFailureKind.CONTEXT_OVERFLOW, AgentFailureKind.OUTPUT_LIMIT})
#: Failure kinds that are arithmetic about the request, never evidence about
#: the model: a size verdict the stage re-plans around, and a session that
#: spent its own request budget. The breaker neither extends nor resets its
#: consecutive-failure run on these - a model that keeps running out of turns
#: is still answering every request it is sent (run ddbe3efc: three spent
#: budgets tripped the model and ended the compile).
_ARITHMETIC_VERDICTS: Final[frozenset[AgentFailureKind]] = _SIZE_VERDICTS | {AgentFailureKind.REQUEST_BUDGET}
logger = logging.getLogger(__name__)


class _DeadlineHost(Protocol):
    """The slice of :class:`RetryHost` the wall clock needs.

    ``session_limits`` reads retry policy; the clock reads only what prices a
    turn, so typing it this narrow keeps a test stub from having to fake the
    whole host.
    """

    timeout: float
    model_string: str
    usage_tracker: UsageTracker | None
    _rlm_usage_limits: UsageLimits | None


def invoke_agent(
    agent: RetryHost,
    user_prompt: str,
    deps: DepsT,
    system_prompt: str,
    message_history: list[ModelMessage] | None,
    *,
    conversation_id: str | None = None,
    run_id: str | None = None,
) -> Any:
    """Run the agent: one transient-retry policy, one cache-rejection retry.

    The retry policy is the *only* place a request is repeated. A stage that
    needs a different number of tries changes ``compile.llm.transient_retries``
    instead of growing its own backoff loop.

    A gateway that does not know the provider's cache field answers 400 with
    the field name in the body; caching is an optimisation, so that failure
    disables caching for this agent and retries immediately.
    """
    if agent._agent is None:
        agent._agent = agent._build_agent()

    require_input_fit(agent, user_prompt, system_prompt, message_history)

    # The run's breaker, if the call is scoped to a run. The check rides at
    # the top of every attempt (not just the first): a trip mid-loop must
    # refuse the next send, not sleep into it.
    breaker = breaker_for_tracker(agent.usage_tracker)
    model_id = agent.model_string
    retry_budget = agent._transient_retries()
    transient_left = retry_budget
    attempt = 0
    while True:
        if breaker is not None:
            breaker.check(model_id)
        try:
            settings = {
                "deps": deps,
                "message_history": message_history,
                "usage_limits": agent._usage_limits_for(deps),
                "conversation_id": conversation_id,
                "run_id": run_id,
            }
            result = agent._agent.run_sync(user_prompt, instructions=system_prompt, **settings)
            if breaker is not None:
                breaker.record_success(model_id)
            return result
        except Exception as exc:
            if agent._prompt_cache and _is_cache_rejection(exc):
                logger.warning(
                    "Prompt caching rejected by '%s' (%s) - retrying without it; set compile.llm.prompt_cache = false to skip the probe",
                    agent.model_string,
                    exc,
                )
                agent._prompt_cache = False
                agent._agent = agent._build_agent()
                continue
            if breaker is not None:
                if is_quota_refusal(exc):
                    # The allowance is dead for the rest of the run: trip
                    # the model and fail this call as a refusal, not as a
                    # transient that would sleep and re-send into the outage.
                    breaker.trip(model_id, quota_cause(exc), stage=deps.source_id)
                    raise failure(agent, breaker.refusal(model_id), deps) from exc
                would_retry = transient_left > 0 and is_transient_error(exc)
                if classify_agent_failure(exc) in _ARITHMETIC_VERDICTS:
                    # A size verdict is evidence about the request, not the
                    # model: an answer outgrew its reserve, or an input-fit
                    # guard refused a payload the stage can split. The stage
                    # shrinks the batch/segment and sends again, so the
                    # failure neither extends nor resets the model's
                    # consecutive-failure run. Counting them tripped the
                    # model for the rest of runs 7f0c2b1b (three reserve
                    # aborts), 266ad50a (three generation segments the
                    # local request-fit guard refused) and ddbe3efc (three
                    # generation segments that spent their request budget).
                    pass
                elif breaker.record_failure(model_id, exc, retry_budget) and would_retry:
                    # The run outlasted a full retry cycle across calls, but
                    # this call still holds retries: refuse instead of
                    # burning them against a model that keeps failing
                    # identically. When no retry is left the loop falls
                    # through to the existing raise path, so a call that
                    # spends its whole budget fails exactly as before.
                    raise failure(agent, breaker.refusal(model_id), deps) from exc
            if transient_left <= 0 or not is_transient_error(exc):
                raise
            attempt += 1
            transient_left -= 1
            delay = agent._transient_backoff() * 2 ** (attempt - 1)
            logger.warning(
                "Transient failure from '%s' (attempt %d, %d retry/retries left, waiting %.1fs): %s",
                agent.model_string,
                attempt,
                transient_left,
                delay,
                exc,
            )
            time.sleep(delay)


def require_input_fit(
    agent: RetryHost,
    user_prompt: str,
    system_prompt: str,
    message_history: list[ModelMessage] | None,
) -> None:
    """Refuse a request whose input alone does not fit the window.

    The provider rejects an oversized prompt with a 400 that reads like a
    model failure and ends the compile, so the send path prices the whole
    payload - instructions, thread and the new turn - before it sends. The
    estimate is the conservative one the planner sizes with; nothing is
    cropped to make a request fit.

    A refusal is a typed :class:`LLMContextOverflowError` naming the window
    the request did not fit, so the stage re-plans instead of failing the
    run: extraction windows the text and halves the batch, generation halves
    the segment. An unknown window, or a payload that cannot be measured,
    passes - the provider's own rejection stays the backstop there.
    """
    window = agent.context_window
    if not window:
        return
    request = ModelRequest(parts=[SystemPromptPart(content=system_prompt), UserPromptPart(content=user_prompt)])
    tokens = agent._estimate_prompt_tokens([*(message_history or []), request])
    if tokens is None or tokens <= window:
        return
    raise input_fit_refusal(type(agent).__name__, tokens, window)


def failure(agent: RetryHost, exc: Exception, deps: DepsT) -> LLMOutputError:
    """Log a failed run once and return the exception the stage must see.

    Both entry points (``run`` and ``run_with_messages``) fail the same
    way, so the log line and the mapping live here instead of in two
    identical ``except`` blocks that could drift apart.

    A spent session budget is not a failure: nothing was refused and the
    model is not at fault, so it is logged at ``INFO`` and the stage that
    takes the remedy (a smaller session) logs the one line the operator
    sees. Reporting it as ``WARNING ... failed`` here put two warnings on
    the console for a single event, and the first one claimed a failure
    where the resume contract had worked as designed.

    A size verdict (context overflow, output limit) is the same shape: the
    stage halves the payload and logs the remedy, so the verdict is
    ``INFO`` too. ``WARNING`` is reserved for a failure no automatic remedy
    covers.
    """
    debug_hint = f" (debug: {agent._last_debug_file})" if agent._last_debug_file else ""
    ctx_info = _context_usage_str(agent.usage_tracker)
    if isinstance(exc, BreakerOpenError):
        # A refusal is the breaker's verdict, not a new failure: the trip
        # already logged the one WARNING naming model, cause and stage, so
        # every refused call after it is debug — otherwise one dead model
        # floods the log with hundreds of identical warnings.
        logger.debug(
            "Agent '%s' refused on '%s': %s%s",
            type(agent).__name__,
            deps.source_id,
            exc,
            ctx_info,
        )
        return _map_agent_error(exc, model_string=agent.model_string, debug_hint=debug_hint)
    kind = classify_agent_failure(exc)
    if kind is AgentFailureKind.REQUEST_BUDGET:
        logger.info(
            "Agent '%s' spent its request budget on '%s': %s%s",
            type(agent).__name__,
            deps.source_id,
            exc,
            ctx_info,
        )
    elif kind in _SIZE_VERDICTS:
        # A size verdict, not a model failure: the stage halves the payload and
        # logs the remedy, so this line only names the verdict at INFO.
        logger.info(
            "Agent '%s' needs a smaller payload on '%s': %s%s",
            type(agent).__name__,
            deps.source_id,
            exc,
            ctx_info,
        )
    else:
        logger.warning(
            "Agent '%s' failed on '%s': %s%s%s",
            type(agent).__name__,
            deps.source_id,
            exc,
            debug_hint,
            ctx_info,
        )
    return _map_agent_error(exc, model_string=agent.model_string, debug_hint=debug_hint)


def _context_usage_str(tracker: UsageTracker | None) -> str:
    """Format the last-known context-window utilization for failure logs.

    Returns an empty string when no context snapshot was recorded (capability
    disabled or no request reached ``before_model_request``).
    """
    if tracker is None or tracker.context_budget <= 0:
        return ""
    pct = 100 * tracker.context_tokens / tracker.context_budget
    return f" (context: {tracker.context_tokens}/{tracker.context_budget} tokens, {pct:.0f}%)"


def _map_agent_error(exc: Exception, *, model_string: str, debug_hint: str) -> LLMOutputError:
    """Map a provider failure to the exception the pipeline understands.

    Four outcomes:

    - an empty answer (:class:`EmptyAnswerError`, raised by the model layer
      before the output-retry budget is spent) stays an empty answer: the
      stage and the classifier both need to see *why* the unit has no
      result, not a generic "agent failed";
    - a breaker refusal (:class:`BreakerOpenError <kompend.llm.breaker.BreakerOpenError>`,
      raised instead of sending to a quota-dead model) passes through
      untouched: it is already the exception the stage must see, and mapping
      it again would lose the trip cause;
    - a request kompend itself refused for its input size
      (:class:`LLMContextOverflowError` from :func:`require_input_fit`)
      passes through untouched: it already names the window the request did
      not fit, and re-deriving a limit from its own message would lose that;
    - a context-window overflow becomes :class:`LLMContextOverflowError`
      carrying the limit the provider named, so the stage can lower the
      effective window and re-plan instead of failing the run;
    - a transient failure becomes :class:`LLMTransientError` (retryable);
    - everything else becomes :class:`LLMOutputError`.
    """
    message = f"Agent failed for model '{model_string}': {exc}{debug_hint}"
    if isinstance(exc, BreakerOpenError):
        return exc
    refused = _refused_input(exc)
    if refused is not None:
        return refused
    if isinstance(exc, EmptyAnswerError):
        return EmptyAnswerError(message)
    if is_context_overflow(exc):
        return LLMContextOverflowError(message, stated_limit=stated_context_size(exc))
    if is_transient_error(exc):
        return LLMTransientError(message)
    return LLMOutputError(message)


def _refused_input(exc: BaseException) -> LLMContextOverflowError | None:
    """The input-fit refusal inside *exc*, if there is one.

    The per-request guard raises it in the middle of a run, where pydantic-ai
    may wrap it in the run's own error type. The refusal has to keep its
    typing through that wrapper: the stage re-plans a size verdict, and
    mapping it to a plain output error would record the unit as lost.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, LLMContextOverflowError):
            return current
        current = current.__cause__ or current.__context__
    return None


def _is_cache_rejection(exc: BaseException) -> bool:
    """True for provider rejections that no retry can fix.

    These are schema mismatches — an unknown field, an extra input —
    reported by the provider as a 4xx cache write rejection; retrying
    would only burn budget.
    """
    status = getattr(exc, "status_code", None)
    text = str(exc).lower()
    return status in {400, 404, 422} and ("cache" in text or "unknown field" in text or "extra inputs" in text)


def transient_retries(agent: RetryHost) -> int:
    """Configured whole-request retries after a transient failure."""
    return agent.llm.transient_retries if agent.llm is not None else _DEFAULT_TRANSIENT_RETRIES


def transient_backoff(agent: RetryHost) -> float:
    """Configured first backoff (seconds) for a transient retry."""
    return agent.llm.transient_backoff if agent.llm is not None else _DEFAULT_TRANSIENT_BACKOFF_SECONDS


def usage_limits_for(agent: RetryHost, deps: DepsT) -> UsageLimits | None:
    """Per-run UsageLimits; default is the RLM preset limits (or None).

    pydantic-ai's implicit default caps a run at 50 requests, which is
    tighter than multi-turn tool agents need - overriding agents derive
    their honest budget from deps via :func:`session_limits`.
    """
    return agent._rlm_usage_limits


def session_limits(
    agent: RetryHost,
    *,
    units: int,
    per_unit: int,
    headroom_frac: float = DEFAULT_HEADROOM_FRAC,
    session_overhead: int = DEFAULT_SESSION_OVERHEAD,
) -> UsageLimits | None:
    """Request budget for a session that works through ``units`` items.

    One formula for every agentic session: the planned turns
    (``units`` x ``per_unit``) plus the fixed session overhead - the
    "no more items" probe and the closing turn - plus the retry
    capacity :func:`retry_requests` derives from the configured
    budgets, scaled by ``headroom_frac``.

    The unit count and its per-unit cost stay in the subclass: only the
    agent knows what one work item costs. Everything that is the same
    for all sessions lives here.
    """
    if agent._rlm_usage_limits is not None:
        return agent._rlm_usage_limits
    planned = session_plan(units, per_unit, session_overhead=session_overhead) + retry_requests(agent)
    return UsageLimits(request_limit=math.ceil(planned * headroom_frac))


def session_deadline_s(
    agent: _DeadlineHost,
    *,
    units: int,
    per_unit: int,
    headroom_frac: float = DEFAULT_HEADROOM_FRAC,
    session_overhead: int = DEFAULT_SESSION_OVERHEAD,
) -> float | None:
    """Wall clock for the same session plan :func:`session_limits` counts.

    The request budget says how many turns a session may take; this says how
    long they may last. Both come from ``units`` x ``per_unit``, so a session
    that covers one small document is not given the same clock as one covering
    a hundred. Each turn is priced by the fit in :mod:`kompend.llm.throughput`
    once there are enough samples - a model that answers a request in 20 s gets
    20 s per turn, not the 120 s ceiling the request allows.

    Returns ``None`` for an unbounded session (RLM presets carry their own
    bounds) or when there is nothing to plan.
    """
    if agent._rlm_usage_limits is not None:
        return None
    planned = session_plan(units, per_unit, session_overhead=session_overhead)
    if planned <= 0:
        return None
    return math.ceil(planned * headroom_frac) * _turn_seconds(agent)


def session_plan(units: int, per_unit: int, *, session_overhead: int = DEFAULT_SESSION_OVERHEAD) -> int:
    """The planned turn count of a session: ``units`` x ``per_unit`` + the fixed overhead.

    The request budget (:func:`session_limits`) and the wall clock
    (:func:`session_deadline_s`) are two views of this plan, so they read the
    same number from here.
    """
    return max(units, 0) * per_unit + session_overhead


def _turn_seconds(agent: _DeadlineHost) -> float:
    """How long one turn should take, priced by the measured throughput."""
    ceiling = max(agent.timeout, MIN_TIMEOUT_S)
    tracker = agent.usage_tracker
    if tracker is None:
        return ceiling
    throughput = tracker.throughput(agent.model_string)
    if throughput is None:
        return ceiling
    return timeout_for(
        throughput,
        tracker.average_prompt_tokens(agent.model_string),
        tracker.average_completion_tokens(agent.model_string),
        ceiling_s=ceiling,
    )


def retry_requests(agent: RetryHost) -> int:
    """Requests the configured retry budgets may add to one run.

    A retried tool call and a rejected structured output each cost another
    request, so a session budget that counts only planned turns aborts as
    soon as the model needs its first retry - a one-group distill session
    with four output retries configured died on ``request_limit of 6``
    while still holding real work. The sum of both budgets is the upper
    bound a single session may legitimately need.
    """
    retries = agent.retries
    if isinstance(retries, int):
        # A bare int sets both categories (pydantic-ai ``AgentRetries``
        # shorthand).
        return max(retries, 0) * 2
    return max(int(retries.get("tools", 0)), 0) + max(int(retries.get("output", 0)), 0)

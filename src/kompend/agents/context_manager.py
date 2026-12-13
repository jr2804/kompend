"""Context compaction for kompend agents, on ``pydantic_ai_harness.compaction``.

Rank-based, tiered stack. The capability ``build_fallback_compaction``
returns is a ``FallbackCompaction`` whose first tier is a growth-gated
``TieredCompaction`` — cheap zero-cost passes first (clear old tool
results, blank superseded file reads), an optional judge-ranked
``RelevanceCompaction`` pass, the ``SummarizingCompaction`` last — and
whose fallback tier is the zero-cost ``SlidingWindowCompaction``.

Why the fallback stays: the summarizer runs in a nested, toolless agent
that never gets an explicit retry budget (harness 0.64,
``_summarizing_compaction.py``), so it inherits ``ToolManager``'s default
of one retry; since it is fed a transcript of the run's own tool calls, a
small model imitates one, the single unknown-tool refusal is consumed, and
``UnexpectedModelBehavior`` escapes ``before_model_request`` and kills the
parent run (pydantic/pydantic-ai#12307). ``FallbackCompaction`` keeps that
from being fatal: when the summarizer cannot answer, the oldest messages
are dropped instead and the run continues. Only
``UnexpectedModelBehavior`` (retry exhaustion, unusable model behaviour)
falls through; provider and programming errors propagate unchanged.

Why the growth gate: a compaction that re-fires on a static large context
re-folds the same material every request and destroys the prompt-cache
prefix. ``GrowthGatedCompaction`` therefore runs the tiered stack only
when the context grew since the last compaction (tracked in
``_baseline_tokens``); a skipped gate is not an error, so the sliding
fallback stays reserved for genuine summarizer failures.

The ``sliding`` preset is the one exception, and it is still a
capability built here: ``build_sliding_compaction`` returns the zero-cost
``SlidingWindowCompaction`` with a *token* trigger (a fraction of the
window) and the message cap as a second bound, wrapped in
``GrowthGatedCompaction`` so the run's first user turn is pinned and an
unchanged context is not re-trimmed; every trim it performs is logged.
A message count alone cannot protect a token budget: a p863 vault set this
preset and the provider rejected one request at 90 154 actual tokens
against a 65 536-token window.

How the budget is derived (``usable_window_tokens``): a request does not own
the whole window — it also carries the answer reserve and the safety margin.
A trigger or a target is therefore a fraction of the *usable* window (window
minus answer reserve minus safety margin), not of the window itself: at
64 000 tokens the usable share is 50 688, at 1 000 000 tokens it is 911 808.
The formula is the contract; the 64 000-token case is only one instance of it.
Every bound kompend derives this way scales with the discovered window, so a
1M-context model gets a proportionally larger budget instead of a fixed one.

How the estimate is defended (``conservative_tokens``): the harness anchors
``estimate_context_tokens`` on the newest provider-reported usage, so most of
any history is measured exactly and only the messages after that anchor are
estimated. Those messages are the dense ones — tool returns, tables, retry
echoes — and the harness charges them 4 characters per token. Measured on the
p863 corpus (733 request tails) the true density is a median 3.86 chars per
token with a p01 of 2.65, so kompend passes its own callable at 2.5 chars per
token: 99.0% of measured tails come out at or above their real cost, and the
seven that do not are off by at most 1.27x, inside the trigger's headroom.
Every strategy kompend builds gets it, so a tier's trigger, its reclaim
accounting and its logged figures cannot disagree about how big the context
is.

NEVER-CROP reconciliation (``.agents/CODE.md``): compaction folds only
re-derivable conversation history. Source text never rides in prompts
alone — agents re-read it through their tools — so no source, chunk or
result set is dropped by this change. Load-bearing state survives
verbatim: the first user turn (which carries the run's task assignment)
is marked with the harness's pin contract before any tier runs, and every
shipped strategy re-injects pinned content; state kompend carries in deps
(``pinned_facts``, ``known_titles``, the extraction memory digest, the
plan) is re-rendered into each run's prompt and never depends on history.
The summarizer's instructions come from the doctrine template
(``compaction/doctrine.md.j2``), which spells out what must survive.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Final, NoReturn

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import (
    INVALID_JSON_KEY,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import AbstractModel, Model, ModelRequestContext
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_harness.compaction import (
    DEFAULT_CONTEXT_WINDOW,
    ClearToolResults,
    CompactionStrategy,
    DeduplicateFileReads,
    FallbackCompaction,
    RelevanceCompaction,
    SlidingWindowCompaction,
    SummarizingCompaction,
    SupportsFocus,
    TieredCompaction,
    estimate_context_tokens,
    estimate_message_tokens,
    estimate_token_count,
    is_pinned,
    pin,
    resolve_context_window,
)
from pydantic_core import ValidationError

from kompend.core.text.density import CONSERVATIVE_CHARS_PER_TOKEN, conservative_tokens
from kompend.core.utils.exceptions import LLMContextOverflowError
from kompend.llm.context_window import answer_reserve_tokens
from kompend.llm.request_budget import usable_window_tokens
from kompend.logging import get_logger

#: Sliding-window defaults (zero-cost, no LLM call). Owned here so the
#: ``sliding`` preset and the summarizer fallback cannot drift apart: the
#: fallback is defined as "do what the sliding preset does".
_SLIDING_MAX_MESSAGES: Final[int] = 100
_SLIDING_KEEP_MESSAGES: Final[int] = 50

#: Token trigger of the ``sliding`` preset: the fraction of the window at
#: which the trim runs. The estimate itself is now conservative (see
#: ``CONSERVATIVE_CHARS_PER_TOKEN``), so this headroom no longer carries the
#: whole error budget: it also absorbs the drift between what a server
#: advertises and what it enforces — one p863 server served 64 000 tokens,
#: enforced 65 536, and the run was configured for 128 000.
_SLIDING_COMPRESS_THRESHOLD: Final[float] = 0.8


#: Characters per token kompend assumes where the provider's own count is not
#: available. The number, the measurement behind it and the counting function
#: live in :mod:`kompend.core.text.density`, so the planner, the request-fit
#: guard and this estimator count in one unit: a request planned against the
#: window cannot arrive over it.

#: Share of the compaction trigger the fallback retains as message-content
#: tokens. Below 1.0 so the fallback actually reclaims room — a result still
#: above the trigger would compact again on every request.
_FALLBACK_KEEP_SHARE: Final[float] = 0.5

#: Tool-call/return pairs ``ClearToolResults`` leaves intact so the newest
#: reads stay reviewable by the model while only superseded content is
#: blanked.
_CLEAR_KEEP_PAIRS: Final[int] = 5

#: Default recent tail, in message-content tokens, the relevance judge may
#: never touch. Mirrors ``CompactionConfig.keep_tokens``.
_DEFAULT_KEEP_TOKENS: Final[int] = 8_000

#: Default token growth that re-arms the tiered stack. Mirrors
#: ``CompactionConfig.min_growth_tokens``.
_DEFAULT_MIN_GROWTH_TOKENS: Final[int] = 2_048

#: Default consecutive summarizer fallbacks before the trigger steps down.
#: Mirrors ``CompactionConfig.fallback_step_after``.
_FALLBACK_STEP_AFTER: Final[int] = 2

#: Default trigger multiplier applied once fallbacks turn consecutive.
#: Mirrors ``CompactionConfig.fallback_step_fraction``.
_FALLBACK_STEP_FRACTION: Final[float] = 0.9

#: Characters per token the harness assumes when it clamps a judge request
#: (``pydantic_ai_harness._message_text.CHARS_PER_TOKEN``). It is the
#: harness's *rendering* ratio, not a sizing one: kompend sizes with
#: :data:`~kompend.core.text.density.CONSERVATIVE_CHARS_PER_TOKEN` and converts
#: a token budget here, so a char-based harness bound is never mistaken for a
#: token budget.
_HARNESS_CHARS_PER_TOKEN: Final[float] = 4.0

#: Share of the judge's usable window one judge step may use; the task and the
#: recent-context clamp take an eighth each, so a judge request stays at three
#: quarters of the budget even when all three are full.
_JUDGE_STEP_SHARE: Final[int] = 2
_JUDGE_CONTEXT_SHARE: Final[int] = 8

#: Read-only tools whose result for identical arguments is identical, so an
#: earlier read is safely blanked once a later read of the same key exists.
#: Queues and writes are absent on purpose: their results differ per call.
#: Tool names are code identifiers shared with ``kompend.compilation``'s
#: tool builders, not prompt text.
_IDEMPOTENT_READ_TOOLS: Final[frozenset[str]] = frozenset(
    {
        "get_claim",  # verification
        "get_figures",  # query
        "get_group",  # distill
        "get_tables",  # query
        "list_known_titles",  # generation
        "list_pages",  # overview
        "list_sources",  # write
        "read_page",  # query / overview
        "read_related",  # write
        "read_segment",  # generation
        "read_source",  # write
        "read_source_window",  # generation
        "search_sources",  # generation / verification
        "search_wiki",  # query
    }
)

logger = get_logger(__name__)


@dataclass(frozen=True)
class _ClampOutcome:
    """What a clamp pass left behind, and what it says about the budget.

    ``messages`` is the surviving history, ``dropped`` names every oversized
    message that went (for one log line, not one line each), and ``pinned_over``
    records that the task assignment itself exceeds the trigger — the case no
    later trim can rescue.
    """

    messages: list[ModelMessage]
    """The history after the clamp."""

    dropped: list[str]
    """Role and size of each dropped message, e.g. ``request ~152215 token(s) [retry-feedback]``."""

    pinned_over: bool
    """Whether a pinned part alone exceeds the trigger."""

    request_over: bool = False
    """Whether the request being answered alone exceeds the clamp's budget.

    It is never dropped — dropping it answers a different question — so the
    caller must either re-plan the request or report a context overflow.
    """

    def merged_with(self, prior: _ClampOutcome) -> _ClampOutcome:
        """Fold an earlier clamp pass into this one, for a single log line.

        A wrapper clamps twice — before the strategy runs, so an un-fittable
        part cannot skew what the strategy keeps, and after it, so the
        guarantee holds whatever the strategy returned. Both passes feed one
        line, or the log would report two partial stories.
        """
        return _ClampOutcome(
            messages=self.messages,
            dropped=[*prior.dropped, *self.dropped],
            pinned_over=self.pinned_over or prior.pinned_over,
            request_over=self.request_over or prior.request_over,
        )


@dataclass
class GrowthGatedCompaction(AbstractCapability[AgentDepsT]):
    """Run the wrapped tiered stack only when the context grew.

    Compaction rewrites older messages, which invalidates the provider's
    prompt cache from the rewrite point onward. Re-firing on a static
    context would re-fold the same material on every request and pay that
    cache-write each time, reclaiming nothing. This wrapper tracks the
    token count after the last pass that was allowed through the gate
    (``_baseline_tokens``) and skips the wrapped strategy — returning the
    request context unchanged, raising nothing — until the history grew by
    ``min_growth_tokens`` since that pass. A skipped request never moves the
    baseline: growth accumulates across skips, so a history that gains less
    than the threshold per request still re-arms the stack once the total
    since the last pass reaches it. A skip is not an error, so a surrounding
    ``FallbackCompaction`` still reserves its fallback for genuine strategy
    failures.

    The wrapper marks the first user turn as pinned before delegating (see
    ``_pin_first_user_turn``), so the tiers and the sliding fallback keep
    the run's task assignment verbatim.
    """

    strategy: TieredCompaction[AgentDepsT]
    """The tiered stack to gate. Its own trigger decides when it would fire."""

    min_growth_tokens: int = _DEFAULT_MIN_GROWTH_TOKENS
    """Token growth since the last pass through the gate that re-arms the stack."""

    _baseline_tokens: int | None = field(default=None, repr=False, compare=False)
    """Estimated tokens after the last pass allowed through the gate.

    ``None`` means no pass has run yet, so the first request always passes.
    A skipped request leaves it alone so growth keeps accumulating.
    """

    tokenizer: Callable[[str], int] = field(default_factory=lambda: conservative_tokens)
    """Counts *text* for every estimate this gate compares.

    Both operands come from the same callable, so the growth this gate measures
    and the ``min_growth_tokens`` it compares against stay on one scale — the
    conservative one, not the harness's optimistic four-chars-per-token default.

    A factory, not a plain default: pyreorder orders module sections, so the
    formatter places ``conservative_tokens`` after the dataclasses. A plain
    default would evaluate the name while the class body runs, before the
    function exists, and the whole package would stop importing.
    """

    def with_focus(self, focus: str) -> GrowthGatedCompaction[AgentDepsT]:
        """Forward the focus to the wrapped stack's focus-capable tiers."""
        inner = self.strategy.with_focus(focus) if isinstance(self.strategy, SupportsFocus) else self.strategy
        focused: GrowthGatedCompaction[AgentDepsT] = GrowthGatedCompaction(
            strategy=inner,
            min_growth_tokens=self.min_growth_tokens,
            tokenizer=self.tokenizer,
        )
        focused._baseline_tokens = self._baseline_tokens
        return focused

    async def compact(
        self,
        messages: list[ModelMessage],
        ctx: RunContext[AgentDepsT],
    ) -> list[ModelMessage]:
        """Pin then gate — the path ``CompactOnRequest`` takes.

        The model's explicit request still passes the growth gate: a request
        made right after a fold would otherwise re-fold the same material and
        pay the cache-write twice for nothing.
        """
        pinned = _pin_first_user_turn(messages)
        if not self._gate_open(pinned):
            return pinned
        trigger = _tiered_target(self.strategy, ctx.model)
        window = _strategy_window(self.strategy, ctx.model)
        cap = _per_message_cap(window)
        before = _clamp_oversized(pinned, trigger, self.tokenizer, cap)
        compacted = await self.strategy.compact(before.messages, ctx)
        outcome = _clamp_oversized(compacted, trigger, self.tokenizer, cap).merged_with(before)
        outcome = _escalate(outcome, trigger, self.tokenizer, window=window)
        _warn_if_still_over(outcome, trigger, self.tokenizer, label="Context compaction", window=window)
        _reject_oversized_request(outcome, trigger, self.tokenizer, label="Context compaction")
        self._baseline_tokens = estimate_token_count(outcome.messages, self.tokenizer)
        return outcome.messages

    async def before_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Pin the task assignment, then gate the wrapped stack's trigger."""
        pinned = _pin_first_user_turn(list(ctx.messages))
        ctx.messages[:] = pinned
        if not self._gate_open(pinned):
            return request_context
        # The request's model, not the run's: the wrapped tiered stack resolves its
        # own escalation target from the request context's model, so a capability
        # that swaps in a smaller-window model must shrink the clamp budget too.
        trigger = _tiered_target(self.strategy, request_context.model)
        window = _strategy_window(self.strategy, request_context.model)
        cap = _per_message_cap(window)
        before = _clamp_oversized(pinned, trigger, self.tokenizer, cap)
        if before.dropped:
            ctx.messages[:] = before.messages
        request_context = await self.strategy.before_model_request(ctx, request_context)
        outcome = _clamp_oversized(list(ctx.messages), trigger, self.tokenizer, cap).merged_with(before)
        outcome = _escalate(outcome, trigger, self.tokenizer, window=window)
        if outcome.dropped:
            ctx.messages[:] = outcome.messages
            request_context = replace(request_context, messages=outcome.messages)
        _warn_if_still_over(outcome, trigger, self.tokenizer, label="Context compaction", window=window)
        _reject_oversized_request(outcome, trigger, self.tokenizer, label="Context compaction")
        self._baseline_tokens = estimate_context_tokens(outcome.messages, self.tokenizer)
        return request_context

    def _gate_open(self, pinned: list[ModelMessage]) -> bool:
        """Whether the context grew enough since the last pass through the gate.

        The growth is raw message text, not the anchored estimate: a rewrite
        moves the provider anchor the next response reports, so an anchored
        baseline can sit above the re-anchored history and keep the gate shut
        while new tool windows push the request past the window (run 3c7c9c7a).
        Raw text has one basis before and after a rewrite.
        """
        if self._baseline_tokens is None:
            return True
        growth = estimate_token_count(pinned, self.tokenizer) - self._baseline_tokens
        if growth < self.min_growth_tokens:
            logger.debug(
                "Compaction skipped: context grew %d token(s) since the last pass (< %d)",
                growth,
                self.min_growth_tokens,
            )
            return False
        return True


@dataclass
class _UsableTargetCompaction(TieredCompaction[AgentDepsT]):
    """``TieredCompaction`` whose target is a fraction of the *usable* window.

    The harness resolves ``target_fraction`` against the whole window, so a
    history at its target already asks for more than the window holds: the
    request also carries the answer reserve and the safety margin. This
    subclass resolves the same fraction against the usable window instead
    (window − answer reserve − safety margin), so the target holds at every
    window size — the formula, not the 64 000-token case, is the contract.
    """

    def _target(self, model: AbstractModel | str) -> int | None:
        """The absolute token target for *model*, or ``None`` for a realtime one."""
        fraction = self.target_fraction
        if fraction is None:
            return super()._target(model)
        window = self.context_window or resolve_context_window(model) or self.fallback_context_window
        return max(1, int(usable_window_tokens(window) * fraction))


@dataclass
class _UsableRelevanceCompaction(RelevanceCompaction[AgentDepsT]):
    """``RelevanceCompaction`` whose target is a fraction of the *usable* window.

    The relevance tier judges the history down to its own target; that target
    has to leave room for the answer and the safety margin exactly like the
    tiered stack's, or the judged history is still too big for the request.
    """

    def __post_init__(self) -> None:
        """Size the judge and summary bounds from the windows they run against.

        The harness defaults (2 000 judge-step tokens, 500 context tokens,
        30 000 summary-input tokens) are fixed guesses: a judge with a small
        window cannot hold them, and a summarizer with a small window cannot
        take a 30 000-token step. Both are therefore capped - never raised - by
        the usable budget of the window that will carry the request. A window
        that cannot be resolved keeps the harness default, which is documented
        to fit an 8 192-token input.
        """
        super().__post_init__()
        judge_window = resolve_context_window(self.model)
        if judge_window is not None:
            usable = usable_window_tokens(judge_window)
            self.judge_step_tokens = min(self.judge_step_tokens, _harness_tokens(usable // _JUDGE_STEP_SHARE))
            self.judge_context_tokens = min(self.judge_context_tokens, _harness_tokens(usable // _JUDGE_CONTEXT_SHARE))
        summarizer = self.summarizer
        if isinstance(summarizer, _LoggedSummarizingCompaction):
            count = summarizer.tokenizer or conservative_tokens
            static = count(summarizer.summary_prompt) + count(summarizer.instructions)
            available = usable_window_tokens(summarizer.window_for()) - static
            self.summary_input_tokens = min(self.summary_input_tokens, max(1, available))

    def _target(self, model: AbstractModel | str) -> int | None:
        """The size to compact down to for *model*, or ``None`` for a realtime one."""
        window = self.context_window or resolve_context_window(model) or self.fallback_context_window
        if self.target_fraction is not None:
            return max(1, int(usable_window_tokens(window) * self.target_fraction))
        if self.max_fraction is not None:
            return max(1, int(usable_window_tokens(window) * self.max_fraction) // 2)
        return super()._target(model)

    async def _summarize(self, ctx: Any, messages: list[ModelMessage], previous_summary: str | None) -> Any:
        """Refuse a summary write the summarizer's own window cannot hold.

        This tier writes its summary through the harness module function
        (``write_summary``), not through the summarizer's ``_summarize``, so the
        guard that refuses an oversized summarizer request never runs for it. It
        runs here instead, on exactly the messages that write would send; the
        refusal type is the one every caller treats as a failed attempt, so the
        tier is skipped and the run continues.
        """
        summarizer = self.summarizer
        if isinstance(summarizer, _LoggedSummarizingCompaction):
            refusal = summarizer._input_fit_refusal(messages, ctx)
            if refusal is not None:
                _raise_input_fit_refusal(refusal, window=summarizer._request_window(ctx))
        return await super()._summarize(ctx, messages, previous_summary=previous_summary)


@dataclass
class _GuardedSlidingCompaction(SlidingWindowCompaction):
    """The ``sliding`` preset: a token-triggered trim that keeps the task.

    ``SlidingWindowCompaction`` alone fires on a message count, which cannot
    protect a token budget: a long tool-call history reaches many times the
    window in far fewer than 100 messages. The p863 vault ran this preset and
    one request was rejected at 90 154 actual tokens against a 65 536-token
    window. This subclass adds the three halves of that fix:

    * **Token trigger.** ``max_fraction`` trims at a fraction of the
      request's window (``_SLIDING_COMPRESS_THRESHOLD``); the message count
      stays as a second, coarser bound.
    * **Pinned task assignment.** The first user turn is marked with the pin
      contract before the trim (``_pin_first_user_turn``), so the trimmed
      history keeps the run's task verbatim.
    * **A clamp.** A retained message that alone exceeds the trigger is
      dropped: it is an echo of a response the provider already counted, and
      trimming around it can never bring the request under budget. The p863
      tail held one 380 538-char retry-feedback part, so dropping every older
      message left the request at 90 154 actual tokens. The pinned task
      assignment and either half of a tool call/return pair are never dropped.
    * **A record.** Every trim logs kept/dropped messages and the token
      estimate before/after; a trim that reclaims nothing says so, and one
      line names both what the clamp dropped and the largest survivor, so a
      run log explains the ranking the provider saw. A tail that cannot
      shrink otherwise logs both lines on every request, so each says it
      once: the no-op warning once per streak (an effective trim re-arms
      it), the still-over line once per distinct (kept, largest) tail. Both lines hold one
      situation for many requests when the tail cannot shrink, so the
      no-op warning fires once per streak and the still-over line once per
      distinct ``(kept, largest)`` pair; repeats drop to debug.

    Every count this class compares comes from the one tokenizer it was
    built with - ``conservative_tokens`` by default, or the run's
    calibrated density when the caller supplies it - so the trigger, the
    recorded figures and ``keep_tokens`` all speak the same density
    instead of the harness's four characters-per-token default.

    ``min_growth_tokens`` gates repeats exactly as in
    ``GrowthGatedCompaction``: a trim normally lands the history far below
    the trigger, but a protected tail close to the trigger leaves it above,
    and re-trimming the same material every request would pay the prompt
    cache write for nothing.
    """

    protected_tools: frozenset[str] = frozenset()
    """Tool results the trim must put back (:func:`_restore_protected_results`)."""

    min_growth_tokens: int = _DEFAULT_MIN_GROWTH_TOKENS
    """Token growth since the last trim that lets the next one run."""

    _baseline_tokens: int | None = field(default=None, repr=False, compare=False)
    """Estimated tokens after the last trim; ``None`` until one ran."""

    _noop_streak: int = field(default=0, repr=False, compare=False)
    """Consecutive no-op trims; only the first of a streak warns."""

    _still_over_seen: set[tuple[int, int]] = field(default_factory=set, repr=False, compare=False)
    """(kept messages, largest survivor) tails already reported at warning level."""

    async def compact(
        self,
        messages: list[ModelMessage],
        ctx: RunContext[AgentDepsT],
    ) -> list[ModelMessage]:
        """Trim, clamp the tail, then record what was kept, what was dropped, and the cost."""
        trigger = self._trigger_tokens(ctx.model)
        window = self._window(ctx.model)
        cap = _per_message_cap(window)
        before = _clamp_oversized(messages, trigger, self.tokenizer, cap)
        # The trim is measured against the post-clamp list: a clamp drop charged
        # to the trim would misname the mechanism, and a clamp-only pass — where
        # the trim itself reclaimed nothing — must still hit the warning below.
        trim_from = len(before.messages)
        before_tokens = estimate_token_count(before.messages, self.tokenizer)
        compacted = await super().compact(before.messages, ctx)
        outcome = _clamp_oversized(compacted, trigger, self.tokenizer, cap).merged_with(before)
        compacted = outcome.messages
        after_tokens = estimate_token_count(compacted, self.tokenizer)
        dropped = trim_from - len(compacted)
        if dropped > 0:
            # Only an effective trim moves the baseline: a no-op trim rewrote
            # nothing, so the next request must be free to try again.
            self._baseline_tokens = after_tokens
            self._noop_streak = 0
            logger.info(
                "Sliding-window trim: dropped %d of %d message(s), kept %d; ~%d → ~%d token(s)",
                dropped,
                trim_from,
                len(compacted),
                before_tokens,
                after_tokens,
            )
        else:
            # The situation is the same until an effective trim lands, so the
            # warning fires once per streak; a repeat is the same fact and
            # drops to debug, keeping the run log readable.
            self._noop_streak += 1
            repeat = f" (repeat {self._noop_streak})" if self._noop_streak > 1 else ""
            log = logger.warning if self._noop_streak == 1 else logger.debug
            log(
                "Sliding-window trim reclaimed nothing%s: %d message(s); an estimated ~%d token(s) survive the %s-token tail",
                repeat,
                len(compacted),
                after_tokens,
                self.keep_tokens,
            )
        _warn_if_still_over(
            outcome,
            trigger,
            self.tokenizer,
            label="Sliding-window trim",
            seen=self._still_over_seen,
            window=window,
        )
        _reject_oversized_request(outcome, trigger, self.tokenizer, label="Sliding-window trim")
        return _restore_protected_results(messages, compacted, self.protected_tools)

    async def before_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Pin the task, apply the growth gate, then let the trim decide."""
        pinned = _pin_first_user_turn(list(ctx.messages))
        if pinned is not ctx.messages:
            ctx.messages[:] = pinned
        fraction = self.max_fraction
        if fraction is None:  # not the shape this build produces; stay passive
            return await super().before_model_request(ctx, request_context)
        window = self.context_window or resolve_context_window(request_context.model) or self.fallback_context_window
        trigger = max(1, int(usable_window_tokens(window) * fraction))
        tokens = estimate_context_tokens(
            pinned,
            self.tokenizer,
            model_request_parameters=request_context.model_request_parameters,
        )
        over_messages = self.max_messages is not None and len(pinned) > self.max_messages
        if tokens <= trigger and not over_messages:
            return request_context
        growth = estimate_token_count(pinned, self.tokenizer) - (self._baseline_tokens or 0)
        if self._baseline_tokens is not None and growth < self.min_growth_tokens:
            logger.debug(
                "Sliding-window trim skipped: history grew %d token(s) since the last trim (< %d)",
                growth,
                self.min_growth_tokens,
            )
            return request_context
        # The trim is driven here, not by the harness: the harness resolves its
        # own fraction against the whole window, while the budget this trim
        # protects is the usable window (window − answer reserve − safety).
        request_ctx = replace(ctx, model=request_context.model)
        compacted = await self.compact(list(ctx.messages), request_ctx)
        ctx.messages[:] = compacted
        return replace(request_context, messages=compacted)

    def _trigger_tokens(self, model: AbstractModel | str) -> int | None:
        """The token budget this trim compares against, ``None`` when it has none."""
        return _fraction_trigger(
            fraction=self.max_fraction,
            context_window=self.context_window,
            fallback_context_window=self.fallback_context_window,
            model=model,
        )

    def _window(self, model: AbstractModel | str) -> int:
        """The window this trim's fractions are resolved against."""
        return self.context_window or resolve_context_window(model) or self.fallback_context_window


@dataclass
class _ReportingGrowthGatedCompaction(GrowthGatedCompaction[AgentDepsT]):
    """``GrowthGatedCompaction`` that reports each pass to the fallback owner.

    The harness swallows the exception a chain entry raises when the next
    entry still succeeds, so the sliding fallback runs with no record of why
    the summarizer failed. This entry reports the outcome first — the
    exception, or ``None`` when the pass did not raise — and re-raises, so
    the harness still falls through to the next entry. Only the fallback
    owner decides what counts: it names failure kinds it would fall back on
    and ignores the rest, so an error that kills the run moves no counter.
    """

    on_entry_outcome: Callable[[Exception | None], None] | None = None
    """Outcome hook the fallback owner sets; ``None`` reports nowhere.

    The hook fires on a failure, and on a pass that actually folds the
    history (fewer estimated tokens afterwards). A pass that changes
    nothing — gated out, or the tiers already fitting — reports nothing,
    so an irrelevant pass neither moves the fallback streak nor breaks it.
    """

    def with_focus(self, focus: str) -> _ReportingGrowthGatedCompaction[AgentDepsT]:
        """Forward the focus, keeping the outcome hook."""
        refocused = super().with_focus(focus)
        return replace(self, strategy=refocused.strategy, _baseline_tokens=refocused._baseline_tokens)

    async def compact(
        self,
        messages: list[ModelMessage],
        ctx: RunContext[AgentDepsT],
    ) -> list[ModelMessage]:
        """Report a real outcome, then behave exactly like the gate."""
        try:
            compacted = await super().compact(messages, ctx)
        except Exception as exc:
            if self.on_entry_outcome is not None:
                self.on_entry_outcome(exc)
            raise
        if self.on_entry_outcome is not None and self._folded(messages, compacted):
            self.on_entry_outcome(None)
        return compacted

    def _folded(self, before: list[ModelMessage], after: list[ModelMessage]) -> bool:
        """Whether the pass reclaimed room: fewer estimated tokens afterwards."""
        if self.tokenizer is None:
            return after != before
        return estimate_context_tokens(after, self.tokenizer) < estimate_context_tokens(before, self.tokenizer)


@dataclass
class _PinningFallbackCompaction(FallbackCompaction):
    """``FallbackCompaction`` that pins the task assignment before the chain runs.

    The harness re-injects pinned parts from the *original* history after a
    chain entry succeeds (``_compact_pinned``), so the pin has to be on
    ``ctx.messages`` before the chain is entered — pinning inside a chain
    entry is invisible to that re-injection and the sliding fallback would
    drop the task assignment along with the trimmed history.

    The gate is kompend's own as well: the harness resolves its trigger
    against the whole window, while a request also carries the answer reserve
    and the safety margin. The chain therefore runs once the history passes
    ``(window − answer reserve − safety margin) x fraction`` — the budget the
    request actually has.

    The gated entry reports real outcomes: a failure the chain falls back on
    names its kind in the log and moves the consecutive-fallback streak, and
    once the streak reaches ``fallback_step_after`` the trigger steps down by
    ``fallback_step_fraction`` — a history the summarizer repeatedly fails on
    is systematically too big for it, so the trigger fires earlier while the
    history is still summarizable. A pass that folds the history breaks the
    streak and restores the base trigger; a pass that changes nothing leaves
    the streak alone.
    """

    protected_tools: frozenset[str] = frozenset()
    """Tool results every chain entry must leave behind (:func:`_restore_protected_results`)."""

    fallback_step_after: int = _FALLBACK_STEP_AFTER
    """Consecutive summarizer fallbacks before the trigger steps down."""

    fallback_step_fraction: float = _FALLBACK_STEP_FRACTION
    """Trigger multiplier applied once fallbacks turn consecutive."""

    _consecutive_fallbacks: int = field(default=0, init=False, repr=False, compare=False)
    """Summarizer fallbacks in a row; any non-fallback pass resets it."""

    async def before_model_request(
        self,
        ctx: RunContext[Any],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        pinned = _pin_first_user_turn(list(ctx.messages))
        if pinned is not ctx.messages:
            ctx.messages[:] = pinned
        trigger = _fraction_trigger(
            fraction=self._effective_fraction(),
            context_window=self.context_window,
            fallback_context_window=self.fallback_context_window,
            model=request_context.model,
        )
        if trigger is None:
            return request_context
        messages = list(ctx.messages)
        tokens = estimate_context_tokens(
            messages,
            self.tokenizer,
            model_request_parameters=request_context.model_request_parameters,
        )
        if tokens <= trigger:
            return request_context
        request_ctx = replace(ctx, model=request_context.model)
        compacted = _restore_protected_results(messages, await self._run_chain(messages, request_ctx), self.protected_tools)
        ctx.messages[:] = compacted
        return replace(request_context, messages=compacted)

    async def compact(self, messages: list[ModelMessage], ctx: RunContext[Any]) -> list[ModelMessage]:
        """Run the chain for an explicit fold, then put the protected results back.

        ``CompactOnRequest`` enters here rather than through
        :meth:`before_model_request`, so the working set needs the same
        guarantee on this path.
        """
        compacted = await super().compact(messages, ctx)
        return _restore_protected_results(list(messages), compacted, self.protected_tools)

    def _note_fallback(self, exc: Exception | None) -> None:
        """Record a gated-entry outcome: count consecutive fallbacks, name the cause.

        An exception the chain falls back on names its failure kind and moves
        the streak; a pass that folds the history breaks the streak and
        restores the base trigger. Anything else — an error outside
        ``fallback_on`` that kills the run, or a pass the hook never reports
        because nothing changed — leaves the streak alone.
        """
        if exc is not None and not isinstance(exc, self.fallback_on):
            return
        if exc is None:
            self._consecutive_fallbacks = 0
            return
        self._consecutive_fallbacks += 1
        streak = self._consecutive_fallbacks
        step_note = ""
        effective = self._effective_fraction()
        if streak >= self.fallback_step_after and effective is not None:
            step_note = f"; trigger stepped down to {effective:.2f} of usable"
        cause = exc.__cause__ or exc.__context__
        cause_note = f" (caused by {type(cause).__name__}: {cause})" if isinstance(cause, BaseException) else ""
        logger.warning(
            "Summarizer failed (%s: %s: %s%s); falling back to sliding-window trimming (%d consecutive fallback(s)%s)",
            _fallback_cause(exc),
            type(exc).__name__,
            exc,
            cause_note,
            streak,
            step_note,
        )

    def _effective_fraction(self) -> float | None:
        """The trigger fraction after consecutive fallbacks step it down.

        The base fraction until the streak reaches ``fallback_step_after``,
        then one step down by ``fallback_step_fraction`` — a single step, not
        a compounding one, so a stale streak cannot ratchet the trigger to
        zero; the next non-fallback pass restores the base.
        """
        if self.max_fraction is None:
            return None
        if self._consecutive_fallbacks >= self.fallback_step_after:
            return self.max_fraction * self.fallback_step_fraction
        return self.max_fraction

    async def _run_chain(self, messages: list[ModelMessage], ctx: RunContext[Any]) -> list[ModelMessage]:
        """Run the fallback chain and re-inject the pinned parts.

        ``_compact_pinned`` is the harness's own entry point for this: it runs
        the chain (a summary that does not shrink the history falls through to
        the next entry) and puts the pinned parts back. A renamed private API
        must fail loudly rather than silently skip the compaction.
        """
        compact_pinned = getattr(self, "_compact_pinned", None)
        if compact_pinned is None:
            raise AttributeError(
                f"{type(self).__name__} has no `_compact_pinned(messages, ctx, held)` method, so the "
                "fallback chain cannot run; the harness FallbackCompaction private API changed; "
                "update `_PinningFallbackCompaction` to match"
            )
        return await compact_pinned(messages, ctx, None)


class _LoggedSummarizingCompaction(SummarizingCompaction):
    """``SummarizingCompaction`` that logs its events and refuses an input the window cannot hold.

    The summarizing tier runs on a nested pydantic-ai agent the harness builds
    inside ``write_summary``, so kompend's pre-send input-fit gate
    (``require_input_fit`` in :mod:`kompend.agents.base.retries`) never sees
    that request. A transcript no clamp can shrink - one pinned turn larger than
    the window - would be sent and rejected by the provider: a wasted round
    trip, no summary, and only the harness's generic "skipped its tier" line.

    A transcript that is too large only because it holds many messages is not
    refused: it is summarized window by window and the summaries are merged, so
    the model history is folded without cropping. The refusal is reserved for a
    single message that alone exceeds the window, the one unit the summarizer
    cannot split; nothing is cropped - a summary that cannot be produced is no
    reason to lose text.
    """

    def window_for(self, model: Any = None) -> int:
        """The window a summarizer request on *model* has to fit.

        Defaults to the summarizer's own model - the one the harness uses when
        the summarizer names none. Callable without a run context so the
        relevance tier can size its summary input at construction time.
        """
        target = model if model is not None else self.model
        resolved = resolve_context_window(target) if target is not None else None
        return self.context_window or resolved or self.fallback_context_window

    # pydantic_ai_harness 0.62 hands ``_summarize`` a ``WrittenSummary``
    # record (``.text``/``.created_at``) instead of the plain ``str`` of
    # 0.61 - the return type follows whichever harness is installed.
    async def _summarize(self, messages: list[ModelMessage], ctx: Any, previous_summary: str | None = None) -> Any:
        refusal = self._input_fit_refusal(messages, ctx)
        if refusal is not None:
            windows = self._summary_windows(messages, ctx)
            if windows is None:
                _raise_input_fit_refusal(refusal, window=self._request_window(ctx))
            logger.info(
                "Context compression splitting %d message(s) into %d window(s) - no single message exceeds the window",
                len(messages),
                len(windows),
            )
            summaries: list[Any] = []
            for index, window in enumerate(windows, 1):
                summaries.append(await super()._summarize(window, ctx, previous_summary=None))
                text = summaries[-1] if isinstance(summaries[-1], str) else summaries[-1].text
                logger.info("Context compression window %d/%d produced %d-char summary", index, len(windows), len(text))
            joined = "\n\n".join(item if isinstance(item, str) else item.text for item in summaries)
            first = summaries[0]
            # A windowed summary is still one summary: keep the harness's
            # record type and timestamp when it returns one, so the caller's
            # WrittenSummary handling is unchanged.
            return joined if isinstance(first, str) else replace(first, text=joined)
        logger.info("Context compression starting: %d message(s)", len(messages))
        summary = await super()._summarize(messages, ctx, previous_summary=previous_summary)
        text = summary if isinstance(summary, str) else summary.text
        logger.info("Context compression produced %d-char summary", len(text))
        return summary

    def _summary_windows(self, messages: list[ModelMessage], ctx: Any) -> list[list[ModelMessage]] | None:
        """Split *messages* into windows the summarizer's own request can hold.

        The summarizer is a nested agent, so nothing upstream can split its
        input for it. When the whole transcript does not fit, the transcript
        is summarized window by window and the summaries are merged; no
        message is cropped. A single message larger than the window is the
        one case that cannot be split here - the message is the unit the
        caller pinned - so the existing refusal stands and the tier is
        skipped rather than sending a request the provider would reject.
        """
        window = self._request_window(ctx)
        budget = usable_window_tokens(window)
        count = self.tokenizer or conservative_tokens
        available = budget - count(self.summary_prompt) - count(self.instructions)
        if available <= 0:
            return None
        sizes = estimate_message_tokens(messages, count)
        windows: list[list[ModelMessage]] = []
        current: list[ModelMessage] = []
        used = 0
        for message, size in zip(messages, sizes, strict=True):
            if size > available:
                return None
            if current and used + size > available:
                windows.append(current)
                current = []
                used = 0
            current.append(message)
            used += size
        if current:
            windows.append(current)
        return windows if len(windows) > 1 else None

    def _request_window(self, ctx: Any) -> int:
        """The window the summarizer's own request has to fit."""
        return self.window_for(self.model if self.model is not None else ctx.model)

    def _input_fit_refusal(self, messages: list[ModelMessage], ctx: Any) -> str | None:
        """The refusal text when the summarizer's request cannot fit, else ``None``.

        Measures what ``write_summary`` sends: the transcript of *messages* - the
        harness renders user and assistant text whole and caps only tool
        returns, so the message estimate is the transcript's size - plus the
        prompt template and the summarizer's instructions. The budget is the
        *usable* window, the one the triggers and the clamp already measure
        against, because the summary itself needs room inside the request.
        """
        window = self._request_window(ctx)
        budget = usable_window_tokens(window)
        count = self.tokenizer or conservative_tokens
        tokens = estimate_context_tokens(messages, count) + count(self.summary_prompt) + count(self.instructions)
        if tokens <= budget:
            return None
        return (
            f"Context compression refused: the summarizer's own request is ~{tokens} token(s), above the "
            f"{budget} token(s) a {window}-token window leaves for a request (window minus the answer reserve "
            "and the safety margin). The tier runs on a nested agent, so the pre-send input-fit gate cannot "
            "see it; nothing was cropped and the tier is skipped. Split the oversized part upstream or raise "
            "the model's context window so a summary can be written."
        )


class _LoggedSlidingWindowCompaction(SlidingWindowCompaction):
    """``SlidingWindowCompaction`` that logs when it trims as a fallback.

    It only ever runs after the summarizer failed, so the warning is the
    record of that failure — the run continues, the context is degraded.
    """

    async def compact(self, messages: list[ModelMessage], ctx: RunContext[Any]) -> list[ModelMessage]:
        logger.warning("Falling back to sliding-window trimming of %d message(s)", len(messages))
        trigger = _fraction_trigger(
            fraction=self.max_fraction,
            context_window=self.context_window,
            fallback_context_window=self.fallback_context_window,
            model=ctx.model,
        )
        window = self.context_window or resolve_context_window(ctx.model) or self.fallback_context_window
        cap = _per_message_cap(window)
        before = _clamp_oversized(messages, trigger, self.tokenizer, cap)
        compacted = await super().compact(before.messages, ctx)
        outcome = _clamp_oversized(compacted, trigger, self.tokenizer, cap).merged_with(before)
        logger.warning("Sliding-window fallback kept %d of %d message(s)", len(outcome.messages), len(messages))
        _warn_if_still_over(outcome, trigger, self.tokenizer, label="Sliding-window fallback", window=window)
        _reject_oversized_request(outcome, trigger, self.tokenizer, label="Sliding-window fallback")
        return outcome.messages


def _harness_tokens(tokens: int) -> int:
    """Convert a real token budget to the harness's char-based clamp unit."""
    return max(1, int(tokens * CONSERVATIVE_CHARS_PER_TOKEN / _HARNESS_CHARS_PER_TOKEN))


def _raise_input_fit_refusal(refusal: str, *, window: int) -> NoReturn:
    """Log a request that cannot fit and fail the way every caller skips a summary.

    ``UnexpectedModelBehavior`` is the type the harness's compaction chain already
    treats as "this attempt failed, keep the history", so the tier is skipped and
    the run continues; the cause carries kompend's typed overflow (with the
    stated limit) for the fallback log. Raising ``LLMContextOverflowError``
    itself would escape the chain and kill the parent run.
    """
    logger.warning("%s", refusal)
    # The fallback log prints the exception and its cause, so they carry the
    # short reason; the warning above stays the record with both numbers.
    reason = "the summarizer's own request does not fit the window, so it was not sent"
    raise UnexpectedModelBehavior(reason) from LLMContextOverflowError(reason, stated_limit=window)


def _fallback_cause(exc: BaseException) -> str:
    """Name the failure kind behind a summarizer fallback.

    A timeout says the history - or the summarizer's answer - outgrew the
    time budget; an empty summary says the model answered nothing usable.
    The run cannot tell them apart from the bare ``UnexpectedModelBehavior``
    the harness raises, so the log names the kind the cause chain shows.
    An ``LLMContextOverflowError`` in the chain is kompend's own refusal: the
    summarizer's request could not fit, so it was never sent. Anything else is
    the model failing some other way, named by its type.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    empty = False
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, LLMContextOverflowError):
            return "input-does-not-fit"
        if isinstance(current, TimeoutError):
            return "timeout"
        if "empty" in str(current).lower():
            empty = True
        next_error = current.__cause__ or current.__context__
        current = next_error if isinstance(next_error, BaseException) else None
    if empty:
        return "empty-summary"
    return f"model-error:{type(exc).__name__}"


def _pin_first_user_turn(messages: Sequence[ModelMessage]) -> list[ModelMessage]:
    """Return *messages* with the first user turn marked pinned (idempotent).

    Uses the harness pin contract — model-invisible metadata, no content
    change — so every shipped strategy keeps that turn verbatim, the sliding
    fallback included. Only string user prompts are marked; structured
    content keeps its parts untouched (the strategies' own head protection
    still applies).
    """
    for index, message in enumerate(messages):
        if not (isinstance(message, ModelRequest) and any(isinstance(part, UserPromptPart) for part in message.parts)):
            continue
        parts = [
            pin(part.content) if isinstance(part, UserPromptPart) and not is_pinned(part) and isinstance(part.content, str) else part for part in message.parts
        ]
        if parts == list(message.parts):
            return list(messages)
        pinned = list(messages)
        pinned[index] = replace(message, parts=parts)
        return pinned
    return list(messages)


def build_fallback_compaction(
    *,
    context_window: int | None,
    compress_threshold: float,
    keep_messages: int,
    model: Any = None,
    judge: Model | None = None,
    keep_tokens: int | None = None,
    min_growth_tokens: int | None = None,
    fallback_step_after: int | None = None,
    fallback_step_fraction: float | None = None,
    instructions: str | None = None,
    tokenizer: Callable[[str], int] | None = None,
    protected_tools: frozenset[str] = frozenset(),
) -> FallbackCompaction:
    """Build the rank-based, tiered compaction capability kompend attaches.

    Tier order, cheap to expensive: zero-cost clearing of old tool
    results, zero-cost deduplication of superseded file reads, the optional
    judge-ranked ``RelevanceCompaction`` (only when *judge* is given), and
    the summarizer last. ``TieredCompaction`` re-measures between tiers and
    stops once the history fits, so the expensive tiers run only when the
    cheap passes cannot reclaim enough. The whole stack is wrapped in
    ``GrowthGatedCompaction`` (see its docstring) and backed by the
    zero-cost sliding window for summarizer failures (see the module
    docstring).

    Parameters
    ----------
    context_window:
        The model's input window; every trigger is a fraction of it.
    compress_threshold:
        Fraction of the *usable* window at which compaction runs (the window
        minus the answer reserve and the safety margin). The single
        fraction the whole stack derives from: tier target, judge trigger
        and fallback trigger all read it.
    keep_messages:
        How many recent messages survive a *successful* summary verbatim.
    model:
        The agent's model, reused for the summary so both run on the same
        failover chain.
    judge:
        Decision model that ranks steps keep/reduce/drop; ``None`` skips
        the relevance tier.
    keep_tokens:
        Recent tail the judge may never touch (``CompactionConfig.keep_tokens``).
    min_growth_tokens:
        Token growth that re-arms the tiered stack
        (``CompactionConfig.min_growth_tokens``).
    fallback_step_after:
        Consecutive summarizer fallbacks before the trigger steps down
        (``CompactionConfig.fallback_step_after``).
    fallback_step_fraction:
        Trigger multiplier applied once fallbacks turn consecutive
        (``CompactionConfig.fallback_step_fraction``).
    instructions:
        The summarizer's doctrine; ``None`` keeps the harness default.
    protected_tools:
        Tool names whose results no tier may lose. A stage names a result it
        cannot re-fetch (the generation concept batch) or one that is its
        sized working set (the windowed segment source); the clear tier skips
        them and :func:`_restore_protected_results` puts them back after a
        fold or a trim, because losing either makes the model re-read and
        spend the pass's request budget on recovery.
    """
    count = tokenizer or conservative_tokens
    summarizer = build_summarizing_compaction(
        context_window=context_window,
        compress_threshold=compress_threshold,
        keep_messages=keep_messages,
        model=model,
        instructions=instructions,
        tokenizer=count,
    )
    tiers: list[CompactionStrategy[Any]] = [
        ClearToolResults(
            max_fraction=compress_threshold,
            context_window=context_window,
            keep_pairs=_CLEAR_KEEP_PAIRS,
            exclude_tools=protected_tools,
            tokenizer=count,
        ),
        DeduplicateFileReads(
            file_key=_file_key,
            max_fraction=compress_threshold,
            context_window=context_window,
            tokenizer=count,
        ),
    ]
    if judge is not None:
        tiers.append(
            _UsableRelevanceCompaction(
                model=judge,
                summarizer=summarizer,
                max_fraction=compress_threshold,
                target_fraction=compress_threshold,
                context_window=context_window,
                keep_tokens=keep_tokens if keep_tokens is not None else _DEFAULT_KEEP_TOKENS,
                tokenizer=count,
            ),
        )
    tiers.append(summarizer)
    gated = _ReportingGrowthGatedCompaction(
        strategy=_UsableTargetCompaction(
            tiers=tiers,
            target_fraction=compress_threshold,
            context_window=context_window,
            tokenizer=count,
        ),
        min_growth_tokens=min_growth_tokens if min_growth_tokens is not None else _DEFAULT_MIN_GROWTH_TOKENS,
        tokenizer=count,
    )
    window = context_window or DEFAULT_CONTEXT_WINDOW
    capability = _PinningFallbackCompaction(
        protected_tools=protected_tools,
        fallback_chain=[
            gated,
            _LoggedSlidingWindowCompaction(
                max_fraction=compress_threshold,
                context_window=context_window,
                keep_tokens=int(usable_window_tokens(window) * compress_threshold * _FALLBACK_KEEP_SHARE),
                tokenizer=count,
            ),
        ],
        fallback_on=(UnexpectedModelBehavior,),
        max_fraction=compress_threshold,
        context_window=context_window,
        tokenizer=count,
        fallback_step_after=fallback_step_after if fallback_step_after is not None else _FALLBACK_STEP_AFTER,
        fallback_step_fraction=fallback_step_fraction if fallback_step_fraction is not None else _FALLBACK_STEP_FRACTION,
    )
    gated.on_entry_outcome = capability._note_fallback
    return capability


def build_sliding_compaction(
    *,
    context_window: int | None,
    compress_threshold: float,
    keep_messages: int,
    keep_tokens: int | None = None,
    min_growth_tokens: int | None = None,
    tokenizer: Callable[[str], int] | None = None,
    protected_tools: frozenset[str] = frozenset(),
) -> SlidingWindowCompaction:
    """Build the zero-cost ``sliding`` preset: a token-triggered trim.

    The trim keeps *message content* tokens, never a message count alone, and
    is gated so a history the tail cannot shrink is not re-trimmed on every
    request (see ``_GuardedSlidingCompaction``). Every trigger, tail and log
    figure it reports is counted with the supplied tokenizer, kompend's
    measured density floor by default, never the harness's four-chars-per-token
    default; the request-fit guard passes the run's calibrated density so
    the trim fires at the same price.

    Parameters
    ----------
    context_window:
        The model's input window; the trigger is a fraction of it.
    compress_threshold:
        Fraction of the *usable* window at which the trim runs. Well below 1.0: it
        absorbs a server that enforces a smaller window than kompend was
        configured for, so a trim that lands near the limit still arrives
        before the provider rejects.
    keep_messages:
        Messages retained when no token tail applies (``keep_tokens`` of 0).
        It also stays the *retention* default; the trigger cap is
        ``_SLIDING_MAX_MESSAGES``.
    keep_tokens:
        Recent-tail budget (``CompactionConfig.keep_tokens``). Capped at half
        the trigger, so a tail sized for a large window cannot exceed the
        budget of a small one and make the trim a no-op. ``0`` disables the
        token tail and retains *keep_messages* instead.
    min_growth_tokens:
        Token growth that re-arms the trim
        (``CompactionConfig.min_growth_tokens``).
    tokenizer:
        The one counter every trigger, tail and logged figure uses. ``None``
        keeps kompend's measured density floor; the request-fit guard passes
        the run's calibrated density so the trim fires at the same price.
    protected_tools:
        Tool names whose results the trim must put back afterwards, the same
        working set :func:`build_fallback_compaction` protects.
    """
    count = tokenizer or conservative_tokens
    window = context_window or DEFAULT_CONTEXT_WINDOW
    headroom = int(usable_window_tokens(window) * compress_threshold * _FALLBACK_KEEP_SHARE)
    tail = min(keep_tokens, headroom) if keep_tokens else 0
    return _GuardedSlidingCompaction(
        protected_tools=protected_tools,
        max_messages=_SLIDING_MAX_MESSAGES,
        max_fraction=compress_threshold,
        context_window=context_window,
        keep_messages=keep_messages,
        keep_tokens=tail or None,
        min_growth_tokens=min_growth_tokens if min_growth_tokens is not None else _DEFAULT_MIN_GROWTH_TOKENS,
        tokenizer=count,
    )


def _restore_protected_results(
    original: Sequence[ModelMessage],
    compacted: list[ModelMessage],
    tools: frozenset[str],
) -> list[ModelMessage]:
    """Put back the protected tool results that cannot be requested again.

    ``ClearToolResults`` is told to leave a stage's working set alone, but the
    tiers behind it fold or trim whole messages. Two kinds of result are in
    that set and only one of them survives a fold:

    * a **queue** result - ``fetch_concepts`` hands out the next batch and
      advances its cursor, so a fold loses it for good (run ddbe3efc: the batch
      fetched in the first step was folded away around step 30, and the pass
      died at its budget having written no page);
    * an **idempotent read** - ``read_segment(offset)`` names its next offset,
      so the model can re-issue the identical call and get the identical
      result. Restoring those is wrong: it re-inflates the folded history with
      the very material the fold removed, the fold can never reach its target,
      and the escalation is then forced to drop the summary (run c34f72d5:
      every pass restored ~30k tokens of windows, kept 3 messages at 47-56k
      against a 45.6k trigger, and deleted the summary 15 times in 39 minutes).

    A pair therefore comes back only when it has no stable read key and is
    really gone, and each pair returns as its own response/request couple so no
    single message aggregates several windows. The restored block sits right
    after the task assignment, which keeps the provider's alternation intact.
    """
    if not tools:
        return compacted
    pairs = _protected_pairs(original, tools)
    if not pairs:
        return compacted
    surviving_calls = [part for message in compacted for part in message.parts if isinstance(part, ToolCallPart)]
    surviving_call_ids = {part.tool_call_id for part in surviving_calls}
    surviving_return_ids = {part.tool_call_id for message in compacted for part in message.parts if isinstance(part, ToolReturnPart)}
    restored: list[ModelMessage] = []
    restored_parts = 0
    for call, ret in pairs:
        if _file_key(call) is not None:
            continue  # an idempotent read: the model can re-issue it, so a fold may drop it
        if call.tool_call_id in surviving_call_ids or ret.tool_call_id in surviving_return_ids:
            continue  # a surviving half is a pair the provider will accept; do not duplicate it
        restored.append(ModelResponse(parts=[call]))
        restored.append(ModelRequest(parts=[ret]))
        restored_parts += 2
    if not restored:
        return compacted
    index = _restore_index(compacted)
    logger.info(
        "Context compaction restored %d unprotected-to-refetch tool result(s) the tiers dropped",
        restored_parts // 2,
    )
    return [*compacted[:index], *restored, *compacted[index:]]


def _protected_pairs(messages: Sequence[ModelMessage], tools: frozenset[str]) -> list[tuple[ToolCallPart, ToolReturnPart]]:
    """The call/return pairs *tools* produced in *messages*, in call order."""
    calls: dict[str, ToolCallPart] = {}
    returns: dict[str, ToolReturnPart] = {}
    for message in messages:
        for part in message.parts:
            if isinstance(part, ToolCallPart) and part.tool_name in tools:
                calls.setdefault(part.tool_call_id, part)
            elif isinstance(part, ToolReturnPart) and part.tool_name in tools:
                returns.setdefault(part.tool_call_id, part)
    return [(calls[key], returns[key]) for key in calls if key in returns]


def _restore_index(messages: Sequence[ModelMessage]) -> int:
    """Where restored tool pairs go: after the task assignment, before a response."""
    index = 0
    for position, message in enumerate(messages):
        if isinstance(message, ModelRequest) and any(isinstance(part, UserPromptPart) for part in message.parts):
            index = position + 1
            break
    while index < len(messages) - 1 and not isinstance(messages[index], ModelResponse):
        index += 1
    return index


def build_summarizing_compaction(
    *,
    context_window: int | None,
    compress_threshold: float,
    keep_messages: int,
    model: Any = None,
    instructions: str | None = None,
    tokenizer: Callable[[str], int] | None = None,
) -> SummarizingCompaction:
    """Build the LLM compaction capability from kompend's config values.

    Parameters
    ----------
    context_window:
        The model's input window; the trigger is a fraction of it.
    compress_threshold:
        Fraction of the *usable* window at which compaction runs
        (``max_fraction``).
    keep_messages:
        How many recent messages survive compaction verbatim.
    model:
        The agent's model, reused for the summary so both run on the same
        failover chain.
    instructions:
        Doctrine for the summarizer agent; ``None`` keeps the harness
        default. kompend passes the rendered ``compaction/doctrine.md.j2``.
    tokenizer:
        The counter the summary's own trigger and input-fit bound use.
        ``None`` keeps kompend's measured density floor.
    """
    count = tokenizer or conservative_tokens
    if instructions is None:
        return _LoggedSummarizingCompaction(
            model=model,
            max_fraction=compress_threshold,
            keep_messages=keep_messages,
            context_window=context_window,
            tokenizer=count,
        )
    return _LoggedSummarizingCompaction(
        model=model,
        max_fraction=compress_threshold,
        keep_messages=keep_messages,
        context_window=context_window,
        instructions=instructions,
        tokenizer=count,
    )


def _fraction_trigger(
    *,
    fraction: float | None,
    context_window: int | None,
    fallback_context_window: int,
    model: AbstractModel | str,
) -> int | None:
    """Resolve a fractional trigger to tokens, or ``None`` when there is none.

    The fraction is a share of the *usable* window — the window minus the
    answer reserve and the safety margin — because a request also carries
    those two: a history at the whole window already asks for more than the
    window holds. Mirrors the harness's own resolution so kompend's clamp
    measures against exactly the budget the strategy measured against.
    """
    if fraction is None:
        return None
    window = context_window or resolve_context_window(model) or fallback_context_window
    return max(1, int(usable_window_tokens(window) * fraction))


def _tiered_target(strategy: Any, model: AbstractModel | str) -> int | None:
    """The token target a ``TieredCompaction`` escalates toward.

    Read through ``_target`` — the harness method the tiered stack itself
    calls — so the clamp cannot disagree with the escalation loop about the
    budget, and so a stack configured with an absolute target works too.
    ``None`` only ever means "realtime model, nothing to clamp against"; a
    strategy without the method is a changed harness contract, and raising
    beats silently disabling the clamp and the still-over warning.
    """
    target = getattr(strategy, "_target", None)
    if target is None:
        raise AttributeError(
            f"{type(strategy).__name__} has no `_target(model)` method, so the clamp cannot resolve its budget; "
            "the harness TieredCompaction private API changed; update `_tiered_target` to match"
        )
    resolved: int | None = target(model)
    return resolved


def _clamp_oversized(
    messages: list[ModelMessage],
    trigger: int | None,
    tokenizer: Callable[[str], int] | None,
    per_message_cap: int | None = None,
) -> _ClampOutcome:
    """Drop retained messages that alone exceed *trigger*; report what went.

    A message the provider already counted can be larger than the budget for
    the whole request. No amount of trimming around it makes the request fit,
    and re-sending it can only end in a provider 400 after minutes of upstream
    work — the p863 run sent one 380 538-char retry-feedback part inside a
    65 536-token window and was refused. Such a message is an echo of a
    response whose cost is already in that response's usage, so it is dropped
    rather than split: a truncated echo would still be sent as prompt text.

    *per_message_cap* is the second, tighter bound on **retained history**:
    it does not apply to the request being answered, whose size is owned by
    the request-fit planner. A history message above the cap can never be
    folded into the request, so it is dropped at the first pass that sees it.

    Three things are never dropped, because a request without them answers
    the wrong question:

    * the current request — the newest request carrying user text, whether or
      not a response follows it. If it alone exceeds the trigger the caller
      gets a typed overflow and re-plans the batch.
    * pinned messages — the task assignment first, then any later part the
      pin contract marks: every strategy re-injects each one, so the clamp
      may not drop them either. If one alone is over budget the request
      cannot be saved, and the caller says so loudly.
    * either half of a tool call/return pair - a provider rejects a return
      whose call is gone, so the pair outlives the budget instead.

    One exception to the pair rule: a turn whose returns all come from
    *idempotent reads* (``read_segment``, ``read_source_window``, ...) is
    dropped as a whole - the call message and its returns together. The model
    can re-issue the identical call for the identical text, so keeping a
    41k-token turn of parallel windows only makes the request unsendable
    (run 8b200b50: three messages at 64-80k against a 64k window, then the
    input-fit guard refused and the segment reset twice before the run died).
    """
    if trigger is None or not messages:
        return _ClampOutcome(messages, [], False)
    counts = estimate_message_tokens(messages, tokenizer)
    if len(counts) != len(messages):  # pragma: no cover - the harness pairs them
        return _ClampOutcome(messages, [], False)
    limit = trigger if per_message_cap is None else min(trigger, per_message_cap)
    oversized = [index for index, count in enumerate(counts) if count > limit]
    if not oversized:
        return _ClampOutcome(messages, [], False)
    protected = _protected_message_indexes(messages)
    request_index = _current_request_index(messages)
    droppable = _idempotent_turn_indexes(messages, oversized)
    dropped: list[str] = []
    survivors: list[ModelMessage] = []
    for index, message in enumerate(messages):
        if index in droppable:
            # Both halves of an idempotent turn go together: a dangling call
            # without its return is what the pair rule exists to prevent.
            dropped.append(_describe(message, counts[index]))
            continue
        if index not in oversized or index in protected:
            survivors.append(message)
            continue
        dropped.append(_describe(message, counts[index]))
    # The request being answered is protected from the drop, and the caller
    # is told it was over the cap: the tighter per-message cap is the history
    # budget, so a request above it is the condition the caller must re-plan
    # around. ``pinned_over`` answers a different question - the warning says
    # a pinned part alone exceeds the trigger and the request cannot be saved,
    # so only the trigger counts. A 45k-token first turn under a 64k window is
    # not unsavable just because the per-message cap is 16k (run 7f0c2b1b
    # warned exactly that for a request the provider answered).
    trigger_oversized = [index for index, count in enumerate(counts) if count > trigger]
    request_over = request_index is not None and request_index in oversized
    return _ClampOutcome(
        survivors,
        dropped,
        bool(_pinned_indexes(messages).intersection(trigger_oversized)),
        request_over=request_over,
    )


def _idempotent_turn_indexes(messages: Sequence[ModelMessage], oversized: list[int]) -> set[int]:
    """Messages of an oversized turn whose reads can simply be re-issued.

    A turn is a model response and the request answering it. When every tool
    call of that response is an idempotent read, the turn is reproducible: the
    model can ask again for the same text. Such a turn is the one exception to
    the pair rule in :func:`_clamp_oversized`, because keeping it can make the
    request unsendable while dropping it costs one repeatable call.

    Only a *fully* idempotent turn qualifies: one queue call
    (``fetch_concepts`` advances a cursor) makes the whole turn irreplaceable,
    and the pair rule keeps it.
    """
    drops: set[int] = set()
    for position, message in enumerate(messages):
        if not isinstance(message, ModelResponse):
            continue
        calls = [part for part in message.parts if isinstance(part, ToolCallPart)]
        if not calls or any(_file_key(call) is None for call in calls):
            continue
        answered = position + 1
        if answered >= len(messages) or not isinstance(messages[answered], ModelRequest):
            continue
        if not any(isinstance(part, ToolReturnPart) for part in messages[answered].parts):
            continue
        if position in oversized or answered in oversized:
            drops.update((position, answered))
    return drops


def _file_key(call: ToolCallPart) -> str | None:
    """Stable identity of an idempotent read tool call, else ``None``.

    The key includes the arguments, so windowed reads (``offset``) of the
    same source keep distinct results and only a true re-read of the same
    window is deduplicated. ``None`` also marks a call whose result cannot be
    requested again — a queue such as ``fetch_concepts`` — which the restore
    pass after a fold must put back.
    """
    if call.tool_name not in _IDEMPOTENT_READ_TOOLS:
        return None
    try:
        args = call.args_as_dict()
    except ValidationError:  # unparseable args cannot be identified safely
        return None
    if INVALID_JSON_KEY in args:  # the harness's marker for raw, unparsed args
        return None
    return f"{call.tool_name}:{sorted(args.items())!r}"


def _escalate(
    outcome: _ClampOutcome,
    target: int | None,
    tokenizer: Callable[[str], int] | None,
    *,
    window: int | None = None,
) -> _ClampOutcome:
    """Drop the turns the tiers could not shrink, and name every drop.

    The last resort of the compaction stack, and the *sendability* bound is
    its bound: the tiers drop or summarise whole messages, so a history that
    still exceeds the usable window after every tier ran needs a message to
    go. The compaction target is an optimisation point, not a limit, so a
    history that sits between the two keeps its summary — dropping it to reach
    the target deleted the fold's only record on every pass (run 9a57ec80:
    107 messages at ~45 987 tokens against a 45 619-token trigger, inside a
    50 688-token usable window, lost its summary). The drop is logged by name
    — role, size and part kinds — so a run log says which turn the escalation
    gave up.
    """
    floor = usable_window_tokens(window) if window else None
    if target is None:
        limit = floor
    elif floor is None:
        limit = target
    else:
        limit = max(target, floor)
    escalated = _drop_largest_to_target(outcome.messages, limit, tokenizer)
    if not escalated.dropped:
        return outcome
    logger.warning(
        "Compaction escalation: dropped %d message(s) the tiers could not shrink (%s)",
        len(escalated.dropped),
        "; ".join(escalated.dropped),
    )
    return escalated.merged_with(outcome)


def _drop_largest_to_target(
    messages: list[ModelMessage],
    target: int | None,
    tokenizer: Callable[[str], int] | None,
) -> _ClampOutcome:
    """Drop the largest droppable turns until the history fits *target*.

    The escalation the compaction tiers cannot do: they drop or summarise
    whole messages, so one message the summarizer cannot shrink leaves the
    history above its target no matter how many tiers ran. The p863 run
    reached that state — every tier ran and the history stayed at an
    estimated 101 849 tokens against a 57 600-token target, because one
    message was 50 502 tokens.

    A *turn* is a request and the response that answered it, so dropping one
    keeps the provider's alternation intact. The pinned task assignment, both
    halves of a tool call/return pair and the request being answered now are
    never dropped: a history without them answers the wrong question.
    """
    if target is None or not messages:
        return _ClampOutcome(list(messages), [], False)
    survivors = list(messages)
    protected = _protected_message_ids(survivors)
    dropped: list[str] = []
    while survivors and estimate_context_tokens(survivors, tokenizer) > target:
        counts = estimate_message_tokens(survivors, tokenizer)
        turn = _largest_droppable_turn(survivors, counts, protected)
        if turn is None:
            break
        for index in turn:
            dropped.append(_describe(survivors[index], counts[index]))
        removed = set(turn)
        survivors = [message for index, message in enumerate(survivors) if index not in removed]
    return _ClampOutcome(survivors, dropped, False)


def _protected_message_ids(messages: Sequence[ModelMessage]) -> set[int]:
    """Identities of :func:`_protected_message_indexes`, for iterative drops."""
    return {id(messages[index]) for index in _protected_message_indexes(messages)}


def _protected_message_indexes(messages: Sequence[ModelMessage]) -> set[int]:
    """The one protection set shared by the clamp and the escalation drop.

    Pinned parts (the task assignment first), both halves of every tool
    call/return pair, the last message and the request being answered now.
    A second list here is how the two passes drift: the clamp used to protect
    only pins and pairs while the escalation protected the last message, so
    the request being answered survived the tiers only to be dropped by the
    clamp.

    The last message and the request being answered are not the same one: a
    tail can end in a response (the model answered, the next request is not
    built yet) and a tail can end in a request that carries no user voice (a
    tool return, a retry prompt). Both are protected — a history that ends
    without a request answers a different question, and dropping the question
    loses it.
    """
    protected = _pinned_indexes(messages) | _paired_indexes(messages)
    if messages:
        protected.add(len(messages) - 1)
    request_index = _current_request_index(messages)
    if request_index is not None:
        protected.add(request_index)
    return protected


def _largest_droppable_turn(
    messages: Sequence[ModelMessage],
    counts: Sequence[int],
    protected: set[int],
) -> list[int] | None:
    """Indexes of the largest turn that may be dropped, or ``None``.

    A turn is a request together with the response that answered it, so the
    provider's request/response alternation survives the drop. A turn holding
    a protected message is not droppable at all.
    """
    turns = _turns(messages)
    best: list[int] | None = None
    best_size = 0
    for turn in turns:
        if any(id(messages[index]) in protected for index in turn):
            continue
        size = sum(counts[index] for index in turn)
        if size > best_size:
            best, best_size = turn, size
    return best


def _turns(messages: Sequence[ModelMessage]) -> list[list[int]]:
    """Group the messages into turns: a request and the response answering it."""
    turns: list[list[int]] = []
    current: list[int] = []
    for index, message in enumerate(messages):
        if isinstance(message, ModelRequest) and current:
            turns.append(current)
            current = []
        current.append(index)
        if isinstance(message, ModelResponse) and current:
            turns.append(current)
            current = []
    if current:
        turns.append(current)
    return turns


def _per_message_cap(window: int) -> int:
    """The largest a single message may be before it leaves the history.

    Twice the answer reserve — the window's own history budget. It scales
    with the discovered window, so a 1M-context model allows a proportionally
    larger message than a 64k one; the number is never fixed.
    """
    return 2 * answer_reserve_tokens(window)


def _strategy_window(strategy: Any, model: AbstractModel | str) -> int:
    """The window a strategy resolves its fractions against."""
    window = getattr(strategy, "context_window", None)
    if window:
        return int(window)
    resolved = resolve_context_window(model)
    if resolved:
        return int(resolved)
    return int(getattr(strategy, "fallback_context_window", DEFAULT_CONTEXT_WINDOW))


def _paired_indexes(messages: Sequence[ModelMessage]) -> set[int]:
    """Indexes of messages on either side of a tool call/return pair.

    A return whose call was dropped is rejected by the provider, so the pair
    is kept whole rather than half-dropped. Call ids are only unique within a
    run, and a provider may reuse one, so a return is matched to the nearest
    preceding call.
    """
    calls: dict[str, int] = {}
    pairs: set[int] = set()
    for index, message in enumerate(messages):
        if isinstance(message, ModelResponse):
            for part in message.parts:
                if isinstance(part, ToolCallPart) and part.tool_call_id:
                    calls[part.tool_call_id] = index
            continue
        for part in message.parts:
            tool_call_id = getattr(part, "tool_call_id", None)
            call_index = calls.get(tool_call_id) if isinstance(tool_call_id, str) else None
            if call_index is not None:
                pairs.update((call_index, index))
    return pairs


def _describe(message: ModelMessage, tokens: int) -> str:
    """Name a dropped message by role and size, for the trim's log line."""
    role = "response" if isinstance(message, ModelResponse) else "request"
    kinds = ",".join(sorted({part.part_kind for part in message.parts}))
    return f"{role} ~{tokens} token(s) [{kinds}]"


def _warn_if_still_over(
    outcome: _ClampOutcome,
    trigger: int | None,
    tokenizer: Callable[[str], int] | None,
    *,
    label: str,
    seen: set[tuple[int, int]] | None = None,
    window: int | None = None,
) -> None:
    """One line naming what the clamp dropped and the largest survivor.

    Two facts belong together because either alone misleads: a trim that
    dropped the oversized part and now fits is a success, while one that kept
    it is a request about to be refused, and only the pair says which happened.
    The largest survivor is also the number to look at when the request is
    still over budget - the tail is what it is - so the line keeps the wording
    an operator greps for and takes the severity that matches the outcome.

    Severity follows *window*, the sendability limit, not *trigger*, the
    compaction target: a history that missed the target but still fits the
    window is compacted as far as the tiers can go and is sent as it is, so
    that line is informational. Only a request the window cannot hold is a
    warning, and a pinned part in that state is the one case no later trim can
    rescue - it is kept, and the line says the request cannot be saved rather
    than implying another pass would help.

    A request whose tail cannot shrink logs this line every turn, so
    *seen* dedupes it: a tail described by the same kept count and largest
    survivor reports once at warning level and exact repeats at debug, and
    only a changed tail warns again.
    """
    if trigger is None:
        return
    counts = estimate_message_tokens(outcome.messages, tokenizer)
    largest = max(counts, default=0)
    estimated = estimate_context_tokens(outcome.messages, tokenizer)
    over = estimated > trigger
    over_window = window is not None and estimated > window
    if not outcome.dropped and not over:
        return
    clamp = ""
    if outcome.dropped:
        clamp = f"dropped the oversized part(s) no trim could fit ({'; '.join(outcome.dropped)}); "
    if outcome.pinned_over and over_window:
        verdict = "a pinned part alone exceeds the window, so this request cannot be saved"
    elif outcome.pinned_over:
        verdict = "a pinned part sits above the compaction target; the request still fits the window"
    elif outcome.request_over:
        verdict = "the current request alone is over budget; it is protected, so re-plan it"
    elif over:
        verdict = "the retained tail cannot reclaim more"
    else:
        verdict = "it fits now"
    unsendable = over_window if window is not None else over
    emit = logger.warning if unsendable else logger.info
    if seen is not None:
        signature = (len(outcome.messages), largest)
        if signature in seen:
            emit = logger.debug
        else:
            seen.add(signature)
    emit(
        "%s %skept %d message(s) at ~%d token(s) against an estimated trigger of %d token(s) (largest ~%d token(s)); %s",
        label,
        clamp,
        len(outcome.messages),
        estimated,
        trigger,
        largest,
        verdict,
    )


def _reject_oversized_request(
    outcome: _ClampOutcome,
    trigger: int | None,
    tokenizer: Callable[[str], int] | None,
    *,
    label: str,
) -> None:
    """Fail as a context overflow when the request itself cannot fit.

    The clamp protects the request being answered: dropping it answers a
    different question, which is how the pyvas run turned an oversized batch
    into a framework history-shape error instead of a re-planned batch. The
    budget for the request is the request-fit trigger, not the tighter
    per-message cap — that cap governs retained history only. A pinned
    assignment is the caller's own work and is reported, not raised: only an
    unpinned request that alone exceeds the trigger can be split by the
    caller, so that is the case that becomes a typed failure the extraction
    stage can catch and re-plan from.
    """
    if trigger is None or not outcome.request_over:
        return
    request_index = _current_request_index(outcome.messages)
    if request_index is None or request_index in _pinned_indexes(outcome.messages):
        return
    counts = estimate_message_tokens(outcome.messages, tokenizer)
    if request_index >= len(counts) or counts[request_index] <= trigger:
        return
    raise LLMContextOverflowError(
        f"{label}: the current request alone exceeds the available context size ({trigger} tokens); "
        "it is protected from the clamp, so split the request instead of dropping it",
        stated_limit=trigger,
    )


def _current_request_index(messages: Sequence[ModelMessage]) -> int | None:
    """Index of the request being answered, not merely the last message.

    A run's tail can end in a response (a tool round, or a staged reply), so
    the request it is answering is the newest request carrying user voice.
    A request made only of tool returns is the tool round's own history, not
    the question the run is answering — but when the history holds no
    question at all, the tail's request is the one being sent.
    """
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, ModelRequest) and any(isinstance(part, UserPromptPart) for part in message.parts):
            return index
    if messages and isinstance(messages[-1], ModelRequest):
        return len(messages) - 1
    return None


def _pinned_indexes(messages: Sequence[ModelMessage]) -> set[int]:
    """Indexes of every message holding a pinned part, not just the first.

    The harness pin contract (``reinject_pinned``) protects each pinned
    part, so a clamp that spared only the first would drop a later pin the
    strategies would faithfully re-inject.
    """
    return {index for index, message in enumerate(messages) if isinstance(message, ModelRequest) and any(is_pinned(part) for part in message.parts)}

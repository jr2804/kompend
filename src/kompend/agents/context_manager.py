"""Context compaction for kompend agents on pydantic-ai's native compaction hooks.

pydantic-ai's core decides when to compact through ``CompactionThreshold`` and
requests strategies in their ``compact_history`` hook; ``process_history`` keeps
the first user turn pinned before every request. kompend supplies only its own
budget invariants on top of the harness strategies:

- triggers and targets are fractions of the *usable* window
  (``usable_window_tokens`` = window minus answer reserve minus safety margin);
- a growth gate avoids re-folding an unchanged context (prompt-cache stability);
- the summarizer folds an oversized transcript window by window and refuses only
  when a single message alone exceeds its window (nothing is cropped);
- after a fold or trim, queue tool results the model cannot re-fetch are restored,
  the first user turn and every pinned part stay verbatim, and every log figure
  uses kompend's calibrated/conservative tokenizer.

``CompactionResult`` post-pass edits always keep the result's ``CompactionPart``
object itself in ``messages`` and return ``kept_from=None`` so pydantic-ai core
computes and validates the kept tail.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Final, NoReturn, override

from pydantic_ai.capabilities import (
    AbstractCapability,
    CompactionRequest,
    CompactionResult,
    CompactionThreshold,
)
from pydantic_ai.exceptions import (
    FallbackExceptionGroup,
    ModelAPIError,
    UnexpectedModelBehavior,
)
from pydantic_ai.messages import (
    INVALID_JSON_KEY,
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,  # noqa: E402
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai_harness.compaction import (
    DEFAULT_CONTEXT_WINDOW,
    ClearToolResults,
    DeduplicateFileReads,
    SlidingWindowCompaction,
    SummarizingCompaction,
    TieredCompaction,
    estimate_context_tokens,
    estimate_message_tokens,
    estimate_token_count,
    is_pinned,
    pin,
    resolve_context_window,
)
from pydantic_core import ValidationError

from kompend.core.text.density import conservative_tokens
from kompend.core.utils.exceptions import LLMContextOverflowError
from kompend.llm.context_window import answer_reserve_tokens
from kompend.llm.request_budget import usable_window_tokens
from kompend.llm.usage import UsageTracker
from kompend.logging import get_logger

#: Sliding-window defaults (zero-cost, no LLM call).
_SLIDING_MAX_MESSAGES: Final[int] = 100
_SLIDING_KEEP_MESSAGES: Final[int] = 50

#: Token trigger of the ``sliding`` preset, as a fraction of the usable window.
_SLIDING_COMPRESS_THRESHOLD: Final[float] = 0.8

#: Share of the compaction trigger the fallback tail retains.
_FALLBACK_KEEP_SHARE: Final[float] = 0.5

#: Tool-call/return pairs ``ClearToolResults`` leaves intact.
_CLEAR_KEEP_PAIRS: Final[int] = 5

#: Default recent tail, in message-content tokens, the relevance judge keeps.
_DEFAULT_KEEP_TOKENS: Final[int] = 8_000

#: Default token growth that re-arms the compaction stack.
_DEFAULT_MIN_GROWTH_TOKENS: Final[int] = 2_048

#: Defaults mirroring ``CompactionConfig`` for consecutive summarizer fallbacks.
_FALLBACK_STEP_AFTER: Final[int] = 2
_FALLBACK_STEP_FRACTION: Final[float] = 0.9

#: Characters per token the harness uses when rendering char-based bounds.
_HARNESS_CHARS_PER_TOKEN: Final[float] = 4.0

#: Reasons that bypass the growth gate (explicit or overflow-driven compaction).
_UNGATED_REASONS: Final[frozenset[str]] = frozenset({"context_overflow", "manual"})

#: Exceptions that make the stack fall back to the sliding trim.
_FALLBACK_ON: Final[tuple[type[Exception], ...]] = (
    UnexpectedModelBehavior,
    FallbackExceptionGroup,
    ModelAPIError,
)

#: Read-only tools whose result for identical arguments is reproducible.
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
    """What a clamp pass left behind and what it dropped (for one log line)."""

    messages: list[ModelMessage]
    dropped: list[str]
    pinned_over: bool
    request_over: bool = False

    def merged_with(self, prior: _ClampOutcome) -> _ClampOutcome:
        """Fold an earlier pass into this one."""
        return _ClampOutcome(
            messages=self.messages,
            dropped=[*prior.dropped, *self.dropped],
            pinned_over=self.pinned_over or prior.pinned_over,
            request_over=self.request_over or prior.request_over,
        )


@dataclass
class GrowthGatedCompaction(AbstractCapability[AgentDepsT]):
    """Run the wrapped compaction capability only when history grew.

    Implements pydantic-ai's ``process_history`` (pins the first user turn) and
    ``compact_history`` (gates, runs the strategy, falls back to ``fallback``
    on ``fallback_on``, then applies the protected-results restore and the
    post-clamp). When ``threshold`` is attached, consecutive fallbacks step its
    token trigger down once by ``fallback_step_fraction`` until a fold succeeds.
    """

    strategy: AbstractCapability[AgentDepsT]
    min_growth_tokens: int = _DEFAULT_MIN_GROWTH_TOKENS
    context_window: int | None = None
    trigger_tokens: int | None = None
    fallback: AbstractCapability[AgentDepsT] | None = None
    fallback_on: tuple[type[Exception], ...] = _FALLBACK_ON
    fallback_step_after: int = _FALLBACK_STEP_AFTER
    fallback_step_fraction: float = _FALLBACK_STEP_FRACTION
    protected_tools: frozenset[str] = frozenset()
    tokenizer: Callable[[str], int] = field(default_factory=lambda: conservative_tokens)
    #: Token account the fired-fold counter rides; ``None`` only counts logs.
    usage_tracker: UsageTracker | None = None
    threshold: CompactionThreshold | None = field(default=None, kw_only=True)

    _base_threshold_tokens: int | None = field(default=None, init=False, repr=False, compare=False)
    _baseline_tokens: int | None = field(default=None, init=False, repr=False, compare=False)
    _consecutive_fallbacks: int = field(default=0, init=False, repr=False, compare=False)
    _still_over_seen: set[tuple[int, int]] = field(default_factory=set, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.threshold is None and self.trigger_tokens is not None:
            self.threshold = CompactionThreshold(tokens=self.trigger_tokens)
        self._base_threshold_tokens = self.threshold.tokens if self.threshold is not None else self.trigger_tokens

    @override
    async def process_history(self, ctx: RunContext[AgentDepsT], messages: list[ModelMessage]) -> list[ModelMessage]:
        """Pin the first user turn persistently before each model request."""
        del ctx
        return _pin_first_user_turn(messages)

    async def compact_history(self, ctx: RunContext[AgentDepsT], request: CompactionRequest) -> CompactionResult | None:
        """Pin, gate, delegate (with optional sliding fallback), then clamp and restore."""
        pinned = _pin_first_user_turn(request.messages)
        current = replace(request, messages=pinned) if pinned != request.messages else request
        window = self._window(request)
        trigger = self._trigger_tokens(request)

        if current.reason not in _UNGATED_REASONS and not self._gate_open(pinned):
            return None

        before_tokens = estimate_token_count(pinned, self.tokenizer)
        used_fallback = False
        try:
            result = await self.strategy.compact_history(ctx, current)
        except self.fallback_on as exc:
            if self.fallback is None:
                raise
            self._note_fallback(exc)
            used_fallback = True
            result = await self.fallback.compact_history(ctx, current)

        if result is None:
            return None

        restored = _restore_protected_results(current.messages, list(result.messages), self.protected_tools)
        outcome = _clamp_oversized(restored, trigger, self.tokenizer, _per_message_cap(window), part=result.part)
        outcome = _escalate(outcome, trigger, self.tokenizer, window=window, part=result.part)
        _warn_if_still_over(
            outcome,
            window,
            self.tokenizer,
            label="Context compaction",
            seen=self._still_over_seen,
        )

        after_tokens = estimate_token_count(outcome.messages, self.tokenizer)
        folded = after_tokens < before_tokens
        if folded:
            if self.usage_tracker is not None:
                self.usage_tracker.record_compaction()
            logger.info(
                "Context compaction fired (%s): %d -> %d token(s).",
                request.reason,
                before_tokens,
                after_tokens,
            )
        if not used_fallback and (folded or result is not None):
            self._consecutive_fallbacks = 0
            if self.threshold is not None and self._base_threshold_tokens is not None:
                self.threshold.tokens = self._base_threshold_tokens
        self._baseline_tokens = after_tokens
        return replace(result, messages=outcome.messages, kept_from=None)

    def _window(self, request: CompactionRequest) -> int:
        """Window this compaction resolves its budgets against."""
        return self.context_window or resolve_context_window(request.conversation_request.model) or DEFAULT_CONTEXT_WINDOW

    def _trigger_tokens(self, request: CompactionRequest) -> int | None:
        """Absolute trigger in tokens when configured, else ``None``."""
        del request
        return self.trigger_tokens

    def _gate_open(self, messages: Sequence[ModelMessage]) -> bool:
        """Whether history grew by at least ``min_growth_tokens`` since the last fold."""
        if self._baseline_tokens is None:
            return True
        growth = estimate_token_count(messages, self.tokenizer) - self._baseline_tokens
        if growth < self.min_growth_tokens:
            logger.debug(
                "Compaction skipped: context grew %d token(s) since last pass (< %d)",
                growth,
                self.min_growth_tokens,
            )
            return False
        return True

    def _note_fallback(self, exc: BaseException) -> None:
        """Log a summarizer failure and apply the configured trigger step-down."""
        self._consecutive_fallbacks += 1
        step_note = ""
        if self._consecutive_fallbacks >= self.fallback_step_after and self.threshold is not None and self._base_threshold_tokens is not None:
            stepped = max(1, int(self._base_threshold_tokens * self.fallback_step_fraction))
            self.threshold.tokens = min(self.threshold.tokens or stepped, stepped)
            step_note = f"; trigger stepped down to {stepped} tokens"
        cause = exc.__cause__ or exc.__context__
        cause_note = f" (caused by {type(cause).__name__}: {cause})" if isinstance(cause, BaseException) else ""
        logger.warning(
            "Compaction strategy failed (%s: %s%s); trying fallback (%d consecutive fallback(s)%s)",
            type(exc).__name__,
            exc,
            cause_note,
            self._consecutive_fallbacks,
            step_note,
        )


@dataclass
class _WindowedSummarizingCompaction(SummarizingCompaction[AgentDepsT]):
    """``SummarizingCompaction`` that windows an oversized transcript.

    The summarizer runs on a nested agent the pre-send input-fit gate cannot
    see. When the transcript plus prompt exceeds the summarizer's usable window,
    it is summarized window by window and the summaries are joined verbatim; a
    single message that alone exceeds the window is refused via
    ``UnexpectedModelBehavior`` so the caller's next compaction tier handles it.
    """

    window_tokens: int | None = field(default=None, kw_only=True)

    def window_for(self, model: Any = None) -> int:
        """Window a summarizer request on *model* (or the summarizer's own model) runs against."""
        target = model if model is not None else self.model
        resolved = resolve_context_window(target) if target is not None else None
        return self.window_tokens or resolved or DEFAULT_CONTEXT_WINDOW

    async def _summarize(
        self,
        messages: list[ModelMessage],
        ctx: RunContext[Any],
        *,
        previous_summary: str | None = None,
        inherited_settings: dict[str, object] | None = None,
        focus: str | None = None,
    ) -> Any:
        """Summarize directly, or split into windows first when over the window."""
        refusal = self._input_fit_refusal(messages, ctx)
        if refusal is not None:
            windows = self._summary_windows(messages, ctx)
            if windows is None:
                _raise_input_fit_refusal(refusal, window=self._request_window(ctx))
            logger.info(
                "Context compression splitting %d message(s) into %d window(s)",
                len(messages),
                len(windows),
            )
            summaries: list[Any] = []
            for index, window in enumerate(windows, 1):
                summaries.append(
                    await super()._summarize(
                        window,
                        ctx,
                        previous_summary=None,
                        inherited_settings=inherited_settings,
                        focus=focus,
                    )
                )
                text = summaries[-1] if isinstance(summaries[-1], str) else summaries[-1].text
                logger.info("Context compression window %d/%d produced %d-char summary", index, len(windows), len(text))
            joined = "\n\n".join(item if isinstance(item, str) else item.text for item in summaries)
            first = summaries[0]
            return joined if isinstance(first, str) else replace(first, text=joined)
        logger.info("Context compression starting: %d message(s)", len(messages))
        summary = await super()._summarize(
            messages,
            ctx,
            previous_summary=previous_summary,
            inherited_settings=inherited_settings,
            focus=focus,
        )
        text = summary if isinstance(summary, str) else summary.text
        logger.info("Context compression produced %d-char summary", len(text))
        return summary

    def _summary_windows(self, messages: list[ModelMessage], ctx: Any) -> list[list[ModelMessage]] | None:
        """Split *messages* into windows that fit, or ``None`` if a single one never fits."""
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
        """Window the summarizer's own model has to fit."""
        return self.window_for(self.model if self.model is not None else ctx.model)

    def _input_fit_refusal(self, messages: list[ModelMessage], ctx: Any) -> str | None:
        """Why the summarizer request does not fit, or ``None`` when it fits."""
        window = self._request_window(ctx)
        budget = usable_window_tokens(window)
        count = self.tokenizer or conservative_tokens
        tokens = estimate_context_tokens(messages, count) + count(self.summary_prompt) + count(self.instructions)
        if tokens <= budget:
            return None
        return (
            f"Context compression refused: the summarizer's request is ~{tokens} token(s), above the "
            f"{budget} token(s) usable in a {window}-token window; nothing was cropped and the summarizer tier is skipped"
        )


def _raise_input_fit_refusal(refusal: str, *, window: int) -> NoReturn:
    """Raise ``UnexpectedModelBehavior`` with a typed overflow cause so the tier skips."""
    logger.warning("%s", refusal)
    reason = "summarizer input exceeds the model context window"
    raise UnexpectedModelBehavior(reason) from LLMContextOverflowError(reason, stated_limit=window)


def build_compaction_threshold(
    *,
    context_window: int | None,
    compress_threshold: float,
) -> CompactionThreshold:
    """Native trigger capability for a fraction of kompend's usable window."""
    window = context_window or DEFAULT_CONTEXT_WINDOW
    tokens = max(1, int(usable_window_tokens(window) * compress_threshold))
    return CompactionThreshold(tokens=tokens, context_window=context_window)


def build_fallback_compaction(
    *,
    context_window: int | None,
    compress_threshold: float,
    keep_messages: int,
    model: Any = None,
    keep_tokens: int | None = None,
    min_growth_tokens: int | None = None,
    fallback_step_after: int | None = None,
    fallback_step_fraction: float | None = None,
    instructions: str | None = None,
    tokenizer: Callable[[str], int] | None = None,
    protected_tools: frozenset[str] = frozenset(),
    usage_tracker: UsageTracker | None = None,
) -> GrowthGatedCompaction[AgentDepsT]:
    """Build the tiered stack (clear, deduplicate, optional relevance, summarize) with sliding fallback."""
    count = tokenizer or conservative_tokens
    window = context_window or DEFAULT_CONTEXT_WINDOW
    target_tokens = max(1, int(usable_window_tokens(window) * compress_threshold))
    summarizer = build_summarizing_compaction(
        context_window=context_window,
        keep_messages=keep_messages,
        model=model,
        keep_tokens=keep_tokens,
        instructions=instructions,
        tokenizer=count,
    )
    tiers: list[AbstractCapability[AgentDepsT]] = [
        ClearToolResults(
            keep_pairs=_CLEAR_KEEP_PAIRS,
            exclude_tools=protected_tools,
            tokenizer=count,
        ),
        DeduplicateFileReads(
            file_key=_file_key,
            tokenizer=count,
        ),
        summarizer,
    ]
    tiered = TieredCompaction(
        tiers=tiers,
        target_tokens=target_tokens,
        tokenizer=count,
    )
    sliding = SlidingWindowCompaction(
        keep_messages=keep_messages,
        keep_tokens=max(1, int(target_tokens * _FALLBACK_KEEP_SHARE)),
        preserve_first_user_message=True,
        tokenizer=count,
    )
    return GrowthGatedCompaction(
        strategy=tiered,
        fallback=sliding,
        fallback_on=_FALLBACK_ON,
        min_growth_tokens=min_growth_tokens if min_growth_tokens is not None else _DEFAULT_MIN_GROWTH_TOKENS,
        context_window=context_window,
        trigger_tokens=target_tokens,
        fallback_step_after=fallback_step_after if fallback_step_after is not None else _FALLBACK_STEP_AFTER,
        fallback_step_fraction=fallback_step_fraction if fallback_step_fraction is not None else _FALLBACK_STEP_FRACTION,
        protected_tools=protected_tools,
        tokenizer=count,
        usage_tracker=usage_tracker,
    )


def build_sliding_compaction(
    *,
    context_window: int | None,
    compress_threshold: float,
    keep_messages: int,
    keep_tokens: int | None = None,
    min_growth_tokens: int | None = None,
    tokenizer: Callable[[str], int] | None = None,
    protected_tools: frozenset[str] = frozenset(),
    usage_tracker: UsageTracker | None = None,
) -> GrowthGatedCompaction[AgentDepsT]:
    """Build the zero-cost ``sliding`` preset as a native ``compact_history`` capability."""
    count = tokenizer or conservative_tokens
    window = context_window or DEFAULT_CONTEXT_WINDOW
    trigger_tokens = max(1, int(usable_window_tokens(window) * compress_threshold))
    headroom = int(trigger_tokens * _FALLBACK_KEEP_SHARE)
    tail = min(keep_tokens, headroom) if keep_tokens else 0
    inner = SlidingWindowCompaction(
        keep_messages=keep_messages,
        keep_tokens=tail or None,
        preserve_first_user_message=True,
        tokenizer=count,
    )
    return GrowthGatedCompaction(
        strategy=inner,
        min_growth_tokens=min_growth_tokens if min_growth_tokens is not None else _DEFAULT_MIN_GROWTH_TOKENS,
        context_window=context_window,
        trigger_tokens=trigger_tokens,
        protected_tools=protected_tools,
        tokenizer=count,
        usage_tracker=usage_tracker,
    )


def build_summarizing_compaction(
    *,
    context_window: int | None,
    keep_messages: int,
    model: Any = None,
    keep_tokens: int | None = None,
    instructions: str | None = None,
    tokenizer: Callable[[str], int] | None = None,
) -> _WindowedSummarizingCompaction[AgentDepsT]:
    """Build the windowed summarizer capability without its own trigger."""
    count = tokenizer or conservative_tokens
    if instructions is None:
        return _WindowedSummarizingCompaction(
            model=model,
            keep_messages=keep_messages,
            keep_tokens=keep_tokens,
            tokenizer=count,
            window_tokens=context_window,
        )
    return _WindowedSummarizingCompaction(
        model=model,
        keep_messages=keep_messages,
        keep_tokens=keep_tokens,
        instructions=instructions,
        tokenizer=count,
        window_tokens=context_window,
    )


def _restore_protected_results(
    original: Sequence[ModelMessage],
    compacted: list[ModelMessage],
    tools: frozenset[str],
) -> list[ModelMessage]:
    """Put back non-idempotent tool results (queue cursors) a fold or trim removed.

    Idempotent reads carry a stable argument key (``_file_key``) and are left out
    so the model can re-issue them without re-inflating the folded history.
    """
    if not tools:
        return compacted
    pairs = _protected_pairs(original, tools)
    if not pairs:
        return compacted
    surviving_call_ids = {part.tool_call_id for message in compacted for part in message.parts if isinstance(part, ToolCallPart)}
    surviving_return_ids = {part.tool_call_id for message in compacted for part in message.parts if isinstance(part, ToolReturnPart)}
    restored: list[ModelMessage] = []
    for call, ret in pairs:
        if _file_key(call) is not None:
            continue
        if call.tool_call_id in surviving_call_ids or ret.tool_call_id in surviving_return_ids:
            continue
        restored.append(ModelResponse(parts=[call]))
        restored.append(ModelRequest(parts=[ret]))
    if not restored:
        return compacted
    index = _restore_index(compacted)
    logger.info("Context compaction restored %d non-idempotent tool result(s)", len(restored) // 2)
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
    """Index after the latest CompactionPart, or after the first user turn."""
    holder = _part_holder_index(messages)
    if holder is not None:
        return holder + 1
    index = 0
    for position, message in enumerate(messages):
        if isinstance(message, ModelRequest) and any(isinstance(part, UserPromptPart) for part in message.parts):
            index = position + 1
            break
    while index < len(messages) - 1 and not isinstance(messages[index], ModelResponse):
        index += 1
    return index


def _pin_first_user_turn(messages: Sequence[ModelMessage]) -> list[ModelMessage]:
    """Return *messages* with the first user turn marked pinned (idempotent)."""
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


def _clamp_oversized(
    messages: list[ModelMessage],
    trigger: int | None,
    tokenizer: Callable[[str], int] | None,
    per_message_cap: int | None = None,
    *,
    part: CompactionPart | None = None,
) -> _ClampOutcome:
    """Drop retained non-pinned history echoes over the budget; keep pairs, pins, request, and ``part``."""
    if trigger is None or not messages:
        return _ClampOutcome(list(messages), [], False)
    counts = estimate_message_tokens(messages, tokenizer)
    limit = trigger if per_message_cap is None else min(trigger, per_message_cap)
    oversized = [index for index, count in enumerate(counts) if count > limit]
    if not oversized:
        return _ClampOutcome(list(messages), [], False)
    protected = _protected_message_indexes(messages, part=part)
    request_index = _current_request_index(messages)
    droppable = _idempotent_turn_indexes(messages, oversized)
    dropped: list[str] = []
    survivors: list[ModelMessage] = []
    for index, message in enumerate(messages):
        if index in droppable and index not in protected:
            dropped.append(_describe(message, counts[index]))
            continue
        if index not in oversized or index in protected:
            survivors.append(message)
            continue
        dropped.append(_describe(message, counts[index]))
    trigger_oversized = [index for index, count in enumerate(counts) if count > trigger]
    request_over = request_index is not None and request_index in oversized
    return _ClampOutcome(
        survivors,
        dropped,
        bool(_pinned_indexes(messages).intersection(trigger_oversized)),
        request_over=request_over,
    )


def _idempotent_turn_indexes(messages: Sequence[ModelMessage], oversized: list[int]) -> set[int]:
    """Both message indexes of a turn made entirely of reproducible read calls."""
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
    """Stable identity of an idempotent read call, or ``None`` for non-reproducible calls."""
    if call.tool_name not in _IDEMPOTENT_READ_TOOLS:
        return None
    try:
        args = call.args_as_dict()
    except ValidationError:
        return None
    if INVALID_JSON_KEY in args:
        return None
    return f"{call.tool_name}:{sorted(args.items())!r}"


def _escalate(
    outcome: _ClampOutcome,
    target: int | None,
    tokenizer: Callable[[str], int] | None,
    *,
    window: int | None = None,
    part: CompactionPart | None = None,
) -> _ClampOutcome:
    """Last resort: drop whole droppable turns down to the usable-window floor if still over."""
    floor = usable_window_tokens(window) if window else None
    limit = floor if target is None else (floor if floor is None else max(target, floor))
    if limit is None:
        return outcome
    escalated = _drop_largest_to_target(outcome.messages, limit, tokenizer, part=part)
    if not escalated.dropped:
        return outcome
    logger.warning("Compaction escalation dropped %d turn message(s) above usable window", len(escalated.dropped))
    return _ClampOutcome(escalated.messages, [*outcome.dropped, *escalated.dropped], outcome.pinned_over, outcome.request_over)


def _drop_largest_to_target(
    messages: list[ModelMessage],
    target: int,
    tokenizer: Callable[[str], int] | None,
    *,
    part: CompactionPart | None = None,
) -> _ClampOutcome:
    """Drop the largest unprotected turn at a time until the estimate fits *target*."""
    survivors = list(messages)
    protected = {id(survivors[i]) for i in _protected_message_indexes(survivors, part=part)}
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


def _protected_message_indexes(messages: Sequence[ModelMessage], *, part: CompactionPart | None = None) -> set[int]:
    """Indexes never dropped by a clamp: standing prompt, pins, pairs, current request, last, ``part``."""
    protected = _pinned_indexes(messages) | _paired_indexes(messages)
    for index, message in enumerate(messages):
        if index == 0 and any(isinstance(p, CompactionPart) for p in message.parts):
            protected.add(index)
        if any(isinstance(p, SystemPromptPart) for p in message.parts) and index < _leading_system_end(messages):
            protected.add(index)
        if part is not None and any(p is part for p in message.parts):
            protected.add(index)
    if messages:
        protected.add(len(messages) - 1)
    request_index = _current_request_index(messages)
    if request_index is not None:
        protected.add(request_index)
    return protected


def _leading_system_end(messages: Sequence[ModelMessage]) -> int:
    """End index of leading standing system messages."""
    end = 0
    for message in messages:
        if isinstance(message, ModelRequest) and any(isinstance(p, SystemPromptPart) for p in message.parts):
            end += 1
            continue
        break
    return max(1, end)


def _largest_droppable_turn(
    messages: Sequence[ModelMessage],
    counts: Sequence[int],
    protected: set[int],
) -> list[int] | None:
    """Indexes of the largest turn holding no protected message, or ``None``."""
    best: list[int] | None = None
    best_size = 0
    for turn in _turns(messages):
        if any(id(messages[index]) in protected for index in turn):
            continue
        size = sum(counts[index] for index in turn)
        if size > best_size:
            best, best_size = turn, size
    return best


def _turns(messages: Sequence[ModelMessage]) -> list[list[int]]:
    """Group indexes into request/response turns so alternation survives."""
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
    """Largest a single retained history message may be (twice the answer reserve)."""
    return 2 * answer_reserve_tokens(window)


def _paired_indexes(messages: Sequence[ModelMessage]) -> set[int]:
    """Indexes of both halves of every tool call/return pair."""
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


def _part_holder_index(messages: Sequence[ModelMessage]) -> int | None:
    """Index of the latest message holding a ``CompactionPart``, or ``None``."""
    for index in reversed(range(len(messages))):
        if any(isinstance(part, CompactionPart) for part in messages[index].parts):
            return index
    return None


def _current_request_index(messages: Sequence[ModelMessage]) -> int | None:
    """Index of the newest request carrying user text, else the trailing request."""
    for index in reversed(range(len(messages))):
        message = messages[index]
        if isinstance(message, ModelRequest) and any(isinstance(part, UserPromptPart) for part in message.parts):
            return index
    if messages and isinstance(messages[-1], ModelRequest):
        return len(messages) - 1
    return None


def _pinned_indexes(messages: Sequence[ModelMessage]) -> set[int]:
    """Indexes of every message holding a pinned part."""
    return {index for index, message in enumerate(messages) if isinstance(message, ModelRequest) and any(is_pinned(part) for part in message.parts)}


def _describe(message: ModelMessage, tokens: int) -> str:
    """Role and size label for a dropped message log line."""
    role = "response" if isinstance(message, ModelResponse) else "request"
    kinds = ",".join(sorted({part.part_kind for part in message.parts}))
    return f"{role} ~{tokens} token(s) [{kinds}]"


def _warn_if_still_over(
    outcome: _ClampOutcome,
    window: int,
    tokenizer: Callable[[str], int] | None,
    *,
    label: str,
    seen: set[tuple[int, int]] | None = None,
) -> None:
    """Log one warning when post-compaction history still exceeds the usable window."""
    budget = usable_window_tokens(window)
    tokens = estimate_context_tokens(outcome.messages, tokenizer)
    if tokens <= budget:
        return
    counts = estimate_message_tokens(outcome.messages, tokenizer)
    largest = max(counts) if counts else 0
    key = (len(outcome.messages), largest)
    repeat = seen is not None and key in seen
    if seen is not None:
        seen.add(key)
    log = logger.debug if repeat else logger.warning
    log(
        "%s still above usable window: ~%d token(s) over %d budget, kept %d message(s) (largest ~%d)",
        label,
        tokens,
        budget,
        len(outcome.messages),
        largest,
    )

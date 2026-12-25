r"""Generation agents — PydanticAI wrappers for the two-phase generation stage.



``AgenticGenerationAgent`` (built via :func:`make_agentic_generation_agent`)

is the live generation path: a tool-using agent whose ``output_type`` is

:class:`~kompend.compilation.schema.GenerationOutput`, so the LLM is asked to

produce that exact Pydantic model. PydanticAI handles JSON extraction +

validation + auto-retry on mismatch internally.

"""

from __future__ import annotations

from typing import ClassVar, Final, override

from pydantic_ai import ModelRetry, RunContext, UsageLimits
from pydantic_ai_harness.step_persistence import StepStore

from kompend.agents.base import UNSET_RETRIES, UNSET_TIMEOUT, AgentSpec, KompendAgentBase
from kompend.agents.factory import build_harness, build_session_agent
from kompend.agents.types import ToolGenerationDeps
from kompend.compilation.gen_tools import build_gen_tools
from kompend.compilation.schema import GenerationOutput, GenerationPage
from kompend.core.config._configs import ContextManagerPreset, LLMConfig, ReasoningEffort
from kompend.core.models.enums import NodeType
from kompend.core.templates import get_template_loader
from kompend.core.text.slug import slugify
from kompend.llm.usage import UsageTracker

#: Requests between coverage-discipline reminders. Long segment
#: conversations drift off the fetch-then-write discipline; the harness
#: re-injects the anchor at the request tail (cache-safe) at this cadence.
_REMINDER_INTERVAL: int = 8

_loader = get_template_loader()


def _generation_validate_output(ctx: RunContext[ToolGenerationDeps], output: GenerationOutput) -> GenerationOutput:
    """Validate generation output for the agentic flow.

    Pages may already have been submitted one by one through save_page(); an
    empty final_result pages list is then valid and means "all pages saved".
    """
    if not output.pages and not ctx.deps.saved_pages:
        raise ModelRetry("No pages submitted. Call save_page(page) for each concept, or return a non-empty pages list.")
    _fix_slugs_locally(output.pages)
    return output


SPEC: Final[AgentSpec] = AgentSpec(
    name="agentic_generation",
    result_type=GenerationOutput,
    deps_type=ToolGenerationDeps,
    template_name="generation_agentic_prompt.md.j2",
    system_template_name="generation_agentic_system.md.j2",
    supports_delta_retry=True,
    validate_output=_generation_validate_output,
)


class AgenticGenerationAgent(KompendAgentBase[GenerationOutput, ToolGenerationDeps]):
    """PydanticAI agent for tool-based agentic generation.

    Unlike a static-prompt generation agent, this agent discovers concepts via

    ``fetch_concepts()``, source content via ``read_segment()``, and the rest
    of the canonical title list via ``list_known_titles()``.
    It uses :class:`~kompend.agents.deps.ToolGenerationDeps` and the
    ``generation_agentic_*`` template pair.

    History is managed by the configured base context capability (the one
    tiered compaction stack); the harness does not add a second one. The
    segment source is served by ``read_segment`` in windows, so no
    truncating clamp is needed; both the source windows and the fetched
    concept batch are the pass's working set and stay out of the clear tier.
    """

    spec: ClassVar[AgentSpec | None] = SPEC

    #: Generation threads one ``message_history`` across every concept of a
    #: section, so a fold at a natural break beats a fold at a threshold.
    compact_on_request: ClassVar[bool] = True

    #: The concept batch is served once and cannot be re-fetched; the segment
    #: source is windowed so the whole segment fits the request. Clearing
    #: either made the model re-read the segment and spend a pass's request
    #: budget on recovery (run f5ac3c38: 3 concepts, 19 requests, no page).
    protected_tool_results: ClassVar[frozenset[str]] = frozenset({"fetch_concepts", "read_segment"})

    #: Requests one concept costs: the fetch round, the source windows it
    #: reads, the title pages it consults, and the page write. The windowed
    #: source and paged titles are per segment, but a model spends them while
    #: working the first concepts; counting four per concept leaves that room.
    #:
    #: Measured at ``topic`` granularity (14 finished units of a reference run):
    #: the write-and-read work is 1.0-1.4 requests per page. The spread up to
    #: ~5 requests per page is corpus research, which the pass bounds on its
    #: own (``generation_research_share``). A concept's page length does not
    #: scale its turn count - a longer answer costs output tokens, not more
    #: requests - so this value is deliberately shape-independent and must not
    #: be raised per aspect: the extra turns would go to research.
    requests_per_concept: ClassVar[int] = 4

    def request_budget_for(self, deps: ToolGenerationDeps) -> int | None:
        """The request budget of one pass for *deps*, or ``None`` when unbounded.

        The generation flow takes the pass's research share from this figure,
        so the allowance is a fraction of the plan the agent itself priced -
        never a second number that could drift from it.
        """
        request_limit = getattr(self._usage_limits_for(deps), "request_limit", None)
        return request_limit if isinstance(request_limit, int) else None

    @override
    def _prompt_vars(self, deps: ToolGenerationDeps) -> dict[str, object]:
        """The concept granularity the generation prompt branches on.

        At ``aspect`` granularity each aspect is already its own concept, so an
        ``aspects`` list the extractor filled anyway must not become extra
        sections: the template's topic instruction is gated on this value.
        """
        del deps
        granularity = self.llm.extraction_granularity if self.llm is not None else "aspect"
        return {"concept_granularity": str(granularity)}

    def _usage_limits_for(self, deps: ToolGenerationDeps) -> UsageLimits | None:
        """Budget the one session that generates a segment's concepts.

        The work queue lives in the broker, so the budget is derived from what
        is still unassigned for this segment - a session that inherits the
        implicit 50-request cap dies mid-segment once a segment carries more
        than ~16 concepts.
        """
        broker = deps.concept_broker
        if broker is None:
            return None
        return self._session_limits(units=broker.remaining(deps.source_id), per_unit=self.requests_per_concept)


def make_agentic_generation_agent(
    *,
    model_string: str,
    timeout: float = UNSET_TIMEOUT,
    skills: dict[str, str] | None = None,
    retries: int = UNSET_RETRIES,
    output_retries: int | None = None,
    delta_retry_enabled: bool | None = None,
    reasoning_effort: ReasoningEffort | None = None,
    context_manager: ContextManagerPreset | bool | None = None,
    context_window: int | None = None,
    usage_tracker: UsageTracker | None = None,
    llm: LLMConfig | None = None,
    step_store: StepStore | None = None,
) -> AgenticGenerationAgent:
    """Factory for :class:`AgenticGenerationAgent` with harness capabilities.

    Injects the standard agentic capabilities via :class:`AgenticHarness`
    (step persistence, conversation search and reminders; the generation flow
    runs without cross-segment memory) and registers the ``read_segment()`` /
    ``fetch_concepts()`` / ``list_known_titles()`` tools. Compaction and the
    truncating clamp are left to the base context capability, so exactly one
    stack manages the history.

    With *step_store*, every run is persisted (``StepPersistence``) and the
    agent gains ``search_conversation_history`` over its own persisted
    transcript (``ConversationSearch``, scope ``conversation``), plus a
    coverage-discipline system reminder that re-anchors long segment
    conversations at a fixed request interval (cache-safe tail injection).

    Retry budgets are passed as a pydantic-ai ``AgentRetries`` dict so output
    validation and tool calls get independent ceilings. ``retries`` is the
    tool-call retry budget (default = ``compile.llm.tool_retries``);
    ``output_retries`` is the output-validation retry budget for agentic
    agents (default = ``compile.llm.agentic_output_retries``, higher because
    agentic turns invalidate more often on small models).
    """
    reminder = _loader.render("compilation/generation_reminder.md.j2").strip()
    harness = build_harness(
        context_window=context_window,
        step_store=step_store,
        search_history=step_store is not None,
        reminder_content=reminder or None,
        reminder_interval=_REMINDER_INTERVAL,
        # One compaction stack: the configured tiered capability from the
        # base. The harness sliding window and its truncating clamp must not
        # run beside it.
        clamp=False,
    )
    return build_session_agent(
        AgenticGenerationAgent,
        model_string=model_string,
        harness=harness,
        timeout=timeout,
        skills=skills,
        retries=retries,
        output_retries=output_retries,
        context_window=context_window,
        llm=llm,
        delta_retry_enabled=delta_retry_enabled,
        reasoning_effort=reasoning_effort,
        context_manager=context_manager,
        usage_tracker=usage_tracker,
        tools=build_gen_tools(),
    )


def _fix_slugs_locally(pages: list[GenerationPage]) -> None:
    """Auto-fix empty and duplicate slugs without triggering a model retry.

    Small models (Qwen3.5-2B) interpret delta-only retry prompts literally —
    when asked to "provide corrected slugs ONLY", they return only
    slug/title and **drop all content**.  Since slugs are deterministic
    (derived from the title), we fix them locally instead of asking the
    model to fix them.
    """
    seen: set[str] = set()
    for page in pages:
        if not page.slug.strip():
            page.slug = slugify(page.title, default=NodeType.CONCEPT.value)
        # De-duplicate: append numeric suffix if slug already seen.
        if page.slug in seen:
            base = page.slug
            counter = 2
            while page.slug in seen:
                page.slug = f"{base}-{counter}"
                counter += 1
        seen.add(page.slug)

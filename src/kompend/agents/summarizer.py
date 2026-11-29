"""SummarizerAgent — one session over a chunk tree's internal nodes.

The agent pulls payload nodes via ``next_node()`` and records each summary
via ``summarize_node(node_id, summary)``. The payload is pre-windowed by
``NodeSummarizer`` (one window per payload entry, cached windows already
applied), so a session never re-asks for finished work.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Final

from pydantic_ai import UsageLimits
from pydantic_ai.capabilities import AbstractCapability

from kompend.agents.agentic_harness import AgenticHarness
from kompend.agents.base import UNSET_RETRIES, UNSET_TIMEOUT, AgentSpec, KompendAgentBase, resolve_retry_budget
from kompend.agents.base.watchdog import AnswerBudgetWatchdog
from kompend.agents.types import SummarizerDeps
from kompend.agents.vault_memory import build_notebook_store
from kompend.compilation.summarizer_tools import build_summarizer_tools
from kompend.core.config._configs import LLMConfig, RlmConfig
from kompend.core.templates import get_template_loader
from kompend.llm.context_window import answer_reserve_tokens

#: Requests between discipline reminders (see the generation agent's
#: ``_REMINDER_INTERVAL`` — same rationale: long tool sessions drift).
_REMINDER_INTERVAL: int = 10

SPEC: Final[AgentSpec] = AgentSpec(
    name="summarizer",
    result_type=str,
    deps_type=SummarizerDeps,
    template_name="summarizer_session_prompt.md.j2",
    system_template_name="summarizer_session_system.md.j2",
    template_prefix="chunking/",
)

DIRECT_SPEC: Final[AgentSpec] = AgentSpec(
    name="summarizer_direct",
    result_type=str,
    deps_type=SummarizerDeps,
    template_name="summarizer_direct_prompt.md.j2",
    system_template_name="summarizer_direct_system.md.j2",
    template_prefix="chunking/",
)

_loader = get_template_loader()


@dataclass
class SummarizerAgent(KompendAgentBase[str, SummarizerDeps]):
    """PydanticAI agent that summarizes chunk-tree nodes via tools."""

    spec: ClassVar[AgentSpec | None] = SPEC

    #: The summarizer threads one ``message_history`` across every section of
    #: a document, so a fold at a natural break beats a fold at a threshold.
    compact_on_request: ClassVar[bool] = True

    #: LLM requests budgeted per payload node. The pipeline sets this from
    #: ``budget.summary_requests_per_node`` — small local models routinely
    #: need more than the historical 2 (prose turns, id retries) and starve
    #: otherwise.
    requests_per_node: int = 2

    def _usage_limits_for(
        self,
        deps: SummarizerDeps,
        *,
        requests_per_node: int | None = None,
        headroom_frac: float = 1.1,
        session_overhead: int = 2,
    ) -> UsageLimits | None:
        """Honest request budget for one tree session.

        The tool loop costs ``requests_per_node`` per node (one
        ``next_node()`` turn plus one ``summarize_node()`` turn), but a
        session also pays a fixed price: one ``next_node()`` probe that finds
        no work left, and the closing turn.  Without that constant a
        single-node session is budgeted at exactly its own cost and dies on
        the closing turn — which is how a one-node payload ends up reported
        as ``request_limit of 3``.

        The per-node factor defaults to the instance value (the pipeline
        passes ``budget.summary_requests_per_node``); an explicit kwarg
        overrides it for probing. The shared arithmetic - overhead, retry
        capacity, headroom - lives in :meth:`KompendAgentBase._session_limits`.
        The pydantic-ai implicit default of 50 requests aborts trees with
        more than ~24 eligible nodes.
        """
        per_node = self.requests_per_node if requests_per_node is None else requests_per_node
        return self._session_limits(
            units=len(deps.nodes),
            per_unit=per_node,
            headroom_frac=headroom_frac,
            session_overhead=session_overhead,
        )


class DirectSummarizerAgent(SummarizerAgent):
    """Summarize one window in a single answer, with no tool protocol.

    The tool loop costs a small model far more than it buys: a one-window
    payload needs ``next_node()`` -> content -> ``summarize_node()``, and a
    model that peeks, or calls ``next_node`` with an argument, spends its
    request budget or its retries without recording anything. Measured on the
    pyvas tree (Tiel-Coder-35B): 145 s and 411 characters of "recorded" prose
    through the tools, 33 s and 679 characters of real summary without them.
    """

    spec: ClassVar[AgentSpec | None] = DIRECT_SPEC


def make_summarizer_agent(
    model_string: str,
    *,
    timeout: float = UNSET_TIMEOUT,
    skills: dict[str, str] | None = None,
    retries: int = UNSET_RETRIES,
    output_retries: int | None = None,
    context_window: int | None = None,
    requests_per_node: int = 2,
    rlm: RlmConfig | None = None,
    llm: LLMConfig | None = None,
    memory_dir: Path | None = None,
    direct: bool = False,
) -> SummarizerAgent:
    """Build a :class:`SummarizerAgent` with tools + harness capabilities.

    Registers the ``next_node()`` / ``summarize_node()`` tools the system
    prompt instructs the model to call, and injects the standard capabilities
    via :class:`AgenticHarness`.

    ``memory_dir`` is the vault's agent-memory directory; it only takes effect
    when ``llm.memory_store`` is ``vault`` — the notebook then persists under
    ``memory_dir/summarizer/`` as a ``MEMORY.md`` index plus topic files
    instead of dying with the process.

    ``direct`` builds the tool-less variant the pipeline uses
    (:class:`DirectSummarizerAgent`): the prompt carries one window and the
    answer is that window's summary, so no notebook, reminder or tool budget
    is attached. The tool session (the default) stays available for probes and
    for models that batch windows well.
    """
    agent_retries = resolve_retry_budget(llm, retries=retries, output_retries=output_retries)
    if direct:
        # No tools, so nothing for the notebook or the discipline reminder to
        # serve: compaction and the answer guard are all a one-shot call needs.
        direct_harness = AgenticHarness(context_window=context_window)
        return DirectSummarizerAgent(
            model_string=model_string,
            timeout=timeout,
            skills=skills or {},
            retries=agent_retries,
            context_window=context_window,
            rlm=rlm,
            llm=llm,
            requests_per_node=requests_per_node,
            extra_capabilities=_capabilities(direct_harness, context_window),
        )
    memory_store = build_notebook_store(llm, memory_dir)
    reminder = _loader.render("chunking/summarizer_reminder.md.j2").strip()
    harness = AgenticHarness(
        context_window=context_window,
        memory_agent_name="summarizer",
        memory=bool(llm and llm.agent_memory),
        memory_store=memory_store,
        reminder_content=reminder or None,
        reminder_interval=_REMINDER_INTERVAL,
    )
    return SummarizerAgent(
        model_string=model_string,
        timeout=timeout,
        skills=skills or {},
        retries=agent_retries,
        context_window=context_window,
        requests_per_node=requests_per_node,
        rlm=rlm,
        llm=llm,
        tools=build_summarizer_tools(),
        # The summarizer sends the largest requests this project makes to the
        # smallest models: an answer that runs past the reserve becomes a
        # 100k-token text part the context tiers cannot trim (run d2aa99bf).
        # The watchdog ends it at the reserve, and the shrink path retries the
        # payload smaller.
        extra_capabilities=_capabilities(harness, context_window),
    )


def _capabilities(harness: AgenticHarness, context_window: int | None) -> list[AbstractCapability[object]]:
    """The harness capabilities plus the answer-budget guard.

    The guard needs a window to size its reserve from; without one (a bare
    test agent) it is omitted rather than guessed - the factory always passes
    ``cw.max_input``.
    """
    capabilities: list[AbstractCapability[object]] = list(harness.build_capabilities())
    if context_window is not None:
        capabilities.append(AnswerBudgetWatchdog(answer_tokens=answer_reserve_tokens(context_window)))
    return capabilities

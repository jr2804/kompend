"""Shared construction path for the agent factories.

Every agent factory wires the same things: the model string, the timeout,
the skills, the split retry budgets, the context window, the RLM and LLM
config, the tools and the harness capabilities. Only the agent class, the
tool builder and a few agent-specific kwargs differ. This module owns the
shared wiring, so a factory states what is specific to its agent and
nothing else.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic_ai import Tool
from pydantic_ai_harness.step_persistence import StepStore

from kompend.agents.agentic_harness import AgenticHarness
from kompend.agents.base import UNSET_RETRIES, UNSET_TIMEOUT, KompendAgentBase, resolve_retry_budget
from kompend.agents.vault_memory import build_notebook_store
from kompend.core.config._configs import LLMConfig, RlmConfig


def build_harness(
    *,
    context_window: int | None,
    llm: LLMConfig | None = None,
    memory_dir: Path | None = None,
    memory_agent_name: str | None = None,
    step_store: StepStore | None = None,
    search_history: bool = False,
    reminder_content: str | None = None,
    reminder_interval: int | None = None,
    compaction: bool = True,
    clamp: bool = True,
) -> AgenticHarness:
    """The standard capability bundle for a session agent.

    Passing a ``memory_agent_name`` switches the notebook on: the harness
    then owns ``<memory_dir>/<memory_agent_name>/`` and the memory
    capability is enabled when ``llm.agent_memory`` is set. Without a name
    the agent runs without a notebook.
    """
    notebook = memory_agent_name is not None
    return AgenticHarness(
        context_window=context_window,
        memory_agent_name=memory_agent_name or "agentic",
        memory=notebook and bool(llm and llm.agent_memory),
        memory_store=build_notebook_store(llm, memory_dir) if notebook else None,
        step_store=step_store,
        search_history=search_history,
        reminder_content=reminder_content,
        reminder_interval=reminder_interval,
        compaction=compaction,
        clamp=clamp,
    )


def build_session_agent[AgentT: KompendAgentBase[Any, Any]](
    agent_cls: type[AgentT],
    *,
    model_string: str,
    harness: AgenticHarness,
    tools: Sequence[Tool[Any]] | None = None,
    timeout: float = UNSET_TIMEOUT,
    skills: dict[str, str] | None = None,
    retries: int = UNSET_RETRIES,
    output_retries: int | None = None,
    context_window: int | None = None,
    rlm: RlmConfig | None = None,
    llm: LLMConfig | None = None,
    **agent_kwargs: Any,
) -> AgentT:
    """Build ``agent_cls`` with the wiring every session agent shares.

    The retry budgets are split here: ``retries`` governs tool-call
    retries, ``output_retries`` governs output-validation retries. The
    harness capabilities are attached to the agent and the tools are
    registered as given. Agent-specific kwargs pass straight through.
    """
    return agent_cls(
        model_string=model_string,
        timeout=timeout,
        skills=skills or {},
        retries=resolve_retry_budget(llm, retries=retries, output_retries=output_retries),
        context_window=context_window,
        rlm=rlm,
        llm=llm,
        tools=list(tools) if tools is not None else [],
        extra_capabilities=list(harness.build_capabilities()),
        **agent_kwargs,
    )

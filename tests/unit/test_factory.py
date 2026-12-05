"""Tests for the shared agent-factory wiring."""

from __future__ import annotations

from pathlib import Path

from pydantic_ai import Tool

from kompend.agents.base import DEFAULT_HEADROOM_FRAC, DEFAULT_SESSION_OVERHEAD, session_plan
from kompend.agents.factory import build_harness, build_session_agent
from kompend.agents.summarizer import SummarizerAgent
from kompend.core.config._configs import LLMConfig, LlmMemoryStore


class TestBuildHarness:
    """The harness carries the capability bundle every session agent shares."""

    def test_without_a_notebook_name_the_agent_runs_without_memory(self) -> None:
        harness = build_harness(context_window=8192)
        assert harness.memory is False
        assert harness.memory_store is None
        assert harness.memory_agent_name == "agentic"

    def test_a_notebook_name_owns_the_memory(self, tmp_path: Path) -> None:
        harness = build_harness(
            context_window=8192,
            llm=LLMConfig(memory_store=LlmMemoryStore.VAULT),
            memory_dir=tmp_path,
            memory_agent_name="distill",
        )
        assert harness.memory_agent_name == "distill"
        assert harness.memory is True
        assert harness.memory_store is not None

    def test_the_config_keeps_the_notebook_off(self, tmp_path: Path) -> None:
        harness = build_harness(
            context_window=8192,
            llm=LLMConfig(agent_memory=False),
            memory_dir=tmp_path,
            memory_agent_name="distill",
        )
        assert harness.memory is False

    def test_the_reminder_fields_pass_through(self) -> None:
        harness = build_harness(context_window=8192, reminder_content="keep going", reminder_interval=3)
        assert harness.reminder_content == "keep going"
        assert harness.reminder_interval == 3


class TestBuildSessionAgent:
    """The shared wiring every factory states once."""

    def test_the_agent_carries_the_shared_wiring(self) -> None:
        harness = build_harness(context_window=8192)
        agent = build_session_agent(
            SummarizerAgent,
            model_string="ollama/noop",
            harness=harness,
            timeout=120.0,
            skills={"one": "two"},
            context_window=8192,
        )
        assert agent.model_string == "ollama/noop"
        assert agent.timeout == 120.0
        assert agent.skills == {"one": "two"}
        assert agent.context_window == 8192
        assert agent.tools == []
        assert len(agent.extra_capabilities) == len(harness.build_capabilities())

    def test_the_skills_default_to_an_empty_mapping(self) -> None:
        agent = build_session_agent(SummarizerAgent, model_string="ollama/noop", harness=build_harness(context_window=8192))
        assert agent.skills == {}

    def test_the_retry_split_comes_from_the_config(self) -> None:
        llm = LLMConfig(tool_retries=5, agentic_output_retries=3)
        agent = build_session_agent(
            SummarizerAgent,
            model_string="ollama/noop",
            harness=build_harness(context_window=8192),
            llm=llm,
        )
        assert agent.retries == {"tools": 5, "output": 3}

    def test_the_tools_are_registered_as_given(self) -> None:

        def _noop() -> str:
            """A tool that does nothing."""
            return "ok"

        tool = Tool(_noop)
        agent = build_session_agent(
            SummarizerAgent,
            model_string="ollama/noop",
            harness=build_harness(context_window=8192),
            tools=[tool],
        )
        assert agent.tools == [tool]

    def test_agent_specific_kwargs_pass_through(self) -> None:
        agent = build_session_agent(
            SummarizerAgent,
            model_string="ollama/noop",
            harness=build_harness(context_window=8192),
            requests_per_node=5,
        )
        assert agent.requests_per_node == 5


class TestSessionPlan:
    """The request budget and the wall clock read the same plan."""

    def test_the_plan_is_the_units_times_their_cost_plus_the_overhead(self) -> None:
        assert session_plan(3, 2) == 8

    def test_a_session_without_units_pays_the_overhead_only(self) -> None:
        assert session_plan(0, 5) == DEFAULT_SESSION_OVERHEAD
        assert session_plan(-2, 5) == DEFAULT_SESSION_OVERHEAD

    def test_the_overhead_is_configurable(self) -> None:
        assert session_plan(3, 2, session_overhead=0) == 6

    def test_the_defaults_are_shared(self) -> None:
        assert DEFAULT_HEADROOM_FRAC == 1.1
        assert DEFAULT_SESSION_OVERHEAD == 2

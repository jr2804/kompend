"""Tests for the ExtractionAgent (knox-pyda Phase 1).

The agent wraps a PydanticAI Agent around the existing extraction
prompt templates. We mock the underlying PydanticAI ``run_stream_sync``
(the extraction agent streams so a runaway answer can be cut mid-flight)
so the test never actually contacts an LLM — we only verify that the kompend
side of the wiring (template rendering, result handling, error
mapping) is correct.
"""

from __future__ import annotations

from typing import cast
from unittest.mock import MagicMock

import pytest

from kompend.agents.deps import PipelineAgentDeps
from kompend.agents.extraction import ExtractionAgent
from kompend.compilation.schema import Concept, Entity, ExtractionOutput, Finding, LLMOutputError


class TestExtractionAgentConstruction:
    def test_class_metadata(self) -> None:
        """Template names and result type are class-level so the registry can introspect."""
        agent = ExtractionAgent(model_string="test")
        assert ExtractionAgent.template_name == "extraction_prompt.md.j2"
        assert ExtractionAgent.system_template_name == "extraction_system.md.j2"
        assert agent.result_type is ExtractionOutput

    def test_constructs_with_model_string(self) -> None:
        # Use a real model string; the underlying pydantic_ai.Agent only
        # tries to resolve the provider at run-time, not at construction.
        agent = ExtractionAgent(model_string="ollama/gpt-oss:20b")
        assert agent.model_string == "ollama/gpt-oss:20b"


class TestExtractionAgentRun:
    def test_run_returns_typed_extraction_output(self) -> None:
        agent, _ = self._make_agent_and_mock()
        deps = PipelineAgentDeps(text="Some text.", source_id="doc1")
        result = agent.run(deps)
        assert isinstance(result, ExtractionOutput)
        assert result.summary == "A summary."
        assert result.entities[0].name == "Foo"
        assert result.concepts[0].name == "Bar"
        assert result.tags == ["a", "b"]

    def test_run_passes_user_prompt_to_agent(self) -> None:
        agent, mock_sync = self._make_agent_and_mock()
        deps = PipelineAgentDeps(text="PAYLOAD-TEXT-XYZ", source_id="doc1")
        agent.run(deps)
        # The mock was called once with a user prompt that includes the text.
        mock_sync.assert_called_once()
        positional_args = mock_sync.call_args.args
        assert len(positional_args) == 1
        assert "PAYLOAD-TEXT-XYZ" in positional_args[0]
        # Deps are passed as keyword argument.
        assert mock_sync.call_args.kwargs.get("deps") is deps

    def test_run_applies_instructions_through_the_override(self) -> None:
        """``run_stream_sync`` has no ``instructions`` kwarg; it must not be leaked.

        The system prompt is applied with ``Agent.override`` around the stream
        read instead. Passing it as a kwarg raised TypeError on the first real
        extraction request, which a mocked runner cannot catch.
        """
        agent, mock_stream = self._make_agent_and_mock()
        deps = PipelineAgentDeps(text="x", source_id="doc1")

        agent.run(deps)

        assert "instructions" not in mock_stream.call_args.kwargs
        mock_agent = cast("MagicMock", agent._agent)
        assert mock_agent.override.call_args.kwargs["instructions"]

    def test_run_wraps_pydantic_ai_exception_as_llm_output_error(self) -> None:
        agent = ExtractionAgent(model_string="ollama/gpt-oss:20b")
        agent._agent = MagicMock()
        agent._agent.run_stream_sync = MagicMock(side_effect=RuntimeError("boom"))
        deps = PipelineAgentDeps(text="x", source_id="doc1")
        with pytest.raises(LLMOutputError) as exc_info:
            agent.run(deps)
        # The exception is an LLMOutputError (kompend.compilation.schema) with the
        # original RuntimeError as __cause__.
        assert "Agent failed for model" in str(exc_info.value)
        assert "ollama/gpt-oss:20b" in str(exc_info.value)
        assert isinstance(exc_info.value.__cause__, RuntimeError)

    def _make_agent_and_mock(self) -> tuple[ExtractionAgent, MagicMock]:
        """Build an agent with a mocked pydantic_ai.Agent.run_stream_sync.

        The underlying PydanticAI Agent is replaced with a MagicMock to
        avoid provider-resolution at construction time. This means the
        ``_build_agent()`` path is never exercised in this test — we
        only verify the kompend-side wiring (prompt rendering, result
        handling, error mapping).
        """
        agent = ExtractionAgent(model_string="ollama/gpt-oss:20b")
        mock_stream = MagicMock()
        mock_output = ExtractionOutput(
            summary="A summary.",
            entities=[Entity(name="Foo", type="Author")],
            concepts=[Concept(name="Bar", definition="A concept.")],
            findings=[Finding(claim="X", evidence="Y")],
            tags=["a", "b"],
        )
        mock_result = MagicMock()
        mock_result.get_output.return_value = mock_output
        mock_result.new_messages.return_value = []
        manager = MagicMock()
        manager.__enter__.return_value = mock_result
        mock_stream.return_value = manager
        # Replace the lazily-created PydanticAI Agent with a mock.
        agent._agent = MagicMock()
        agent._agent.run_stream_sync = mock_stream
        return agent, mock_stream


class TestPipelineAgentDeps:
    def test_deps_carry_no_timeout(self) -> None:
        """The agent owns the request timeout; deps only carry the prompt."""
        deps = PipelineAgentDeps(text="x", source_id="y")
        assert not hasattr(deps, "timeout")

    def test_template_vars_excludes_underscore_keys(self) -> None:
        """Internal Python attributes should not leak into Jinja2 context."""
        deps = PipelineAgentDeps(text="hello", source_id="world")
        vars_ = ExtractionAgent._deps_to_template_vars(deps)
        assert "text" in vars_
        assert "source_id" in vars_
        assert "timeout" not in vars_
        for k in vars_:
            assert not k.startswith("_")

"""The generation prompts branch on ``compile.llm.extraction_granularity``.

At ``aspect`` granularity each aspect is already its own concept, so an
``aspects`` list the extractor filled anyway (measured: it does fill it) must
not become extra sections. At ``topic`` granularity it must: the concept is the
topic, its aspects are that page's sections, and the page budget scales with
their count — a seven-aspect topic is not compressed into one 150–400-word page.
"""

from __future__ import annotations

from typing import Literal

from kompend.agents.generation import AgenticGenerationAgent
from kompend.agents.types import ToolGenerationDeps
from kompend.core.config._configs import LLMConfig


class TestGenerationGranularityBranch:
    def test_aspect_mode_keeps_one_page_one_budget(self) -> None:
        agent = _agent(None)
        system = agent.render_system_prompt(_deps())
        user = agent.render_user_prompt(_deps())

        assert "Each page must be 150–400 words." in system
        assert "of its own" not in system
        assert "(150–400 words, with ## subheadings" in user
        assert "per section" not in user

    def test_aspect_mode_never_turns_aspects_into_sections(self) -> None:
        system = _agent("aspect").render_system_prompt(_deps())

        assert "extraction bookkeeping, not a page outline" in system
        assert "cover every aspect" not in system

    def test_topic_mode_scales_the_page_budget_with_aspects(self) -> None:
        agent = _agent("topic")
        system = agent.render_system_prompt(_deps())
        user = agent.render_user_prompt(_deps())

        assert "each 150–400 words of its own" in system
        assert "grows with its aspect count" in system
        assert "150–400 words per section" in user

    def test_topic_mode_is_what_reaches_the_model(self) -> None:
        """The branch reaches the model as instructions, not only as text."""
        assert "each 150–400 words of its own" in _agent("topic").render_system_prompt(_deps())
        assert "each 150–400 words of its own" not in _agent("aspect").render_system_prompt(_deps())


def _agent(granularity: Literal["aspect", "topic"] | None) -> AgenticGenerationAgent:
    llm = LLMConfig(extraction_granularity=granularity) if granularity else LLMConfig()
    return AgenticGenerationAgent(model_string="ollama/gpt-oss:20b", llm=llm)


def _deps() -> ToolGenerationDeps:
    return ToolGenerationDeps(source_id="doc")

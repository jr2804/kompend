"""Tests for the agentic summarizer toolset (summarizer_tools.py)."""

from __future__ import annotations

import asyncio
from typing import cast

import pytest
from pydantic_ai import ModelRetry, RunContext

from kompend.agents.types import SummarizerDeps, SummaryNode
from kompend.compilation.summarizer_tools import next_node, summarize_node


class _Ctx:
    """Minimal stand-in for ``RunContext`` (tools only read ``deps``)."""

    def __init__(self, deps: SummarizerDeps) -> None:
        self.deps = deps


class TestNextNode:
    def test_returns_first_pending_node_with_an_explicit_id(self) -> None:
        deps = SummarizerDeps(nodes=[_node("a"), _node("b")], source_id="root")

        out = asyncio.run(next_node(_ctx(deps)))

        assert out.startswith("node_id: a")
        assert deps.current_node is not None
        assert deps.current_node["id"] == "a"

    def test_skips_nodes_already_recorded(self) -> None:
        deps = SummarizerDeps(nodes=[_node("a"), _node("b")], source_id="root", results={"a": "x"})

        out = asyncio.run(next_node(_ctx(deps)))

        assert "node_id: b" in out

    def test_reports_when_every_node_is_recorded(self) -> None:
        deps = SummarizerDeps(nodes=[_node("a")], source_id="root", results={"a": "x"})

        assert asyncio.run(next_node(_ctx(deps))) == "No more nodes to summarize."

    def test_accepts_an_explicit_node_id(self) -> None:
        """Some models call next_node(node_id=...) by analogy with summarize_node.

        Without the parameter each such call is an argument-validation
        failure; pydantic-ai ends the run after three ("Tool 'next_node'
        exceeded max retries count of 3", run e14d5525).
        """
        deps = SummarizerDeps(nodes=[_node("a"), _node("b")], source_id="root")

        out = asyncio.run(next_node(_ctx(deps), "b"))

        assert "node_id: b" in out

    def test_rejects_an_unknown_explicit_id(self) -> None:
        deps = SummarizerDeps(nodes=[_node("a")], source_id="root")

        with pytest.raises(ModelRetry) as excinfo:
            asyncio.run(next_node(_ctx(deps), "z"))

        assert "Unknown node id 'z'" in str(excinfo.value)

    def test_unnamed_walk_stops_after_delivering_every_node(self) -> None:
        """A peek loop must end when the content is already in the history."""
        deps = SummarizerDeps(nodes=[_node("a")], source_id="root")
        ctx = _ctx(deps)

        first = asyncio.run(next_node(ctx))
        second = asyncio.run(next_node(ctx))

        assert "content: c" in first
        assert second.startswith("No more nodes to summarize.")
        assert "content: c" not in second


class TestSummarizeNode:
    """Regression (p863 request_limit storm): a mangled node id used to be
    written to ``deps.results`` unvalidated, so the resume loop saw "progress"
    while the real payload never shrank and re-ran the same session forever.
    """

    def test_records_a_payload_node_and_strips_the_summary(self) -> None:
        deps = SummarizerDeps(nodes=[_node("a")], source_id="root")

        out = asyncio.run(summarize_node(_ctx(deps), "a", "  body  "))

        assert deps.results == {"a": "body"}
        assert deps.current_node is None
        assert "a" in out

    def test_tolerates_surrounding_whitespace_on_the_id(self) -> None:
        deps = SummarizerDeps(nodes=[_node("a")], source_id="root")

        asyncio.run(summarize_node(_ctx(deps), " a ", "body"))

        assert deps.results == {"a": "body"}

    def test_rejects_an_unknown_id_with_a_retry(self) -> None:
        deps = SummarizerDeps(nodes=[_node("a")], source_id="root")

        with pytest.raises(ModelRetry) as excinfo:
            asyncio.run(summarize_node(_ctx(deps), "a/mangled", "body"))

        assert "Unknown node id 'a/mangled'" in str(excinfo.value)
        assert "'a'" in str(excinfo.value)
        assert deps.results == {}


class TestTurnAccounting:
    """Every tool call is counted, so a burnt budget names its loop."""

    def test_each_tool_call_is_counted(self) -> None:
        deps = SummarizerDeps(nodes=[_node("a")], source_id="root")
        ctx = _ctx(deps)
        asyncio.run(next_node(ctx))
        asyncio.run(summarize_node(ctx, "a", "body"))
        assert deps.turns == {"next_node": 1, "summarize_node": 1}


def _ctx(deps: SummarizerDeps) -> RunContext[SummarizerDeps]:
    return cast("RunContext[SummarizerDeps]", _Ctx(deps))


def _node(node_id: str) -> SummaryNode:
    return SummaryNode(id=node_id, heading_chain="h", content="c")

"""Tests for NodeSummarizer (summarizer.py)."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock

import pytest
from pydantic_ai.exceptions import OutputTokenLimitExceeded, UsageLimitExceeded

from kompend.agents.summarizer import DirectSummarizerAgent, SummarizerAgent, make_summarizer_agent
from kompend.agents.types import SummarizerDeps
from kompend.chunking.outline import OutlineNode
from kompend.chunking.summarizer import (
    LevelPlan,
    NodeSummarizer,
    PlanContext,
    PlanEntry,
    PlanMode,
    SummarizerContentPolicy,
    SummarizerSessionPolicy,
    _content_chars_for_window,
    _SplitState,
)
from kompend.core.config._configs import BudgetConfig
from kompend.core.models import (
    Chunk,
    ChunkNode,
    ChunkStrategy,
    ChunkTree,
    ElementType,
    StructuredTable,
)
from kompend.core.types import ReasonCode, StageOutcome
from kompend.core.utils.exceptions import LLMContextOverflowError, LLMOutputError


class _StubAgent:
    """Minimal stand-in for the summarizer agent: returns fixed text."""

    model_string = "test-model"

    def __init__(self, summary: str = "Summary.") -> None:
        self.summary = summary
        self.calls: list = []

    def run(self, deps: SummarizerDeps) -> str:
        self.calls.append(deps)
        for entry in deps.nodes:
            deps.results[entry["id"]] = self.summary
        return self.summary


# ── tests ────────────────────────────────────────────────────────────────


class TestSummarizerSkip:
    def test_single_pass_skipped(self, single_pass_tree: ChunkTree) -> None:
        summarizer = NodeSummarizer(agent=_agent(), content_policy=_policy())
        result = summarizer.summarize(single_pass_tree)
        root = result.nodes["root"]
        assert root.summary == ""

    def test_single_child_skipped_by_default(self, single_child_tree: ChunkTree) -> None:
        summarizer = NodeSummarizer(agent=_agent(), content_policy=_policy(skip_single_child=True))
        summarizer.summarize(single_child_tree)
        wrapper = single_child_tree.nodes["w"]
        assert wrapper.summary == ""

    def test_single_child_summarized_when_disabled(self, single_child_tree: ChunkTree) -> None:
        summarizer = NodeSummarizer(agent=_agent(), content_policy=_policy(skip_single_child=False))
        summarizer.summarize(single_child_tree)
        wrapper = single_child_tree.nodes["w"]
        assert wrapper.summary != ""


class TestSummarizerRequiresAnAgent:
    def test_no_agent_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="requires an agent"):
            NodeSummarizer(agent=None, content_policy=_policy())

    def test_llm_failure_is_contained(self, sample_tree: ChunkTree, caplog: pytest.LogCaptureFixture) -> None:
        """A failed session strands only its own batch — it never raises."""
        failing = MagicMock()
        failing.model_string = "test-model"
        failing.run.side_effect = RuntimeError("model exploded")

        summarizer = NodeSummarizer(agent=failing, content_policy=_policy())
        tree = summarizer.summarize(sample_tree)

        assert tree.nodes["doc_h1"].summary == ""
        assert any("model exploded" in record.message for record in caplog.records)


class TestSummarizerSessionRetry:
    """A mis-called tool is an error, not a payload verdict."""

    def test_a_tool_failure_retries_once_with_a_fresh_conversation(self, sample_tree: ChunkTree, caplog: pytest.LogCaptureFixture) -> None:
        calls: list[object] = []

        class _FlakyAgent:
            model_string = "test-model"

            def run(self, deps: SummarizerDeps) -> str:
                calls.append(deps)
                if len(calls) == 1:
                    raise RuntimeError("Tool 'write_memory' exceeded max retries count of 3")
                deps.results.update({entry["id"]: "Summary." for entry in deps.nodes})
                return "done"

        summarizer = NodeSummarizer(agent=cast(SummarizerAgent, _FlakyAgent()), content_policy=_policy())
        tree = summarizer.summarize(sample_tree)

        assert tree.nodes["doc_h1"].summary == "Summary."
        assert len(calls) == 2  # the failed conversation, then the retry
        assert calls[0] is not calls[1]  # a fresh conversation, not a resumed one
        assert any("retrying once" in record.message for record in caplog.records)

    def test_a_second_failure_is_not_retried_again(self, sample_tree: ChunkTree) -> None:
        calls = 0

        class _BrokenAgent:
            model_string = "test-model"

            def run(self, deps: object) -> str:
                nonlocal calls
                calls += 1
                raise RuntimeError("Tool 'write_memory' exceeded max retries count of 3")

        summarizer = NodeSummarizer(agent=cast(SummarizerAgent, _BrokenAgent()), content_policy=_policy())
        tree = summarizer.summarize(sample_tree)

        assert tree.nodes["doc_h1"].summary == ""
        assert calls == 2  # one attempt plus its single retry, then the remedy


class _DirectStub(DirectSummarizerAgent):
    """Direct summarizer double: one request per payload window."""

    model_string = "test-model"

    def __init__(self, summary: str = "Window summary.") -> None:
        self.summary = summary
        self.calls: list[SummarizerDeps] = []

    def run(self, deps: SummarizerDeps, **_: object) -> str:
        self.calls.append(deps)
        return f"{self.summary} {deps.nodes[0]['id']}"


class TestDirectSummarizer:
    """A window is one request: no tool loop, no per-node turn budget."""

    def test_one_request_per_window(self, sample_tree: ChunkTree) -> None:
        agent = _DirectStub()
        tree = NodeSummarizer(agent=cast(SummarizerAgent, agent), content_policy=_policy()).summarize(sample_tree)

        assert len(agent.calls) >= 2
        assert all(len(call.nodes) == 1 for call in agent.calls)
        assert tree.nodes["doc_h1"].summary == "Window summary. doc_h1"

    def test_a_later_failed_window_keeps_the_earlier_summary(
        self, sample_tree: ChunkTree, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        agent = _DirectStub()
        asked: list[str] = []

        def fail_after_the_first(deps: SummarizerDeps) -> str:
            asked.append(deps.nodes[0]["id"])
            if len(asked) == 1:
                return "Kept."
            raise RuntimeError("model exploded")

        monkeypatch.setattr(agent, "run", fail_after_the_first)
        tree = NodeSummarizer(agent=cast(SummarizerAgent, agent), content_policy=_policy()).summarize(sample_tree)

        first_id = asked[0].split("#w", 1)[0]
        assert tree.nodes[first_id].summary == "Kept."
        assert any("model exploded" in record.message for record in caplog.records)

    def test_an_output_limit_takes_the_split_path(self, sample_tree: ChunkTree, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
        agent = _DirectStub()

        def refuse(deps: SummarizerDeps) -> str:
            raise LLMOutputError("session failed") from OutputTokenLimitExceeded(
                "Model token limit (provider default) exceeded before any response was generated."
            )

        monkeypatch.setattr(agent, "run", refuse)
        policy = SummarizerSessionPolicy(recovery_sessions=3, batch_size=4, stall_retries=0, payload_chars=10_000)
        NodeSummarizer(agent=cast(SummarizerAgent, agent), content_policy=_policy(), session_policy=policy).summarize(sample_tree)

        assert len(agent.calls) < 40
        assert "split floor" in caplog.text

    def test_the_direct_agent_has_its_own_spec(self) -> None:
        agent = make_summarizer_agent(model_string="ollama/gpt-oss:20b", direct=True)

        assert isinstance(agent, DirectSummarizerAgent)
        assert agent.spec is not None
        assert agent.spec.name == "summarizer_direct"


class TestSummarizerLLM:
    def test_llm_called_for_internal_nodes(self, sample_tree: ChunkTree) -> None:
        mock_llm = _session_llm("LLM summary.")

        summarizer = NodeSummarizer(agent=mock_llm, content_policy=_policy())
        summarizer.summarize(sample_tree)

        section1 = sample_tree.nodes["doc_h1"]
        assert section1.summary == "LLM summary."
        assert mock_llm.run.called

    def test_payload_carries_the_node_content(self, sample_tree: ChunkTree) -> None:
        mock_llm = _session_llm("Summary.")

        summarizer = NodeSummarizer(agent=mock_llm, content_policy=_policy())
        summarizer.summarize(sample_tree)

        payload_texts = [entry["content"] for call in mock_llm.run.call_args_list for entry in call[0][0].nodes]
        assert any("SNR" in text or "threshold" in text.lower() for text in payload_texts)

    def test_returns_same_tree_object(self, sample_tree: ChunkTree) -> None:
        summarizer = NodeSummarizer(agent=_agent(), content_policy=_policy())
        result = summarizer.summarize(sample_tree)
        assert result is sample_tree


class TestSummarizerCache:
    def test_cache_hit_skips_llm(self, sample_tree: ChunkTree) -> None:
        mock_llm = _session_llm("Fresh summary.")

        mock_cache = MagicMock()
        mock_cache.get.return_value = "Cached summary."

        summarizer = NodeSummarizer(agent=mock_llm, cache_store=mock_cache, content_policy=_policy())
        summarizer.summarize(sample_tree)

        mock_llm.run.assert_not_called()

    def test_cache_miss_calls_llm(self, sample_tree: ChunkTree) -> None:
        mock_llm = _session_llm("Fresh summary.")

        mock_cache = MagicMock()
        mock_cache.get.return_value = None

        summarizer = NodeSummarizer(agent=mock_llm, cache_store=mock_cache, content_policy=_policy())
        summarizer.summarize(sample_tree)

        assert mock_llm.run.called
        assert mock_cache.set.called

    def test_cache_includes_model_in_deps(self, sample_tree: ChunkTree) -> None:
        mock = MagicMock()
        mock.model_string = "my-model"
        mock_llm = mock
        mock.run.side_effect = lambda deps: deps.results.update({entry["id"]: "Summary." for entry in deps.nodes})

        mock_cache = MagicMock()
        mock_cache.get.return_value = None

        summarizer = NodeSummarizer(agent=mock_llm, cache_store=mock_cache, content_policy=_policy())
        summarizer.summarize(sample_tree)

        for call in mock_cache.set.call_args_list:
            deps = call[0][1]
            assert deps["model"] == "my-model"

    def test_cache_deps_skip_model_when_ignoring(self, sample_tree: ChunkTree) -> None:
        """knox-wflz: ``cache_ignore_model`` reuses summaries across a model switch."""
        mock = MagicMock()
        mock.model_string = "my-model"
        mock_llm = mock
        mock.run.side_effect = lambda deps: deps.results.update({entry["id"]: "Summary." for entry in deps.nodes})

        mock_cache = MagicMock()
        mock_cache.get.return_value = None

        summarizer = NodeSummarizer(agent=mock_llm, cache_store=mock_cache, content_policy=_policy(), cache_ignore_model=True)
        summarizer.summarize(sample_tree)

        assert mock_llm.run.called
        for call in mock_cache.set.call_args_list:
            deps = call[0][1]
            assert "model" not in deps
            assert deps["content_hash"]

    def test_cache_deps_exclude_the_agent_notebook(self, sample_tree: ChunkTree) -> None:
        """The agent notebook is not a cache input: the agent writes it mid-run."""
        mock = MagicMock()
        mock.model_string = "my-model"
        mock_llm = mock
        mock.run.side_effect = lambda deps: deps.results.update({entry["id"]: "Summary." for entry in deps.nodes})

        mock_cache = MagicMock()
        mock_cache.get.return_value = None

        summarizer = NodeSummarizer(agent=mock_llm, cache_store=mock_cache, content_policy=_policy())
        summarizer.summarize(sample_tree)

        for call in mock_cache.set.call_args_list:
            deps = call[0][1]
            assert "memory" not in deps
            assert set(deps) <= {"content_hash", "heading_chain", "model"}


class TestSummarizerStructuredLeaf:
    def test_structured_leaf_content(self) -> None:
        root = ChunkNode(id="r", depth=0)
        section = ChunkNode(id="s", parent_id="r", depth=1, heading_chain=("Data",))
        table_leaf = ChunkNode(
            id="t",
            parent_id="s",
            depth=2,
            heading_chain=("Data",),
            structured=StructuredTable(
                columns=["A", "B"],
                rows=[{"A": "1", "B": "2"}],
                caption="Results table",
            ),
            chunk=_make_chunk("t", "Table: Results table\nA | B\n1 | 2"),
            token_count=10,
        )
        root.children_ids = ["s"]
        section.children_ids = ["t"]

        tree = ChunkTree(
            root_id="r",
            nodes={"r": root, "s": section, "t": table_leaf},
            source_file=Path("d.md"),
            strategy=ChunkStrategy.TWO_LEVEL,
        )

        summarizer = NodeSummarizer(agent=_agent(), content_policy=_policy(skip_single_child=False))
        summarizer.summarize(tree)

        section_node = tree.nodes["s"]
        assert section_node.summary != ""


class TestSummarizerProgress:
    """Meaningful node progress is emitted while a large tree is processed."""

    def test_reports_initial_and_completed_node_counts(self, agentic_tree: ChunkTree) -> None:
        agent = cast(SummarizerAgent, _session_llm())
        summarizer = NodeSummarizer(
            agent=agent,
            content_policy=_policy(),
            session_policy=SummarizerSessionPolicy(recovery_sessions=3, batch_size=2, stall_retries=0, payload_chars=10_000),
        )
        events: list[tuple[int, int, str]] = []
        summarizer.on_progress = lambda current, total, detail: events.append((current, total, detail))

        summarizer.summarize(agentic_tree)

        assert summarizer.progress_units(agentic_tree) == 4
        assert events[0][:2] == (0, 4)
        assert events[-1][:2] == (4, 4)
        assert "doc.md" in events[-1][2]
        assert "nodes" in events[-1][2]

    def test_agentic_run_reports_node_progress_and_rate(self, agentic_tree: ChunkTree) -> None:
        agent = cast(SummarizerAgent, _StubAgent())
        policy = SummarizerSessionPolicy(recovery_sessions=3, batch_size=10, stall_retries=1, payload_chars=100_000)
        events: list[tuple[int, int, str]] = []
        summarizer = NodeSummarizer(agent=agent, content_policy=_policy(), session_policy=policy)
        summarizer.on_progress = lambda current, total, detail: events.append((current, total, detail))

        summarizer.summarize(agentic_tree)

        assert events[0][0] == 0
        assert events[-1][0:2] == (summarizer.progress_units(agentic_tree),) * 2
        assert "nodes" in events[-1][2]
        assert "sessions/min" in events[-1][2]

    def test_progress_names_the_cached_share(self, sample_tree: ChunkTree) -> None:
        """A fully cached tree says so on the bar instead of looking like work."""
        mock_llm = _session_llm("Fresh summary.")
        mock_cache = MagicMock()
        mock_cache.get.return_value = "Cached summary."
        summarizer = NodeSummarizer(agent=mock_llm, cache_store=mock_cache, content_policy=_policy())
        events: list[tuple[int, int, str]] = []
        summarizer.on_progress = lambda current, total, detail: events.append((current, total, detail))

        summarizer.summarize(sample_tree)

        mock_llm.run.assert_not_called()
        assert events[-1][0:2] == (summarizer.progress_units(sample_tree),) * 2
        assert f"{summarizer.progress_units(sample_tree)} cached" in events[-1][2]


class TestSummarizerAgenticResume:
    """Regression (p863 ``ITU-T_P_863__03_2018__root``): one agentic session
    that ran out of its request budget abandoned the rest of the tree.  A
    session that exhausts its budget must be resumed for the nodes it left
    unsummarized, and must stop instead of spinning when a round makes no
    progress.
    """

    def test_resumes_after_request_budget_exhaustion(
        self,
        agentic_tree: ChunkTree,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """The agent boundary re-wraps the budget error, so the stage must see it.

        ``KompendAgentBase.run`` raises ``LLMOutputError`` with the original
        ``UsageLimitExceeded`` one link down the cause chain - that wrap is the
        production shape, and raising the bare exception here is what let a
        dead ``except UsageLimitExceeded`` branch pass review.

        A session that recorded something is a designed resume, not a failure:
        the remaining nodes are simply asked again in a fresh session.
        """
        agent = make_summarizer_agent(model_string="ollama/gpt-oss:20b")
        rounds: list[list[str]] = []

        def _run(deps: SummarizerDeps) -> None:
            ids = [entry["id"] for entry in deps.nodes]
            rounds.append(ids)
            if len(rounds) == 1:
                deps.results[ids[0]] = f"summary {ids[0]}"
                raise LLMOutputError("Agent failed for model 'test-model'") from UsageLimitExceeded("The next request would exceed the request_limit of 3.")
            for node_id in ids:
                deps.results[node_id] = f"summary {node_id}"

        monkeypatch.setattr(agent, "run", _run)
        tree = NodeSummarizer(agent=agent, content_policy=_policy()).summarize(agentic_tree)

        assert len(rounds) == 2
        assert len(rounds[0]) == 4
        assert rounds[0][0] not in rounds[1]
        assert set(rounds[1]) == set(rounds[0]) - {rounds[0][0]}
        for node_id in rounds[0]:
            assert tree.nodes[node_id].summary == f"summary {node_id}"
        # The recorded summary is kept, so there is nothing to split and no
        # line claiming a failure.
        assert "failed" not in caplog.text.lower()

    def test_stops_when_a_round_records_nothing(
        self,
        agentic_tree: ChunkTree,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A session that records nothing shrinks the batch, never repeats it.

        Re-asking a byte-identical payload spends the same request budget the
        same way, so the loop halves the batch instead. It must terminate:
        at the split floor the nodes are left unsummarized rather than
        spinning.
        """
        agent = make_summarizer_agent(model_string="ollama/gpt-oss:20b")
        rounds: list[list[str]] = []

        def _run(deps: SummarizerDeps) -> None:
            rounds.append([entry["id"] for entry in deps.nodes])
            raise LLMOutputError("Agent failed for model 'test-model'") from UsageLimitExceeded("The next request would exceed the request_limit of 3.")

        monkeypatch.setattr(agent, "run", _run)
        tree = NodeSummarizer(agent=agent, content_policy=_policy()).summarize(agentic_tree)

        # No round repeats an earlier payload: every retry is strictly smaller.
        for earlier, later in zip(rounds, rounds[1:], strict=False):
            assert len(later) < len(earlier) or not set(later) <= set(earlier)
        assert len(set(map(tuple, rounds))) == len(rounds)
        for node_id in rounds[0]:
            assert not tree.nodes[node_id].summary

    def test_a_single_node_shrinks_the_window_instead_of_being_dropped(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """At batch limit 1 the window is the only unit left to shrink.

        A node larger than the model's history budget makes every request
        fight its own history, so halving the batch cannot help; halving the
        window can, and it must happen before the node is given up.
        """
        root = ChunkNode(id="r", depth=0)
        section = ChunkNode(id="s", parent_id="r", depth=1, heading_chain=("Big",))
        leaves = [
            ChunkNode(
                id=f"b{index}",
                parent_id="s",
                depth=2,
                heading_chain=("Big",),
                chunk=_make_chunk(f"b{index}", "y" * 1_500),
                token_count=600,
            )
            for index in range(2)
        ]
        section.children_ids = [leaf.id for leaf in leaves]
        root.children_ids = ["s"]
        source = ChunkTree(
            root_id="r",
            nodes={"r": root, "s": section, **{leaf.id: leaf for leaf in leaves}},
            source_file=Path("big.md"),
            strategy=ChunkStrategy.TWO_LEVEL,
        )

        agent = make_summarizer_agent(model_string="ollama/gpt-oss:20b")
        rounds: list[list[tuple[str, str]]] = []

        def _run(deps: SummarizerDeps) -> None:
            rounds.append([(entry["id"], entry["content"]) for entry in deps.nodes])
            raise LLMOutputError("Agent failed for model 'test-model'") from UsageLimitExceeded("The next request would exceed the request_limit of 3.")

        monkeypatch.setattr(agent, "run", _run)
        tree = NodeSummarizer(
            agent=agent,
            content_policy=_policy(window_chars=2_000),
            session_policy=SummarizerSessionPolicy(recovery_sessions=3, batch_size=1, stall_retries=0, payload_chars=10_000),
        ).summarize(source)

        first, second = rounds[0], rounds[1]
        assert len(first) == 2
        assert len(second) == 1
        assert second[0][0] == first[0][0]
        assert len(second[0][1]) < len(first[0][1])
        assert "shrunk" in caplog.text
        # The floor is reached on the next failure, and nothing is invented.
        assert not tree.nodes["s"].summary

    def test_a_single_window_session_hands_the_text_over_without_a_peek(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """One window is one summary, so the prompt carries the content.

        Run e14d5525 dropped nine nodes at the ~7 128-character window floor:
        a model that kept calling ``next_node()`` burned the session's turns
        without recording a summary. With a single payload entry the text is
        in the prompt and the node is pre-marked delivered, so a stray peek
        cannot paste the same window again.
        """
        root = ChunkNode(id="r", depth=0)
        section = ChunkNode(id="s", parent_id="r", depth=1, heading_chain=("Small",))
        leaves = [
            ChunkNode(
                id=f"b{index}",
                parent_id="s",
                depth=2,
                heading_chain=("Small",),
                chunk=_make_chunk(f"b{index}", "y" * 1_500),
                token_count=600,
            )
            for index in range(2)
        ]
        section.children_ids = [leaf.id for leaf in leaves]
        root.children_ids = ["s"]
        source = ChunkTree(
            root_id="r",
            nodes={"r": root, "s": section, **{leaf.id: leaf for leaf in leaves}},
            source_file=Path("small.md"),
            strategy=ChunkStrategy.TWO_LEVEL,
        )

        agent = make_summarizer_agent(model_string="ollama/gpt-oss:20b")
        seen: list[SummarizerDeps] = []

        def _run(deps: SummarizerDeps) -> None:
            seen.append(deps)
            deps.results[deps.nodes[0]["id"]] = "summary"

        monkeypatch.setattr(agent, "run", _run)
        tree = NodeSummarizer(
            agent=agent,
            content_policy=_policy(window_chars=10_000),
            session_policy=SummarizerSessionPolicy(recovery_sessions=3, batch_size=1, stall_retries=0, payload_chars=10_000),
        ).summarize(source)

        assert len(seen) == 1
        assert [entry["id"] for entry in seen[0].nodes] == ["s"]
        assert "s" in seen[0].delivered
        prompt = agent.render_user_prompt(seen[0])
        assert "node_id: s" in prompt
        assert "content:" in prompt
        assert "Do not call next_node()" in prompt
        assert tree.nodes["s"].summary == "summary"

    def test_a_single_window_prose_answer_becomes_the_summary(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The one-window prompt asks for the text itself; a prose answer counts.

        Run e14d5525 dropped nine nodes at the window floor: each session was
        one window, the model answered in prose instead of calling
        summarize_node(), and the stage recorded nothing. The answer is the
        summary, so it must be kept.
        """
        root = ChunkNode(id="r", depth=0)
        section = ChunkNode(id="s", parent_id="r", depth=1, heading_chain=("Small",))
        leaves = [
            ChunkNode(
                id=f"b{index}",
                parent_id="s",
                depth=2,
                heading_chain=("Small",),
                chunk=_make_chunk(f"b{index}", "y" * 1_500),
                token_count=600,
            )
            for index in range(2)
        ]
        section.children_ids = [leaf.id for leaf in leaves]
        root.children_ids = ["s"]
        source = ChunkTree(
            root_id="r",
            nodes={"r": root, "s": section, **{leaf.id: leaf for leaf in leaves}},
            source_file=Path("small.md"),
            strategy=ChunkStrategy.TWO_LEVEL,
        )

        agent = make_summarizer_agent(model_string="ollama/gpt-oss:20b")
        monkeypatch.setattr(agent, "run", lambda deps: "  A concise summary.  ")
        tree = NodeSummarizer(
            agent=agent,
            content_policy=_policy(window_chars=10_000),
            session_policy=SummarizerSessionPolicy(recovery_sessions=3, batch_size=1, stall_retries=0, payload_chars=10_000),
        ).summarize(source)

        assert tree.nodes["s"].summary == "A concise summary."

    def test_junk_ids_do_not_count_as_progress(
        self,
        agentic_tree: ChunkTree,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A model that mangles ids must not freeze the payload and re-run forever."""
        agent = make_summarizer_agent(model_string="ollama/gpt-oss:20b")
        rounds: list[list[str]] = []

        def _run(deps: SummarizerDeps) -> None:
            rounds.append([entry["id"] for entry in deps.nodes])
            deps.results[f"not-a-node-{len(rounds)}"] = "junk"

        monkeypatch.setattr(agent, "run", _run)
        tree = NodeSummarizer(agent=agent, content_policy=_policy()).summarize(agentic_tree)

        assert len(rounds) == 1
        for node_id in rounds[0]:
            assert not tree.nodes[node_id].summary

    def test_single_round_when_the_budget_suffices(
        self,
        agentic_tree: ChunkTree,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        agent = make_summarizer_agent(model_string="ollama/gpt-oss:20b")
        rounds: list[list[str]] = []

        def _run(deps: SummarizerDeps) -> None:
            rounds.append([entry["id"] for entry in deps.nodes])
            for node_id in rounds[-1]:
                deps.results[node_id] = f"summary {node_id}"

        monkeypatch.setattr(agent, "run", _run)
        tree = NodeSummarizer(agent=agent, content_policy=_policy()).summarize(agentic_tree)

        assert len(rounds) == 1
        for node_id in rounds[0]:
            assert tree.nodes[node_id].summary == f"summary {node_id}"


class TestSummarizerAgenticBatching:
    """Batch size and stall retries come from ``SummarizerSessionPolicy``.

    A session that records nothing must not abandon the whole tree: it only
    strands its own batch, and that batch is retried per the policy.
    """

    def test_sessions_are_bounded_by_the_policy(
        self,
        agentic_tree: ChunkTree,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        agent = make_summarizer_agent(model_string="ollama/gpt-oss:20b")
        rounds: list[list[str]] = []

        def _run(deps: SummarizerDeps) -> None:
            rounds.append([entry["id"] for entry in deps.nodes])
            for node_id in rounds[-1]:
                deps.results[node_id] = f"summary {node_id}"

        monkeypatch.setattr(agent, "run", _run)
        policy = SummarizerSessionPolicy(recovery_sessions=3, batch_size=2, stall_retries=0, payload_chars=100_000)
        tree = NodeSummarizer(agent=agent, content_policy=_policy(), session_policy=policy).summarize(agentic_tree)

        assert [len(round) for round in rounds] == [2, 2]
        for node_id in ("s0", "s1", "s2", "r"):
            assert tree.nodes[node_id].summary == f"summary {node_id}"

    def test_stalled_batch_does_not_abandon_the_rest(
        self,
        agentic_tree: ChunkTree,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        agent = make_summarizer_agent(model_string="ollama/gpt-oss:20b")
        rounds: list[list[str]] = []

        def _run(deps: SummarizerDeps) -> None:
            rounds.append([entry["id"] for entry in deps.nodes])
            if len(rounds) == 1:
                return  # model answers in prose: no summarize_node() calls
            for node_id in rounds[-1]:
                deps.results[node_id] = f"summary {node_id}"

        monkeypatch.setattr(agent, "run", _run)
        policy = SummarizerSessionPolicy(recovery_sessions=3, batch_size=2, stall_retries=0, payload_chars=100_000)
        tree = NodeSummarizer(agent=agent, content_policy=_policy(), session_policy=policy).summarize(agentic_tree)

        assert len(rounds) == 2
        for node_id in rounds[0]:
            assert not tree.nodes[node_id].summary
        for node_id in rounds[1]:
            assert tree.nodes[node_id].summary == f"summary {node_id}"

    def test_stalled_batch_is_retried_per_policy(
        self,
        agentic_tree: ChunkTree,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        agent = make_summarizer_agent(model_string="ollama/gpt-oss:20b")
        rounds: list[list[str]] = []

        def _run(deps: SummarizerDeps) -> None:
            rounds.append([entry["id"] for entry in deps.nodes])
            if len(rounds) == 1:
                return  # first attempt records nothing
            for node_id in rounds[-1]:
                deps.results[node_id] = f"summary {node_id}"

        monkeypatch.setattr(agent, "run", _run)
        policy = SummarizerSessionPolicy(recovery_sessions=3, batch_size=2, stall_retries=1, payload_chars=100_000)
        tree = NodeSummarizer(agent=agent, content_policy=_policy(), session_policy=policy).summarize(agentic_tree)

        assert [len(round) for round in rounds] == [2, 2, 2]
        for node_id in ("s0", "s1", "s2", "r"):
            assert tree.nodes[node_id].summary == f"summary {node_id}"


class TestSummarizerPayloadBound:
    """The payload budget splits a request; it must never drop a node.

    Regression (run 5861db13): a batch window whose content exceeded the
    payload budget packed only its head, and the tail nodes — silently
    un-pended because they were absent from the payload — were never asked
    and never summarized. The run ended with ``left 2 node(s) unsummarized``
    and no log line saying which or why.
    """

    def test_a_node_the_payload_budget_skips_stays_pending(
        self,
        agentic_tree: ChunkTree,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Nodes behind a full payload budget are asked in the next session."""
        agent = make_summarizer_agent(model_string="ollama/gpt-oss:20b")
        rounds: list[list[str]] = []

        def _run(deps: SummarizerDeps) -> None:
            rounds.append([entry["id"] for entry in deps.nodes])
            for entry in deps.nodes:
                deps.results[entry["id"]] = f"summary {entry['id']}"

        monkeypatch.setattr(agent, "run", _run)
        policy = SummarizerSessionPolicy(recovery_sessions=3, batch_size=10, stall_retries=2, payload_chars=30)
        tree = NodeSummarizer(agent=agent, content_policy=_policy(), session_policy=policy).summarize(agentic_tree)

        # The budget fits one section's content per session: the tail of the
        # first batch window (s1, then s0) waits its turn instead of being
        # abandoned — each comes back as its own later session.
        assert len(rounds) >= 3
        assert ["s1"] in rounds
        assert ["s0"] in rounds
        for node_id in ("s0", "s1", "s2", "r"):
            assert tree.nodes[node_id].summary == f"summary {node_id}"

    def test_the_tail_warning_names_the_nodes(
        self,
        agentic_tree: ChunkTree,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A node dropped by stall strikes is named in the tail warning."""
        agent = make_summarizer_agent(model_string="ollama/gpt-oss:20b")

        def _run(deps: SummarizerDeps) -> None:
            pass  # records nothing: every payload id takes a stall strike

        monkeypatch.setattr(agent, "run", _run)
        policy = SummarizerSessionPolicy(recovery_sessions=3, batch_size=10, stall_retries=0, payload_chars=100_000)
        NodeSummarizer(agent=agent, content_policy=_policy(), session_policy=policy).summarize(agentic_tree)

        assert "left 4 node(s) unsummarized after 1 session(s)" in caplog.text
        for node_id in ("s0", "s1", "s2", "r"):
            assert node_id in caplog.text


class TestSummarizerOversizeSplit:
    """A payload the provider refuses is split, never re-asked byte-identical.

    Covers both sides of the budget: pydantic-ai's ``OutputTokenLimitExceeded``
    (the provider's default output ceiling, ``finish_reason == 'length'``)
    and a named input-window overflow. Either way the batch halves and the
    payload budget shrinks with no stall retry spent; a batch that still does
    not fit at the split floor is named and left unsummarized.
    """

    def test_output_limit_splits_and_recovers(
        self,
        agentic_tree: ChunkTree,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        agent = make_summarizer_agent(model_string="ollama/gpt-oss:20b")
        rounds: list[list[str]] = []
        calls = 0

        def _run(deps: SummarizerDeps) -> None:
            nonlocal calls
            rounds.append([entry["id"] for entry in deps.nodes])
            calls += 1
            if calls == 1:
                raise LLMOutputError("session failed") from OutputTokenLimitExceeded(
                    "Model token limit (provider default) exceeded before any response was generated. "
                    "Increase the `max_tokens` model setting, or simplify the prompt to result in a shorter "
                    "response that will fit within the limit."
                )
            for node_id in rounds[-1]:
                deps.results[node_id] = f"summary {node_id}"

        monkeypatch.setattr(agent, "run", _run)
        policy = SummarizerSessionPolicy(recovery_sessions=3, batch_size=4, stall_retries=0, payload_chars=100_000)
        tree = NodeSummarizer(agent=agent, content_policy=_policy(), session_policy=policy).summarize(agentic_tree)

        assert [len(round) for round in rounds] == [4, 2, 2]
        for node_id in ("s0", "s1", "s2", "r"):
            assert tree.nodes[node_id].summary == f"summary {node_id}"
        assert "splitting into smaller windows" in caplog.text
        assert "spent its answer window" in caplog.text
        assert "provider's input window" not in caplog.text

    def test_input_overflow_learns_the_stated_window(
        self,
        agentic_tree: ChunkTree,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        agent = make_summarizer_agent(model_string="ollama/gpt-oss:20b")
        rounds: list[list[str]] = []
        calls = 0

        def _run(deps: SummarizerDeps) -> None:
            nonlocal calls
            rounds.append([entry["id"] for entry in deps.nodes])
            calls += 1
            if calls == 1:
                raise LLMContextOverflowError("request (20000 tokens) exceeds the available context size (16384 tokens)")
            for node_id in rounds[-1]:
                deps.results[node_id] = f"summary {node_id}"

        monkeypatch.setattr(agent, "run", _run)
        policy = SummarizerSessionPolicy(recovery_sessions=3, batch_size=4, stall_retries=0, payload_chars=100_000)
        tree = NodeSummarizer(agent=agent, content_policy=_policy(), session_policy=policy).summarize(agentic_tree)

        assert [len(round) for round in rounds] == [4, 2, 2]
        for node_id in ("s0", "s1", "s2", "r"):
            assert tree.nodes[node_id].summary == f"summary {node_id}"
        assert "clamping summarizer session payload" in caplog.text
        assert "provider's input window" in caplog.text
        assert "spent its answer window" not in caplog.text

    def test_persistent_overflow_abandons_at_the_floor(
        self,
        agentic_tree: ChunkTree,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        agent = make_summarizer_agent(model_string="ollama/gpt-oss:20b")
        rounds: list[list[str]] = []

        def _run(deps: SummarizerDeps) -> None:
            rounds.append([entry["id"] for entry in deps.nodes])
            raise LLMContextOverflowError("request (9000 tokens) exceeds the available context size (8192 tokens)")

        monkeypatch.setattr(agent, "run", _run)
        policy = SummarizerSessionPolicy(recovery_sessions=3, batch_size=4, stall_retries=0, payload_chars=100_000)
        tree = NodeSummarizer(agent=agent, content_policy=_policy(), session_policy=policy).summarize(agentic_tree)

        # Terminates instead of halving forever: every node named at the floor.
        assert len(rounds) < 40
        for node_id in ("s0", "s1", "s2", "r"):
            assert not tree.nodes[node_id].summary
        assert "split floor" in caplog.text
        assert "leaving unsummarized" in caplog.text


class TestSummarizerWindowing:
    """Content longer than the per-call budget is split — never truncated."""

    def test_the_default_window_leaves_room_for_the_answer(self) -> None:
        """A window that fills the whole request leaves the model no room.

        The derived window is half the payload budget, so every request keeps
        room for reasoning and for the answer.
        """
        policy = SummarizerContentPolicy.from_config(BudgetConfig(), payload_chars=48_000)

        assert policy.window_chars == 24_000

    def test_configured_window_overrides_request_payload_budget(self) -> None:
        budget = BudgetConfig(summary_window_chars=12_000)

        policy = SummarizerContentPolicy.from_config(budget, payload_chars=48_000)

        assert policy.window_chars == 12_000

    def test_agentic_payload_carries_every_window(self, monkeypatch: pytest.MonkeyPatch) -> None:
        agent = make_summarizer_agent("test-model")
        seen: list[list[tuple[str, str]]] = []

        def _run(deps: SummarizerDeps) -> None:
            seen.append([(entry["id"], entry["content"]) for entry in deps.nodes])
            for entry in deps.nodes:
                deps.results[entry["id"]] = f"summary {entry['id']}"

        monkeypatch.setattr(agent, "run", _run)
        policy = SummarizerSessionPolicy(recovery_sessions=3, batch_size=10, stall_retries=1, payload_chars=100_000)
        tree = NodeSummarizer(agent=agent, content_policy=_policy(window_chars=40), session_policy=policy).summarize(_long_tree())

        entries = [entry for session in seen for entry in session]
        ids = [entry_id for entry_id, _ in entries]
        assert any(entry_id.startswith("s#w") for entry_id in ids)
        assert any("TAIL-MARKER" in content for _, content in entries)
        assert tree.nodes["s"].summary != ""

    def test_agentic_payload_is_bounded_by_the_session_payload_size(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A payload never exceeds its character budget; the rest is asked later."""
        agent = make_summarizer_agent("test-model")
        seen: list[list[str]] = []

        def _run(deps: SummarizerDeps) -> None:
            entries = list(deps.nodes)
            seen.append([entry["id"] for entry in entries])
            assert sum(len(entry["content"]) for entry in entries) <= 120
            for entry in entries:
                deps.results[entry["id"]] = f"summary {entry['id']}"

        monkeypatch.setattr(agent, "run", _run)
        policy = SummarizerSessionPolicy(recovery_sessions=3, batch_size=10, stall_retries=1, payload_chars=120)
        tree = NodeSummarizer(agent=agent, content_policy=_policy(window_chars=50), session_policy=policy).summarize(_long_tree())

        # The long node needs several windows, so it takes several sessions -
        # and every window is eventually summarised.
        assert len(seen) > 1
        assert tree.nodes["s"].summary != ""

    def test_agentic_window_size_comes_from_the_config(self, monkeypatch: pytest.MonkeyPatch) -> None:
        agent = make_summarizer_agent("test-model")
        seen: list[list[str]] = []

        def _run(deps: SummarizerDeps) -> None:
            seen.append([entry["id"] for entry in deps.nodes])
            for entry in deps.nodes:
                deps.results[entry["id"]] = f"summary {entry['id']}"

        monkeypatch.setattr(agent, "run", _run)
        policy = SummarizerSessionPolicy(recovery_sessions=3, batch_size=100, stall_retries=1, payload_chars=100_000)
        NodeSummarizer(agent=agent, content_policy=_policy(window_chars=40), session_policy=policy).summarize(_long_tree())
        small_window_entries = [entry_id for session in seen for entry_id in session]

        seen.clear()
        NodeSummarizer(agent=agent, content_policy=_policy(window_chars=4000), session_policy=policy).summarize(_long_tree())
        large_window_entries = [entry_id for session in seen for entry_id in session]

        # A bigger window means fewer summarize calls — never fewer windows of
        # content.
        assert len(small_window_entries) > len(large_window_entries)


class _RecordingPlanner:
    """Planner stand-in recording every consulted child, expanding all."""

    def __init__(self) -> None:
        self.consulted: list[str] = []

    def plan_level(
        self,
        *,
        outline: Sequence[OutlineNode],
        depth: int,
        context: PlanContext,
    ) -> LevelPlan:
        self.consulted.extend(entry.node_id for entry in outline)
        return LevelPlan(entries=tuple(PlanEntry(node_id=entry.node_id, mode=PlanMode.EXPAND, focus=None, reason=None) for entry in outline))


class TestPlanTreeConsultation:
    def test_planner_is_never_asked_about_leaves(self) -> None:
        root = ChunkNode(id="r", depth=0)
        section = ChunkNode(id="s", parent_id="r", depth=1, heading_chain=("S",))
        leaves = [
            ChunkNode(
                id=leaf_id,
                parent_id=parent_id,
                depth=2,
                heading_chain=("S",),
                chunk=_make_chunk(leaf_id, f"body {leaf_id}"),
            )
            for leaf_id, parent_id in (("l1", "s"), ("l2", "s"), ("l3", "r"))
        ]
        section.children_ids = ["l1", "l2"]
        root.children_ids = ["s", "l3"]
        tree = ChunkTree(
            root_id="r",
            nodes={node.id: node for node in [root, section, *leaves]},
            source_file=Path("doc.md"),
            strategy=ChunkStrategy.TWO_LEVEL,
        )
        planner = _RecordingPlanner()
        summarizer = NodeSummarizer(agent=_agent(), content_policy=_policy(), planner=planner)
        eligible = summarizer._eligible_nodes(tree)

        work_ids, _skip, _focus, expand_count, planner_calls = summarizer._plan_tree(
            tree, PlanContext(tree_hash="h", title="t"), frozenset(node.id for node in eligible)
        )

        # Only the summarizable child is consulted: the root-level leaf and
        # the section's leaves pay for no verdict.
        assert planner.consulted == ["s"]
        assert planner_calls == 1
        assert work_ids == {"r", "s"}
        assert expand_count == 1


class TestSummarizerTurnBurn:
    """A budget spent in seconds names the call the model looped on."""

    def test_a_fast_exhaustion_names_the_histogram(self, caplog: pytest.LogCaptureFixture) -> None:
        summarizer = NodeSummarizer(agent=_agent(), content_policy=_policy())
        with caplog.at_level("WARNING"):
            summarizer._report_fast_exhaustion([{"id": "a", "heading_chain": "H", "content": "c"}], {"next_node": 16}, 17.0)  # noqa: SLF001
        assert "spent its turn budget in 17.0s" in caplog.text
        assert "next_node x16" in caplog.text

    def test_a_slow_exhaustion_is_a_long_generation(self, caplog: pytest.LogCaptureFixture) -> None:
        summarizer = NodeSummarizer(agent=_agent(), content_policy=_policy())
        with caplog.at_level("WARNING"):
            summarizer._report_fast_exhaustion([{"id": "a", "heading_chain": "H", "content": "c"}], {"next_node": 2}, 120.0)  # noqa: SLF001
        assert "turn budget" not in caplog.text


class TestSummarizerLearnedFloor:
    """A provider-stated window below the configured floor still shrinks the unit.

    The floor is a fraction of the *configured* payload budget, so a server
    that serves a much smaller slot can leave it above the real window. The
    node must then shrink past that floor instead of being dropped (run
    191e31e6: 64 000-token config against a 4 096-token server, "prompt of
    36656 tokens fills the context").
    """

    def test_a_stated_window_below_the_configured_floor_still_shrinks(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        root = ChunkNode(id="r", depth=0)
        section = ChunkNode(id="s", parent_id="r", depth=1, heading_chain=("Big",))
        leaves = [
            ChunkNode(
                id=f"b{index}",
                parent_id="s",
                depth=2,
                heading_chain=("Big",),
                chunk=_make_chunk(f"b{index}", "y" * 15_000),
                token_count=3_750,
            )
            for index in range(2)
        ]
        section.children_ids = [leaf.id for leaf in leaves]
        root.children_ids = ["s"]
        source = ChunkTree(
            root_id="r",
            nodes={"r": root, "s": section, **{leaf.id: leaf for leaf in leaves}},
            source_file=Path("big.md"),
            strategy=ChunkStrategy.TWO_LEVEL,
        )

        # What a 2 000-token server can carry: the answer reserve and the
        # safety margin come off the top, so the ceiling is far below
        # tokens_to_chars(2000).
        ceiling = _content_chars_for_window(2_000)
        agent = make_summarizer_agent(model_string="ollama/gpt-oss:20b")
        payload_sizes: list[int] = []

        def _run(deps: SummarizerDeps) -> str:
            total = sum(len(entry["content"]) for entry in deps.nodes)
            payload_sizes.append(total)
            if total > ceiling:
                raise LLMContextOverflowError("prompt of 2000 tokens fills the context")
            return "ok"

        monkeypatch.setattr(agent, "run", _run)
        tree = NodeSummarizer(
            agent=agent,
            content_policy=_policy(window_chars=20_000),
            session_policy=SummarizerSessionPolicy(recovery_sessions=3, batch_size=1, stall_retries=0, payload_chars=100_000),
        ).summarize(source)

        assert payload_sizes[-1] <= ceiling
        assert "leaving unsummarized" not in caplog.text
        assert f"shrunk to ~{ceiling} chars" in caplog.text
        assert tree.nodes["s"].summary


class TestSummarizerBatchRecovery:
    """A halved batch limit is restored after the provider accepts work again.

    A provider refusal halves the batch limit for the rest of the tree
    (run 9df83a8a: 246 of 942 nodes in 5h 30m, one node per session). A
    session that answered shows the model can carry that many nodes again.
    """

    def test_the_limit_climbs_back_after_three_successful_sessions(self) -> None:
        split = _SplitState(batch_limit=2, payload_budget=100_000, window_chars=1_000, full_batch_limit=8)

        split.note_success()
        split.note_success()
        assert split.recover_batch_limit() is False
        split.note_success()
        assert split.recover_batch_limit() is True
        assert split.batch_limit == 4

    def test_a_failed_session_resets_the_recovery_count(self) -> None:
        split = _SplitState(batch_limit=2, payload_budget=100_000, window_chars=1_000, full_batch_limit=8)

        split.note_success()
        split.note_success()
        split.note_failure()
        split.note_success()
        assert split.recover_batch_limit() is False
        split.note_success()
        split.note_success()
        assert split.recover_batch_limit() is True
        assert split.batch_limit == 4

    def test_zero_recovery_sessions_keeps_the_halved_limit(self) -> None:
        split = _SplitState(
            batch_limit=2,
            payload_budget=100_000,
            window_chars=1_000,
            full_batch_limit=8,
            recovery_sessions=0,
        )

        for _ in range(10):
            split.note_success()
        assert split.recover_batch_limit() is False
        assert split.batch_limit == 2

    def test_the_limit_never_exceeds_the_configured_one(self) -> None:
        split = _SplitState(batch_limit=8, payload_budget=100_000, window_chars=1_000, full_batch_limit=8)

        for _ in range(3):
            split.note_success()
        assert split.recover_batch_limit() is False
        assert split.batch_limit == 8

    def test_one_refusal_does_not_cripple_the_rest_of_the_tree(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        agent = make_summarizer_agent(model_string="ollama/gpt-oss:20b")
        rounds: list[int] = []
        calls = 0

        def _run(deps: SummarizerDeps) -> None:
            nonlocal calls
            rounds.append(len(deps.nodes))
            calls += 1
            if calls == 1:
                raise LLMContextOverflowError("request (9000 tokens) exceeds the available context size (8192 tokens)")
            for entry in deps.nodes:
                deps.results[entry["id"]] = f"summary {entry['id']}"

        monkeypatch.setattr(agent, "run", _run)
        tree = _wide_tree(8)
        policy = SummarizerSessionPolicy(recovery_sessions=3, batch_size=8, stall_retries=0, payload_chars=100_000)
        result = NodeSummarizer(agent=agent, content_policy=_policy(), session_policy=policy).summarize(tree)

        # 8 refused, then the half-batches that answered, then the rest.
        assert rounds[0] == 8
        for node_id in ("r", "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7"):
            assert result.nodes[node_id].summary == f"summary {node_id}"
        assert "batch limit back up to" in caplog.text


class TestSummarizerFallbackChain:
    """The chain of fallback models is asked for a payload the primary refused.

    The pydantic-ai failover covers a failed model call; a payload the
    provider refuses is raised after the response (``finish_reason='length'``
    with no content), so the chain never sees it (run 9df83a8a: 11 nodes
    dropped at 25-35 minutes each).
    """

    def test_a_fallback_model_answers_a_payload_the_primary_refused(
        self,
        agentic_tree: ChunkTree,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        primary = make_summarizer_agent(model_string="ollama/primary")
        fallback = make_summarizer_agent(model_string="ollama/fallback")
        asked: list[str] = []

        def _primary_run(deps: SummarizerDeps) -> None:
            raise LLMContextOverflowError("request (9000 tokens) exceeds the available context size (8192 tokens)")

        def _fallback_run(deps: SummarizerDeps) -> str:
            asked.append(fallback.model_string)
            for entry in deps.nodes:
                deps.results[entry["id"]] = f"fallback {entry['id']}"
            return "done"

        monkeypatch.setattr(primary, "run", _primary_run)
        monkeypatch.setattr(fallback, "run", _fallback_run)
        policy = SummarizerSessionPolicy(recovery_sessions=3, batch_size=4, stall_retries=0, payload_chars=100_000)
        tree = NodeSummarizer(
            agent=primary,
            content_policy=_policy(),
            session_policy=policy,
            fallback_agents=[fallback],
        ).summarize(agentic_tree)

        assert asked, "the chain was never asked"
        for node_id in ("s0", "s1", "s2", "r"):
            assert tree.nodes[node_id].summary.startswith("fallback")
        assert "could not carry them" in caplog.text

    def test_a_node_stays_unsummarized_when_no_model_answers(
        self,
        agentic_tree: ChunkTree,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        primary = make_summarizer_agent(model_string="ollama/primary")
        fallback = make_summarizer_agent(model_string="ollama/fallback")

        def _refuse(deps: SummarizerDeps) -> None:
            raise LLMContextOverflowError("request (9000 tokens) exceeds the available context size (8192 tokens)")

        monkeypatch.setattr(primary, "run", _refuse)
        monkeypatch.setattr(fallback, "run", _refuse)
        policy = SummarizerSessionPolicy(recovery_sessions=3, batch_size=4, stall_retries=0, payload_chars=100_000)
        tree = NodeSummarizer(
            agent=primary,
            content_policy=_policy(),
            session_policy=policy,
            fallback_agents=[fallback],
        ).summarize(agentic_tree)

        for node_id in ("s0", "s1", "s2", "r"):
            assert not tree.nodes[node_id].summary
        assert "refused part of the payload" in caplog.text


class TestSummarizerUnsummarizedRecord:
    """The nodes without a summary are a ledger row, not a log line."""

    def test_the_ledger_row_names_the_unsummarized_nodes(
        self,
        agentic_tree: ChunkTree,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        agent = make_summarizer_agent(model_string="ollama/gpt-oss:20b")
        db = tmp_path / "led.db"

        def _run(deps: SummarizerDeps) -> None:
            pass  # records nothing: every payload id takes a stall strike

        monkeypatch.setattr(agent, "run", _run)
        policy = SummarizerSessionPolicy(recovery_sessions=3, batch_size=10, stall_retries=0, payload_chars=100_000)
        NodeSummarizer(agent=agent, content_policy=_policy(), session_policy=policy, ledger_db_path=db).summarize(agentic_tree)

        rows = _ledger_rows(db)
        assert rows, "the unsummarized nodes were not recorded"
        source, stage, outcome, reason_code, detail = rows[-1]
        assert source == "doc.md"
        assert stage == "summarize"
        assert outcome == StageOutcome.PARTIAL.value
        assert reason_code == ReasonCode.UNSUMMARIZED_NODES.value
        assert "unsummarized" in detail
        for node_id in ("s0", "s1", "s2", "r"):
            assert node_id in detail


def _session_llm(summary: str = "Summary.") -> MagicMock:
    """A MagicMock agent obeying the session contract: records into deps.results."""
    mock = MagicMock()
    mock.model_string = "test-model"
    mock.run.side_effect = lambda deps: deps.results.update({entry["id"]: summary for entry in deps.nodes})
    return mock


def _agent(summary: str = "Summary.") -> SummarizerAgent:
    return cast(SummarizerAgent, _StubAgent(summary))


def _policy(
    window_chars: int | None = None,
    skip_single_child: bool | None = None,
) -> SummarizerContentPolicy:
    """Content policy from the config defaults, with optional overrides."""
    policy = SummarizerContentPolicy.from_config(BudgetConfig(), payload_chars=10_000)
    if window_chars is not None:
        policy = replace(policy, window_chars=window_chars)
    if skip_single_child is not None:
        policy = replace(policy, skip_single_child=skip_single_child)
    return policy


# ── fixtures ─────────────────────────────────────────────────────────────


def _long_tree() -> ChunkTree:
    """Root → one section with four long leaves (the last one is the tail)."""
    root = ChunkNode(id="r", depth=0)
    section = ChunkNode(id="s", parent_id="r", depth=1, heading_chain=("Intro",))
    leaves: list[ChunkNode] = []
    for index in range(4):
        text = f"line {index} " + "x" * 700 + (". TAIL-MARKER" if index == 3 else "")
        leaves.append(
            ChunkNode(
                id=f"l{index}",
                parent_id="s",
                depth=2,
                heading_chain=("Intro",),
                chunk=_make_chunk(f"l{index}", text),
                token_count=30,
            )
        )
    section.children_ids = [leaf.id for leaf in leaves]
    root.children_ids = ["s"]
    nodes = {node.id: node for node in [root, section, *leaves]}
    return ChunkTree(
        root_id="r",
        nodes=nodes,
        source_file=Path("doc.md"),
        strategy=ChunkStrategy.TWO_LEVEL,
    )


@pytest.fixture
def sample_tree() -> ChunkTree:
    """Build a 5-node tree: root → section (leaf-a, leaf-b) + section-c."""
    root = ChunkNode(id="doc_root", depth=0)
    section1 = ChunkNode(
        id="doc_h1",
        parent_id="doc_root",
        depth=1,
        heading_chain=("Introduction",),
    )
    leaf_a = ChunkNode(
        id="doc_t1",
        parent_id="doc_h1",
        depth=2,
        heading_chain=("Introduction",),
        chunk=_make_chunk("doc_t1", "The SNR threshold is 20 dB for intelligibility."),
        token_count=10,
    )
    leaf_b = ChunkNode(
        id="doc_t2",
        parent_id="doc_h1",
        depth=2,
        heading_chain=("Introduction",),
        chunk=_make_chunk("doc_t2", "Results show improvement at higher levels."),
        token_count=8,
    )
    section2 = ChunkNode(
        id="doc_h2",
        parent_id="doc_root",
        depth=1,
        heading_chain=("Methodology",),
    )
    leaf_c = ChunkNode(
        id="doc_t3",
        parent_id="doc_h2",
        depth=2,
        heading_chain=("Methodology",),
        chunk=_make_chunk("doc_t3", "We used a standard test setup with calibration."),
        token_count=10,
    )

    root.children_ids = ["doc_h1", "doc_h2"]
    section1.children_ids = ["doc_t1", "doc_t2"]
    section2.children_ids = ["doc_t3"]

    nodes = {n.id: n for n in [root, section1, leaf_a, leaf_b, section2, leaf_c]}
    return ChunkTree(
        root_id="doc_root",
        nodes=nodes,
        source_file=Path("doc.md"),
        strategy=ChunkStrategy.TWO_LEVEL,
    )


@pytest.fixture
def agentic_tree() -> ChunkTree:
    """Root → 3 sections with 2 leaves each: 4 eligible internal nodes."""
    root = ChunkNode(id="r", depth=0)
    nodes: dict[str, ChunkNode] = {"r": root}
    for index in range(3):
        section_id = f"s{index}"
        section = ChunkNode(
            id=section_id,
            parent_id="r",
            depth=1,
            heading_chain=(f"Section {index}",),
        )
        for leaf in range(2):
            leaf_id = f"l{index}{leaf}"
            nodes[leaf_id] = ChunkNode(
                id=leaf_id,
                parent_id=section_id,
                depth=2,
                heading_chain=(f"Section {index}",),
                chunk=_make_chunk(leaf_id, f"body {leaf_id}"),
                token_count=4,
            )
            section.children_ids.append(leaf_id)
        nodes[section_id] = section
        root.children_ids.append(section_id)
    return ChunkTree(
        root_id="r",
        nodes=nodes,
        source_file=Path("doc.md"),
        strategy=ChunkStrategy.TWO_LEVEL,
    )


@pytest.fixture
def single_pass_tree() -> ChunkTree:
    """A SINGLE_PASS tree — should be skipped by summarizer."""
    root = ChunkNode(id="root", depth=0)
    leaf = ChunkNode(
        id="leaf",
        parent_id="root",
        depth=1,
        chunk=_make_chunk("leaf", "text"),
        token_count=1,
    )
    root.children_ids = ["leaf"]
    return ChunkTree(
        root_id="root",
        nodes={"root": root, "leaf": leaf},
        source_file=Path("d.md"),
        strategy=ChunkStrategy.SINGLE_PASS,
    )


@pytest.fixture
def single_child_tree() -> ChunkTree:
    """Tree with single-child internal nodes."""
    root = ChunkNode(id="r", depth=0)
    wrapper = ChunkNode(id="w", parent_id="r", depth=1, heading_chain=("Wrapper",))
    leaf = ChunkNode(
        id="l",
        parent_id="w",
        depth=2,
        heading_chain=("Wrapper",),
        chunk=_make_chunk("l", "content"),
        token_count=2,
    )
    root.children_ids = ["w"]
    wrapper.children_ids = ["l"]
    return ChunkTree(
        root_id="r",
        nodes={"r": root, "w": wrapper, "l": leaf},
        source_file=Path("d.md"),
        strategy=ChunkStrategy.TWO_LEVEL,
    )


def _ledger_rows(db: Path) -> list[tuple[str, str, str, str, str]]:
    conn = sqlite3.connect(db)
    try:
        return list(conn.execute("SELECT source, stage, outcome, reason_code, detail FROM stages ORDER BY id"))
    finally:
        conn.close()


def _wide_tree(sections: int) -> ChunkTree:
    """Root plus ``sections`` sections, each with two leaves."""
    root = ChunkNode(id="r", depth=0)
    nodes: dict[str, ChunkNode] = {"r": root}
    for index in range(sections):
        section_id = f"s{index}"
        section = ChunkNode(id=section_id, parent_id="r", depth=1, heading_chain=(f"Section {index}",))
        for leaf in range(2):
            leaf_id = f"l{index}{leaf}"
            nodes[leaf_id] = ChunkNode(
                id=leaf_id,
                parent_id=section_id,
                depth=2,
                heading_chain=(f"Section {index}",),
                chunk=_make_chunk(leaf_id, f"body {leaf_id}"),
                token_count=4,
            )
            section.children_ids.append(leaf_id)
        nodes[section_id] = section
        root.children_ids.append(section_id)
    return ChunkTree(
        root_id="r",
        nodes=nodes,
        source_file=Path("doc.md"),
        strategy=ChunkStrategy.TWO_LEVEL,
    )


def _make_chunk(cid: str, text: str, source: str = "doc.md") -> Chunk:
    """Build a Chunk with required fields."""
    return Chunk(
        id=cid,
        text=text,
        element_types=[ElementType.TEXT],
        source_elements=[],
        source_file=Path(source),
        token_count=max(1, len(text) // 4),
    )

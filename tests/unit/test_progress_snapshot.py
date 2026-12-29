"""Periodic progress snapshots during generation (knox-fs91).

A progress snapshot is a partial graph for inspection and crash recovery only.
Resume stays on the step-store transcripts, and the compiled snapshot remains
the single complete tier-handoff artifact.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from pydantic_ai.messages import ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, RunRecord, SqliteStepStore

from kompend.agents.types import ToolGenerationDeps
from kompend.compilation.flows.generation import snapshots as snapshot_mod
from kompend.compilation.flows.generation.flow import generate_all_pages_agentic
from kompend.compilation.flows.generation.snapshots import ProgressSnapshotter
from kompend.compilation.schema import GenerationOutput, GenerationPage
from kompend.compilation.two_phase import TwoPhaseCompiler
from kompend.core.config import BudgetConfig, EmbeddingConfig, LLMConfig
from kompend.core.models import (
    WIKI_SNAPSHOT_COMPILED,
    WIKI_SNAPSHOT_PROGRESS,
    MetadataField,
    WikiNode,
    load_cached_wiki,
    load_wiki_snapshot,
    write_wiki_snapshot_payload,
)
from kompend.core.models.enums import NodeType
from kompend.core.pipeline.config import PipelineConfig


class TestProgressSnapshotPartialWiki:
    """A crash leaves a loadable partial wiki that names its progress."""

    def test_abort_leaves_loadable_partial_progress_snapshot(self, tmp_path: Path) -> None:
        vault = tmp_path / "vault"
        compiler = _make_compiler(vault, budget=_snapshot_budget())
        segments, concepts = _segments_and_concepts()
        write_wiki_snapshot_payload(
            vault,
            WIKI_SNAPSHOT_COMPILED,
            nodes=[],
            edges=[],
            toc=[],
            quality_score=0.0,
            iteration=0,
            metadata={"sentinel": "compiled"},
        )
        agent = _SnapshotAgent(abort_after=1)

        with (
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", side_effect=agent.factory),
            pytest.raises(KeyboardInterrupt),
        ):
            generate_all_pages_agentic(compiler, concepts, segments, [], pinned_facts=[], known_titles=[])

        snapshot = load_wiki_snapshot(vault, WIKI_SNAPSHOT_PROGRESS)
        assert snapshot is not None
        assert [node.title for node in snapshot.nodes] == ["Alpha Page"]
        assert snapshot.metadata[MetadataField.SNAPSHOT_PARTIAL] is True
        assert snapshot.metadata[MetadataField.SNAPSHOT_UNITS_COMPLETED] == 1
        assert snapshot.metadata[MetadataField.SNAPSHOT_UNITS_TOTAL] == 3
        assert snapshot.metadata[MetadataField.SNAPSHOT_PAGES_DONE] == 1
        written_at = snapshot.metadata[MetadataField.SNAPSHOT_WRITTEN_AT]
        assert isinstance(written_at, str)
        assert written_at
        assert agent.calls == 2

        compiled = load_wiki_snapshot(vault, WIKI_SNAPSHOT_COMPILED)
        assert compiled is not None
        assert compiled.nodes == []
        assert compiled.metadata["sentinel"] == "compiled"
        assert load_cached_wiki(vault) is None


class TestProgressSnapshotResumeEquivalence:
    """Resuming from the step store produces the uninterrupted final wiki."""

    def test_resumed_run_matches_uninterrupted_final_wiki(self, tmp_path: Path) -> None:
        budget = _snapshot_budget()
        segments, concepts = _segments_and_concepts()

        baseline_compiler = _make_compiler(tmp_path / "baseline", budget=budget)
        baseline_agent = _SnapshotAgent()
        with patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", side_effect=baseline_agent.factory):
            baseline_nodes, baseline_slugs, baseline_progress, baseline_decision = generate_all_pages_agentic(
                baseline_compiler, concepts, segments, [], pinned_facts=[], known_titles=[]
            )

        store = SqliteStepStore(database=tmp_path / "steps.db")
        aborted_vault = tmp_path / "aborted"
        first_compiler = _make_compiler(aborted_vault, budget=budget, no_cache=False)
        first_compiler._active_gen_deps = {"MODEL": "test/model", "EXTRACTIONS": "seed"}
        aborting_agent = _SnapshotAgent(store, abort_after=1)
        with (
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", side_effect=aborting_agent.factory),
            pytest.raises(KeyboardInterrupt),
        ):
            generate_all_pages_agentic(first_compiler, concepts, segments, [], pinned_facts=[], known_titles=[], step_store=store)
        partial = load_wiki_snapshot(aborted_vault, WIKI_SNAPSHOT_PROGRESS)
        assert partial is not None
        assert [node.title for node in partial.nodes] == ["Alpha Page"]

        # A fresh vault has no page cache, so only the step store can replay
        # the finished first unit.
        resumed_vault = tmp_path / "resumed"
        resumed_compiler = _make_compiler(resumed_vault, budget=budget, no_cache=False)
        resumed_compiler._active_gen_deps = {"MODEL": "test/model", "EXTRACTIONS": "seed"}
        resuming_agent = _SnapshotAgent(store)
        with patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", side_effect=resuming_agent.factory):
            resumed_nodes, resumed_slugs, resumed_progress, resumed_decision = generate_all_pages_agentic(
                resumed_compiler, concepts, segments, [], pinned_facts=[], known_titles=[], step_store=store
            )

        assert resuming_agent.calls == 2, "the finished first unit replay from the step store"
        assert resumed_nodes == baseline_nodes
        assert resumed_slugs == baseline_slugs
        assert resumed_progress == baseline_progress
        assert resumed_decision == baseline_decision
        final_snapshot = load_wiki_snapshot(resumed_vault, WIKI_SNAPSHOT_PROGRESS)
        assert final_snapshot is not None
        assert final_snapshot.metadata[MetadataField.SNAPSHOT_UNITS_COMPLETED] == 3
        assert final_snapshot.metadata[MetadataField.SNAPSHOT_UNITS_TOTAL] == 3
        assert final_snapshot.metadata[MetadataField.SNAPSHOT_PAGES_DONE] == 3


class TestProgressSnapshotCadenceAndFailure:
    """Cadence is logged once and a snapshot write failure never fails the run."""

    def test_cadence_and_cost_are_logged_once(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        compiler = _make_compiler(tmp_path / "vault", budget=_snapshot_budget())
        segments, concepts = _segments_and_concepts()
        agent = _SnapshotAgent()

        with caplog.at_level(logging.INFO), patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", side_effect=agent.factory):
            generate_all_pages_agentic(compiler, concepts, segments, [], pinned_facts=[], known_titles=[])

        messages = [record.getMessage() for record in caplog.records if "Progress wiki snapshot cadence" in record.getMessage()]
        assert len(messages) == 1
        assert "every 1 completed unit(s) or 0 minute(s)" in messages[0]
        assert "cost: O(pages) JSON serialization per write" in messages[0]

    def test_disabled_cadence_writes_no_snapshot_and_logs_once(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        vault = tmp_path / "vault"
        budget = BudgetConfig(concepts_per_segment=1, progress_snapshot_units=0, progress_snapshot_minutes=0)
        compiler = _make_compiler(vault, budget=budget)
        segments, concepts = _segments_and_concepts()
        agent = _SnapshotAgent()

        with caplog.at_level(logging.INFO), patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", side_effect=agent.factory):
            nodes, _slugs, _progress, _decision = generate_all_pages_agentic(compiler, concepts, segments, [], pinned_facts=[], known_titles=[])

        assert [node.title for node in nodes] == ["Alpha Page", "Beta Page", "Gamma Page"]
        assert load_wiki_snapshot(vault, WIKI_SNAPSHOT_PROGRESS) is None
        messages = [record.getMessage() for record in caplog.records if "Progress wiki snapshot: disabled" in record.getMessage()]
        assert len(messages) == 1
        assert "cost when enabled: O(pages) JSON serialization per write" in messages[0]

    def test_minutes_trigger_writes_after_elapsed_time(self, tmp_path: Path) -> None:
        now = [0.0]
        snapshotter = ProgressSnapshotter(tmp_path, every_units=0, every_minutes=5, clock=lambda: now[0])
        node = WikiNode(id="alpha", title="Alpha", content="Body.", node_type=NodeType.CONCEPT)

        snapshotter.record_unit([node], 1)
        assert load_wiki_snapshot(tmp_path, WIKI_SNAPSHOT_PROGRESS) is None

        now[0] = 300.0
        snapshotter.record_unit([node], 0)

        snapshot = load_wiki_snapshot(tmp_path, WIKI_SNAPSHOT_PROGRESS)
        assert snapshot is not None
        assert [item.title for item in snapshot.nodes] == ["Alpha"]
        assert snapshot.metadata[MetadataField.SNAPSHOT_PARTIAL] is True
        assert snapshot.metadata[MetadataField.SNAPSHOT_UNITS_COMPLETED] == 2
        assert snapshot.metadata[MetadataField.SNAPSHOT_UNITS_TOTAL] == 2
        assert snapshot.metadata[MetadataField.SNAPSHOT_PAGES_DONE] == 1

    @pytest.mark.parametrize(
        "error",
        [sqlite3.OperationalError("disk I/O error"), OSError("read-only filesystem")],
        ids=["sqlite", "oserror"],
    )
    def test_write_failure_warns_once_and_generation_finishes(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        error: Exception,
    ) -> None:
        compiler = _make_compiler(tmp_path / "vault", budget=_snapshot_budget())
        segments, concepts = _segments_and_concepts()
        attempts: list[tuple[object, ...]] = []

        def _fail(*args: object, **_kwargs: object) -> None:
            attempts.append(args)
            raise error

        monkeypatch.setattr(snapshot_mod, "write_wiki_snapshot_payload", _fail)
        agent = _SnapshotAgent()
        with (
            caplog.at_level(logging.WARNING),
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", side_effect=agent.factory),
        ):
            nodes, _slugs, _progress, _decision = generate_all_pages_agentic(compiler, concepts, segments, [], pinned_facts=[], known_titles=[])

        assert [node.title for node in nodes] == ["Alpha Page", "Beta Page", "Gamma Page"]
        assert len(attempts) == 1, "the first failure disables further progress snapshots for the run"
        warnings = [record.getMessage() for record in caplog.records if "Progress wiki snapshot failed" in record.getMessage()]
        assert len(warnings) == 1
        assert type(error).__name__ in warnings[0]


class _SnapshotAgent:
    """Fake generation agent: pages from the broker plus optional step-store writes."""

    def __init__(self, store: SqliteStepStore | None = None, *, abort_after: int | None = None) -> None:
        self._store = store
        self._abort_after = abort_after
        self.calls = 0
        self._registered: set[str] = set()

    def factory(self, **_kwargs: object) -> MagicMock:
        agent = MagicMock()
        agent.result_type = GenerationOutput
        agent.run_with_messages.side_effect = self._run_paired
        return agent

    def _run_paired(
        self,
        deps: ToolGenerationDeps,
        *,
        run_id: str | None = None,
        conversation_id: str | None = None,
        **_kwargs: object,
    ) -> tuple[GenerationOutput, list[Any]]:
        """The pass loop unpacks ``(output, messages)``; the fake keeps one empty conversation."""
        return self._run(deps, run_id=run_id, conversation_id=conversation_id), []

    def _run(
        self,
        deps: ToolGenerationDeps,
        *,
        run_id: str | None = None,
        conversation_id: str | None = None,
        **_kwargs: object,
    ) -> GenerationOutput:
        self.calls += 1
        if self._abort_after is not None and self.calls > self._abort_after:
            raise KeyboardInterrupt
        broker = deps.concept_broker
        batch = broker.fetch(deps.source_id, limit=100) if broker is not None else []
        pages = [
            GenerationPage(
                title=str(concept["name"]),
                content=f"Detailed body for {concept['name']}.",
                provenance=["sources/a.pdf"],
            )
            for concept in batch
        ]
        output = GenerationOutput(pages=pages)
        if self._store is not None and run_id is not None and conversation_id is not None:
            self._persist(run_id, conversation_id, output)
        return output

    def _persist(self, run_id: str, conversation_id: str, output: GenerationOutput) -> None:
        store = self._store
        assert store is not None
        payload = output.model_dump_json()
        registered = self._registered

        async def _write() -> None:
            if run_id not in registered:
                await store.register_run(RunRecord(run_id=run_id, conversation_id=conversation_id))
                registered.add(run_id)
            await store.save_snapshot(
                ContinuableSnapshot(
                    run_id=run_id,
                    step_index=1,
                    state="complete",
                    messages=[
                        ModelResponse(parts=[ToolCallPart(tool_name="final_result", args=payload, tool_call_id="final")]),
                        ModelRequest(parts=[ToolReturnPart(tool_name="final_result", content="ok", tool_call_id="final")]),
                    ],
                )
            )

        asyncio.run(_write())


def _snapshot_budget() -> BudgetConfig:
    return BudgetConfig(concepts_per_segment=1, progress_snapshot_units=1, progress_snapshot_minutes=0)


def _make_compiler(vault: Path, *, budget: BudgetConfig, no_cache: bool = True) -> TwoPhaseCompiler:
    config = PipelineConfig(
        source_dir=vault / "sources",
        output_dir=vault / "wiki",
        llm=LLMConfig(default_model="ollama/test", vlm_model="vlm"),
        embedding=EmbeddingConfig(model="hash"),
        budget=budget,
    )
    config.no_cache = no_cache
    return TwoPhaseCompiler(config=config)


def _segments_and_concepts() -> tuple[list[list[tuple[str, str]]], list[dict[str, Any]]]:
    segments = [
        [("a.pdf", "Source text about Alpha Page.")],
        [("b.pdf", "Source text about Beta Page.")],
        [("c.pdf", "Source text about Gamma Page.")],
    ]
    concepts = [
        {"name": "Alpha Page", "kind": "concept", "definition": "d", "sources": ["a.pdf"]},
        {"name": "Beta Page", "kind": "concept", "definition": "d", "sources": ["b.pdf"]},
        {"name": "Gamma Page", "kind": "concept", "definition": "d", "sources": ["c.pdf"]},
    ]
    return segments, concepts

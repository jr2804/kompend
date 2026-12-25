"""Tests for kompend targeted refinement (knox-yedl.1).

Covers the refinement engine: target resolution, regeneration of the
affected units only, the improvement gate (strict improvement accepted,
equal/regression candidates discarded, the mixed band adjudicated), the
iteration cap and budget stops, and the page-merge mechanics.

No real LLM calls: the WiCER probe/evaluate/diagnose agents are mocked with
the canonical patch pattern, and generation runs against a recording
stand-in for ``TwoPhaseCompiler``.
"""

from __future__ import annotations

import itertools
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

from kompend.agents.wicer import WicerDiagnoseAgent, WicerEvaluateAgent, WicerProbeAgent
from kompend.compilation.concept_keys import normalize_concept_key
from kompend.compilation.refinement import (
    RefinementTargets,
    TargetedRefiner,
    _merge_candidate,
    _resolve_scope,
)
from kompend.compilation.schema import (
    Concept,
    WicerDiagnoseOutput,
    WicerEvalResult,
    WicerEvaluateOutput,
    WicerProbe,
    WicerProbeOutput,
)
from kompend.compilation.two_phase import Extraction, ExtractionSet
from kompend.core.cache.store import CacheStore
from kompend.core.config import EmbeddingConfig, LLMConfig
from kompend.core.models import (
    Chunk,
    CompiledWiki,
    ElementType,
    MetadataField,
    ResolvedChunk,
    WikiNode,
)
from kompend.core.models.enums import NodeType
from kompend.core.models.metadata import meta_dict, meta_int
from kompend.core.pipeline.config import PipelineConfig
from kompend.core.utils.exceptions import LLMOutputError
from kompend.llm.context_window import ContextSource, ContextWindow
from kompend.llm.decision import DecisionState, RefinementGateOutcome

_PROBES = WicerProbeOutput(probes=[WicerProbe(question="Q1?", answer="A1"), WicerProbe(question="Q2?", answer="A2")])

_FACTS = ["Alpha must carry the rating citation."]


class _RecordingCompiler:
    """A ``TwoPhaseCompiler`` stand-in: records what generation was asked for."""

    def __init__(
        self,
        config: PipelineConfig,
        extractions: ExtractionSet,
        candidate_nodes: list[WikiNode],
        *,
        raise_on_generate: bool = False,
    ) -> None:
        self._config = config
        self._budget = config.budget
        self._model = config.llm.default_model or ""
        self._cache_store = CacheStore(config.paths.cache_dir)
        self._active_gen_deps: dict[str, str] = {}
        self._extractions = extractions
        self._candidate_nodes = candidate_nodes
        self._raise_on_generate = raise_on_generate
        self.generate_calls: list[tuple[ExtractionSet, list[str] | None]] = []

    def extract(self, chunks: list[ResolvedChunk], *, trees: list[Any] | None = None) -> ExtractionSet:
        return self._extractions

    def generate(
        self,
        extractions: ExtractionSet,
        chunks: list[ResolvedChunk],
        *,
        trees: list[Any] | None = None,
        pinned_facts: list[str] | None = None,
    ) -> CompiledWiki:
        self.generate_calls.append((extractions, pinned_facts))
        if self._raise_on_generate:
            raise LLMOutputError("generation produced no pages")
        return CompiledWiki(nodes=list(self._candidate_nodes), edges=[], toc=[], metadata={})

    @staticmethod
    def merge_by_concept_key(nodes: list[WikiNode]) -> list[WikiNode]:
        return list(nodes)


class _Judge:
    """Routes eval segments to scripted verdicts by a content marker."""

    def __init__(self, verdicts: dict[str, list[dict[str, Any]]]) -> None:
        self.verdicts = verdicts
        self.calls: list[str] = []

    def evaluate(self, deps: Any) -> WicerEvaluateOutput:
        for marker, results in self.verdicts.items():
            if marker in deps.wiki_text:
                self.calls.append(marker)
                return WicerEvaluateOutput(results=[WicerEvalResult(**row) for row in results])
        raise AssertionError(f"unrouted eval segment: {deps.wiki_text[:60]!r}")


class TestTargetedRefinement:
    """The refine loop: scope, regeneration, gate, merge, metadata."""

    def test_accepts_strict_improvement(self, tmp_path: Path) -> None:
        config = _config(tmp_path)
        compiler = _RecordingCompiler(config, _extractions(), [_candidate("alpha-page", "Alpha", "sources/doc-a.md")])
        refiner = TargetedRefiner(config, compiler=compiler, context_window=_cw())
        judge = _Judge(
            {
                "BASELINE-ALPHA": [_verdict(False, 2), _verdict(True, 4)],
                "CANDIDATE-ALPHA": [_verdict(True, 5), _verdict(True, 5)],
            }
        )
        baseline = _baseline_wiki()
        with _mocked_agents(judge):
            wiki, report = refiner.refine(baseline, _chunks(), targets=RefinementTargets(pages=("alpha-page",)))

        assert report.accepted is True
        assert report.stop_reason == "iteration-cap"
        assert report.scope_pages == 1
        assert report.scope_concepts == 1
        assert report.pinned_facts == 1

        by_id = {n.id: n for n in wiki.nodes}
        assert by_id["alpha-page"].content == "CANDIDATE-ALPHA content [doc:1-9]"
        assert by_id["beta-page"].content == "BASELINE-BETA content [doc-b:1-9]"
        assert by_id["gamma-page"].content == "BASELINE-GAMMA content [doc-c:1-9]"

        assert len(compiler.generate_calls) == 1
        narrowed, facts = compiler.generate_calls[0]
        names = [c.name for ext in narrowed.extractions for c in ext.concepts]
        assert names == ["Alpha"]
        assert facts == _FACTS

        assert wiki.metadata["refine_accepted"] is True
        assert wiki.metadata["refine_verdict"] == "accepted"
        assert wiki.metadata["refine_stop_reason"] == "iteration-cap"
        assert wiki.metadata["refine_gate_reason"] == "strict-improvement"
        baseline_meta = meta_dict(wiki.metadata.get("refine_baseline_metrics"))
        candidate_meta = meta_dict(wiki.metadata.get("refine_candidate_metrics"))
        assert meta_int(baseline_meta.get("probes_passed")) == 1
        assert meta_int(candidate_meta.get("probes_passed")) == 2

    def test_unaffected_units_are_not_regenerated(self, tmp_path: Path) -> None:
        config = _config(tmp_path)
        compiler = _RecordingCompiler(config, _extractions(), [_candidate("alpha-page", "Alpha", "sources/doc-a.md")])
        refiner = TargetedRefiner(config, compiler=compiler, context_window=_cw())
        judge = _Judge(
            {
                "BASELINE-ALPHA": [_verdict(False, 2), _verdict(True, 4)],
                "CANDIDATE-ALPHA": [_verdict(True, 5), _verdict(True, 5)],
            }
        )
        baseline = _baseline_wiki()
        with _mocked_agents(judge):
            wiki, _report = refiner.refine(baseline, _chunks(), targets=RefinementTargets(pages=("alpha-page",)))

        # Exactly one generation call, carrying only the affected concept —
        # the sibling concept of the same source and the other sources'
        # concepts are absent from the narrowed set.
        assert len(compiler.generate_calls) == 1
        narrowed, _facts = compiler.generate_calls[0]
        names = sorted(c.name for ext in narrowed.extractions for c in ext.concepts)
        assert names == ["Alpha"]
        # The judge only ever saw the scoped pages.
        assert judge.calls == ["BASELINE-ALPHA", "CANDIDATE-ALPHA"]
        # The unaffected pages are byte-identical to the baseline.
        by_id = {n.id: n for n in wiki.nodes}
        assert by_id["beta-page"].content == "BASELINE-BETA content [doc-b:1-9]"
        assert by_id["gamma-page"].content == "BASELINE-GAMMA content [doc-c:1-9]"

    def test_discards_equal_candidate(self, tmp_path: Path) -> None:
        config = _config(tmp_path)
        compiler = _RecordingCompiler(config, _extractions(), [_candidate("alpha-page", "Alpha", "sources/doc-a.md")])
        refiner = TargetedRefiner(config, compiler=compiler, context_window=_cw())
        judge = _Judge(
            {
                "BASELINE-ALPHA": [_verdict(False, 2), _verdict(True, 4)],
                "CANDIDATE-ALPHA": [_verdict(False, 2), _verdict(True, 4)],
            }
        )
        baseline = _baseline_wiki()
        with _mocked_agents(judge):
            wiki, report = refiner.refine(baseline, _chunks(), targets=RefinementTargets(pages=("alpha-page",)))

        assert report.accepted is False
        assert report.stop_reason == "discarded"
        assert report.iterations[0].reason == "no-improvement"
        by_id = {n.id: n for n in wiki.nodes}
        assert by_id["alpha-page"].content == "BASELINE-ALPHA content [doc-a:1-9]"
        assert wiki.metadata["refine_verdict"] == "unchanged"

    def test_discards_regression(self, tmp_path: Path) -> None:
        config = _config(tmp_path)
        compiler = _RecordingCompiler(config, _extractions(), [_candidate("alpha-page", "Alpha", "sources/doc-a.md")])
        refiner = TargetedRefiner(config, compiler=compiler, context_window=_cw())
        judge = _Judge(
            {
                "BASELINE-ALPHA": [_verdict(False, 2), _verdict(True, 4)],
                "CANDIDATE-ALPHA": [_verdict(False, 1), _verdict(False, 1)],
            }
        )
        baseline = _baseline_wiki()
        with _mocked_agents(judge):
            wiki, report = refiner.refine(baseline, _chunks(), targets=RefinementTargets(pages=("alpha-page",)))

        assert report.accepted is False
        assert report.stop_reason == "discarded"
        assert report.iterations[0].reason == "regression"
        by_id = {n.id: n for n in wiki.nodes}
        assert by_id["alpha-page"].content == "BASELINE-ALPHA content [doc-a:1-9]"

    def test_adjudicates_mixed_band_with_decision_model(self, tmp_path: Path) -> None:
        config = _config(tmp_path)
        compiler = _RecordingCompiler(config, _extractions(), [_candidate("alpha-page", "Alpha", "sources/doc-a.md")])
        refiner = TargetedRefiner(config, compiler=compiler, context_window=_cw())
        judge = _Judge(
            {
                # passed 0 -> 1 (up) but catastrophic 0 -> 1 (up): the mixed band
                "BASELINE-ALPHA": [_verdict(False, 2), _verdict(False, 2)],
                "CANDIDATE-ALPHA": [_verdict(True, 5), _verdict(False, 1)],
            }
        )
        baseline = _baseline_wiki()
        outcome = RefinementGateOutcome(state=DecisionState.ANSWERED, accept=True)
        with _mocked_agents(judge), patch("kompend.compilation.refinement.decide_refinement_gate", return_value=outcome) as gate:
            wiki, report = refiner.refine(baseline, _chunks(), targets=RefinementTargets(pages=("alpha-page",)))

        assert gate.call_count == 1
        assert report.accepted is True
        assert report.iterations[0].reason == "adjudicated-accept"
        assert report.iterations[0].adjudication == "answered"
        by_id = {n.id: n for n in wiki.nodes}
        assert by_id["alpha-page"].content == "CANDIDATE-ALPHA content [doc:1-9]"

    def test_mixed_band_without_decision_model_fails_closed(self, tmp_path: Path) -> None:
        config = _config(tmp_path)  # decision sidecar off by default
        compiler = _RecordingCompiler(config, _extractions(), [_candidate("alpha-page", "Alpha", "sources/doc-a.md")])
        refiner = TargetedRefiner(config, compiler=compiler, context_window=_cw())
        judge = _Judge(
            {
                # passed 0 -> 1 (up) but catastrophic 0 -> 1 (up): the mixed band
                "BASELINE-ALPHA": [_verdict(False, 2), _verdict(False, 2)],
                "CANDIDATE-ALPHA": [_verdict(True, 5), _verdict(False, 1)],
            }
        )
        baseline = _baseline_wiki()
        with _mocked_agents(judge):
            wiki, report = refiner.refine(baseline, _chunks(), targets=RefinementTargets(pages=("alpha-page",)))

        assert report.accepted is False
        assert report.stop_reason == "discarded"
        assert report.iterations[0].reason == "adjudication-unavailable"
        assert report.iterations[0].adjudication == "not_configured"
        by_id = {n.id: n for n in wiki.nodes}
        assert by_id["alpha-page"].content == "BASELINE-ALPHA content [doc-a:1-9]"

    def test_target_by_concept(self, tmp_path: Path) -> None:
        config = _config(tmp_path)
        compiler = _RecordingCompiler(config, _extractions(), [_candidate("beta-page", "Beta", "sources/doc-b.md")])
        refiner = TargetedRefiner(config, compiler=compiler, context_window=_cw())
        judge = _Judge(
            {
                "BASELINE-BETA": [_verdict(False, 2), _verdict(True, 4)],
                "CANDIDATE-BETA": [_verdict(True, 5), _verdict(True, 5)],
            }
        )
        baseline = _baseline_wiki()
        with _mocked_agents(judge):
            wiki, report = refiner.refine(baseline, _chunks(), targets=RefinementTargets(concepts=("Beta",)))

        assert report.accepted is True
        assert report.scope_pages == 1
        narrowed, _facts = compiler.generate_calls[0]
        names = [c.name for ext in narrowed.extractions for c in ext.concepts]
        assert names == ["Beta"]
        by_id = {n.id: n for n in wiki.nodes}
        assert by_id["beta-page"].content == "CANDIDATE-BETA content [doc:1-9]"
        assert by_id["alpha-page"].content == "BASELINE-ALPHA content [doc-a:1-9]"

    def test_target_by_source(self, tmp_path: Path) -> None:
        config = _config(tmp_path)
        compiler = _RecordingCompiler(config, _extractions(), [_candidate("gamma-page", "Gamma", "sources/doc-c.md")])
        refiner = TargetedRefiner(config, compiler=compiler, context_window=_cw())
        judge = _Judge(
            {
                "BASELINE-GAMMA": [_verdict(False, 2), _verdict(True, 4)],
                "CANDIDATE-GAMMA": [_verdict(True, 5), _verdict(True, 5)],
            }
        )
        baseline = _baseline_wiki()
        with _mocked_agents(judge):
            _wiki, report = refiner.refine(baseline, _chunks(), targets=RefinementTargets(sources=("doc-c",)))

        assert report.accepted is True
        assert report.scope_pages == 1
        assert judge.calls == ["BASELINE-GAMMA", "CANDIDATE-GAMMA"]

    def test_unmatched_targets_leave_the_wiki_unchanged(self, tmp_path: Path) -> None:
        config = _config(tmp_path)
        compiler = _RecordingCompiler(config, _extractions(), [])
        refiner = TargetedRefiner(config, compiler=compiler, context_window=_cw())
        baseline = _baseline_wiki()
        _wiki, report = refiner.refine(baseline, _chunks(), targets=RefinementTargets(pages=("missing-page",)))
        assert report.accepted is False
        assert report.stop_reason == "no-targets"
        assert compiler.generate_calls == []

    def test_concept_without_page_or_extraction_is_no_target(self, tmp_path: Path) -> None:
        config = _config(tmp_path)
        compiler = _RecordingCompiler(config, _extractions(), [])
        refiner = TargetedRefiner(config, compiler=compiler, context_window=_cw())
        baseline = _baseline_wiki()
        _wiki, report = refiner.refine(baseline, _chunks(), targets=RefinementTargets(concepts=("Nonexistent",)))
        assert report.stop_reason == "no-targets"
        assert compiler.generate_calls == []

    def test_empty_targets_refuse_to_run(self, tmp_path: Path) -> None:
        config = _config(tmp_path)
        compiler = _RecordingCompiler(config, _extractions(), [])
        refiner = TargetedRefiner(config, compiler=compiler, context_window=_cw())
        assert RefinementTargets().is_empty is True
        baseline = _baseline_wiki()
        _wiki, report = refiner.refine(baseline, _chunks(), targets=RefinementTargets())
        assert report.stop_reason == "no-targets"

    def test_evaluation_unavailable_stops_without_regeneration(self, tmp_path: Path) -> None:
        config = _config(tmp_path)
        compiler = _RecordingCompiler(config, _extractions(), [_candidate("alpha-page", "Alpha", "sources/doc-a.md")])
        refiner = TargetedRefiner(config, compiler=compiler, context_window=_cw())
        with (
            patch.object(WicerProbeAgent, "run", return_value=_PROBES),
            patch.object(WicerEvaluateAgent, "run", side_effect=LLMOutputError("judge dead")),
        ):
            _wiki, report = refiner.refine(_baseline_wiki(), _chunks(), targets=RefinementTargets(pages=("alpha-page",)))
        assert report.stop_reason == "evaluation-unavailable"
        assert compiler.generate_calls == []

    def test_generation_failure_keeps_the_baseline(self, tmp_path: Path) -> None:
        config = _config(tmp_path)
        compiler = _RecordingCompiler(config, _extractions(), [], raise_on_generate=True)
        refiner = TargetedRefiner(config, compiler=compiler, context_window=_cw())
        judge = _Judge({"BASELINE-ALPHA": [_verdict(False, 2), _verdict(True, 4)]})
        baseline = _baseline_wiki()
        with _mocked_agents(judge):
            wiki, report = refiner.refine(baseline, _chunks(), targets=RefinementTargets(pages=("alpha-page",)))
        assert report.accepted is False
        assert report.stop_reason == "generation-failed"
        by_id = {n.id: n for n in wiki.nodes}
        assert by_id["alpha-page"].content == "BASELINE-ALPHA content [doc-a:1-9]"
        assert wiki.metadata["refine_stop_reason"] == "generation-failed"

    def test_budget_stop_before_any_iteration(self, tmp_path: Path) -> None:
        config = _config(tmp_path, refine_max_seconds=1800)
        compiler = _RecordingCompiler(config, _extractions(), [_candidate("alpha-page", "Alpha", "sources/doc-a.md")])
        refiner = TargetedRefiner(config, compiler=compiler, context_window=_cw())
        judge = _Judge(
            {
                "BASELINE-ALPHA": [_verdict(False, 2), _verdict(True, 4)],
                "CANDIDATE-ALPHA": [_verdict(True, 5), _verdict(True, 5)],
            }
        )
        # An inexhaustible clock: 0.0 at start, then far past any budget.
        with _mocked_agents(judge), patch("kompend.compilation.refinement.time.monotonic", side_effect=itertools.count(0.0, 100000.0)):
            _wiki, report = refiner.refine(_baseline_wiki(), _chunks(), targets=RefinementTargets(pages=("alpha-page",)))
        assert report.stop_reason == "budget"
        assert report.iterations == ()
        assert compiler.generate_calls == []

    def test_second_iteration_converges_on_the_accepted_candidate(self, tmp_path: Path) -> None:
        config = _config(tmp_path, refine_max_iterations=2)
        compiler = _RecordingCompiler(config, _extractions(), [_candidate("alpha-page", "Alpha", "sources/doc-a.md")])
        refiner = TargetedRefiner(config, compiler=compiler, context_window=_cw())
        judge = _Judge(
            {
                "BASELINE-ALPHA": [_verdict(False, 2), _verdict(True, 4)],
                "CANDIDATE-ALPHA": [_verdict(True, 5), _verdict(True, 5)],
            }
        )
        with _mocked_agents(judge):
            wiki, report = refiner.refine(_baseline_wiki(), _chunks(), targets=RefinementTargets(pages=("alpha-page",)))
        # Iteration 1 accepted; iteration 2's baseline evaluation is the cached
        # candidate verdict (all passed) — converged, no second regeneration.
        assert report.accepted is True
        assert report.stop_reason == "converged"
        assert len(report.iterations) == 1
        assert len(compiler.generate_calls) == 1
        assert judge.calls == ["BASELINE-ALPHA", "CANDIDATE-ALPHA"]
        by_id = {n.id: n for n in wiki.nodes}
        assert by_id["alpha-page"].content == "CANDIDATE-ALPHA content [doc:1-9]"


class TestMergeCandidate:
    """Page-level merge: identity, hierarchy, edges and TOC survive the swap."""

    def test_merge_preserves_identity_hierarchy_and_edges(self, tmp_path: Path) -> None:
        config = _config(tmp_path)
        compiler = _RecordingCompiler(config, _extractions(), [])
        baseline = CompiledWiki(
            nodes=[
                WikiNode(
                    id="alpha-page",
                    title="Alpha",
                    content="old",
                    node_type=NodeType.CONCEPT,
                    parent_id="root",
                    children_ids=["child"],
                    depth=2,
                    heading_chain=("Root", "Alpha"),
                    metadata={},
                )
            ],
            edges=[{"source": "alpha-page", "target": "other", "type": "relates_to"}],
            toc=[{"title": "Alpha", "id": "alpha-page", "level": 1}],
            metadata={},
        )
        candidate = CompiledWiki(
            nodes=[
                WikiNode(id="alpha-page", title="Alpha", content="new [doc-a:1-2]", node_type=NodeType.CONCEPT, metadata={}),
                WikiNode(id="delta-page", title="Delta", content="delta", node_type=NodeType.CONCEPT, metadata={}),
            ],
            edges=[
                {"source": "alpha-page", "target": "delta-page", "type": "relates_to"},
                {"source": "alpha-page", "target": "ghost", "type": "relates_to"},
            ],
            toc=[],
            metadata={},
        )
        merged = _merge_candidate(baseline, candidate, compiler)

        alpha = next(n for n in merged.nodes if n.id == "alpha-page")
        assert alpha.content == "new [doc-a:1-2]"
        assert alpha.parent_id == "root"
        assert alpha.children_ids == ["child"]
        assert alpha.depth == 2
        assert alpha.heading_chain == ("Root", "Alpha")
        assert any(n.id == "delta-page" for n in merged.nodes)
        assert {"source": "alpha-page", "target": "other", "type": "relates_to"} in merged.edges
        assert {"source": "alpha-page", "target": "delta-page", "type": "relates_to"} in merged.edges
        assert {"source": "alpha-page", "target": "ghost", "type": "relates_to"} not in merged.edges
        assert merged.toc[-1]["id"] == "delta-page"


class TestResolveScope:
    """Selector matching: pages by id/title, concepts by key, sources by stem."""

    def test_matches_pages_concepts_and_sources(self) -> None:
        wiki = _baseline_wiki()
        scope = _resolve_scope(
            wiki,
            _extractions(),
            _chunks(),
            RefinementTargets(pages=("Alpha",), concepts=("Gamma",), sources=("doc-b",)),
        )
        assert {n.id for n in scope.pages} == {"alpha-page", "beta-page", "gamma-page"}
        assert normalize_concept_key("Alpha") in scope.concept_keys
        assert normalize_concept_key("Beta") in scope.concept_keys
        assert normalize_concept_key("Gamma") in scope.concept_keys
        # Probe material covers every in-scope source.
        assert len(scope.probe_chunks) == 3

    def test_nodes_in_tracks_replaced_pages_by_concept_key(self) -> None:
        wiki = _baseline_wiki()
        scope = _resolve_scope(wiki, _extractions(), _chunks(), RefinementTargets(pages=("alpha-page",)))
        scoped = scope.nodes_in(wiki)
        assert [n.id for n in scoped] == ["alpha-page"]
        # A regenerated page under a shifted title still falls in scope.
        renamed = CompiledWiki(
            nodes=[_node("alpha-page", "Alpha (rating)", "new", "sources/doc-a.md")],
            edges=[],
            toc=[],
            metadata={},
        )
        assert [n.id for n in scope.nodes_in(renamed)] == ["alpha-page"]


def _cw() -> ContextWindow:
    """A minimal context window — no discovery, no real calls."""
    return ContextWindow(max_input=128000, max_output=32768, source=ContextSource.FALLBACK)


def _config(tmp_path: Path, **budget: Any) -> PipelineConfig:
    config = PipelineConfig(
        source_dir=tmp_path / "sources",
        output_dir=tmp_path / "wiki",
        llm=LLMConfig(default_model="ollama/mock-agent", vlm_model="vlm"),
        embedding=EmbeddingConfig(model="mock/embedding"),
    )
    for key, value in budget.items():
        setattr(config.budget, key, value)
    return config


def _chunks() -> list[ResolvedChunk]:
    return [
        _chunk("Alpha source text about the rating scale.", "sources/doc-a.md", "ca"),
        _chunk("Beta source text about the loudness model.", "sources/doc-b.md", "cb"),
        _chunk("Gamma source text about the codec.", "sources/doc-c.md", "cg"),
    ]


def _chunk(text: str, source: str, chunk_id: str) -> ResolvedChunk:
    chunk = Chunk(
        id=chunk_id,
        text=text,
        element_types=[ElementType.TEXT],
        source_elements=[0],
        heading_context="Section",
        source_file=Path(source),
    )
    return ResolvedChunk(chunk=chunk)


def _baseline_wiki() -> CompiledWiki:
    nodes = [
        _node("alpha-page", "Alpha", "BASELINE-ALPHA content [doc-a:1-9]", "sources/doc-a.md"),
        _node("beta-page", "Beta", "BASELINE-BETA content [doc-b:1-9]", "sources/doc-b.md"),
        _node("gamma-page", "Gamma", "BASELINE-GAMMA content [doc-c:1-9]", "sources/doc-c.md"),
    ]
    return CompiledWiki(
        nodes=nodes,
        edges=[],
        toc=[{"title": n.title, "id": n.id, "level": 1} for n in nodes],
        metadata={},
    )


def _extractions() -> ExtractionSet:
    pool = ExtractionSet()
    pool.add(Extraction(source="sources/doc-a.md", concepts=[Concept(name="Alpha"), Concept(name="Alpha Aspect")]))
    pool.add(Extraction(source="sources/doc-b.md", concepts=[Concept(name="Beta")]))
    pool.add(Extraction(source="sources/doc-c.md", concepts=[Concept(name="Gamma")]))
    return pool


def _verdict(correct: bool, score: int) -> dict[str, Any]:
    return {
        "question": "Q?",
        "expected_answer": "A",
        "found_answer": "A" if correct else "",
        "correct": correct,
        "score": score,
    }


@contextmanager
def _mocked_agents(judge: _Judge | None = None, *, facts: list[str] | None = None) -> Generator[None]:
    """The canonical agent patches: probes, the scripted judge, the diagnosis."""
    with (
        patch.object(WicerProbeAgent, "run", return_value=_PROBES),
        patch.object(WicerEvaluateAgent, "run", side_effect=judge.evaluate if judge is not None else None),
        patch.object(WicerDiagnoseAgent, "run", return_value=WicerDiagnoseOutput(critical_facts=list(facts if facts is not None else _FACTS))),
    ):
        yield


def _candidate(node_id: str, title: str, source: str) -> WikiNode:
    return _node(node_id, title, f"CANDIDATE-{title.upper()} content [doc:1-9]", source)


def _node(node_id: str, title: str, content: str, source: str) -> WikiNode:
    return WikiNode(
        id=node_id,
        title=title,
        content=content,
        node_type=NodeType.CONCEPT,
        metadata={MetadataField.SOURCE_FILE: source},
    )

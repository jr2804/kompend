"""The shared probe/evaluate/diagnose service behind targeted refinement.

knox-m83i.4 moved these mechanics out of the removed whole-corpus WiCER
compiler into :mod:`kompend.compilation.refinement_probe`; the pass-level
"unavailable ends the round" behaviour is covered by ``test_refinement.py``.
What is pinned here is the service's own contract: deterministic fallbacks
without a model, probes a judge never covered staying absent (never wrong),
breaker refusals propagating, and the ``probe`` / ``wicer-eval`` caches
replaying unchanged work.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from pydantic_ai.exceptions import ModelQuotaExceededError

from kompend.agents.wicer import WicerDiagnoseAgent, WicerEvaluateAgent, WicerProbeAgent
from kompend.compilation.base import BaseCompiler
from kompend.compilation.refinement_probe import RefinementProbeLoop, WicerEvalStatus
from kompend.compilation.schema import WicerEvaluateOutput, WicerProbeOutput
from kompend.core.cache.store import CacheStore
from kompend.core.config import EmbeddingConfig, LLMConfig
from kompend.core.models import Chunk, ChunkTree, CompiledWiki, ElementType, NodeType, ResolvedChunk, WikiNode
from kompend.core.pipeline.config import PipelineConfig
from kompend.core.utils.exceptions import LLMOutputError
from kompend.llm.context_window import ContextSource, ContextWindow
from tests.conftest import make_tmp_vault

_PROBE_OUTPUT = WicerProbeOutput(probes=[{"question": "Q?", "answer": "A."}])
_EVAL_OUTPUT = WicerEvaluateOutput(
    results=[{"question": "Q?", "expected_answer": "A.", "found_answer": "A.", "correct": True}],
)


class _CacheCarrier(BaseCompiler):
    """A base-compiler stand-in carrying only the cache store the loop reads."""

    def __init__(self, cache: CacheStore | None) -> None:
        super().__init__()
        self._cache_store = cache

    def compile(
        self,
        chunks: list[ResolvedChunk],
        *,
        trees: list[ChunkTree] | None = None,
        pinned_facts: list[str] | None = None,
    ) -> CompiledWiki:
        del chunks, trees, pinned_facts
        return CompiledWiki(nodes=[], edges=[], toc=[], metadata={})


class TestNoModelDeterministicFallbacks:
    def test_no_llm_generates_no_probes_and_evaluates_unavailable(self) -> None:
        loop = _loop(model="")
        chunks = _chunks("Content about kompend.")

        assert loop._generate_probes(_wiki(), chunks) == []
        outcome = loop._evaluate(_wiki(), [{"question": "Q?", "answer": "A."}])
        assert outcome.status is WicerEvalStatus.UNAVAILABLE
        assert outcome.results == []
        assert outcome.unevaluated == 1

    def test_no_llm_diagnosis_falls_back_to_expected_answers(self) -> None:
        loop = _loop(model="")
        facts = loop._diagnose([{"question": "Q?", "expected_answer": "A.", "correct": False}])
        assert facts == ["A."]


class TestJudgeFailureContract:
    def test_a_failed_judge_leaves_probes_absent_never_wrong(self, monkeypatch: pytest.MonkeyPatch) -> None:
        loop = _loop()
        monkeypatch.setattr(WicerProbeAgent, "run", lambda *_a, **_k: _PROBE_OUTPUT)
        monkeypatch.setattr(WicerEvaluateAgent, "run", MagicMock(side_effect=LLMOutputError("boom")))

        outcome = loop._evaluate(_wiki(), [{"question": "Q?", "answer": "A."}])

        assert outcome.status is WicerEvalStatus.UNAVAILABLE
        assert outcome.results == [], "an unjudged probe is absent, never marked wrong"
        assert outcome.unevaluated == 1
        assert outcome.failure_kinds, "the failure kind is recorded for the log"

    def test_a_breaker_refusal_propagates_from_probes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        loop = _loop()
        monkeypatch.setattr(
            WicerProbeAgent,
            "run",
            MagicMock(side_effect=ModelQuotaExceededError("model", "circuit-broken")),
        )
        with pytest.raises(ModelQuotaExceededError):
            loop._generate_probes(_wiki(), _chunks("Content."))

    def test_a_breaker_refusal_propagates_from_the_judge(self, monkeypatch: pytest.MonkeyPatch) -> None:
        loop = _loop()
        monkeypatch.setattr(WicerProbeAgent, "run", lambda *_a, **_k: _PROBE_OUTPUT)
        monkeypatch.setattr(
            WicerEvaluateAgent,
            "run",
            MagicMock(side_effect=ModelQuotaExceededError("model", "circuit-broken")),
        )
        with pytest.raises(ModelQuotaExceededError):
            loop._evaluate(_wiki(), [{"question": "Q?", "answer": "A."}])

    def test_diagnosis_failure_falls_back_to_expected_answers(self, monkeypatch: pytest.MonkeyPatch) -> None:
        loop = _loop()
        monkeypatch.setattr(WicerDiagnoseAgent, "run", MagicMock(side_effect=LLMOutputError("boom")))
        facts = loop._diagnose([{"question": "Q?", "expected_answer": "A.", "correct": False}])
        assert facts == ["A."]


class TestProbeAndEvalCaches:
    def test_a_repeated_probe_batch_is_served_from_cache(self, tmp_path: Path) -> None:
        cache = CacheStore(tmp_path / "cache")
        loop = _loop(cache=cache)
        probe_run = MagicMock(return_value=_PROBE_OUTPUT)
        with patch.object(WicerProbeAgent, "run", probe_run):
            first = loop._probe_batch("same text")
            second = loop._probe_batch("same text")
        assert first == second
        assert probe_run.call_count == 1, "a cached probe batch costs no model call"

    def test_a_changed_probe_batch_misses_the_cache(self, tmp_path: Path) -> None:
        cache = CacheStore(tmp_path / "cache")
        loop = _loop(cache=cache)
        probe_run = MagicMock(return_value=_PROBE_OUTPUT)
        with patch.object(WicerProbeAgent, "run", probe_run):
            loop._probe_batch("text one")
            loop._probe_batch("text two")
        assert probe_run.call_count == 2

    def test_a_repeated_judgement_is_served_from_cache_and_a_new_segment_misses(self, tmp_path: Path) -> None:
        cache = CacheStore(tmp_path / "cache")
        loop = _loop(cache=cache)
        probe_run = MagicMock(return_value=_PROBE_OUTPUT)
        judge_run = MagicMock(return_value=_EVAL_OUTPUT)
        probes: list[dict[str, Any]] = [{"question": "Q?", "answer": "A."}]
        with patch.object(WicerProbeAgent, "run", probe_run), patch.object(WicerEvaluateAgent, "run", judge_run):
            first = loop._evaluate(_wiki("wiki text"), probes)
            second = loop._evaluate(_wiki("wiki text"), probes)
            loop._evaluate(_wiki("a different wiki"), probes)
        assert first.status is WicerEvalStatus.EVALUATED
        assert second.status is WicerEvalStatus.EVALUATED
        assert judge_run.call_count == 2, "the unchanged segment replays; the changed one re-judges"


def _loop(*, model: str = "ollama/test", cache: CacheStore | None = None) -> RefinementProbeLoop:
    carrier = _CacheCarrier(cache)
    return RefinementProbeLoop(
        config=_config(model=model),
        context_window=ContextWindow(max_input=128000, max_output=32768, source=ContextSource.FALLBACK),
        base_compiler=carrier,
    )


def _config(*, model: str = "ollama/test") -> PipelineConfig:
    config = PipelineConfig(
        source_dir=make_tmp_vault(),
        output_dir=make_tmp_vault(),
        llm=LLMConfig(default_model=model, vlm_model="vlm"),
        embedding=EmbeddingConfig(model="model"),
    )
    return config


def _wiki(text: str = "X") -> CompiledWiki:
    return CompiledWiki(
        nodes=[WikiNode(id="n0", title="N", content=text, node_type=NodeType.SECTION)],
        edges=[],
        toc=[],
        metadata={},
    )


def _chunks(*texts: str) -> list[ResolvedChunk]:
    return [
        ResolvedChunk(
            chunk=Chunk(
                id=f"chunk_{i:03d}",
                text=text,
                element_types=[ElementType.TEXT],
                source_elements=[0],
                heading_context="Section 1",
                source_file=Path("doc.md"),
            ),
        )
        for i, text in enumerate(texts)
    ]

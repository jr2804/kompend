"""Tests for the Q20-N3-N8-N4-Q21 throughput feature chain."""

# ruff: noqa: S608 — SQL is assembled only from Final[str] table-name constants.

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock, Mock, patch

import pytest
from pydantic_ai import RunContext
from pydantic_ai.exceptions import ModelQuotaExceededError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, RunRecord, SnapshotState, SqliteStepStore

import kompend.compilation.flows.generation.flow as gen_module
from kompend.agents.types import ToolGenerationDeps, VerificationDeps, VerificationVerdict
from kompend.agents.verification import VerificationAgent
from kompend.compilation.concept_keys import normalize_concept_key
from kompend.compilation.flows.generation import (
    _agentic_budget,
    _known_titles_windows,
    generate_all_pages_agentic,
    prepare_source_segments,
)
from kompend.compilation.flows.generation.segments import DecisionReport
from kompend.compilation.gen_tools import list_known_titles
from kompend.compilation.schema import Concept, Entity, GenerationOutput, GenerationPage
from kompend.compilation.step_recovery import generation_conversation, pass_run_id, unit_run_prefix
from kompend.compilation.two_phase import (
    Extraction,
    ExtractionSet,
    TwoPhaseCompiler,
    cosine_similarity,
    merge_similar_concepts,
    segment_sources,
)
from kompend.compilation.two_phase.state import _FAILURE_THRESHOLD_MIN
from kompend.core.config import EmbeddingConfig, LLMConfig
from kompend.core.models import Chunk, Citation, CompiledWiki, ElementType, ResolvedChunk, WikiNode, extract_citations, merge_duplicate_citations
from kompend.core.models.enums import NodeType
from kompend.core.models.metadata import meta_dict_list
from kompend.core.paths import KOMP_DIR, REVIEW_DIR, STATE_FILE
from kompend.core.pipeline.config import Tier
from kompend.core.pipeline.orchestrator import (
    ALL_TIERS,
    TIER_CHUNK,
    TIER_COMPILE,
    TIER_INDEX,
    TIER_OUTPUT,
    TIER_RESOLVE,
    PipelineConfig,
    WikiPipeline,
)
from kompend.core.pipeline.state import (
    SourceState,
    TierState,
    TierStateStore,
    auto_promote_demote,
    classify_compile_status,
)
from kompend.core.store import open_store
from kompend.core.store.schema import PRIVATE_PAGES_TABLE, PROVENANCE_TABLE, VERIFICATION_TABLE
from kompend.core.utils.exceptions import LLMContextOverflowError, LLMOutputError
from kompend.llm.context_window import ContextSource, ContextWindow
from kompend.llm.request_budget import RequestBudget
from kompend.provenance import annotate_wiki_with_provenance
from kompend.review import ReviewQueue, ReviewStatus, slugify
from kompend.trust import (
    LIFECYCLE_DRAFT,
    LIFECYCLE_STALE,
    LifecycleEntry,
    LifecycleState,
    LifecycleStore,
    filter_sensitive,
    has_sensitive_content,
    mark_stale,
    mark_wiki_private,
)
from kompend.verification import (
    verify_wiki,
)
from tests.conftest import make_tmp_vault


class TestTierLevelRanges:
    """TIER_LEVEL and tier range sanity."""

    def test_all_tiers_ordered(self) -> None:
        assert ALL_TIERS == (TIER_INDEX, TIER_CHUNK, TIER_RESOLVE, TIER_COMPILE, TIER_OUTPUT)

    def test_should_run_default_runs_all(self) -> None:
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="test/model", vlm_model="test/vlm"),
            embedding=EmbeddingConfig(model="test/model"),
        )
        pipeline = WikiPipeline(config=config, state_store=TierStateStore(Path("/dev/null")))
        for tier in Tier:
            assert pipeline._should_run(tier)

    def test_should_run_output_only(self) -> None:
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="test/model", vlm_model="test/vlm"),
            embedding=EmbeddingConfig(model="test/model"),
            start_at_tier=Tier.OUTPUT,
        )
        pipeline = WikiPipeline(config=config, state_store=TierStateStore(Path("/dev/null")))
        assert not pipeline._should_run(Tier.INDEX)
        assert not pipeline._should_run(Tier.CHUNK)
        assert not pipeline._should_run(Tier.RESOLVE)
        assert not pipeline._should_run(Tier.COMPILE)
        assert pipeline._should_run(Tier.OUTPUT)


class TestTierStateStore:
    """Tier state persistence."""

    def test_empty_state_on_missing_file(self, tmp_path: Path) -> None:
        store = TierStateStore(tmp_path / "missing.json")
        state = store.load()
        assert state.entries == {}

    def test_round_trip(self, tmp_path: Path) -> None:
        path = tmp_path / STATE_FILE
        store = TierStateStore(path)
        state = TierState(entries={"a-x": SourceState(stem="a", source_file="a", content_hash="x")})
        store.save(state)
        loaded = store.load()
        assert "a-x" in loaded.entries
        assert loaded.entries["a-x"].content_hash == "x"

    def test_record_creates_entry(self, tmp_path: Path) -> None:
        store = TierStateStore(tmp_path / STATE_FILE)
        state = TierState()
        entry = store.record(state, "doc1", Path("doc1.pdf"), "abc123", tier=1)
        assert entry.current_tier == 1
        assert entry.content_hash == "abc123"
        assert state.entries["doc1-abc123"].last_compile

    def test_record_updates_existing_entry(self, tmp_path: Path) -> None:
        store = TierStateStore(tmp_path / STATE_FILE)
        state = TierState()
        store.record(state, "doc1", Path("doc1.pdf"), "abc", tier=1)
        store.record(state, "doc1", Path("doc1.pdf"), "abc", tier=3)
        assert state.entries["doc1-abc"].current_tier == 3
        assert state.entries["doc1-abc"].search_hits == 0

    def test_record_hit_increments(self, tmp_path: Path) -> None:
        store = TierStateStore(tmp_path / STATE_FILE)
        state = TierState()
        store.record(state, "doc1", Path("d.pdf"), "h", tier=1)
        store.record_hit(state, "doc1-h")
        store.record_hit(state, "doc1-h")
        assert state.entries["doc1-h"].search_hits == 2

    def test_same_name_with_other_content_is_a_separate_source(self, tmp_path: Path) -> None:
        """Two files sharing a name but differing in content must not collide."""
        store = TierStateStore(tmp_path / STATE_FILE)
        state = TierState()
        store.record(state, "DOC1", Path("sources/doc-v1.0/DOC1.pdf"), "aaaa1111", tier=1)
        store.record(state, "DOC1", Path("sources/doc-v2.0/DOC1.pdf"), "bbbb2222", tier=1)
        assert sorted(state.entries) == ["DOC1-aaaa1111", "DOC1-bbbb2222"]
        assert state.entries["DOC1-aaaa1111"].source_file == "sources/doc-v1.0/DOC1.pdf"
        assert state.entries["DOC1-bbbb2222"].source_file == "sources/doc-v2.0/DOC1.pdf"

    def test_moving_a_source_keeps_its_entry(self, tmp_path: Path) -> None:
        """Regrouping sources into folders is a path change, not a new source."""
        store = TierStateStore(tmp_path / STATE_FILE)
        state = TierState()
        store.record(state, "note", Path("sources/misc/note.md"), "abc", tier=1)
        store.record(state, "note", Path("sources/paper/note.md"), "abc", tier=1)
        assert list(state.entries) == ["note-abc"]
        assert state.entries["note-abc"].source_file == "sources/paper/note.md"

    def test_record_sets_ingested_by(self, tmp_path: Path) -> None:
        store = TierStateStore(tmp_path / STATE_FILE)
        state = TierState()
        store.record(state, "doc1", Path("doc1.pdf"), "abc", tier=1, ingested_by="alice")
        assert state.entries["doc1-abc"].ingested_by == "alice"

    def test_record_preserves_ingested_by_when_unset(self, tmp_path: Path) -> None:
        # The compile path does not pass ingested_by — it must preserve the
        # value recorded during ingest rather than clobbering it.
        store = TierStateStore(tmp_path / STATE_FILE)
        state = TierState()
        store.record(state, "doc1", Path("doc1.pdf"), "abc", tier=1, ingested_by="alice")
        store.record(state, "doc1", Path("doc1.pdf"), "abc", tier=2)
        assert state.entries["doc1-abc"].ingested_by == "alice"
        assert state.entries["doc1-abc"].current_tier == 2

    def test_record_empty_ingested_when_disabled(self, tmp_path: Path) -> None:
        store = TierStateStore(tmp_path / STATE_FILE)
        state = TierState()
        store.record(state, "doc1", Path("doc1.pdf"), "abc", tier=1, ingested_by="")
        assert state.entries["doc1-abc"].ingested_by == ""

    def test_ingested_by_round_trip(self, tmp_path: Path) -> None:
        path = tmp_path / STATE_FILE
        store = TierStateStore(path)
        state = TierState()
        store.record(state, "doc1", Path("d.pdf"), "h", tier=1, ingested_by="bob")
        store.save(state)
        loaded = store.load()
        assert loaded.entries["doc1-h"].ingested_by == "bob"

    def test_legacy_state_file_is_not_read(self, tmp_path: Path) -> None:
        # Clean-cut policy (B3): legacy .kompend JSON is never read. A pre-existing
        # compile_state.json is ignored; the store is the single source.
        path = tmp_path / STATE_FILE
        path.write_text(
            json.dumps({"entries": {"doc1": {"stem": "doc1", "source_file": "d", "content_hash": "h", "current_tier": 1}}}),
            encoding="utf-8",
        )
        assert TierStateStore(path).load().entries == {}

    def test_legacy_corrupt_state_file_is_ignored(self, tmp_path: Path) -> None:
        # Clean-cut policy (B3): a corrupt legacy file is not read, so it can
        # neither raise nor silently reset — it is simply inert.
        path = tmp_path / STATE_FILE
        path.write_text("not json", encoding="utf-8")
        assert TierStateStore(path).load().entries == {}

    def test_tier_distribution(self) -> None:
        state = TierState(
            entries={
                "a": SourceState(stem="a", source_file="", content_hash="", current_tier=1),
                "b": SourceState(stem="b", source_file="", content_hash="", current_tier=3),
                "c": SourceState(stem="c", source_file="", content_hash="", current_tier=3),
            }
        )
        assert state.tier_distribution() == {1: 1, 3: 2}


class TestClassifyCompileStatus:
    """classify_compile_status() classification logic."""

    def test_not_initialized(self) -> None:
        info = classify_compile_status(
            state_dir_exists=False,
            sources_count=0,
            tier_state=None,
            wiki_exists=False,
        )
        assert info.status.value == "not-initialized"

    def test_no_sources(self) -> None:
        info = classify_compile_status(
            state_dir_exists=True,
            sources_count=0,
            tier_state=None,
            wiki_exists=False,
        )
        assert info.status.value == "no-sources"

    def test_not_indexed(self) -> None:
        info = classify_compile_status(
            state_dir_exists=True,
            sources_count=3,
            tier_state=None,
            wiki_exists=False,
        )
        assert info.status.value == "not-indexed"
        assert info.total == 3

    def test_in_progress(self) -> None:
        state = TierState(
            entries={
                "a": SourceState(stem="a", source_file="", content_hash="", current_tier=1),
                "b": SourceState(stem="b", source_file="", content_hash="", current_tier=2),
            }
        )
        info = classify_compile_status(
            state_dir_exists=True,
            sources_count=2,
            tier_state=state,
            wiki_exists=False,
        )
        assert info.status.value == "in-progress"
        assert info.indexed == 2
        assert info.compiled == 0

    def test_partially_compiled_by_tier(self) -> None:
        state = TierState(
            entries={
                "a": SourceState(stem="a", source_file="", content_hash="", current_tier=4),
                "b": SourceState(stem="b", source_file="", content_hash="", current_tier=1),
            }
        )
        info = classify_compile_status(
            state_dir_exists=True,
            sources_count=2,
            tier_state=state,
            wiki_exists=False,
        )
        assert info.status.value == "partially-compiled"
        assert info.compiled == 1

    def test_partially_compiled_by_wiki(self) -> None:
        # Wiki exists but not all entries at tier 4
        state = TierState(
            entries={
                "a": SourceState(stem="a", source_file="", content_hash="", current_tier=3),
                "b": SourceState(stem="b", source_file="", content_hash="", current_tier=3),
            }
        )
        info = classify_compile_status(
            state_dir_exists=True,
            sources_count=2,
            tier_state=state,
            wiki_exists=True,
        )
        assert info.status.value == "partially-compiled"

    def test_compiled(self) -> None:
        state = TierState(
            entries={
                "a": SourceState(stem="a", source_file="", content_hash="", current_tier=4),
                "b": SourceState(stem="b", source_file="", content_hash="", current_tier=4),
            }
        )
        info = classify_compile_status(
            state_dir_exists=True,
            sources_count=2,
            tier_state=state,
            wiki_exists=True,
        )
        assert info.status.value == "compiled"
        assert info.compiled == 2

    def test_broken(self) -> None:
        info = classify_compile_status(
            state_dir_exists=True,
            sources_count=5,
            tier_state=None,
            wiki_exists=False,
            error="Invalid JSON at line 1",
        )
        assert info.status.value == "broken"
        assert "Invalid JSON" in info.error
        assert "broken" in info.label()

    def test_label_formats(self) -> None:
        """label() returns human-readable strings."""
        info = classify_compile_status(
            state_dir_exists=False,
            sources_count=0,
            tier_state=None,
            wiki_exists=False,
        )
        assert info.label() == "not initialized"

        state = TierState(
            entries={
                "a": SourceState(stem="a", source_file="", content_hash="", current_tier=4),
            }
        )
        info = classify_compile_status(
            state_dir_exists=True,
            sources_count=1,
            tier_state=state,
            wiki_exists=True,
        )
        assert "compiled" in info.label()


class TestAutoPromoteDemote:
    """Auto-promote / auto-demote rules."""

    def test_promote_after_threshold(self) -> None:
        state = TierState(
            entries={
                "a": SourceState(
                    stem="a",
                    source_file="",
                    content_hash="",
                    current_tier=1,
                    search_hits=5,
                )
            }
        )
        changed = auto_promote_demote(state, promote_threshold=3, demote_days=90)
        assert changed == 1
        assert state.entries["a-"].current_tier == 3

    def test_no_promote_below_threshold(self) -> None:
        state = TierState(
            entries={
                "a": SourceState(
                    stem="a",
                    source_file="",
                    content_hash="",
                    current_tier=1,
                    search_hits=1,
                )
            }
        )
        changed = auto_promote_demote(state, promote_threshold=3)
        assert changed == 0
        assert state.entries["a"].current_tier == 1

    def test_demote_old_entries(self) -> None:
        old = (datetime.now(UTC) - timedelta(days=200)).isoformat(timespec="seconds")
        state = TierState(
            entries={
                "a": SourceState(
                    stem="a",
                    source_file="",
                    content_hash="",
                    current_tier=3,
                    last_compile=old,
                )
            }
        )
        changed = auto_promote_demote(state, promote_threshold=3, demote_days=90)
        assert changed == 1
        assert state.entries["a-"].current_tier == 1


class TestWikiPipelineTiered:
    """WikiPipeline.run() and run_tier() with tier range filtering."""

    def test_pipeline_config_defaults(self) -> None:
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="test/model", vlm_model="test/vlm"),
            embedding=EmbeddingConfig(model="test/model"),
        )
        assert config.start_at_tier == "index"
        assert config.stop_at_tier == "output"

    def test_start_level_default(self) -> None:
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="test/model", vlm_model="test/vlm"),
            embedding=EmbeddingConfig(model="test/model"),
        )
        pipeline = WikiPipeline(config=config, state_store=TierStateStore(Path("/dev/null")))
        assert pipeline.start_level() == 0
        assert pipeline.stop_level() == 4

    def test_start_level_output_only(self) -> None:
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="test/model", vlm_model="test/vlm"),
            embedding=EmbeddingConfig(model="test/model"),
            start_at_tier=Tier.OUTPUT,
        )
        pipeline = WikiPipeline(config=config, state_store=TierStateStore(Path("/dev/null")))
        assert pipeline.start_level() == 4
        assert pipeline.stop_level() == 4

    def test_validate_prerequisites_empty_state_raises(self) -> None:
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="test/model", vlm_model="test/vlm"),
            embedding=EmbeddingConfig(model="test/model"),
            start_at_tier=Tier.RESOLVE,
        )
        pipeline = WikiPipeline(config=config, state_store=TierStateStore(Path("/dev/null")))
        with pytest.raises(ValueError, match="no previous run"):
            pipeline._validate_prerequisites()

    def test_run_tier_unknown_raises(self) -> None:
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="test/model", vlm_model="test/vlm"),
            embedding=EmbeddingConfig(model="test/model"),
        )
        pipeline = WikiPipeline(config=config, state_store=TierStateStore(Path("/dev/null")))
        with pytest.raises(ValueError, match="Unknown tier"):
            pipeline.run_tier("nonsense")

    def test_list_tiers_returns_all(self, tmp_path: Path) -> None:
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=tmp_path,
            llm=LLMConfig(default_model="test/model", vlm_model="test/vlm"),
            embedding=EmbeddingConfig(model="test/model"),
        )
        pipeline = WikiPipeline(
            config=config,
            state_store=TierStateStore(tmp_path / STATE_FILE),
        )
        tiers = pipeline.list_tiers()
        tier_names = {t["tier"] for t in tiers}
        assert {TIER_INDEX, TIER_CHUNK, TIER_RESOLVE, TIER_COMPILE, TIER_OUTPUT} <= tier_names


# ===========================================================================
#  N3: Two-phase compiler
# ===========================================================================


class TestExtractionData:
    """Extraction / ExtractionSet behaviour."""

    def test_concept_pages_unions_aspects_across_sources(self) -> None:
        """A topic keeps every aspect its mentions name, in first-seen order."""
        ext = ExtractionSet(
            extractions=[
                Extraction(source="a.pdf", concepts=[Concept(name="Spread Coherence", definition="d1", aspects=["coding", "panning"])]),
                Extraction(source="b.pdf", concepts=[Concept(name="Spread Coherence", definition="d2", aspects=["panning", "decoding"])]),
            ]
        )

        pages = ext.concept_pages()

        assert len(pages) == 1
        assert pages[0]["aspects"] == ["coding", "panning", "decoding"]
        assert pages[0]["sources"] == ["a.pdf", "b.pdf"]

    def test_an_aspect_granularity_concept_has_no_aspects(self) -> None:
        ext = ExtractionSet(extractions=[Extraction(source="a.pdf", concepts=[Concept(name="Packet Loss Concealment", definition="d")])])

        assert ext.concept_pages()[0]["aspects"] == []

    def test_concept_pages_merges_by_name(self) -> None:
        ext = ExtractionSet(
            extractions=[
                Extraction(
                    source="a.pdf",
                    concepts=[Concept(name="attention", definition="x")],
                ),
                Extraction(
                    source="b.pdf",
                    concepts=[Concept(name="attention", definition="y")],
                ),
            ]
        )
        pages = ext.concept_pages()
        assert len(pages) == 1
        assert pages[0]["name"] == "attention"
        assert sorted(pages[0]["sources"]) == ["a.pdf", "b.pdf"]
        assert sorted(pages[0]["definitions"]) == ["x", "y"]

    def test_entity_index(self) -> None:
        ext = ExtractionSet(
            extractions=[
                Extraction(source="a.pdf", entities=[Entity(name="kompend", type="PROJECT")]),
                Extraction(source="b.pdf", entities=[Entity(name="kompend", type="PROJECT")]),
            ]
        )
        idx = ext.entity_index()
        assert idx["kompend"] == ["a.pdf", "b.pdf"]


class TestNormalizeConceptKey:
    """Normalization for concept merge-key dedup (Option A)."""

    def test_strip_acronym(self) -> None:

        assert normalize_concept_key("Deep Neural Networks (DNNs)") == "deep neural network"
        assert normalize_concept_key("Short-Time Objective Intelligibility (STOI)") == "short time objective intelligibility"
        assert normalize_concept_key("Binaural Unmasking (BU)") == "binaural unmasking"

    def test_strip_mixed_case_acronym(self) -> None:

        assert normalize_concept_key("Mean Temporal Distance (M-Measure)") == "mean temporal distance"
        assert normalize_concept_key("Mean Temporal Distance (MTD)") == "mean temporal distance"

    def test_keep_year_in_parens(self) -> None:

        assert normalize_concept_key("ITU-T P.58 (2023)") == "itu t p.58 (2023)"

    def test_hyphen_to_space(self) -> None:

        assert normalize_concept_key("Short-Time") == "short time"

    def test_case_fold(self) -> None:

        assert normalize_concept_key("Deep Neural Network") == "deep neural network"
        assert normalize_concept_key("Deep neural network") == "deep neural network"

    def test_plural_collapse(self) -> None:

        # -s → singular
        assert normalize_concept_key("Networks") == "network"
        assert normalize_concept_key("Posteriorgrams") == "posteriorgram"


class TestConceptPagesMerge:
    """concept_pages() merges variants via normalized key."""

    def test_merge_acronym_variant(self) -> None:
        ext = ExtractionSet(
            extractions=[
                Extraction(
                    source="a.pdf",
                    concepts=[Concept(name="Deep Neural Network", definition="x")],
                ),
                Extraction(
                    source="b.pdf",
                    concepts=[Concept(name="Deep Neural Networks (DNNs)", definition="y")],
                ),
            ]
        )
        pages = ext.concept_pages()
        assert len(pages) == 1
        assert pages[0]["name"] == "Deep Neural Networks (DNNs)"  # longest variant wins

    def test_merge_case_diff(self) -> None:
        ext = ExtractionSet(
            extractions=[
                Extraction(
                    source="a.pdf",
                    concepts=[Concept(name="Automatic Speech Recognition (ASR)", definition="x")],
                ),
                Extraction(
                    source="b.pdf",
                    concepts=[Concept(name="Automatic speech recognition (ASR)", definition="y")],
                ),
            ]
        )
        pages = ext.concept_pages()
        assert len(pages) == 1
        assert len(pages[0]["sources"]) == 2
        assert len(pages[0]["definitions"]) == 2

    def test_merge_hyphen_variant(self) -> None:
        ext = ExtractionSet(
            extractions=[
                Extraction(
                    source="a.pdf",
                    concepts=[Concept(name="Short-Time Objective Intelligibility (STOI)", definition="x")],
                ),
                Extraction(
                    source="b.pdf",
                    concepts=[Concept(name="Short Time Objective Intelligibility (STOI)", definition="y")],
                ),
            ]
        )
        pages = ext.concept_pages()
        assert len(pages) == 1

    def test_distinct_concepts_not_merged(self) -> None:
        ext = ExtractionSet(
            extractions=[
                Extraction(
                    source="a.pdf",
                    concepts=[Concept(name="Listening Effort", definition="x")],
                ),
                Extraction(
                    source="b.pdf",
                    concepts=[Concept(name="Speech Intelligibility", definition="y")],
                ),
            ]
        )
        pages = ext.concept_pages()
        assert len(pages) == 2


class TestCosineSimilarity:
    """_cosine_similarity helper."""

    def test_identical(self) -> None:
        assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)

    def test_orthogonal(self) -> None:
        assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)

    def test_similar(self) -> None:
        sim = cosine_similarity([1.0, 2.0, 3.0], [1.1, 2.1, 2.9])
        assert sim > 0.99

    def test_zero_vector(self) -> None:
        assert cosine_similarity([1.0], [0.0]) == 0.0

    def test_empty_vectors_raise(self) -> None:
        with pytest.raises(ValueError, match="equal-length"):
            cosine_similarity([], [])


class TestMergeSimilarConcepts:
    """_merge_similar_concepts with mocked embedding provider."""

    def test_skip_when_hash(self) -> None:
        """'hash' model skips embedding merge."""
        concepts = [{"name": "A", "sources": ["a.pdf"], "definitions": ["x"]}]
        result = merge_similar_concepts(concepts, "hash", threshold=0.82, string_threshold=0.70, jaccard_min_token_len=1)
        assert result == concepts  # unchanged

    def test_skip_when_empty_model(self) -> None:
        result = merge_similar_concepts([], "", threshold=0.82, string_threshold=0.70, jaccard_min_token_len=1)
        assert result == []

    def test_provider_failure_returns_unchanged(self) -> None:
        concepts = [{"name": "A", "sources": ["a.pdf"], "definitions": ["x"]}]
        result = merge_similar_concepts(
            concepts,
            "nonexistent-model-xyz",
            threshold=0.82,
            string_threshold=0.70,
            jaccard_min_token_len=1,
        )
        assert result == concepts

    def test_merge_similar_names(self) -> None:
        """Two concepts with semantically similar names get merged."""
        concepts = [
            {"name": "Posteriorgram", "sources": ["a.pdf"], "definitions": ["x"]},
            {"name": "Phoneme Posteriorgram", "sources": ["b.pdf"], "definitions": ["y"]},
        ]
        vectors = {
            "Posteriorgram": [1.0, 0.0, 0.0],
            "Posteriorgram. x": [1.0, 0.0, 0.0],
            "Phoneme Posteriorgram": [0.9, 0.1, 0.0],
            "Phoneme Posteriorgram. y": [0.9, 0.1, 0.0],
        }
        with patch("kompend.compilation.flows.assembly.make_provider") as mock_factory:
            mock_provider = mock_factory.return_value
            mock_provider.embed.side_effect = lambda text: vectors[text]
            result = merge_similar_concepts(
                concepts,
                "any",
                threshold=0.82,
                string_threshold=0.70,
                jaccard_min_token_len=1,
            )

        assert len(result) == 1
        # Longest name wins as canonical
        assert result[0]["name"] == "Phoneme Posteriorgram"

    def test_keep_distinct_concepts(self) -> None:
        """Dissimilar names stay separate."""
        concepts = [
            {"name": "Listening Effort", "sources": ["a.pdf"], "definitions": ["x"]},
            {"name": "Speech Intelligibility", "sources": ["b.pdf"], "definitions": ["y"]},
        ]
        vectors = {
            "Listening Effort": [1.0, 0.0, 0.0],
            "Listening Effort. x": [1.0, 0.0, 0.0],
            "Speech Intelligibility": [0.0, 1.0, 0.0],
            "Speech Intelligibility. y": [0.0, 1.0, 0.0],
        }
        with patch("kompend.compilation.flows.assembly.make_provider") as mock_factory:
            mock_provider = mock_factory.return_value
            mock_provider.embed.side_effect = lambda text: vectors[text]
            result = merge_similar_concepts(
                concepts,
                "any",
                threshold=0.82,
                string_threshold=0.70,
                jaccard_min_token_len=1,
            )

        assert len(result) == 2

    def test_empty_sources_returns_empty(self) -> None:
        assert segment_sources([], 1000) == []

    def test_under_segment_size_returns_single_segment(self) -> None:
        result = segment_sources([("a", "short")], 100)
        assert len(result) == 1
        assert result[0] == [("a", "short")]

    def test_large_source_split_across_segments(self) -> None:
        result = segment_sources([("a", "x" * 100)], 30)
        total_content = "".join(content for segment in result for _, content in segment)
        assert len(total_content) == 100  # no data loss

    def test_multiple_sources_packed_efficiently(self) -> None:
        result = segment_sources(
            [("a", "x" * 20), ("b", "y" * 20)],
            30,
        )
        # Both sources should be in one or two segments, no data lost
        total = sum(len(content) for seg in result for _, content in seg)
        assert total == 40  # no data loss


class TestAgenticSegmentSizing:
    """Agentic-aware segment sizing and the request-fit guard."""

    def test_a_line_that_outgrows_the_room_starts_the_next_segment(self) -> None:
        """A segment ends at a line break; the next line is not cut into its first characters.

        Run ae07d945: after the cut at the last line break inside the budget,
        the few characters left were filled with the start of the next line.
        Every segment then carried one block of about 100,000 characters and
        a leftover of 20-170, which the shrink loop later handed to the model
        as a "half".
        """
        text = "a" * 97 + "\n" + "b" * 50 + "\n" + "c" * 200

        result = segment_sources([("t", text)], 100)

        assert "".join(content for segment in result for _, content in segment) == text
        assert result[0] == [("t", "a" * 97)]
        assert result[1] == [("t", "\n" + "b" * 50)]

    def test_reserved_tokens_measured_not_hardcoded(self) -> None:
        """The agentic reservation measures the real templates + variables."""
        compiler = self._compiler()
        budget = _agentic_budget(compiler, ["Alpha", "Beta"], 4000, ["fact one"])
        reserved = budget.reserved_total
        # Templates alone are ~1K tokens; known_titles + pinned add more. The
        # reservation must be a few thousand — never zero and never negative.
        assert reserved > 500
        assert reserved < 20000
        # One tool round follows the first request; its result window is
        # reserved before the segment content is sized.
        assert budget.next_turn_reserve > 0

    def test_reserved_tokens_shrink_segments_with_known_titles(self) -> None:
        """A big known_titles list reserves more context, so segments shrink.

        Content preservation is guaranteed by segment_sources splitting — the
        total content across segments stays identical, never cropped.
        """
        compiler = self._compiler()
        chunks = [
            ResolvedChunk(
                chunk=Chunk(
                    id="c1",
                    text="x" * 100_000,
                    element_types=[ElementType.TEXT],
                    source_elements=[0],
                    heading_context="H",
                    source_file=Path("a.pdf"),
                )
            )
        ]
        lean = _agentic_budget(compiler, [], 0, [])
        budget = _agentic_budget(compiler, [f"Title {i}" for i in range(300)], 4000, [])
        loose = prepare_source_segments(compiler, chunks, budget=lean)
        sized = prepare_source_segments(compiler, chunks, budget=budget)
        loose_chars = sum(len(c) for seg in loose for _, c in seg)
        sized_chars = sum(len(c) for seg in sized for _, c in seg)
        # No data loss either way — the content is fully preserved (the
        # +2 per source is the "\n\n" separator the segmenter adds).
        assert loose_chars == sized_chars
        # The reservation must actually shrink the per-segment budget.
        assert len(sized) >= len(loose)

    def test_request_fit_guard_raises_when_a_segment_exceeds_the_window(self) -> None:
        """A segment that cannot fit beside the answer reserve must fail loudly
        instead of letting the provider stall mid-stream.

        Segmentation normally sizes segments to fit; this test hands the loop
        an oversized segment directly to exercise the guard.
        """
        compiler = self._compiler(context_window=8192)
        [
            ResolvedChunk(
                chunk=Chunk(
                    id="c1",
                    text="y" * 40_000,
                    element_types=[ElementType.TEXT],
                    source_elements=[0],
                    heading_context="H",
                    source_file=Path("a.pdf"),
                )
            )
        ]
        cw = compiler._context_window.max_input
        cpt = compiler._config.llm.default_chars_per_token
        oversized_chars = int((cw + 4096) * cpt)
        concepts = [{"name": "Concept One", "kind": "concept", "importance": "high", "definition": "def"}]
        with pytest.raises(Exception, match="context window"):
            generate_all_pages_agentic(
                compiler,
                concepts,
                [[("a.pdf", "y" * oversized_chars)]],
                [],
                pinned_facts=[],
                known_titles=[],
            )

    def test_correctly_sized_segment_does_not_trip_guard(self) -> None:
        """A segment sized with the label-overhead reservation must pass the
        request-fit guard — the rendered block (content + labels) + reserved
        + output budget fits the window.
        """
        compiler = self._compiler(context_window=16384)
        # Content sized to fit: 16K window - 4K output - reserved - labels.
        chunks = [
            ResolvedChunk(
                chunk=Chunk(
                    id="c1",
                    text="y" * 20_000,
                    element_types=[ElementType.TEXT],
                    source_elements=[0],
                    heading_context="H",
                    source_file=Path("a.pdf"),
                )
            )
        ]
        budget = _agentic_budget(compiler, [], 0, [])
        segments = prepare_source_segments(compiler, chunks, budget=budget)
        # The guard must not raise for a correctly-sized segment: the
        # rendered content + reserved + output budget fits the window.
        # (We only assert the sizing math here — the guard itself is
        # exercised end-to-end in the overflow test above.)
        # The guard measures one request, so the invariant is per segment:
        # summing the whole source would fail as soon as a source needs more
        # than one segment, which is exactly what "never crop" requires (the
        # remainder becomes a second request, not lost text).
        rendered_tokens = [sum(len(f"### {label}\n{content}") for label, content in seg) / compiler._config.llm.default_chars_per_token for seg in segments]
        assert all(tokens + budget.reserved_total + 4096 <= 16384 for tokens in rendered_tokens)
        # Nothing was dropped to make the sizing work.
        assert sum(len(content) for seg in segments for _, content in seg) >= len(chunks[0].chunk.text)

    def test_known_titles_under_the_window_are_untouched(self) -> None:
        """A short titles list is inlined whole, with no paging needed."""
        compiler = self._compiler(context_window=65536)
        head, page_chars = _known_titles_windows(compiler, ["Alpha", "Beta"])
        assert head == ["Alpha", "Beta"]
        # Nothing to page, so no tool round is reserved either.
        assert page_chars == 0

    def test_known_titles_are_windowed_to_a_fraction_of_the_window(self) -> None:
        """The inline head may not grow past its share of the window.

        It is the only reserved payload that grows with the corpus; unbounded
        it ate the whole window and left no room for segment content.
        """
        compiler = self._compiler(context_window=16384)
        titles = [f"Concept number {i} with a longish name" for i in range(5000)]
        head, page_chars = _known_titles_windows(compiler, titles)
        assert 0 < len(head) < len(titles)
        # The head is a share of the window, not a fixed count.
        assert sum(len(t) + 1 for t in head) <= page_chars + 1
        # Order is preserved, so the most relevant titles are already inline.
        assert head[0] == titles[0]

    def test_every_title_is_reachable_through_the_tool(self) -> None:
        """Paging through the tool reaches every title — the list is windowed.

        The head is not a crop: the rest is served by ``list_known_titles()``,
        which names the next offset, so no title is lost to the model.
        """
        compiler = self._compiler(context_window=16384)
        titles = [f"Concept number {i} with a longish name" for i in range(500)]
        head, page_chars = _known_titles_windows(compiler, titles)
        served: list[str] = []
        offset = len(head)
        pages = 0
        while offset < len(titles):
            reply = _title_reply(titles, page_chars, offset)
            pages += 1
            for line in reply.splitlines():
                if line.startswith("- "):
                    served.append(line[2:])
            match = re.search(r"list_known_titles\(offset=(\d+)\)", reply)
            if match is None:  # the last page ends the list
                break
            next_offset = int(match.group(1))
            assert next_offset > offset
            offset = next_offset
        # Head + tool pages together cover the list exactly, in order.
        assert head + served == titles
        assert pages > 1

    def test_a_corpus_sized_title_list_still_leaves_room_for_segments(self) -> None:
        """Regression: 8156 titles against a 64K window must stay feasible.

        Unbounded, the titles block reserved ~47K tokens, the segment budget
        collapsed to its 512-token floor and every segment tripped the
        request-fit guard — the run aborted after hours of upstream work.
        """
        compiler = self._compiler(context_window=64000)
        titles = [f"Concept {i}" for i in range(8156)]
        head, page_chars = _known_titles_windows(compiler, titles)
        assert len(head) < len(titles)
        budget = _agentic_budget(compiler, head, page_chars, [])
        chunks = [
            ResolvedChunk(
                chunk=Chunk(
                    id="c1",
                    text="z" * 100_000,
                    element_types=[ElementType.TEXT],
                    source_elements=[0],
                    heading_context="H",
                    source_file=Path("a.pdf"),
                )
            )
        ]
        # Must not raise: the sizing invariant holds.
        segments = prepare_source_segments(compiler, chunks, budget=budget)
        assert segments

    def test_segment_sizing_fails_at_planning_time(self) -> None:
        """A reservation that leaves no room for the smallest segment must
        fail before any LLM call, naming the components.

        Without it the first segment fails later with a message about the
        conversation outgrowing its reservation.
        """
        compiler = self._compiler(context_window=8192)
        chunks = [
            ResolvedChunk(
                chunk=Chunk(
                    id="c1",
                    text="y" * 40_000,
                    element_types=[ElementType.TEXT],
                    source_elements=[0],
                    heading_context="H",
                    source_file=Path("a.pdf"),
                )
            )
        ]
        # A reservation that leaves no room for the smallest segment.
        budget = RequestBudget(
            window=compiler._context_window,
            reserved={"system": 8192},
        )
        with pytest.raises(Exception, match="Segment sizing impossible"):
            prepare_source_segments(compiler, chunks, budget=budget)

    def test_the_window_is_lowered_to_the_providers_limit(self) -> None:
        """A provider that names its limit wins over the configured window.

        The server enforces 32768 tokens while kompend planned against 65536;
        the run learns the real limit instead of repeating the same rejected
        request.
        """
        compiler = self._compiler(context_window=65536)
        # The configured window is a cap on the discovered one; the discovered
        # one is what a server rejects against.
        compiler._context_window = ContextWindow(max_input=65536, max_output=8192, source=ContextSource.OLLAMA)
        exc = LLMContextOverflowError(
            "request (33145 tokens) exceeds the available context size (32768 tokens)",
            stated_limit=32768,
        )

        limit = exc.stated_limit
        assert limit is not None
        assert compiler._clamp_window(limit, reason="provider enforces 32768 tokens")
        assert compiler._context_window.max_input == 32768
        # The window before the clamp is remembered, so the log can name both.
        assert compiler._window.discovered is not None
        assert compiler._window.discovered.max_input == 65536

    def test_the_window_is_never_raised_by_a_later_limit(self) -> None:
        """A provider that rejected a request has rejected the evidence for more."""
        compiler = self._compiler(context_window=65536)
        compiler._context_window = ContextWindow(max_input=65536, max_output=8192, source=ContextSource.OLLAMA)
        compiler._clamp_window(32768, reason="provider enforces 32768 tokens")

        assert not compiler._clamp_window(65536, reason="provider enforces 65536 tokens")
        assert compiler._context_window.max_input == 32768

    def test_known_titles_are_re_bounded_after_a_clamp(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The titles block is a window fraction; a clamp must shrink it too.

        Unbounded after a clamp, the block keeps paying the old window's 10%
        and the re-segmentation gains nothing.

        The clamp lands on 16384 tokens — a window that still leaves room for
        a segment beside the agentic overhead. A window that does not is
        refused by the planner (see the next test).
        """
        compiler = self._compiler(context_window=65536)
        compiler._context_window = ContextWindow(max_input=65536, max_output=8192, source=ContextSource.OLLAMA)
        concepts = [{"name": f"Concept-{i}-with-a-longish-name"} for i in range(3000)]
        calls: list[tuple[int, bool]] = []

        def fake_generation(
            _compiler: object,
            _concepts: object,
            _segments: object,
            _images: object,
            _pinned: object,
            *,
            known_titles: list[str] | None = None,
            known_titles_prompt: list[str] | None = None,
            known_titles_page_chars: int = 0,
            budget: object = None,
        ) -> tuple[list[object], dict[str, int], dict[str, list[str]], DecisionReport]:
            assert known_titles_prompt is not None
            calls.append((len(known_titles_prompt), len(known_titles or []) == len(known_titles_prompt)))
            if len(calls) == 1:
                raise LLMContextOverflowError("too big", stated_limit=16384)
            raise RuntimeError("stop after the re-plan")

        monkeypatch.setattr(gen_module, "prepare_concepts", lambda *_args, **_kwargs: concepts)
        monkeypatch.setattr(gen_module, "run_generation_resumable", fake_generation)

        with pytest.raises(RuntimeError, match="stop after the re-plan"):
            gen_module.run_generation(compiler, ExtractionSet(), [])

        assert compiler._context_window.max_input == 16384
        assert len(calls) == 2
        assert calls[0][1] is False  # 3000 titles do not fit a 64K window inline
        assert calls[1][0] < calls[0][0]  # the head re-windows to the 16K window
        assert calls[1][1] is False
        # The full list stays intact; only the windows moved.
        assert calls[0][0] > 0
        assert calls[1][0] > 0

    def test_a_clamped_window_that_cannot_host_the_turn_fails_at_planning(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A window without room for a segment is refused in the planner.

        The fixed overhead of an agentic turn (system prompt, tool framing,
        titles window) is counted with the same pessimistic ratio as the
        content. An 8192-token window therefore leaves 264 content tokens —
        below the 512-token floor. The planner says so instead of sending a
        request that cannot fit.
        """
        compiler = self._compiler(context_window=65536)
        compiler._context_window = ContextWindow(max_input=65536, max_output=8192, source=ContextSource.OLLAMA)
        concepts = [{"name": f"Concept-{i}-with-a-longish-name"} for i in range(3000)]
        calls: list[int] = []

        def fake_generation(*_args: object, **_kwargs: object) -> tuple[object, dict[str, int], dict[str, list[str]]]:
            calls.append(1)
            raise LLMContextOverflowError("too big", stated_limit=8192)

        monkeypatch.setattr(gen_module, "prepare_concepts", lambda *_args, **_kwargs: concepts)
        monkeypatch.setattr(gen_module, "run_generation_resumable", fake_generation)

        with pytest.raises(LLMOutputError, match="Segment sizing impossible"):
            gen_module.run_generation(compiler, ExtractionSet(), [])
        # The first request was rejected, the re-plan refused — no second
        # request was sent against a window that cannot hold one.
        assert len(calls) == 1
        assert compiler._context_window.max_input == 8192

    def test_repeated_clamps_keep_re_planning(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A second, lower limit is honoured instead of raising on the retry.

        The first rejection answers the window kompend planned against, but a
        later one can still name less (a failover model with a narrower
        context); the run must re-plan against that too.
        """
        compiler = self._compiler(context_window=65536)
        compiler._context_window = ContextWindow(max_input=65536, max_output=8192, source=ContextSource.OLLAMA)
        limits = [32768, 16384]
        windows: list[int] = []

        def fake_generation(
            _compiler: object,
            _concepts: object,
            _segments: object,
            _images: object,
            _pinned: object,
            *,
            known_titles: list[str] | None = None,
            known_titles_prompt: list[str] | None = None,
            known_titles_page_chars: int = 0,
            budget: object = None,
        ) -> tuple[list[object], dict[str, int], dict[str, list[str]], DecisionReport]:
            windows.append(compiler._context_window.max_input)
            if limits:
                raise LLMContextOverflowError("too big", stated_limit=limits.pop(0))
            return [], {}, {}, DecisionReport(engaged=False, unjudged=())

        monkeypatch.setattr(gen_module, "prepare_concepts", lambda *_args, **_kwargs: [{"name": "Alpha"}])
        monkeypatch.setattr(gen_module, "run_generation_resumable", fake_generation)
        monkeypatch.setattr(gen_module, "assemble_wiki", lambda *_args, **_kwargs: "wiki")

        assert gen_module.run_generation(compiler, ExtractionSet(), []) == "wiki"
        # 65536 -> 32768 -> 16384: each lower limit earns its own re-plan.
        assert windows == [65536, 32768, 16384]
        assert compiler._context_window.max_input == 16384

    def test_a_repeated_limit_is_not_re_planned_again(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Only a strictly lower limit earns another attempt."""
        compiler = self._compiler(context_window=65536)
        compiler._context_window = ContextWindow(max_input=65536, max_output=8192, source=ContextSource.OLLAMA)
        attempts: list[int] = []

        def fake_generation(*_args: object, **_kwargs: object) -> tuple[list[object], dict[str, int], dict[str, list[str]], DecisionReport]:
            attempts.append(compiler._context_window.max_input)
            raise LLMContextOverflowError("too big", stated_limit=8192)

        monkeypatch.setattr(gen_module, "prepare_concepts", lambda *_args, **_kwargs: [{"name": "Alpha"}])
        monkeypatch.setattr(gen_module, "run_generation_resumable", fake_generation)

        with pytest.raises(LLMContextOverflowError):
            gen_module.run_generation(compiler, ExtractionSet(), [])

        assert attempts == [65536, 8192]
        assert compiler._context_window.max_input == 8192

    def _compiler(self, *, context_window: int = 65536) -> TwoPhaseCompiler:
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(
                default_model="test/model",
                vlm_model="test/vlm",
                request_ceiling_s=120.0,
            ),
            embedding=EmbeddingConfig(model="hash"),
        )
        config.llm.context_window = context_window
        compiler = TwoPhaseCompiler(config=config)
        return compiler


class TestTwoPhaseCompiler:
    """TwoPhaseCompiler behaviour."""

    def test_empty_input(self) -> None:
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="test/model", vlm_model="test/vlm"),
            embedding=EmbeddingConfig(model="test/model"),
        )
        compiler = TwoPhaseCompiler(config=config)
        wiki = compiler.compile([])
        assert wiki.metadata["two_phase"] is True
        assert wiki.nodes == []

    def test_extraction_failure_fails_the_run(self) -> None:
        """An extraction that yields nothing must fail, not write an empty wiki."""
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="test/model", vlm_model="test/vlm", batch_retry_attempts=0),
            embedding=EmbeddingConfig(model="hash"),
        )
        config.no_cache = True
        compiler = TwoPhaseCompiler(config=config)
        chunks = [
            ResolvedChunk(
                chunk=Chunk(
                    id="c1",
                    text="Some text",
                    element_types=[ElementType.TEXT],
                    source_elements=[0],
                    heading_context="H",
                    source_file=Path("a.pdf"),
                )
            )
        ]
        with (
            patch("kompend.compilation.flows.extraction.units.try_pydanticai_extraction", side_effect=_validated_side_effect([None])),
            pytest.raises(LLMOutputError, match="no concepts"),
        ):
            compiler.compile(chunks)

    def test_all_batches_failing_fails_the_run(self) -> None:
        """When every batch fails, the run fails instead of returning an empty wiki."""
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="test/model", vlm_model="test/vlm"),
            embedding=EmbeddingConfig(model="hash"),
        )
        config.no_cache = True
        compiler = TwoPhaseCompiler(config=config)
        # Enough distinct sources to clear the threshold minimum.
        n_sources = _FAILURE_THRESHOLD_MIN + 1
        chunks = [
            ResolvedChunk(
                chunk=Chunk(
                    id=f"c{i}",
                    text=f"text {i}",
                    element_types=[ElementType.TEXT],
                    source_elements=[0],
                    heading_context="H",
                    source_file=Path(f"src{i}.pdf"),
                )
            )
            for i in range(n_sources)
        ]
        # Every extraction batch fails → nothing to write a wiki from.
        with (
            patch("kompend.compilation.flows.extraction.units.try_pydanticai_extraction", return_value=None),
            pytest.raises(LLMOutputError, match=r"extraction produced no concepts for 6 source\(s\)"),
        ):
            compiler.compile(chunks)

    def test_extract_returns_extractions(self) -> None:
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="test/model", vlm_model="test/vlm"),
            embedding=EmbeddingConfig(model="test/model"),
        )
        compiler = TwoPhaseCompiler(config=config)
        chunks = [
            ResolvedChunk(
                chunk=Chunk(
                    id="c1",
                    text="Hello",
                    element_types=[ElementType.TEXT],
                    source_elements=[0],
                    heading_context="H",
                    source_file=Path("a.pdf"),
                )
            )
        ]
        with patch(
            "kompend.compilation.flows.extraction.units.try_pydanticai_extraction",
            side_effect=_validated_side_effect(
                [
                    {
                        "summary": "x",
                        "entities": [{"name": "kompend", "type": "PROJECT"}],
                        "concepts": [{"name": "attention", "definition": "y"}],
                        "tags": ["ml"],
                    },
                ]
            ),
        ):
            ext = compiler.extract(chunks)
        assert ext.extractions[0].summary == "x"
        assert ext.extractions[0].concepts[0].name == "attention"

    def test_extract_populates_extraction_stats(self) -> None:
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="test/model", vlm_model="test/vlm"),
            embedding=EmbeddingConfig(model="test/model"),
        )
        compiler = TwoPhaseCompiler(config=config)
        chunks = [
            ResolvedChunk(
                chunk=Chunk(
                    id="c1",
                    text="Hello world this is a test",
                    element_types=[ElementType.TEXT],
                    source_elements=[0],
                    heading_context="H",
                    source_file=Path("a.pdf"),
                )
            )
        ]
        with patch(
            "kompend.compilation.flows.extraction.units.try_pydanticai_extraction",
            side_effect=_validated_side_effect(
                [
                    {
                        "summary": "one two three four",
                        "entities": [{"name": "kompend", "type": "PROJECT"}],
                        "concepts": [{"name": "attention", "definition": "y"}],
                        "tags": ["ml"],
                    },
                ]
            ),
        ):
            compiler.extract(chunks)
        stats = compiler._extraction_stats
        assert len(stats) == 1
        s = stats[0]
        assert s.source == "a.pdf"
        assert s.duration_s >= 0.0
        assert s.summary_words == 4
        assert s.summary_chars == len("one two three four")
        assert s.entity_count == 1
        assert s.concept_count == 1
        assert s.tag_count == 1
        assert s.batches == 1

    def test_compile_writes_extraction_stats_to_metadata(self) -> None:
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="test/model", vlm_model="test/vlm"),
            embedding=EmbeddingConfig(model="test/model"),
        )
        config.no_cache = True
        compiler = TwoPhaseCompiler(config=config)
        chunks = [
            ResolvedChunk(
                chunk=Chunk(
                    id="c1",
                    text="Hello world",
                    element_types=[ElementType.TEXT],
                    source_elements=[0],
                    heading_context="H",
                    source_file=Path("a.pdf"),
                )
            )
        ]
        extract_side_effect = _validated_side_effect(
            [
                {
                    "summary": "a summary",
                    "entities": [],
                    "concepts": [{"name": "attention", "definition": "y"}],
                    "tags": [],
                },
            ]
        )
        gen_side_effect = _validated_side_effect(
            [
                {
                    "pages": [
                        {
                            "title": "Attention",
                            "content": (
                                "Attention is the cognitive process of selectively focusing "
                                "on discrete information while ignoring other perceivable input. "
                                "It plays a critical role in learning and memory."
                            ),
                            "provenance": ["sources/a.pdf"],
                        }
                    ]
                },
            ]
        )

        # The agentic generation path builds a real agent per segment; patch the
        # factory to return a stub whose run() validates the side-effect dict
        # against GenerationOutput (the agentic generation seam).
        def _fake_agent_factory(**kwargs: object) -> object:
            agent = MagicMock()
            agent.result_type = GenerationOutput

            def _run(_deps: object, **_kwargs: object) -> object:
                # Drain the broker so the coverage loop terminates normally
                # (the real agent would call fetch_concepts).
                broker = getattr(_deps, "concept_broker", None)
                if broker is not None:
                    broker.fetch(getattr(_deps, "source_id", ""), limit=10)
                return gen_side_effect(agent, _deps)

            agent.run_with_messages = _paired(_run)
            return agent

        with (
            patch("kompend.compilation.flows.extraction.units.try_pydanticai_extraction", side_effect=extract_side_effect),
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", side_effect=_fake_agent_factory),
        ):
            wiki = compiler.compile(chunks)
        assert "extraction_stats" in wiki.metadata
        stats = meta_dict_list(wiki.metadata["extraction_stats"])
        assert len(stats) == 1
        assert stats[0]["source"] == "a.pdf"
        assert stats[0]["summary_words"] == 2


class TestStepStoreRecovery:
    """Transcript-level resume — the step store replaces the gen checkpoint."""

    PAGE = {
        "title": "Attention",
        "content": (
            "Attention is the cognitive process of selectively focusing on "
            "discrete information while ignoring other perceivable input. "
            "It plays a critical role in learning and memory."
        ),
        "provenance": ["sources/a.pdf"],
    }
    CONCEPTS = [{"name": "attention", "kind": "concept", "importance": "high", "definition": "def"}]
    SEGMENTS = [[("a.pdf", "Source body text about attention.")]]

    def test_finished_transcript_skips_the_agent(self) -> None:
        compiler = self._compiler()
        compiler._active_gen_deps = {"MODEL": "test/model", "EXTRACTIONS": "seed"}
        self._seed_finished_run(compiler, pages=[dict(self.PAGE)])

        def _fail_factory(**_kwargs: object) -> object:
            raise AssertionError("the agent must not run for a recovered segment")

        nodes, slug_to_idx, progress, _decision = self._run_generation(compiler, _fail_factory)
        assert [n.title for n in nodes] == ["Attention"]
        assert "attention" in slug_to_idx
        assert progress == {"seg_0": ["attention"]}

    def test_empty_transcript_result_reruns_fresh(self) -> None:
        compiler = self._compiler()
        compiler._active_gen_deps = {"MODEL": "test/model", "EXTRACTIONS": "seed"}
        self._seed_finished_run(compiler, pages=[])
        calls: list[dict[str, object]] = []

        nodes, _slug_to_idx, progress, _decision = self._run_generation(compiler, self._agent_factory(calls))
        assert len(calls) == 1
        assert [n.title for n in nodes] == ["Attention"]
        assert progress == {"seg_0": ["attention"]}

        # The seeded transcript yielded no page, so the fresh attempt is the
        # SECOND attempt of the segment (the transcript key must advance).
        conversation = generation_conversation(self._unit_scope(compiler))
        assert calls[0]["run_id"] == pass_run_id(self._unit_prefix(conversation), 2, 1)

    def test_no_cache_ignores_the_transcript(self) -> None:
        compiler = self._compiler()
        compiler._config.no_cache = True
        compiler._active_gen_deps = {"MODEL": "test/model", "EXTRACTIONS": "seed"}
        self._seed_finished_run(compiler, pages=[dict(self.PAGE)])
        calls: list[dict[str, object]] = []

        nodes, _slug_to_idx, _progress, _decision = self._run_generation(compiler, self._agent_factory(calls))
        assert len(calls) == 1
        assert [n.title for n in nodes] == ["Attention"]

    def test_interrupted_transcript_resumes_with_history(self) -> None:
        compiler = self._compiler()
        compiler._active_gen_deps = {"MODEL": "test/model", "EXTRACTIONS": "seed"}
        self._seed_finished_run(compiler, pages=[dict(self.PAGE)], state="interrupted")
        calls: list[dict[str, object]] = []

        nodes, _slug_to_idx, _progress, _decision = self._run_generation(compiler, self._agent_factory(calls))
        assert len(calls) == 1
        # The run continues the interrupted conversation: history is passed,
        # the prompt is the resume template, and the run id advances to
        # attempt 2.
        assert calls[0]["message_history"]
        assert calls[0]["user_prompt"]
        conversation = generation_conversation(self._unit_scope(compiler))
        assert calls[0]["run_id"] == pass_run_id(self._unit_prefix(conversation), 2, 1)
        assert calls[0]["conversation_id"] == conversation
        assert [n.title for n in nodes] == ["Attention"]

    def test_fresh_run_uses_deterministic_transcript_keys(self) -> None:
        compiler = self._compiler()
        compiler._active_gen_deps = {"MODEL": "test/model", "EXTRACTIONS": "seed"}
        calls: list[dict[str, object]] = []

        self._run_generation(compiler, self._agent_factory(calls))

        # The run keys are what the real StepPersistence capability persists
        # under — they must be deterministic per (inputs, segment, attempt)
        # so a later process can find the transcript again.
        conversation = generation_conversation(self._unit_scope(compiler))
        assert calls[0]["conversation_id"] == conversation
        assert calls[0]["run_id"] == pass_run_id(self._unit_prefix(conversation), 1, 1)

    def test_a_breaker_refusal_ends_generation_instead_of_skipping(self) -> None:
        compiler = self._compiler()
        compiler._active_gen_deps = {"MODEL": "test/model", "EXTRACTIONS": "seed"}
        calls: list[dict[str, object]] = []

        def _refusing_factory(**_kwargs: object) -> object:
            agent = MagicMock()
            agent.result_type = GenerationOutput

            def _run(_deps: object, **run_kwargs: object) -> GenerationOutput:
                calls.append(dict(run_kwargs))
                raise ModelQuotaExceededError("model", "Model 'test/model' is circuit-broken for this run (empty answer)")

            agent.run_with_messages = _run
            return agent

        with pytest.raises(ModelQuotaExceededError, match="circuit-broken"):
            self._run_generation(compiler, _refusing_factory)
        assert len(calls) == 1

    def _compiler(self) -> TwoPhaseCompiler:
        vault = make_tmp_vault()
        config = PipelineConfig(
            base_dir=vault,
            source_dir=vault / "sources",
            output_dir=vault / "wiki",
            llm=LLMConfig(default_model="test/model", vlm_model="test/vlm", request_ceiling_s=120.0),
            embedding=EmbeddingConfig(model="hash"),
        )
        return TwoPhaseCompiler(config=config)

    def _run_generation(
        self, compiler: TwoPhaseCompiler, factory: Callable[..., object]
    ) -> tuple[list[WikiNode], dict[str, int], dict[str, list[str]], DecisionReport]:
        with patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", side_effect=factory):
            return generate_all_pages_agentic(
                compiler,
                list(self.CONCEPTS),
                list(self.SEGMENTS),
                [],
                pinned_facts=[],
                known_titles=[],
                step_store=SqliteStepStore(database=compiler._config.paths.step_db_file),
            )

    @staticmethod
    def _unit_scope(compiler: TwoPhaseCompiler) -> dict[str, str]:
        """The scope the flow hashes: the deps without the extraction hash."""
        return {key: value for key, value in (compiler._active_gen_deps or {}).items() if key.upper() != "EXTRACTIONS"}

    @staticmethod
    def _unit_prefix(conversation: str) -> str:
        """The run prefix the flow computes for this class's single unit."""
        names = [str(concept["name"]) for concept in TestStepStoreRecovery.CONCEPTS]
        return unit_run_prefix(conversation, TestStepStoreRecovery.SEGMENTS[0], names)

    @staticmethod
    def _seed_finished_run(
        compiler: TwoPhaseCompiler,
        *,
        pages: Sequence[Mapping[str, object]],
        attempt: int = 1,
        state: SnapshotState = "complete",
    ) -> SqliteStepStore:
        store = SqliteStepStore(database=compiler._config.paths.step_db_file)
        conversation = generation_conversation(TestStepStoreRecovery._unit_scope(compiler))
        run_id = pass_run_id(TestStepStoreRecovery._unit_prefix(conversation), attempt, 1)
        payload = GenerationOutput.model_validate({"pages": pages}).model_dump_json()
        messages: list[ModelMessage] = [
            ModelResponse(parts=[ToolCallPart(tool_name="final_result", args=payload, tool_call_id="seed")]),
            ModelRequest(parts=[ToolReturnPart(tool_name="final_result", content="ok", tool_call_id="seed")]),
        ]

        def _seed() -> None:
            snapshot = ContinuableSnapshot(run_id=run_id, step_index=1, messages=messages, state=state)
            record = RunRecord(run_id=run_id, conversation_id=conversation)

            async def _inner() -> None:
                await store.register_run(record)
                await store.save_snapshot(snapshot)

            asyncio.run(_inner())

        _seed()
        return store

    @staticmethod
    def _agent_factory(calls: list[dict[str, object]], page_title: str = "Attention") -> Callable[..., object]:
        def _factory(**kwargs: object) -> object:
            agent = MagicMock()
            agent.result_type = GenerationOutput

            def _run(_deps: object, **run_kwargs: object) -> GenerationOutput:
                calls.append(dict(run_kwargs))
                broker = getattr(_deps, "concept_broker", None)
                if broker is not None:
                    broker.fetch(getattr(_deps, "source_id", ""), limit=10)
                return GenerationOutput(
                    pages=[
                        GenerationPage(title=page_title, content=f"The {page_title} page body, written by the fresh attempt.", provenance=["sources/src.pdf"])
                    ]
                )

            agent.run_with_messages = _paired(_run)
            return agent

        return _factory


# ===========================================================================
#  N8: Review queue
# ===========================================================================


class TestReviewQueue:
    """ReviewQueue behaviour."""

    def test_enqueue_creates_pending_file(self, tmp_path: Path) -> None:
        queue = ReviewQueue(review_dir=tmp_path / REVIEW_DIR)
        node = WikiNode(id="n1", title="Hello World", content="body", node_type=NodeType.SECTION)
        queue.enqueue(node)
        assert (tmp_path / REVIEW_DIR / "hello-world.md").exists()
        assert (tmp_path / REVIEW_DIR / "_state.json").exists()

    def test_approve_moves_file(self, tmp_path: Path) -> None:
        queue = ReviewQueue(review_dir=tmp_path / REVIEW_DIR)
        node = WikiNode(id="n1", title="My Page", content="b", node_type=NodeType.SECTION)
        queue.enqueue(node)
        approved = queue.approve("my-page")
        assert approved
        assert approved[0].status == ReviewStatus.APPROVED
        assert (tmp_path / REVIEW_DIR / "my-page.approved.md").exists()
        assert not (tmp_path / REVIEW_DIR / "my-page.md").exists()

    def test_approve_all(self, tmp_path: Path) -> None:
        queue = ReviewQueue(review_dir=tmp_path / REVIEW_DIR)
        for i in range(3):
            queue.enqueue(WikiNode(id=f"n{i}", title=f"Page {i}", content="x", node_type=NodeType.SECTION))
        approved = queue.approve("", approve_all=True)
        assert len(approved) == 3

    def test_reject_with_reason(self, tmp_path: Path) -> None:
        queue = ReviewQueue(review_dir=tmp_path / REVIEW_DIR)
        queue.enqueue(WikiNode(id="n1", title="Bad", content="x", node_type=NodeType.SECTION))
        rejected = queue.reject("bad", reason="too long")
        assert rejected[0].reason == "too long"
        assert (tmp_path / REVIEW_DIR / "bad.rejected.md").exists()

    def test_lock_and_unlock(self, tmp_path: Path) -> None:
        queue = ReviewQueue(review_dir=tmp_path / REVIEW_DIR)
        queue.enqueue(WikiNode(id="n1", title="L", content="x", node_type=NodeType.SECTION))
        queue.approve("l")
        assert queue.lock("l") is True
        assert queue.is_locked("l") is True

    def test_list_entries(self, tmp_path: Path) -> None:
        queue = ReviewQueue(review_dir=tmp_path / REVIEW_DIR)
        queue.enqueue(WikiNode(id="n1", title="A", content="x", node_type=NodeType.SECTION))
        entries = queue.list_entries()
        assert len(entries) == 1
        assert entries[0].status == ReviewStatus.PENDING

    def test_slugify(self) -> None:
        assert slugify("Hello, World!") == "hello-world"
        assert slugify("---") == "untitled"


# ===========================================================================
#  N4: Provenance
# ===========================================================================


class TestExtractCitations:
    """extract_citations parses [source:42-58] markers."""

    def test_single_citation(self) -> None:
        text = "Some claim. [paper.pdf:42-58]"
        out = extract_citations(text)
        assert len(out) == 1
        assert out[0].source == "paper.pdf"
        assert out[0].start == 42
        assert out[0].end == 58

    def test_multiple_citations(self) -> None:
        text = "First. [a.pdf:1-3] Second. [b.pdf:5-9]"
        out = extract_citations(text)
        assert len(out) == 2
        assert [c.source for c in out] == ["a.pdf", "b.pdf"]

    def test_no_citations(self) -> None:
        assert extract_citations("no markers here") == []

    def test_to_marker_round_trip(self) -> None:
        c = Citation(source="x.pdf", start=1, end=5)
        assert extract_citations(c.to_marker())[0] == c


class TestMergeDuplicates:
    """merge_duplicate_citations removes duplicate (source, start, end) keys."""

    def test_dedup_preserves_order(self) -> None:
        c1 = Citation(source="a.pdf", start=1, end=5)
        c2 = Citation(source="a.pdf", start=1, end=5)
        c3 = Citation(source="a.pdf", start=10, end=15)
        out = merge_duplicate_citations([c1, c2, c3])
        assert len(out) == 2
        assert out[0] == c1
        assert out[1] == c3


class TestAnnotateWikiWithProvenance:
    """annotate_wiki_with_provenance persists per-node citations and updates metadata."""

    def test_annotates_and_persists(self, tmp_path: Path) -> None:
        wiki = _wiki(
            nodes=[
                WikiNode(
                    id="n1",
                    title="A",
                    content="Claim. ^[a.pdf:1-3]",
                    node_type=NodeType.SECTION,
                )
            ]
        )
        out = annotate_wiki_with_provenance(wiki, tmp_path)
        assert out.metadata["provenance_annotated"] is True
        assert out.nodes[0].metadata["citation_count"] == 1
        with open_store(tmp_path / KOMP_DIR / "kompend.db") as conn:
            row = conn.execute(f"SELECT title, citations FROM {PROVENANCE_TABLE} WHERE node_id = ?", ("n1",)).fetchone()
        assert row is not None
        assert row["title"] == "A"
        assert json.loads(row["citations"]) == ["[a.pdf:1-3]"]


# ===========================================================================
#  Q21: Trust / privacy
# ===========================================================================


class TestPrivacyFilter:
    """filter_sensitive / has_sensitive_content behaviour."""

    @pytest.mark.parametrize(
        ("text", "expected_token"),
        [
            ("API key is sk-12345678901234567890abc", "[REDACTED]"),
            ("Email me at user@example.com", "[REDACTED]"),
            ("SSN 123-45-6789 is sensitive", "[REDACTED]"),
            ("AWS AKIAIOSFODNN7EXAMPLE key", "[REDACTED]"),
        ],
    )
    def test_redacts_pattern(self, text: str, expected_token: str) -> None:
        out, n = filter_sensitive(text)
        assert expected_token in out
        assert n >= 1

    def test_clean_text_unchanged(self) -> None:
        out, n = filter_sensitive("nothing to redact here")
        assert n == 0
        assert out == "nothing to redact here"

    def test_has_sensitive_detects(self) -> None:
        assert has_sensitive_content("sk-12345678901234567890")
        assert not has_sensitive_content("plain text")


class TestMarkWikiPrivate:
    """mark_wiki_private writes a private.json index."""

    def test_creates_private_index(self, tmp_path: Path) -> None:
        wiki = _wiki(nodes=[WikiNode(id="n1", title="A", content="x", node_type=NodeType.SECTION)])
        mark_wiki_private(wiki, tmp_path)
        with open_store(tmp_path / KOMP_DIR / "kompend.db") as conn:
            rows = {r["id"] for r in conn.execute(f"SELECT id FROM {PRIVATE_PAGES_TABLE}")}
        assert "n1" in rows


class TestLifecycleStore:
    """Lifecycle persistence and transitions."""

    def test_load_empty(self, tmp_path: Path) -> None:
        store = LifecycleStore(tmp_path / "life.json")
        assert store.load().entries == {}

    def test_round_trip(self, tmp_path: Path) -> None:
        store = LifecycleStore(tmp_path / "life.json")
        state = LifecycleState()
        store.transition(state, "n1", LIFECYCLE_DRAFT)
        store.save(state)
        loaded = store.load()
        assert loaded.entries["n1"].state == LIFECYCLE_DRAFT

    def test_invalid_state_raises(self, tmp_path: Path) -> None:
        store = LifecycleStore(tmp_path / "life.json")
        state = LifecycleState()
        with pytest.raises(ValueError, match="Invalid lifecycle state"):
            store.transition(state, "n1", "bogus")

    def test_mark_stale(self) -> None:
        old = (datetime.now(UTC) - timedelta(days=200)).isoformat(timespec="seconds")
        state = LifecycleState(
            entries={
                "n1": LifecycleEntry(node_id="n1", state="reviewed", last_transition=old),
            }
        )
        changed = mark_stale(state, stale_after_days=90)
        assert changed == 1
        assert state.entries["n1"].state == LIFECYCLE_STALE


# ===========================================================================
#  Q21: Grounding verification
# ===========================================================================


class TestVerificationUnavailable:
    """verify_wiki behaviour when the session records no verdicts."""

    def test_verify_wiki_writes_report(self, tmp_path: Path) -> None:
        wiki = _wiki(
            nodes=[
                WikiNode(id="n1", title="A", content="x" * 50, node_type=NodeType.SECTION),
            ]
        )
        result = verify_wiki(wiki, tmp_path, agent=self._fake_client())
        assert result.total >= 1
        with open_store(tmp_path / KOMP_DIR / "kompend.db") as conn:
            row = conn.execute(f"SELECT total FROM {VERIFICATION_TABLE} ORDER BY id DESC LIMIT 1").fetchone()
        assert row is not None
        assert row["total"] == result.total

    @staticmethod
    def _fake_client() -> Mock:
        """Agent whose run records no verdicts — every claim stays unverified."""
        c = Mock()
        c.run.return_value = None
        c.timeout = 120
        return c


class TestVerificationSession:
    """One multi-turn session over all claims."""

    def test_single_session_all_claims(self, tmp_path: Path) -> None:
        wiki = _wiki(
            nodes=[
                WikiNode(id="n1", title="A", content="Claim about transformers. ^[a.pdf:1-2]" * 5, node_type=NodeType.SECTION),
                WikiNode(id="n2", title="B", content="Claim about attention. ^[b.pdf:1-2]" * 5, node_type=NodeType.SECTION),
            ]
        )
        # _split_claims produces 5 claims per node (4 from repeated citation pattern)
        verdicts = {0: "supported", 5: "contradicted"}
        agent = self._fake_session_client(verdicts)
        result = verify_wiki(wiki, tmp_path, agent=agent)
        assert agent.run.call_count == 1
        assert result.total == 10

    def test_session_failure_propagates(self, tmp_path: Path) -> None:
        """A failed verification call is an error, not a silent "unverified" verdict."""
        wiki = _wiki(nodes=[WikiNode(id="n1", title="A", content="Some claim text. ^[a.pdf:1-2]" * 5, node_type=NodeType.SECTION)])
        agent = MagicMock(spec=VerificationAgent)
        agent.run.side_effect = RuntimeError("LLM failed")

        with pytest.raises(RuntimeError, match="LLM failed"):
            verify_wiki(wiki, tmp_path, agent=agent)

    def _fake_session_client(self, verdicts: dict[int, str]) -> MagicMock:
        agent = MagicMock(spec=VerificationAgent)

        def _run(deps: VerificationDeps) -> None:
            for cid, v in verdicts.items():
                deps.results.append(VerificationVerdict(claim_id=cid, verdict=v, evidence="test evidence", sources=[]))

        agent.run.side_effect = _run
        return agent


# ── helpers ─────────────────────────────────────────────────────────────


class _TitleCtx:
    """Minimal stand-in for ``RunContext`` (the tool only reads ``deps``)."""

    def __init__(self, deps: ToolGenerationDeps) -> None:
        self.deps = deps


def _paired(fn: Callable) -> Callable:
    """Adapt a pass side effect to the ``(output, messages)`` pair the flow unpacks."""

    def wrapped(*args: object, **kwargs: object) -> tuple[object, list[object]]:
        return fn(*args, **kwargs), []

    return wrapped


def _title_reply(titles: list[str], page_chars: int, offset: int = 0) -> str:
    """One ``list_known_titles()`` reply for *titles*."""
    deps = ToolGenerationDeps(source_id="t", known_titles=titles, known_titles_page_chars=page_chars)
    return asyncio.run(list_known_titles(cast("RunContext[ToolGenerationDeps]", _TitleCtx(deps)), offset))


def _wiki(nodes: list[WikiNode] | None = None) -> CompiledWiki:
    return CompiledWiki(
        nodes=nodes or [],
        edges=[],
        toc=[{"title": n.title, "id": n.id, "level": 1} for n in nodes or []],
        metadata={},
    )


def _validated_side_effect(dicts: list) -> Callable:
    """Mock agent helper that validates each dict via the agent's result_type.

    Each call returns the validated model; a ``None`` entry yields ``None``
    (a failed batch). Mirrors the agent helper contract so tests can supply
    raw LLM-output dicts without constructing models by hand.
    """
    it = iter(dicts)

    def _impl(*args: object, **_kwargs: object) -> object | None:
        data = next(it)
        if data is None:
            return None
        agent_obj = args[0]
        rt = getattr(agent_obj, "result_type", None)
        return rt.model_validate(data) if rt else None

    return _impl

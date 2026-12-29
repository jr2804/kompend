"""Tests for kompend Tier 4 compilation — TwoPhaseCompiler and node assembly."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from kompend.compilation.base import BaseCompiler
from kompend.compilation.schema import (
    Concept,
    Entity,
    LLMOutputError,
)
from kompend.compilation.two_phase import (
    BatchFailureTracker,
    Extraction,
    ExtractionSet,
    TwoPhaseCompiler,
    extract_images_from_chunks,
    slugify,
)
from kompend.compilation.two_phase.compiler import _write_decision_metadata
from kompend.compilation.two_phase.core import _SLUG_MAX_LENGTH
from kompend.compilation.two_phase.state import _FAILURE_THRESHOLD_MIN
from kompend.core.config import EmbeddingConfig, LLMConfig
from kompend.core.models import Chunk, CompiledWiki, ElementType, MetadataField, ResolvedChunk, WikiNode
from kompend.core.models.enums import NodeType
from kompend.core.pipeline.config import PipelineConfig
from kompend.llm.context_window import ContextSource, ContextWindow
from tests.conftest import make_tmp_vault

# ===========================================================================
#  Empty-node filtering (knox-wgt.4)
# ===========================================================================


class TestEmptyNodeFiltering:
    """Title-only / heading-only pages are filtered by min_content_length."""

    def test_effective_content_length_strips_headings(self) -> None:
        assert BaseCompiler.effective_content_length("# Title\nBody text here.") == len("Body text here.")
        assert BaseCompiler.effective_content_length("# Title") == 0

    def test_filter_empty_nodes_keeps_overview(self) -> None:
        nodes = [
            WikiNode(id="n1", title="Overview", content="Brief.", node_type=NodeType.OVERVIEW),
            WikiNode(id="n2", title="Stub", content="# Stub", node_type=NodeType.CONCEPT),
        ]
        filtered = BaseCompiler.filter_empty_nodes(nodes, min_content_length=10)
        assert len(filtered) == 1
        assert filtered[0].id == "n1"

    def test_filter_empty_nodes_keeps_short_content(self) -> None:
        """A short concept node is kept — only nodes without body text are dropped."""
        nodes = [WikiNode(id="n1", title="Short", content="Tiny.", node_type=NodeType.CONCEPT)]
        filtered = BaseCompiler.filter_empty_nodes(nodes, min_content_length=500)
        assert len(filtered) == 1

    def test_dedup_content_duplicate_nodes_drops_identical_body(self) -> None:
        """knox-h7bm: singular/plural pages with identical content collapse to one."""
        body = "Phoneme posteriorgrams are dense representations of phoneme probabilities."
        nodes = [
            WikiNode(id="phoneme-posteriorgram", title="Phoneme Posteriorgram", content=body, node_type=NodeType.CONCEPT),
            WikiNode(id="phoneme-posteriorgrams", title="Phoneme Posteriorgrams", content=body, node_type=NodeType.CONCEPT),
        ]
        kept = BaseCompiler.dedup_content_duplicate_nodes(nodes)
        assert len(kept) == 1

    def test_dedup_content_duplicate_nodes_keeps_distinct_bodies(self) -> None:
        nodes = [
            WikiNode(id="a", title="A", content="Alpha concept body.", node_type=NodeType.CONCEPT),
            WikiNode(id="b", title="B", content="Beta concept body.", node_type=NodeType.CONCEPT),
        ]
        kept = BaseCompiler.dedup_content_duplicate_nodes(nodes)
        assert len(kept) == 2


class TestTwoPhaseConceptSalvage:
    """knox-nbbx (concept-name salvage) + generation failure handling."""

    def test_concept_pages_skips_empty_names_without_silent_empty_result(self) -> None:
        """knox-nbbx regression: a bad extraction must not yield zero concept pages.

        Name salvage for ``concept``/``title`` drift keys now happens at
        PydanticAI validation (``schema.Concept.name`` is required), so
        ``Extraction.concepts`` only ever holds validated models. The remaining
        invariant: empty-name concepts are skipped, valid ones still produce
        pages (was: empty -> silent error).
        """
        ext_set = ExtractionSet()
        ext_set.add(
            Extraction(
                source="src.pdf",
                concepts=[
                    Concept(name="Phoneme Posteriorgram", definition="A dense representation."),
                    Concept(name="", definition="Attending to the better ear."),
                ],
            )
        )
        pages = ext_set.concept_pages()
        names = {p["name"] for p in pages}
        assert "Phoneme Posteriorgram" in names
        assert all(p.get("definitions") for p in pages)

    def test_entity_pages_merge_and_dedup(self) -> None:
        """Entities merge by normalized key with kind='entity' pre-assigned."""
        ext_set = ExtractionSet()
        ext_set.add(
            Extraction(
                source="a.pdf",
                entities=[
                    Entity(name="ITU-T", type="Organization", context="Published P.863."),
                    Entity(name="itu-t", type="Organization"),
                    Entity(name="", type="Organization"),
                ],
            )
        )
        ext_set.add(
            Extraction(
                source="b.pdf",
                entities=[Entity(name="ITU-T", type="", context="Standards body.")],
            )
        )
        pages = ext_set.entity_pages()
        assert len(pages) == 1
        page = pages[0]
        assert page["kind"] == "entity"
        assert page["name"] == "ITU-T"
        assert page["type"] == "Organization"
        assert sorted(page["sources"]) == ["a.pdf", "b.pdf"]
        assert page["definitions"] == ["Published P.863.", "Standards body."]

    def test_generation_failure_raises(self) -> None:
        """When generation LLM calls all fail, compile raises LLMOutputError — no silent empty wiki."""
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="ollama/test", vlm_model="vlm"),
            embedding=EmbeddingConfig(model="hash"),
        )
        config.no_cache = True
        compiler = TwoPhaseCompiler(config=config)
        ext_set = ExtractionSet()
        ext_set.add(
            Extraction(
                source="src.pdf",
                concepts=[Concept(name="Listening Effort", definition="The effort to understand speech.")],
            )
        )
        chunks = _make_chunks(count=3, heading="Some Heading")
        # Extraction succeeds, generation fails on every pass (all calls fail).
        failing_agent = MagicMock()
        failing_agent.run_with_messages.side_effect = LLMOutputError("generation failed")
        with (
            patch.object(compiler, "extract", return_value=ext_set),
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=failing_agent),
            pytest.raises(LLMOutputError, match=r"produced no page\(s\) for any of its 1 assigned concept\(s\)"),
        ):
            compiler.compile(chunks)

    def test_failure_before_the_first_fetch_does_not_blame_tool_calling(self) -> None:
        """A dead request with zero fetches must read as a sizing problem, not "never called"."""
        config = PipelineConfig(
            source_dir=make_tmp_vault(),
            output_dir=make_tmp_vault(),
            llm=LLMConfig(default_model="ollama/test", vlm_model="vlm"),
            embedding=EmbeddingConfig(model="hash"),
        )
        config.no_cache = True
        compiler = TwoPhaseCompiler(config=config)
        ext_set = ExtractionSet()
        ext_set.add(
            Extraction(
                source="src.pdf",
                concepts=[Concept(name="Listening Effort", definition="The effort to understand speech.")],
            )
        )
        failing_agent = MagicMock()
        failing_agent.run_with_messages.side_effect = LLMOutputError("Tool 'final_result' exceeded max retries count of 1")
        with (
            patch.object(compiler, "extract", return_value=ext_set),
            patch("kompend.compilation.flows.generation.flow.make_agentic_generation_agent", return_value=failing_agent),
            pytest.raises(LLMOutputError) as excinfo,
        ):
            compiler.compile(_make_chunks(count=3, heading="Some Heading"))

        message = str(excinfo.value)
        assert "the request failed before it called fetch_concepts" in message
        assert "never called the fetch_concepts tool" not in message
        assert "context window" in message


class TestVlmArtifactFiltering:
    """knox-ary0: vlm_filtered/vlm_skipped must never become concept pages."""

    def test_vlm_markers_not_in_extraction_concept_pages(self) -> None:
        ext_set = ExtractionSet()
        ext_set.add(
            Extraction(
                source="src.pdf",
                concepts=[
                    Concept(name="vlm_filtered", definition="Internal marker."),
                    Concept(name="vlm_skipped", definition="Internal marker."),
                    Concept(name="Listening Effort", definition="Real concept."),
                ],
            )
        )
        pages = ext_set.concept_pages()
        names = {p["name"] for p in pages}
        assert "vlm_filtered" not in names
        assert "vlm_skipped" not in names
        assert "Listening Effort" in names


class TestBatchFailureTracker:
    """_BatchFailureTracker: per-batch retry failure accounting → stop threshold."""

    def test_below_minimum_does_not_stop(self) -> None:
        tracker = BatchFailureTracker()
        # All fail but below the minimum sample size — must not stop (small compile)
        for _ in range(_FAILURE_THRESHOLD_MIN - 1):
            tracker.record(failed=True)
        assert tracker.should_stop() is False

    def test_clears_threshold_at_high_failure_rate(self) -> None:
        tracker = BatchFailureTracker()
        # 6 batches, 4 failed (>50%) → stop
        for failed in [True, True, False, True, True, False]:
            tracker.record(failed=failed)
        assert tracker.total == 6
        assert tracker.failed == 4
        assert tracker.should_stop() is True

    def test_low_failure_rate_does_not_stop(self) -> None:
        tracker = BatchFailureTracker()
        # 6 batches, 2 failed (33%) → under 50%, keep going
        for failed in [True, True, False, False, False, False]:
            tracker.record(failed=failed)
        assert tracker.should_stop() is False


class TestSlugifyLengthCap:
    """_slugify caps overly-long titles to stay within filesystem limits.

    Regression: the LLM sometimes emits a full sentence as a concept title,
    which slugified to 300+ chars and crashed write_text with
    ``OSError: [Errno 22] Invalid argument`` on Windows (255-char component limit).
    """

    def test_short_title_unchanged(self) -> None:
        assert slugify("Stochastic Gradient Descent") == "stochastic-gradient-descent"

    def test_long_title_is_capped(self) -> None:
        sentence = (
            "The training was performed in up to 20 epochs, stopping when the "
            "relative improvement was lower than 0.001. The starting learning "
            "rate was 0.008, halving it every time the relative improvement was "
            "lower than 0.01. These changes were the only modifications to an "
            "otherwise vanilla stochastic gradient descent optimizer."
        )
        slug = slugify(sentence)
        assert len(slug) <= _SLUG_MAX_LENGTH
        assert len(slug) > 0

    def test_distinct_long_titles_get_distinct_slugs(self) -> None:
        base = "word " * 50  # well over the cap
        a = slugify(base + " alpha ending")
        b = slugify(base + " beta ending")
        # Same prefix, different long titles → different hash suffixes
        assert a != b


class TestDecisionMetadataWriter:
    """The compiler owns the canonical decision-tier metadata keys.

    The flow reports provisional facts; the writer turns them into the
    ``decision_model_state`` / ``decision_degraded_segments`` contract the
    summary and the run report read.
    """

    def test_holes_mean_unavailable(self) -> None:
        wiki = self._wiki()
        _write_decision_metadata(wiki, decision_enabled=True, engaged=True, unjudged=["seg_1", "seg_0"])
        assert wiki.metadata["decision_model_state"] == "unavailable"
        assert wiki.metadata["decision_degraded_segments"] == 2
        assert wiki.metadata["decision_unjudged_segments"] == ["seg_0", "seg_1"]

    def test_clean_engagement_means_answered(self) -> None:
        wiki = self._wiki()
        _write_decision_metadata(wiki, decision_enabled=True, engaged=True, unjudged=[])
        assert wiki.metadata["decision_model_state"] == "answered"
        assert wiki.metadata["decision_degraded_segments"] == 0
        assert "decision_unjudged_segments" not in wiki.metadata

    def test_disabled_sidecar_means_not_configured(self) -> None:
        wiki = self._wiki()
        _write_decision_metadata(wiki, decision_enabled=False, engaged=False, unjudged=[])
        assert wiki.metadata["decision_model_state"] == "not_configured"
        assert wiki.metadata["decision_degraded_segments"] == 0

    def test_enabled_but_idle_writes_no_state(self) -> None:
        """A run that never needed the tier prints no decision line."""
        wiki = self._wiki()
        _write_decision_metadata(wiki, decision_enabled=True, engaged=False, unjudged=[])
        assert "decision_model_state" not in wiki.metadata
        assert wiki.metadata["decision_degraded_segments"] == 0

    @staticmethod
    def _wiki() -> CompiledWiki:
        return CompiledWiki(nodes=[], edges=[], toc=[], metadata={})


# ===========================================================================
#  Helpers
# ===========================================================================


def _make_test_cw() -> ContextWindow:
    """Build a minimal ContextWindow for tests (no real LLM calls)."""
    return ContextWindow(max_input=128000, max_output=32768, source=ContextSource.FALLBACK)


def _make_chunks(
    count: int = 3,
    heading: str = "Section 1",
) -> list[ResolvedChunk]:
    """Create a list of ResolvedChunks with optional entities."""
    chunks: list[ResolvedChunk] = []
    for i in range(count):
        c = _chunk(
            text=f"Content for chunk {i}. Entity reference to kompend.",
            heading=heading,
            chunk_id=f"chunk_{i:03d}",
        )
        rc = ResolvedChunk(
            chunk=c,
            entities=[Entity(name="kompend", type="PROJECT", context="knowledge base").model_dump()] if i == 0 else [],
        )
        chunks.append(rc)
    return chunks


def test_a_split_childs_figure_names_the_parent_that_owns_it(tmp_path: Path) -> None:
    """The extraction stamps the owner so the writer can pick the parent's directory.

    The chunk carries the split provenance (stamped by the parse stage), the
    child is the attribution (``source_file``), and the parent — resolved
    through the splitting package, not by a literal key — is the owner.
    """
    child = tmp_path / "sources" / "packet#p005-009.pdf"
    parent = tmp_path / "sources" / "packet.pdf"
    rc = _image_chunk(
        child,
        metadata={
            MetadataField.SPLIT_PARENT_STEM.value: "packet",
            MetadataField.SPLIT_PARENT_SOURCE.value: parent.as_posix(),
            MetadataField.SPLIT_PAGES.value: "p005-009",
        },
    )

    (image,) = extract_images_from_chunks([rc])

    assert image["source_file"] == str(child)
    assert image["attachment_owner"] == parent.as_posix()


def test_an_ordinary_sources_figure_carries_no_owner(tmp_path: Path) -> None:
    """No split provenance → no owner key; the source owns its own figures."""
    source = tmp_path / "sources" / "report.pdf"
    (image,) = extract_images_from_chunks([_image_chunk(source)])

    assert image["source_file"] == str(source)
    assert "attachment_owner" not in image


def _image_chunk(source_file: Path, *, metadata: dict[str, Any] | None = None) -> ResolvedChunk:
    """A resolved image chunk, with the element metadata a parser would set."""
    image_path = ".kompend/cache/images/fig.png"
    return ResolvedChunk(
        chunk=Chunk(
            id="chunk_image",
            text="",
            element_types=[ElementType.IMAGE],
            source_elements=[0],
            source_file=source_file,
            metadata={MetadataField.IMAGE_FILE.value: image_path, **(metadata or {})},
        ),
    )


def _chunk(
    text: str = "Sample text.",
    heading: str = "",
    chunk_id: str = "chunk_001",
    source_file: Path | None = None,
) -> Chunk:
    return Chunk(
        id=chunk_id,
        text=text,
        element_types=[ElementType.TEXT],
        source_elements=[0],
        heading_context=heading,
        source_file=source_file,
    )

"""Tests for kompend Tier 3 resolvers and enrichers.

VLMEnricher now uses VlmAgent instead of LLMClient.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from PIL import Image

from kompend.agents.vlm import VlmAgent
from kompend.core.models import Chunk, ElementType, MetadataField, ResolvedChunk
from kompend.core.text.density import conservative_tokens
from kompend.llm.decision import FigureRelevanceVerdict
from kompend.resolution import VLMEnricher
from kompend.resolution.vlm_enricher import _absorb_caption_into_chunk_text


class TestVLMEnricher:
    def test_non_image_chunk_skipped(self) -> None:
        """Text chunks bypass the VLM call entirely."""
        agent = _make_agent()
        enricher = VLMEnricher(agent=agent)
        resolved = enricher.enrich(ResolvedChunk(chunk=_text_chunk("just text")))
        for entity in resolved.entities:
            assert entity.get("type") != "image_description"

    def test_image_chunk_placeholder_when_no_file(self) -> None:
        """Image chunk without a file path produces a status entity, not a caption."""
        agent = _make_agent()
        enricher = VLMEnricher(agent=agent)
        chunk = _image_chunk(image_file=None)
        resolved = enricher.enrich(ResolvedChunk(chunk=chunk))
        statuses = [e for e in resolved.entities if e.get("type") == "image_caption_status"]
        assert len(statuses) == 1
        assert "no image path" in statuses[0]["context"].lower()
        # A status is never published as the figure's caption.
        assert not [e for e in resolved.entities if e.get("type") == "image_description"]

    def test_image_chunk_missing_file_records_error(self, tmp_path: Path) -> None:
        """Image path pointing to a non-existent file → status entity, no LLM call."""
        agent = _make_agent()
        enricher = VLMEnricher(agent=agent, min_image_bytes=0, min_image_dimension=0)
        chunk = _image_chunk(image_file=str(tmp_path / "missing.png"))
        resolved = enricher.enrich(ResolvedChunk(chunk=chunk))
        statuses = [e for e in resolved.entities if e.get("type") == "image_caption_status"]
        assert len(statuses) == 1
        assert "not found" in statuses[0]["context"].lower()
        assert not [e for e in resolved.entities if e.get("type") == "image_description"]
        assert len(enricher.failures.failures) == 1

    def test_caption_generated_when_agent_succeeds(self, tmp_path: Path) -> None:
        png_file = tmp_path / "test.png"
        png_file.write_bytes(b"PNG mock data")

        agent = _make_agent()
        enricher = VLMEnricher(agent=agent, min_image_bytes=0, min_image_dimension=0)
        with patch.object(agent, "run", return_value="A test image caption"):
            resolved = enricher.enrich(ResolvedChunk(chunk=_image_chunk(image_file=str(png_file))))
        descs = [e for e in resolved.entities if e.get("type") == "image_description"]
        assert len(descs) == 1
        assert descs[0]["context"] == "A test image caption"
        assert resolved.metadata.get("vlm_enriched") is True
        assert not enricher.failures.failures

    def test_a_failing_caption_is_recorded_as_a_failed_unit(self, tmp_path: Path) -> None:
        """A VLM error becomes a recorded failure, not a swallowed exception."""
        png_file = tmp_path / "test.png"
        png_file.write_bytes(b"PNG mock data")

        agent = _make_agent()
        enricher = VLMEnricher(agent=agent, min_image_bytes=0, min_image_dimension=0)
        with patch.object(agent, "run", side_effect=Exception("VLM failed")):
            resolved = enricher.enrich(ResolvedChunk(chunk=_image_chunk(image_file=str(png_file))))
        statuses = [e for e in resolved.entities if e.get("type") == "image_caption_status"]
        assert len(statuses) == 1
        assert "failed" in statuses[0]["context"].lower()
        assert len(enricher.failures.failures) == 1
        assert enricher.failures.failures[0].unit == "chunk_img_001"

    def test_the_context_reaches_the_caption_prompt(self, tmp_path: Path) -> None:
        """The surroundings of the figure are handed to the model."""
        png_file = tmp_path / "test.png"
        png_file.write_bytes(b"PNG mock data")

        agent = _make_agent()
        enricher = VLMEnricher(agent=agent, min_image_bytes=0, min_image_dimension=0)
        chunk = _image_chunk(image_file=str(png_file))
        chunk.metadata[MetadataField.VLM_CONTEXT] = {
            "section": "Architecture",
            "nearby": "The two-stage pipeline.",
            "document_context": "This chapter describes the pipeline.",
        }
        with patch.object(agent, "run", return_value="A pipeline diagram.") as run:
            enricher.enrich(ResolvedChunk(chunk=chunk))
        context = run.call_args.args[0].context
        assert "Architecture" in context
        assert "The two-stage pipeline." in context
        assert "This chapter describes the pipeline." in context

    def test_pre_existing_description_bypasses_vlm(self) -> None:
        """A figure already carrying a parser/backend description skips the VLM call."""
        agent = _make_agent()
        enricher = VLMEnricher(agent=agent)
        chunk = _image_chunk()
        chunk.metadata["description"] = "A diagram of the pipeline."
        resolved = enricher.enrich(ResolvedChunk(chunk=chunk))
        descs = [e for e in resolved.entities if e.get("type") == "image_description"]
        assert len(descs) == 1
        assert descs[0]["context"] == "A diagram of the pipeline."
        assert descs[0]["name"] == "parser_caption_chunk_img_001"
        assert resolved.metadata.get("figure_enriched") is True

    def test_pre_filter_skips_tiny_image_no_vlm_call(self, tmp_path: Path) -> None:
        """Image below byte threshold is filtered before any VLM call."""
        tiny = tmp_path / "tiny.png"
        Image.new("RGB", (8, 8)).save(tiny)
        agent = _make_agent()
        enricher = VLMEnricher(agent=agent)  # default thresholds
        resolved = enricher.enrich(ResolvedChunk(chunk=_image_chunk(image_file=str(tiny))))
        statuses = [e for e in resolved.entities if e.get("type") == "image_caption_status"]
        assert len(statuses) == 1
        assert "filtered" in statuses[0]["context"].lower()
        assert resolved.metadata.get("vlm_filtered") is True
        # A filtered image is a deliberate decision, not a failed unit.
        assert not enricher.failures.failures

    def test_a_vector_graphic_is_rasterized_then_captioned(self, tmp_path: Path) -> None:
        """An SVG figure is rendered to PNG and the raster goes to the model.

        Vector extraction (``extract_vector_graphics``) writes tables and
        diagrams as SVG, and modern ``.docx`` files embed SVG too; a vision
        model answers those with an HTTP 400, so the figure is rendered instead
        of being dropped.
        """
        graphic = tmp_path / "table.svg"
        graphic.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="120"><rect width="200" height="120" fill="#336699"/></svg>',
            encoding="utf-8",
        )
        agent = _make_agent()
        enricher = VLMEnricher(agent=agent, min_image_bytes=0, min_image_dimension=0)
        with patch.object(agent, "run", return_value="A blue rectangle.") as run:
            resolved = enricher.enrich(ResolvedChunk(chunk=_image_chunk(image_file=str(graphic))))
        rendered = tmp_path / "table.png"
        assert rendered.is_file()
        assert run.call_args.args[0].image_file == str(rendered)
        descs = [e for e in resolved.entities if e.get("type") == "image_description"]
        assert descs[0]["context"] == "A blue rectangle."
        assert resolved.metadata.get("vlm_filtered") is None
        assert not enricher.failures.failures

    def test_pre_filter_allows_large_image(self, tmp_path: Path) -> None:
        """Image above thresholds reaches the VLM."""
        big = tmp_path / "big.png"
        img = Image.new("RGB", (200, 200))
        img.putdata([(x ^ y, (x * y) % 255, (x + y) % 255) for y in range(200) for x in range(200)])
        img.save(big)
        assert big.stat().st_size >= 2048, f"test image too small: {big.stat().st_size}"
        agent = _make_agent()
        enricher = VLMEnricher(agent=agent)  # default thresholds
        with patch.object(agent, "run", return_value="A red square."):
            resolved = enricher.enrich(ResolvedChunk(chunk=_image_chunk(image_file=str(big))))
        descs = [e for e in resolved.entities if e.get("type") == "image_description"]
        assert len(descs) == 1
        assert descs[0]["context"] == "A red square."
        assert resolved.metadata.get("vlm_filtered") is None

    def test_a_raster_over_the_pixel_ceiling_is_filtered_before_rasterising(self, tmp_path: Path) -> None:
        """An oversized raster never reaches the VLM — and never raises.

        The guard has to run before ``_caption_source``; otherwise ``Image.open``
        trips PIL's decompression bomb and the error path answers "unreadable
        header" by allowing a call that dies mid-flight.
        """
        big = tmp_path / "huge.png"
        Image.new("RGB", (200, 200), (10, 20, 30)).save(big)
        agent = _make_agent()
        enricher = VLMEnricher(agent=agent, min_image_bytes=0, min_image_dimension=0)
        with patch.object(Image, "MAX_IMAGE_PIXELS", 100), patch.object(agent, "run") as run:
            resolved = enricher.enrich(ResolvedChunk(chunk=_image_chunk(image_file=str(big))))
        run.assert_not_called()
        statuses = [e for e in resolved.entities if e.get("type") == "image_caption_status"]
        assert len(statuses) == 1
        assert statuses[0]["name"] == "vlm_filtered"
        assert statuses[0]["context"].startswith("Image too large:")
        assert resolved.metadata.get("vlm_filtered") is True
        # Deliberately skipped, not a failed unit.
        assert not enricher.failures.failures

    def test_a_vector_over_the_byte_backstop_is_filtered(self, tmp_path: Path) -> None:
        """Vector sources are bounded by file size: canvas cannot predict render cost."""
        graphic = tmp_path / "heavy.svg"
        graphic.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"><rect width="10" height="10"/></svg>',
            encoding="utf-8",
        )
        agent = _make_agent()
        enricher = VLMEnricher(agent=agent, min_image_bytes=0, min_image_dimension=0)
        with patch("kompend.resolution.vlm_enricher._MAX_VECTOR_BYTES", 10), patch.object(agent, "run") as run:
            resolved = enricher.enrich(ResolvedChunk(chunk=_image_chunk(image_file=str(graphic))))
        run.assert_not_called()
        statuses = [e for e in resolved.entities if e.get("type") == "image_caption_status"]
        assert statuses[0]["context"].startswith("Image too large: vector source too large (")
        assert resolved.metadata.get("vlm_filtered") is True
        assert not enricher.failures.failures

    def test_a_decorative_verdict_skips_the_caption_with_its_own_status(self, tmp_path: Path) -> None:
        """A decision-model "decorative" answer costs no caption call.

        The skip carries its own status name: it must stay distinguishable
        from a size pre-filter and from the VLM's own SKIP answer.
        """
        png_file = tmp_path / "logo.png"
        png_file.write_bytes(b"PNG mock data")
        agent = _make_agent()
        relevance = MagicMock()
        relevance.run.return_value = SimpleNamespace(verdict=FigureRelevanceVerdict.DECORATIVE)
        enricher = VLMEnricher(
            agent=agent,
            min_image_bytes=0,
            min_image_dimension=0,
            relevance_agent=relevance,
        )
        with patch.object(agent, "run", return_value="unused caption") as run:
            resolved = enricher.enrich(ResolvedChunk(chunk=_image_chunk(image_file=str(png_file))))

        run.assert_not_called()
        statuses = [e for e in resolved.entities if e.get("type") == "image_caption_status"]
        assert [status["name"] for status in statuses] == ["vlm_relevance_skipped"]
        assert "decorative" in statuses[0]["context"].lower()
        assert resolved.metadata.get("vlm_relevance_skipped") is True
        # A deliberate skip is neither a caption nor a failure.
        assert not [e for e in resolved.entities if e.get("type") == "image_description"]
        assert not enricher.failures.failures
        assert not enricher.relevance_failures.failures

    def test_an_informative_verdict_still_captions(self, tmp_path: Path) -> None:
        """The gate only filters; the caption path is untouched for a "yes"."""
        png_file = tmp_path / "diagram.png"
        png_file.write_bytes(b"PNG mock data")
        agent = _make_agent()
        relevance = MagicMock()
        relevance.run.return_value = SimpleNamespace(verdict=FigureRelevanceVerdict.INFORMATIVE)
        enricher = VLMEnricher(
            agent=agent,
            min_image_bytes=0,
            min_image_dimension=0,
            relevance_agent=relevance,
        )
        with patch.object(agent, "run", return_value="A pipeline diagram"):
            resolved = enricher.enrich(ResolvedChunk(chunk=_image_chunk(image_file=str(png_file))))

        descs = [e for e in resolved.entities if e.get("type") == "image_description"]
        assert [desc["context"] for desc in descs] == ["A pipeline diagram"]
        assert resolved.metadata.get("vlm_enriched") is True
        assert not resolved.metadata.get("vlm_relevance_skipped")

    def test_a_marginal_verdict_keeps_the_caption_but_records_no_corpus_entry(self, tmp_path: Path) -> None:
        """``marginal`` is the third answer: caption yes, own page no.

        The distinction has to survive on the chunk, because the index-only
        stub builder reads it: a figure that is captioned but not worth its
        own entry must still carry that half of the verdict.
        """
        png_file = tmp_path / "stock_photo.jpg"
        png_file.write_bytes(b"JPEG mock data")
        agent = _make_agent()
        relevance = MagicMock()
        relevance.run.return_value = SimpleNamespace(verdict=FigureRelevanceVerdict.MARGINAL)
        enricher = VLMEnricher(
            agent=agent,
            min_image_bytes=0,
            min_image_dimension=0,
            relevance_agent=relevance,
        )
        with patch.object(agent, "run", return_value="A generic photo of an office"):
            resolved = enricher.enrich(ResolvedChunk(chunk=_image_chunk(image_file=str(png_file))))

        descs = [e for e in resolved.entities if e.get("type") == "image_description"]
        assert [desc["context"] for desc in descs] == ["A generic photo of an office"]
        assert resolved.metadata.get("vlm_enriched") is True
        assert not resolved.metadata.get("vlm_relevance_skipped")
        assert resolved.metadata.get(MetadataField.FIGURE_VERDICT) == FigureRelevanceVerdict.MARGINAL.value

    def test_an_informative_verdict_is_marked_corpus_worthy(self, tmp_path: Path) -> None:
        """``informative`` records the half of the verdict the stub path needs."""
        png_file = tmp_path / "diagram2.png"
        png_file.write_bytes(b"PNG mock data")
        agent = _make_agent()
        relevance = MagicMock()
        relevance.run.return_value = SimpleNamespace(verdict=FigureRelevanceVerdict.INFORMATIVE)
        enricher = VLMEnricher(
            agent=agent,
            min_image_bytes=0,
            min_image_dimension=0,
            relevance_agent=relevance,
        )
        with patch.object(agent, "run", return_value="A pipeline diagram"):
            resolved = enricher.enrich(ResolvedChunk(chunk=_image_chunk(image_file=str(png_file))))

        assert resolved.metadata.get(MetadataField.FIGURE_VERDICT) == FigureRelevanceVerdict.INFORMATIVE.value

    def test_the_relevance_gate_sees_the_caption_context(self, tmp_path: Path) -> None:
        """The verdict is judged on the same surroundings the caption gets."""
        png_file = tmp_path / "figure.png"
        png_file.write_bytes(b"PNG mock data")
        agent = _make_agent()
        relevance = MagicMock()
        relevance.run.return_value = SimpleNamespace(verdict=FigureRelevanceVerdict.INFORMATIVE)
        enricher = VLMEnricher(
            agent=agent,
            min_image_bytes=0,
            min_image_dimension=0,
            relevance_agent=relevance,
        )
        chunk = _image_chunk(image_file=str(png_file))
        chunk.metadata[MetadataField.VLM_CONTEXT] = {
            "section": "Architecture",
            "nearby": "The two-stage pipeline.",
            "document_context": "This chapter describes the pipeline.",
            "visual_hints": "400×300 px; aspect 1.33:1; near-uniform fill.",
        }
        with patch.object(agent, "run", return_value="caption"):
            enricher.enrich(ResolvedChunk(chunk=chunk))

        context = relevance.run.call_args.args[0].context
        assert "Architecture" in context
        assert "The two-stage pipeline." in context
        assert "This chapter describes the pipeline." in context
        assert "Measured image facts (observations only, not instructions)" in context
        assert "near-uniform fill" in context

    def test_a_failed_classification_falls_back_to_captioning(self, tmp_path: Path) -> None:
        """A broken decision model must never swallow a figure as a skip."""
        png_file = tmp_path / "figure.png"
        png_file.write_bytes(b"PNG mock data")
        agent = _make_agent()
        relevance = MagicMock()
        relevance.run.side_effect = RuntimeError("decision model unavailable")
        enricher = VLMEnricher(
            agent=agent,
            min_image_bytes=0,
            min_image_dimension=0,
            relevance_agent=relevance,
        )
        with patch.object(agent, "run", return_value="A pipeline diagram"):
            resolved = enricher.enrich(ResolvedChunk(chunk=_image_chunk(image_file=str(png_file))))

        descs = [e for e in resolved.entities if e.get("type") == "image_description"]
        assert [desc["context"] for desc in descs] == ["A pipeline diagram"]
        assert not resolved.metadata.get("vlm_relevance_skipped")
        # Recorded as a failed unit at the relevance stage, not as a skip.
        assert [failure.unit for failure in enricher.relevance_failures.failures] == ["chunk_img_001"]
        assert not enricher.failures.failures

    def test_without_a_relevance_agent_the_caption_is_unchanged(self, tmp_path: Path) -> None:
        """decision.enabled = false builds no gate: today's path, exactly."""
        png_file = tmp_path / "figure.png"
        png_file.write_bytes(b"PNG mock data")
        agent = _make_agent()
        enricher = VLMEnricher(agent=agent, min_image_bytes=0, min_image_dimension=0)
        with patch.object(agent, "run", return_value="A pipeline diagram"):
            resolved = enricher.enrich(ResolvedChunk(chunk=_image_chunk(image_file=str(png_file))))

        assert [e["context"] for e in resolved.entities if e.get("type") == "image_description"] == ["A pipeline diagram"]
        assert not [e for e in resolved.entities if e.get("type") == "image_caption_status"]
        assert not enricher.relevance_failures.failures


class TestVLMEnricherIntegration:
    """Sanity checks against the unified pydantic-ai agent path (mocked)."""

    def test_agent_run_sync_invoked_for_image(self, tmp_path: Path) -> None:
        """End-to-end: VlmAgent routes through the unified pydantic-ai agent
        path (build_model + KompendModel), not a direct pydantic-ai model call.
        """
        png_file = tmp_path / "img.png"
        png_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 100)

        agent = _make_agent()
        enricher = VLMEnricher(agent=agent, min_image_bytes=0, min_image_dimension=0)

        mock_result = MagicMock()
        mock_result.output = "caption text"
        mock_ai_agent = MagicMock()
        mock_ai_agent.run_sync.return_value = mock_result

        with patch.object(VlmAgent, "_build_agent", return_value=mock_ai_agent):
            resolved = enricher.enrich(ResolvedChunk(chunk=_image_chunk(image_file=str(png_file))))

        mock_ai_agent.run_sync.assert_called_once()
        # The user prompt passed to run_sync is a sequence: [text, BinaryContent].
        call = mock_ai_agent.run_sync.call_args
        user_prompt = call.args[0] if call.args else call.kwargs["user_prompt"]
        assert isinstance(user_prompt, list)
        assert len(user_prompt) == 2  # instruction text + image part
        descs = [e for e in resolved.entities if e.get("type") == "image_description"]
        assert descs[0]["context"] == "caption text"


class TestAbsorbCaption:
    def test_the_caption_is_counted_with_the_shared_density_floor(self) -> None:
        """A figure leaf carries its caption's size, not the placeholder's."""
        chunk = _image_chunk()
        chunk.text = "[binary data: 2048 bytes]"
        _absorb_caption_into_chunk_text(chunk, "  A rising curve.  ")
        assert chunk.text == "A rising curve."
        assert chunk.token_count == conservative_tokens("A rising curve.")


def _text_chunk(text: str = "Apple Inc. was founded by Steve Jobs in 1976.") -> Chunk:
    return Chunk(id="chunk_001", text=text, element_types=[ElementType.TEXT], source_elements=[0])


def _image_chunk(image_file: str | None = "/tmp/test.png") -> Chunk:  # noqa: S108
    return Chunk(
        id="chunk_img_001",
        text="Figure showing architecture.",
        element_types=[ElementType.IMAGE],
        source_elements=[2],
        metadata={"image_file": image_file} if image_file else {},
    )


def _make_agent() -> VlmAgent:
    """Build a VlmAgent with a test model."""
    return VlmAgent("ollama/test", timeout=120)

"""Tests for `kompend query` output-format encoding.

Covers the four LlmDataFormat outputs (text/json/toon/ison). Encoding logic
is exercised directly so the test stays fast and deterministic (no LLM,
no vector store, no live CLI).
"""

from __future__ import annotations

import json

import pytest
import toon_format as _toon

from kompend.cli.query.render import encode_raw_results, encode_structured, structured_answer
from kompend.cli.query.synthesize import synthesize_and_output
from kompend.core.config import resolve_config
from kompend.core.config._configs import LlmDataFormat
from kompend.core.models import CompiledWiki, ImageRef
from kompend.core.models.references import Author, Reference
from kompend.search.retriever import SearchResult, SynthesisResult
from tests.conftest import make_tmp_vault


class TestStructuredAnswer:
    def test_builds_answer_and_citations(self) -> None:
        payload = structured_answer(_synth())
        assert payload["answer"] == "Neural nets approximate functions via layers."
        # wiki_link is None when no wiki is supplied (node_type lookup unavailable)
        assert payload["citations"] == [
            {
                "article": "Neural Networks",
                "wiki_link": None,
                "source": "src.pdf",
                "snippet": "A neural net...",
                "score": 0.9,
                "figures": [{"caption": "Fig. 1. Layers", "path": "attachments/fig1.png"}],
            },
        ]

    def test_a_citation_without_figures_carries_an_empty_list(self) -> None:
        payload = structured_answer(
            SynthesisResult(
                answer="a",
                citations=[{"article": "A", "article_id": "a", "source": None, "snippet": "s", "score": 1.0}],
            )
        )
        assert payload["citations"] == [
            {
                "article": "A",
                "wiki_link": None,
                "source": None,
                "snippet": "s",
                "score": 1.0,
                "figures": [],
            }
        ]

    def test_the_bibliography_is_its_own_key(self) -> None:
        reference = Reference(
            id="evs",
            title="Codec for Enhanced Voice Services (EVS); General Overview",
            author=[Author(literal="3GPP")],
            issued="2024",
            doi="10.1/evs",
        )

        payload = structured_answer(_synth(), bibliography=[reference])

        assert payload["citations"]  # wiki citations are unchanged
        assert payload["bibliography"] == [
            {
                "entry": "3GPP. *Codec for Enhanced Voice Services (EVS); General Overview*. 2024. doi:[10.1/evs](https://doi.org/10.1/evs)",
                "id": "evs",
                "doi": "10.1/evs",
                "url": "",
            },
        ]

    def test_no_bibliography_key_without_entries(self) -> None:
        assert "bibliography" not in structured_answer(_synth())


class TestMarkdownAnswer:
    def test_the_bibliography_follows_the_wiki_sources(self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
        vault = make_tmp_vault()
        cfg = resolve_config(base_dir=vault)
        monkeypatch.setattr(
            "kompend.cli.query.synthesize.synthesize_results",
            lambda *args, **kwargs: SynthesisResult(
                answer="An answer.",
                citations=[{"article": "Page", "article_id": "page", "source": "s", "snippet": "", "score": 1.0}],
            ),
        )
        reference = Reference(
            id="evs",
            title="Codec for Enhanced Voice Services (EVS); General Overview",
            author=[Author(literal="3GPP")],
            issued="2024",
        )

        synthesize_and_output(
            "codec",
            [SearchResult(article_id="page", title="Page", source_file="s", snippet="", score=1.0)],
            LlmDataFormat.MARKDOWN,
            None,
            None,
            CompiledWiki(nodes=[], edges=[], toc=[]),
            "model",
            None,
            False,
            vault / ".kompend",
            cfg,
            bibliography=[reference],
        )

        out = capsys.readouterr().out
        assert "Sources:" in out
        assert "Bibliography:" in out
        assert "3GPP. *Codec for Enhanced Voice Services (EVS); General Overview*. 2024." in out
        assert out.index("Sources:") < out.index("Bibliography:")


class TestEncodeStructured:
    def test_json_is_pretty_parsed(self) -> None:
        out = encode_structured(structured_answer(_synth()), LlmDataFormat.JSON)
        parsed = json.loads(out)
        assert parsed["answer"].startswith("Neural nets")
        # pretty-printed (indent) — multi-line
        assert "\n" in out

    def test_toon_round_trips(self) -> None:
        payload = structured_answer(_synth())
        out = encode_structured(payload, LlmDataFormat.TOON)
        assert out  # non-empty
        parsed = _toon.decode(out)
        assert isinstance(parsed, dict)
        assert parsed["answer"] == payload["answer"]

    def test_ison_round_trips(self) -> None:
        payload = structured_answer(_synth())
        out = encode_structured(payload, LlmDataFormat.ISON)
        assert out  # non-empty
        # ISON wraps the answer in a single-row table so the scalar survives
        assert str(payload["answer"]) in out
        assert "table.answer" in out
        assert "table.citations" in out

    def test_toon_and_ison_are_more_compact_than_json(self) -> None:
        """Token-efficient formats must not be larger than pretty JSON."""
        payload = structured_answer(_synth())
        json_len = len(encode_structured(payload, LlmDataFormat.JSON))
        assert len(encode_structured(payload, LlmDataFormat.TOON)) <= json_len
        assert len(encode_structured(payload, LlmDataFormat.ISON)) <= json_len


class TestEncodeRawResults:
    def test_json_raw_results_parse(self) -> None:
        results = [SearchResult(article_id="x", title="Title", source_file="f.pdf", snippet="snip", score=0.5)]
        parsed = json.loads(encode_raw_results(results, LlmDataFormat.JSON))
        assert parsed[0]["article"] == "Title"
        assert parsed[0]["score"] == 0.5

    def test_toon_raw_results_decode(self) -> None:
        results = [SearchResult(article_id="x", title="Title", source_file="f.pdf", snippet="snip", score=0.5)]
        out = encode_raw_results(results, LlmDataFormat.TOON)
        assert "Title" in out

    def test_raw_results_carry_the_figures_of_the_page(self) -> None:
        results = [
            SearchResult(
                article_id="x",
                title="Title",
                source_file="f.pdf",
                snippet="snip",
                score=0.5,
                figures=[_figure()],
            )
        ]
        parsed = json.loads(encode_raw_results(results, LlmDataFormat.JSON))
        assert parsed[0]["figures"] == [{"caption": "Fig. 1. Layers", "path": "attachments/fig1.png"}]


def _synth() -> SynthesisResult:
    return SynthesisResult(
        answer="Neural nets approximate functions via layers.",
        citations=[
            {
                "article": "Neural Networks",
                "article_id": "neural-networks",
                "source": "src.pdf",
                "snippet": "A neural net...",
                "score": 0.9,
                "figures": [_figure()],
            },
        ],
    )


def _figure() -> ImageRef:
    return {"caption": "Fig. 1. Layers", "path": "attachments/fig1.png", "element_type": "image", "source_file": "f.pdf"}

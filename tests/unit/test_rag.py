"""Tests for kompend Hybrid RAG — the sqlite-vec vector store."""

import gc
import logging
import shutil
import sqlite3
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock, patch

import pytest

from kompend.core.models import CompiledWiki, WikiNode
from kompend.core.models.enums import NodeType
from kompend.llm.model_id import to_native_model_string
from kompend.rag import SqliteVecWikiStore
from kompend.rag.embedding_pydantic import PydanticAIEmbeddingProvider, make_provider
from tests.conftest import DeterministicTestEmbeddingProvider

_TEST_PROVIDER = DeterministicTestEmbeddingProvider(dim=384)


class TestSqliteVecWikiStore:
    """Tests for SqliteVecWikiStore."""

    def test_empty_store_returns_empty_search(self) -> None:
        store = SqliteVecWikiStore()
        assert store.search("anything") == []
        assert store.available is False

    def test_empty_wiki_returns_zero_indexed(self) -> None:
        empty = CompiledWiki(nodes=[], edges=[], toc=[])
        store = SqliteVecWikiStore(embedding_provider=_TEST_PROVIDER)
        assert store.build_index(empty) == 0

    def test_build_index_works(self, vectors_db: Path) -> None:
        wiki = CompiledWiki(
            nodes=[WikiNode(id="n1", title="Test", content="...", node_type=NodeType.SECTION)],
            edges=[],
            toc=[],
        )
        store = SqliteVecWikiStore(db_file=str(vectors_db), embedding_provider=_TEST_PROVIDER)
        assert store.build_index(wiki) == 1
        store.close()

    def test_search_after_build_returns_results(self, vectors_db: Path) -> None:
        """Integration test: build index and search."""
        try:
            store = SqliteVecWikiStore(db_file=str(vectors_db), embedding_provider=_TEST_PROVIDER)
            wiki = CompiledWiki(
                nodes=[
                    WikiNode(id="n1", title="Testing", content="test content here", node_type=NodeType.SECTION),
                    WikiNode(id="n2", title="Results", content="important findings", node_type=NodeType.SECTION),
                ],
                edges=[],
                toc=[],
            )
            count = store.build_index(wiki)
            assert count == 2, "Should index 2 nodes"
            results = store.search("test")
            assert len(results) >= 1
            store.close()
        finally:
            gc.collect()
            shutil.rmtree(vectors_db, ignore_errors=True)

    def test_build_index_creates_parent_dir(self, vectors_db: Path) -> None:
        db = vectors_db / "nested" / "deep" / "store"
        try:
            store = SqliteVecWikiStore(db_file=str(db), embedding_provider=_TEST_PROVIDER)
            wiki = CompiledWiki(
                nodes=[
                    WikiNode(id="n1", title="Test", content="...", node_type=NodeType.SECTION),
                ],
                edges=[],
                toc=[],
            )
            count = store.build_index(wiki)
            assert count == 1
            assert db.parent.exists()
            store.close()
        finally:
            gc.collect()
            shutil.rmtree(vectors_db, ignore_errors=True)

    def test_close_then_search_returns_empty(self) -> None:
        store = SqliteVecWikiStore()
        store.close()
        assert store.search("anything") == []

    def test_deterministic_embedding_deterministic(self) -> None:
        provider = DeterministicTestEmbeddingProvider(dim=10)
        v1 = provider.embed("hello world")
        v2 = provider.embed("hello world")
        v3 = provider.embed("different text")
        assert v1 == v2
        assert v1 != v3

    def test_deterministic_embedding_normalized(self) -> None:
        provider = DeterministicTestEmbeddingProvider(dim=20)
        vec = provider.embed("test")
        norm = sum(v * v for v in vec) ** 0.5
        assert abs(norm - 1.0) < 0.001

    def test_available_property_before_build(self) -> None:
        store = SqliteVecWikiStore()
        assert store.available is False
        store.close()

    def test_close_is_idempotent(self) -> None:
        store = SqliteVecWikiStore()
        store.close()
        store.close()  # should not raise

    def test_close_records_a_sqlite_error_instead_of_hiding_it(self, caplog: pytest.LogCaptureFixture) -> None:
        """A close the daemon already refused is logged, not silently swallowed."""
        store = SqliteVecWikiStore()
        broken = MagicMock()
        broken.close.side_effect = sqlite3.ProgrammingError("already closed")
        store._conn = cast("sqlite3.Connection", broken)

        with caplog.at_level(logging.DEBUG, logger="kompend.rag.sqlite_vec.store"):
            store.close()

        assert store._conn is None
        assert any("Closing the vector store" in record.message for record in caplog.records)

    def test_close_lets_a_non_sqlite_failure_escape(self) -> None:
        """Only sqlite3.Error is a close race; anything else is a bug and must surface."""
        store = SqliteVecWikiStore()
        broken = MagicMock()
        broken.close.side_effect = RuntimeError("boom")
        store._conn = cast("sqlite3.Connection", broken)

        with pytest.raises(RuntimeError, match="boom"):
            store.close()

    def test_open_existing_store_and_search(self, vectors_db: Path) -> None:
        """Opening an existing collection allows querying without rebuilding."""
        wiki = CompiledWiki(
            nodes=[WikiNode(id="n1", title="Testing", content="test content here", node_type=NodeType.SECTION)],
            edges=[],
            toc=[],
        )
        store = SqliteVecWikiStore(db_file=str(vectors_db), embedding_provider=_TEST_PROVIDER)
        store.build_index(wiki)
        store.close()

        try:
            reopened = SqliteVecWikiStore.open(str(vectors_db), embedding_provider=_TEST_PROVIDER)
            assert reopened.available
            results = reopened.search("test")
            assert any(r["id"] == "n1" for r in results)
            reopened.close()
        finally:
            gc.collect()
            shutil.rmtree(vectors_db, ignore_errors=True)

    def test_source_file_is_preserved_in_search_results(self, vectors_db: Path) -> None:
        """Node source metadata is stored as a searchable field."""
        wiki = CompiledWiki(
            nodes=[
                WikiNode(
                    id="n1",
                    title="Methods",
                    content="Analysis methods used in the study.",
                    node_type=NodeType.SECTION,
                    metadata={"source": "paper.pdf"},
                ),
            ],
            edges=[],
            toc=[],
        )
        store = SqliteVecWikiStore(db_file=str(vectors_db), embedding_provider=_TEST_PROVIDER)
        store.build_index(wiki)
        try:
            results = store.search("methods")
            assert results
            assert results[0].get("source_file") == "paper.pdf"
        finally:
            store.close()
            gc.collect()
            shutil.rmtree(vectors_db, ignore_errors=True)


class TestEmbeddingStringConversion:
    """Tests for _to_native_model_string format translation."""

    def test_provider_slash_format_translated_to_colon(self) -> None:
        assert to_native_model_string("openai/text-embedding-3-small") == "openai:text-embedding-3-small"

    def test_ollama_slash_format_translated(self) -> None:
        assert to_native_model_string("ollama/nomic-embed-text") == "ollama:nomic-embed-text"

    def test_provider_colon_format_unchanged(self) -> None:
        assert to_native_model_string("openai:text-embedding-3-small") == "openai:text-embedding-3-small"

    def test_bare_name_rejected_without_provider(self) -> None:
        """A model without an explicit provider prefix is rejected (no local fallback)."""
        with pytest.raises(ValueError, match="provider"):
            to_native_model_string("all-MiniLM-L6-v2")

    def test_hf_repo_id_translates_with_its_prefix(self) -> None:
        assert to_native_model_string("BAAI/bge-small-en") == "BAAI:bge-small-en"


class TestPydanticAIEmbeddingProvider:
    """Tests for PydanticAIEmbeddingProvider dimension handling."""

    def test_auto_detects_dimension_on_first_embed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Provider should auto-detect dimension after the first embed call."""
        monkeypatch.setattr("kompend.rag.embedding_pydantic.build_embedder", lambda _s: object())
        provider = PydanticAIEmbeddingProvider(model_string="test:test-model")
        mock_result = MagicMock()
        mock_result.embeddings = [[0.1] * 768]
        with patch.object(provider, "_embedder") as mock_embedder:
            mock_embedder.embed_documents_sync.return_value = mock_result
            vec = provider.embed("test text")
        assert len(vec) == 768
        assert provider.dim == 768

    def test_dim_probe_triggers_embed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Accessing dim before any embed call triggers a probe embed."""
        monkeypatch.setattr("kompend.rag.embedding_pydantic.build_embedder", lambda _s: object())
        provider = PydanticAIEmbeddingProvider(model_string="test:test-model")
        mock_result = MagicMock()
        mock_result.embeddings = [[0.1] * 384]
        with patch.object(provider, "_embedder") as mock_embedder:
            mock_embedder.embed_documents_sync.return_value = mock_result
            assert provider.dim == 384

    def test_dim_shortcut_skips_probe(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A known ``dim`` makes ``.dim`` daemon-free — the probe embed must
        not be issued when the caller already supplies the dimension.
        """
        monkeypatch.setattr("kompend.rag.embedding_pydantic.build_embedder", lambda _s: object())
        provider = PydanticAIEmbeddingProvider(model_string="test:test-model", dim=768)
        with patch.object(provider, "_embedder") as mock_embedder:
            assert provider.dim == 768
        mock_embedder.embed_documents_sync.assert_not_called()

    def test_make_provider_forwards_dim_to_provider(self) -> None:
        """``make_provider`` wires the ``dim`` shortcut through to the
        underlying provider so factory callers can avoid the probe embed.
        """
        provider = make_provider("ollama:granite-embedding:278m", dim=384)
        assert provider.dim == 384


@pytest.fixture
def sample_wiki() -> CompiledWiki:
    return CompiledWiki(
        nodes=[
            WikiNode(
                id="intro",
                title="Introduction",
                content="This is the introduction content.",
                node_type=NodeType.SECTION,
            ),
            WikiNode(
                id="methods",
                title="Methods",
                content="We used several analysis methods.",
                node_type=NodeType.SECTION,
            ),
        ],
        edges=[{"source": "intro", "target": "methods", "type": "next"}],
        toc=[{"title": "Introduction", "id": "intro", "level": 1}],
        metadata={"chunk_count": 2},
    )


@pytest.fixture
def vectors_db(tmp_path: Path) -> Path:
    """Provide a temp directory for the vector-store test databases."""
    return tmp_path / "vector_test_store"

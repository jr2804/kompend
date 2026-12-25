"""Tests for the semantic-gap embedding-vector cache keying.

Covers ``_load_vector_cache`` / ``_save_vector_cache`` in
``kompend.lint.semantic_gaps`` directly — no embedding provider is involved.
The cache must be keyed by embedding model, so a model change is a full
miss (stale cross-dimension vectors must never be compared).

The cache key hashes the raw chunk text.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from kompend.core.cache import CacheStore
from kompend.lint import semantic_gaps
from kompend.lint.semantic_gaps import _load_vector_cache, _save_vector_cache
from kompend.rag.embedding_base import EmbeddingProvider
from kompend.types import CacheValue


class TestVectorCacheKeying:
    def test_same_model_roundtrip_is_a_hit(self, tmp_path: Path) -> None:
        path = _cache_file(tmp_path)
        vectors = {"a": [1.0, 2.0], "b": [3.0, 4.0]}
        _save_vector_cache(path, vectors, "model-x")
        assert _load_vector_cache(path, "model-x") == vectors

    def test_different_model_is_a_full_miss(self, tmp_path: Path) -> None:
        path = _cache_file(tmp_path)
        _save_vector_cache(path, {"a": [1.0, 2.0]}, "model-x")
        assert _load_vector_cache(path, "model-y") == {}

    def test_same_model_ignores_dim_field(self, tmp_path: Path) -> None:
        """``dim`` is metadata; the model is the load-time invalidation key.

        A same-model payload with an inconsistent ``dim`` is still returned —
        a genuine dimension change surfaces later as ``cosine``'s
        length-mismatch ``ValueError``, never as a silent wrong score.
        """
        path = _cache_file(tmp_path)
        path.write_text(
            json.dumps({"model": "model-x", "dim": 99, "vectors": {"a": [1.0, 2.0]}}),
            encoding="utf-8",
        )
        assert _load_vector_cache(path, "model-x") == {"a": [1.0, 2.0]}

    def test_legacy_model_less_shape_is_a_miss(self, tmp_path: Path) -> None:
        path = _cache_file(tmp_path)
        path.write_text(json.dumps({"a": [1.0, 2.0]}), encoding="utf-8")
        assert _load_vector_cache(path, "model-x") == {}

    def test_corrupt_json_is_a_miss(self, tmp_path: Path) -> None:
        path = _cache_file(tmp_path)
        path.write_text("{not json", encoding="utf-8")
        assert _load_vector_cache(path, "model-x") == {}

    def test_missing_file_is_a_miss(self, tmp_path: Path) -> None:
        assert _load_vector_cache(_cache_file(tmp_path), "model-x") == {}

    def test_saved_file_uses_model_dim_vectors_shape(self, tmp_path: Path) -> None:
        path = _cache_file(tmp_path)
        _save_vector_cache(path, {"a": [1.0, 2.0, 3.0]}, "model-x")
        assert json.loads(path.read_text(encoding="utf-8")) == {
            "model": "model-x",
            "dim": 3,
            "vectors": {"a": [1.0, 2.0, 3.0]},
        }


class _RecordingProvider(EmbeddingProvider):
    """Deterministic provider that records every embedded string."""

    def __init__(self, dim: int = 3) -> None:
        self.calls: list[str] = []
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        self.calls.append(text)
        return [float(len(text)), float(sum(map(ord, text)) % 97), 1.0]


class TestGapCacheKeyUsesRawChunkText:
    def test_chunk_vector_cache_key_hashes_the_raw_text(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        provider = _RecordingProvider()
        monkeypatch.setattr(semantic_gaps, "make_provider", lambda _model: provider)

        _write_chunk_cache(tmp_path, text="chunk body")
        semantic_gaps.verify_topics(["topic"], tmp_path, "model-x")

        expected_key = hashlib.sha256(b"chunk body").hexdigest()[:16]
        assert expected_key in _gap_vectors(tmp_path)
        assert "chunk body" in provider.calls


def _cache_file(tmp_path: Path) -> Path:
    return tmp_path / "gap_chunk_vectors.json"


def _write_chunk_cache(base_dir: Path, *, text: str) -> None:
    """Store a one-node chunk tree in the ``chunk`` layer of the vault store."""
    tree: CacheValue = {
        "source_file": "doc.md",
        "nodes": {"n1": {"chunk": {"text": text}}},
    }
    CacheStore(base_dir).set("chunk", {"source": "doc.md"}, tree)


def _gap_vectors(base_dir: Path) -> dict[str, list[float]]:
    path = base_dir / ".kompend" / "cache" / "gap_chunk_vectors.json"
    return json.loads(path.read_text(encoding="utf-8"))["vectors"]

"""Unit tests for wiki cache write/load round-trip (N1.5)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from kompend.core.cache.wiki import write_wiki_cache
from kompend.core.models import CompiledWiki, MetadataField, WikiNode, load_cached_wiki
from kompend.core.models.enums import NodeType
from kompend.core.paths import KOMP_DIR
from kompend.core.store import open_store, vault_db_path


class TestWriteWikiCache:
    def test_writes_snapshot(self, tmp_path: Any) -> None:
        wiki = _make_wiki()
        write_wiki_cache(wiki, tmp_path)

        assert vault_db_path(tmp_path).exists()
        with open_store(vault_db_path(tmp_path)) as conn:
            row = conn.execute("SELECT nodes, quality_score, iteration FROM wiki_snapshot WHERE kind = 'last'").fetchone()
        assert row is not None
        assert len(json.loads(row["nodes"])) == 1
        assert json.loads(row["nodes"])[0]["id"] == "intro"
        assert row["quality_score"] == 0.85
        assert row["iteration"] == 2

    def test_source_file_is_stored_vault_relative_with_forward_slashes(self, tmp_path: Any) -> None:
        """The snapshot is read back on any platform, so ``source_file`` is the
        vault-relative POSIX spelling — never the host's native separators. A
        source outside the vault stays absolute.
        """
        wiki = _make_wiki()
        inside, outside = wiki.nodes[0].metadata, {}
        inside[MetadataField.SOURCE_FILE] = str(tmp_path / "sources" / "notes" / "a.md")
        outside_path = tmp_path.parent / "elsewhere.md"
        outside[MetadataField.SOURCE_FILE] = str(outside_path)
        wiki.nodes.append(WikiNode(id="outer", title="Outer", content="x", node_type=NodeType.SECTION, metadata=outside))
        write_wiki_cache(wiki, tmp_path)

        with open_store(vault_db_path(tmp_path)) as conn:
            row = conn.execute("SELECT nodes FROM wiki_snapshot WHERE kind = 'last'").fetchone()
        assert row is not None
        stored = {node["id"]: node["metadata"][MetadataField.SOURCE_FILE] for node in json.loads(row["nodes"])}
        assert stored["intro"] == "sources/notes/a.md"
        assert stored["outer"] == outside_path.as_posix()
        assert all("\\" not in value for value in stored.values())

    def test_creates_kompend_dir(self, tmp_path: Any) -> None:
        wiki = _make_wiki()
        assert not (tmp_path / KOMP_DIR).exists()
        write_wiki_cache(wiki, tmp_path)
        assert (tmp_path / KOMP_DIR).exists()

    def test_keeps_the_previous_graph_over_an_empty_write(self, tmp_path: Any, caplog: pytest.LogCaptureFixture) -> None:
        """A degraded compile must not erase the last good cached graph.

        An extraction that failed on every batch produces a wiki with no
        pages; overwriting the ``last`` snapshot with it would leave lint and
        gap analysis reading an empty graph while the pages still sit in the
        output directory (run 5861db13 linted 1189 checks "over 0 page(s)").
        """
        wiki1 = _make_wiki()
        write_wiki_cache(wiki1, tmp_path)

        write_wiki_cache(CompiledWiki(nodes=[], edges=[], toc=[], quality_score=0.0), tmp_path)

        loaded = load_cached_wiki(tmp_path)
        assert loaded is not None
        assert len(loaded.nodes) == 1
        assert loaded.quality_score == 0.85
        assert "keeping the previous wiki cache" in caplog.text

    def test_writes_an_empty_graph_when_there_is_no_previous(self, tmp_path: Any, caplog: pytest.LogCaptureFixture) -> None:
        """A genuinely empty vault caches an empty graph — nothing to protect."""
        write_wiki_cache(CompiledWiki(nodes=[], edges=[], toc=[], quality_score=0.0), tmp_path)

        loaded = load_cached_wiki(tmp_path)
        assert loaded is not None
        assert len(loaded.nodes) == 0
        assert "keeping the previous wiki cache" not in caplog.text


class TestLoadCachedWiki:
    def test_returns_none_when_no_cache(self, tmp_path: Any) -> None:
        result = load_cached_wiki(tmp_path)
        assert result is None

    def test_round_trip(self, tmp_path: Any) -> None:
        wiki = _make_wiki()
        write_wiki_cache(wiki, tmp_path)

        loaded = load_cached_wiki(tmp_path)
        assert loaded is not None
        assert len(loaded.nodes) == 1
        assert loaded.nodes[0].title == "Introduction"
        assert loaded.nodes[0].content == "Hello world"
        assert len(loaded.edges) == 1
        assert loaded.quality_score == 0.85
        assert loaded.iteration == 2

    def test_corrupt_payload_raises(self, tmp_path: Any) -> None:
        # Per src/kompend/AGENTS.md: a corrupt wiki snapshot is a bug, not a silent miss.
        # Missing -> None (caller prompts to compile); corrupt -> raises so the
        # real cause surfaces instead of a misleading "run compile first".
        db_path = vault_db_path(tmp_path)
        with open_store(db_path) as conn:
            conn.execute("INSERT INTO wiki_snapshot(kind, nodes) VALUES ('last', '{invalid json')")
        # Wrapped as "Corrupt wiki snapshot …" (ValueError) since the store
        # boundary names the layer and row key instead of leaking the raw
        # JSONDecodeError — see load_wiki_snapshot.
        with pytest.raises(ValueError, match="Corrupt wiki snapshot"):
            load_cached_wiki(tmp_path)


def _make_wiki() -> CompiledWiki:
    return CompiledWiki(
        nodes=[
            WikiNode(
                id="intro",
                title="Introduction",
                content="Hello world",
                node_type=NodeType.SECTION,
                source_chunks=["chunk-1"],
            ),
        ],
        edges=[{"source": "intro", "target": "intro", "type": "self"}],
        toc=[{"id": "intro", "title": "Introduction", "level": 1}],
        quality_score=0.85,
        iteration=2,
        metadata={"key": "value"},
    )

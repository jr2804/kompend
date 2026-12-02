"""Tests for the purge command — what it removes and what it keeps."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from kompend.cli.cmds import purge as purge_cmd_module
from kompend.core.paths import VaultPaths
from kompend.core.purge import PurgeTarget, build_plan, purge_vault, resolve_targets
from kompend.core.reporting.handle import set_current_run_id
from kompend.core.store.connection import open_store
from kompend.mcp.tools.purge import wiki_purge


class TestPlan:
    def test_a_plan_names_the_tables_of_its_target(self, vault: VaultPaths) -> None:
        plan = build_plan(vault.base_dir, (PurgeTarget.SOURCES,))
        assert "documents" in plan.tables
        assert "tier_state" in plan.tables
        assert "extractions" not in plan.tables

    def test_the_cache_target_keeps_the_parsed_documents(self, vault: VaultPaths) -> None:
        plan = build_plan(vault.base_dir, (PurgeTarget.CACHE,))
        assert plan.tables == ("chunks", "extractions")

    def test_all_expands_to_every_target(self, vault: VaultPaths) -> None:
        plan = build_plan(vault.base_dir, (PurgeTarget.ALL,))
        assert set(plan.targets) == set(PurgeTarget) - {PurgeTarget.ALL}

    def test_a_plan_never_touches_the_vault(self, vault: VaultPaths) -> None:
        build_plan(vault.base_dir, (PurgeTarget.ALL,))
        assert _rows(vault, "documents") == 1
        assert vault.cache_dir.is_dir()

    def test_an_unknown_target_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="unknown purge target"):
            resolve_targets(["nonsense"])


class TestPurge:
    def test_a_dry_run_removes_nothing(self, vault: VaultPaths) -> None:
        result = purge_vault(vault.base_dir, (PurgeTarget.ALL,), dry_run=True)
        assert result.dry_run
        assert result.cleared_tables == ()
        assert result.removed_paths == ()
        assert _rows(vault, "documents") == 1
        assert vault.cache_dir.is_dir()

    def test_the_sources_target_clears_the_parsed_documents(self, vault: VaultPaths) -> None:
        purge_vault(vault.base_dir, (PurgeTarget.SOURCES,))
        assert _rows(vault, "documents") == 0
        assert _rows(vault, "tier_state") == 0

    def test_the_sources_target_keeps_the_model_answers(self, vault: VaultPaths) -> None:
        purge_vault(vault.base_dir, (PurgeTarget.SOURCES,))
        assert _rows(vault, "extractions") == 1
        assert _rows(vault, "chunks") == 1

    def test_the_sources_target_removes_the_parse_cache(self, vault: VaultPaths) -> None:
        purge_vault(vault.base_dir, (PurgeTarget.SOURCES,))
        assert not vault.cache_dir.exists()

    def test_the_cache_target_keeps_the_parsed_documents(self, vault: VaultPaths) -> None:
        purge_vault(vault.base_dir, (PurgeTarget.CACHE,))
        assert _rows(vault, "extractions") == 0
        assert _rows(vault, "chunks") == 0
        assert _rows(vault, "documents") == 1

    def test_the_pages_target_removes_the_generated_pages(self, vault: VaultPaths) -> None:
        purge_vault(vault.base_dir, (PurgeTarget.PAGES,))
        assert not (vault.output_dir / "index.md").exists()
        assert not (vault.output_dir / "concepts" / "c.md").exists()
        assert _rows(vault, "wiki_snapshot") == 0

    def test_the_pages_target_keeps_what_the_user_wrote(self, vault: VaultPaths) -> None:
        purge_vault(vault.base_dir, (PurgeTarget.PAGES,))
        assert (vault.output_dir / "write" / "mine.md").exists()
        assert (vault.output_dir / "log.md").exists()

    def test_the_pages_target_removes_the_overview_at_the_vault_root(self, vault: VaultPaths) -> None:
        purge_vault(vault.base_dir, (PurgeTarget.PAGES,))
        assert not (vault.base_dir / "overview.md").exists()

    def test_the_embeddings_target_removes_the_vector_index(self, vault: VaultPaths) -> None:
        purge_vault(vault.base_dir, (PurgeTarget.EMBEDDINGS,))
        assert not vault.vectors_db_file.exists()
        assert not vault.vectors_db_file.with_name(f"{vault.vectors_db_file.name}-wal").exists()
        assert _rows(vault, "vector_manifest") == 0

    def test_the_memory_target_removes_the_log_and_its_index(self, vault: VaultPaths) -> None:
        purge_vault(vault.base_dir, (PurgeTarget.MEMORY,))
        assert not vault.memory_db_file.exists()
        assert _rows(vault, "memory_log") == 0

    def test_the_logs_target_removes_the_run_history(self, vault: VaultPaths) -> None:
        purge_vault(vault.base_dir, (PurgeTarget.LOGS,))
        assert not (vault.logs_dir / "run-abc.log").exists()
        assert not vault.log_file.exists()
        assert not vault.step_db_file.exists()
        assert _rows(vault, "runs") == 0

    def test_the_running_commands_own_log_is_kept(self, vault: VaultPaths) -> None:
        own_log = vault.run_log_file("run123")
        set_current_run_id("run123")
        try:
            plan = build_plan(vault.base_dir, (PurgeTarget.LOGS,))
        finally:
            set_current_run_id(None)
        assert own_log in plan.keep
        assert own_log not in plan.files

    def test_the_running_commands_own_log_survives_the_purge(self, vault: VaultPaths) -> None:
        own_log = vault.run_log_file("run123")
        own_log.write_text("log", encoding="utf-8")
        set_current_run_id("run123")
        try:
            purge_vault(vault.base_dir, (PurgeTarget.LOGS,))
        finally:
            set_current_run_id(None)
        assert own_log.exists()
        assert not (vault.logs_dir / "run-abc.log").exists()

    def test_a_locked_file_is_reported_and_the_purge_continues(self, vault: VaultPaths, monkeypatch: pytest.MonkeyPatch) -> None:
        original = Path.unlink

        def _unlink(self: Path) -> None:
            if self == vault.step_db_file:
                raise OSError("the file is in use")
            original(self)

        monkeypatch.setattr(Path, "unlink", _unlink)
        result = purge_vault(vault.base_dir, (PurgeTarget.LOGS,))
        assert [path for path, _ in result.kept] == [vault.step_db_file]
        assert not vault.log_file.exists()

    def test_a_purge_never_removes_the_inputs(self, vault: VaultPaths) -> None:
        purge_vault(vault.base_dir, (PurgeTarget.ALL,))
        assert (vault.base_dir / "sources" / "doc.md").exists()
        assert (vault.base_dir / "attachments" / "fig.png").exists()
        assert (vault.base_dir / "kompend.toml").exists()
        assert vault.config_file.exists()
        assert (vault.agent_memory_dir / "MEMORY.md").exists()

    def test_a_purge_keeps_the_attachment_tombstones(self, vault: VaultPaths) -> None:
        purge_vault(vault.base_dir, (PurgeTarget.ALL,))
        assert _rows(vault, "attachment_manifest") == 1

    def test_a_second_purge_removes_nothing_new(self, vault: VaultPaths) -> None:
        purge_vault(vault.base_dir, (PurgeTarget.ALL,))
        result = purge_vault(vault.base_dir, (PurgeTarget.ALL,))
        assert result.removed_paths == ()
        assert result.removed_pages == ()


class TestCommand:
    def test_without_a_target_the_command_is_a_usage_error(self, vault: VaultPaths, monkeypatch: pytest.MonkeyPatch) -> None:

        monkeypatch.setattr(purge_cmd_module, "vault_paths_from_ctx", lambda: vault)
        with pytest.raises(SystemExit) as exit_info:
            purge_cmd_module.purge_cmd()
        assert exit_info.value.code == 2

    def test_without_yes_the_command_is_a_usage_error(self, vault: VaultPaths, monkeypatch: pytest.MonkeyPatch) -> None:

        monkeypatch.setattr(purge_cmd_module, "vault_paths_from_ctx", lambda: vault)
        with pytest.raises(SystemExit) as exit_info:
            purge_cmd_module.purge_cmd(sources=True)
        assert exit_info.value.code == 2
        assert _rows(vault, "documents") == 1

    def test_a_path_that_could_not_be_removed_fails_the_command(self, vault: VaultPaths, monkeypatch: pytest.MonkeyPatch) -> None:

        monkeypatch.setattr(purge_cmd_module, "vault_paths_from_ctx", lambda: vault)
        original = Path.unlink

        def _unlink(self: Path) -> None:
            if self == vault.step_db_file:
                raise OSError("the file is in use")
            original(self)

        monkeypatch.setattr(Path, "unlink", _unlink)
        with pytest.raises(SystemExit) as exit_info:
            purge_cmd_module.purge_cmd(logs=True, yes=True)
        assert exit_info.value.code == 1
        assert not vault.log_file.exists()


class TestMcpTool:
    def test_an_unknown_target_is_an_error(self, vault: VaultPaths) -> None:

        result = wiki_purge(["nonsense"], wiki_dir=str(vault.base_dir))
        assert result["status"] == "error"

    def test_without_confirm_the_tool_removes_nothing(self, vault: VaultPaths) -> None:

        result = wiki_purge(["sources"], wiki_dir=str(vault.base_dir))
        assert result["status"] == "error"
        assert _rows(vault, "documents") == 1

    def test_a_dry_run_reports_the_plan(self, vault: VaultPaths) -> None:

        result = wiki_purge(["sources"], wiki_dir=str(vault.base_dir), dry_run=True)
        assert result["status"] == "ok"
        assert result["dry_run"] is True
        assert "documents" in result["tables"]
        assert _rows(vault, "documents") == 1

    def test_a_confirmed_purge_removes_the_targets(self, vault: VaultPaths) -> None:

        result = wiki_purge(["sources"], wiki_dir=str(vault.base_dir), confirm=True)
        assert result["status"] == "ok"
        assert _rows(vault, "documents") == 0
        assert not vault.cache_dir.exists()


def _rows(paths: VaultPaths, table: str) -> int:
    with sqlite3.connect(paths.kompend_db_file) as conn:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]  # noqa: S608 — test-owned table name


def _seed(vault: Path) -> VaultPaths:
    """A vault with one row in every layer a purge can empty."""
    paths = VaultPaths(vault)
    paths.ensure_dirs()
    (vault / "kompend.toml").write_text("", encoding="utf-8")
    paths.config_file.write_text("", encoding="utf-8")
    (vault / "sources").mkdir(exist_ok=True)
    (vault / "sources" / "doc.md").write_text("# doc", encoding="utf-8")
    (vault / "attachments").mkdir(exist_ok=True)
    (vault / "attachments" / "fig.png").write_bytes(b"\x89PNG")
    paths.agent_memory_dir.mkdir(parents=True, exist_ok=True)
    (paths.agent_memory_dir / "MEMORY.md").write_text("notes", encoding="utf-8")
    paths.cache_dir.mkdir(parents=True, exist_ok=True)
    (paths.cache_dir / "images").mkdir(exist_ok=True)
    (paths.cache_dir / "images" / "fig-1.png").write_bytes(b"\x89PNG")
    paths.logs_dir.mkdir(parents=True, exist_ok=True)
    (paths.logs_dir / "run-abc.log").write_text("log", encoding="utf-8")
    paths.log_file.write_text("log", encoding="utf-8")
    paths.step_db_file.write_bytes(b"")
    paths.vectors_db_file.write_bytes(b"")
    paths.vectors_db_file.with_name(f"{paths.vectors_db_file.name}-wal").write_bytes(b"")
    paths.memory_db_file.write_bytes(b"")
    paths.vectors_manifest_file.write_text("{}", encoding="utf-8")
    output = paths.output_dir
    (output / "concepts").mkdir(parents=True, exist_ok=True)
    (output / "write").mkdir(parents=True, exist_ok=True)
    (output / "index.md").write_text("# index", encoding="utf-8")
    (output / "log.md").write_text("log", encoding="utf-8")
    (output / "concepts" / "c.md").write_text("# c", encoding="utf-8")
    (output / "write" / "mine.md").write_text("# mine", encoding="utf-8")
    (vault / "overview.md").write_text("# overview", encoding="utf-8")
    with open_store(paths.kompend_db_file) as conn:
        conn.execute("INSERT INTO documents (cache_key, source_file, parser_fingerprint) VALUES ('d1', 'doc.md', 'p1')")
        conn.execute("INSERT INTO chunks (cache_key, deps, payload) VALUES ('c1', '{}', '{}')")
        conn.execute("INSERT INTO extractions (layer, cache_key, deps, payload) VALUES ('extract', 'e1', '{}', '{}')")
        conn.execute("INSERT INTO tier_state (key, stem, source_file, content_hash) VALUES ('doc-1234abcd', 'doc', 'doc.md', 'h1')")
        conn.execute("INSERT INTO wiki_snapshot (kind) VALUES ('compiled')")
        conn.execute("INSERT INTO memory_log (mem_id, ts, query, answer) VALUES ('m1', 'now', 'q', 'a')")
        conn.execute("INSERT INTO runs (event, run_id, cmd, ts) VALUES ('start', 'r1', 'compile', 'now')")
        conn.execute("INSERT INTO vector_manifest (id) VALUES (1)")
        conn.execute(
            "INSERT INTO attachment_manifest (path, source, ingestible, embed, content_digest, registered_at, deleted)"
            " VALUES ('attachments/fig.png', 'doc.md', 1, 0, 'd', 'now', 1)"
        )
    return paths


@pytest.fixture
def vault(tmp_path: Path) -> VaultPaths:
    """A seeded vault."""
    root = tmp_path / "vault"
    root.mkdir()
    return _seed(root)

"""Tests for CLI doctor and status commands."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import ollama
import pytest
from rich.console import Console

from kompend.cli.app import app
from kompend.cli.cmds.pipeline.status import collect_stats, print_status
from kompend.cli.cmds.quality.doctor import DoctorRenderer, print_doctor_results
from kompend.core.config import ProviderEndpoint
from kompend.core.config.engine import _precedence
from kompend.core.paths import COMPILE_STATE_FILE, KOMP_DB_FILE
from kompend.core.pipeline.state import SourceState, TierState, TierStateStore
from kompend.core.reporting.last_run import LastRunReport
from kompend.diagnostics import models, providers
from kompend.diagnostics import runner as diag_runner
from kompend.diagnostics.base import CheckResult
from kompend.diagnostics.runner import run_doctor
from kompend.llm.context_window import ContextSource, ContextWindow
from tests.helpers.cli import CliRunner


class TestCheckResult:
    def test_to_dict(self) -> None:
        result = CheckResult("test-check", True, "All good")
        d = result.to_dict()
        assert d["name"] == "test-check"
        assert d["passed"] is True
        assert d["message"] == "All good"

    def test_to_dict_failed(self) -> None:
        result = CheckResult("failing-check", False, "Something broke")
        d = result.to_dict()
        assert d["passed"] is False


class TestPrintDoctorResults:
    def test_all_passed_exit_code(self) -> None:
        results = [
            CheckResult("a", True, "OK"),
            CheckResult("b", True, "OK"),
        ]
        code = print_doctor_results(results)
        assert code == 0

    def test_some_failed_exit_code(self) -> None:
        results = [
            CheckResult("a", True, "OK"),
            CheckResult("b", False, "FAIL"),
        ]
        code = print_doctor_results(results)
        assert code == 1

    def test_json_output(self, capsys: pytest.CaptureFixture[str]) -> None:
        results = [
            CheckResult("a", True, "OK"),
            CheckResult("b", False, "FAIL"),
        ]
        print_doctor_results(results, json_output=True)
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["passed"] == 1
        assert data["failed"] == 1
        assert data["total"] == 2


class TestRunDoctor:
    def test_basic_run(self) -> None:
        """Doctor runs without crashing, returns CheckResult list."""
        results = run_doctor()
        assert isinstance(results, list)
        assert len(results) >= 5
        assert all(isinstance(r, CheckResult) for r in results)

    def test_with_paths(self, tmp_path: Path) -> None:
        """Doctor accepts explicit paths."""
        results = run_doctor(
            sources_dir=tmp_path,
            output_dir=tmp_path,
        )
        # sources-directory and output-directory checks should pass
        src_check = next(r for r in results if r.name == "sources-directory")
        out_check = next(r for r in results if r.name == "output-directory")
        assert src_check.passed is True
        assert out_check.passed is True

    def test_no_model_fails_llm(self) -> None:
        """Without a model, LLM connectivity check is a hard failure."""
        results = run_doctor()
        llm_check = next(r for r in results if r.name == "connectivity-llm")
        assert llm_check.passed is False
        assert "skipped" in llm_check.message

    def test_vlm_skipped_without_model(self) -> None:
        """Without a VLM model, VLM check is a warning, not a pass."""
        results = run_doctor()
        vlm_check = next(r for r in results if r.name == "connectivity-vlm")
        assert vlm_check.passed is True
        assert vlm_check.warning is True
        assert "skipped" in vlm_check.message

    def test_embed_skipped_without_model(self) -> None:
        """Without an embed model, embed check is a warning, not a pass."""
        results = run_doctor()
        embed_check = next(r for r in results if r.name == "connectivity-embed")
        assert embed_check.passed is True
        assert embed_check.warning is True
        assert "skipped" in embed_check.message


class TestDoctorWikiContext:
    """CLI-level tests for wiki-context enforcement."""

    def test_fails_without_wiki_dir(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Doctor exits 1 when no --wiki-dir and no output dir exists."""
        monkeypatch.chdir(tmp_path)
        runner = CliRunner()
        result = runner.invoke(app, ["doctor"])
        assert result.exit_code == 1
        assert isinstance(result.exception, LookupError)

    def test_works_with_explicit_wiki_dir(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Doctor runs (bypasses wiki-context gate) when --wiki-dir is set."""
        (tmp_path / ".kompend").mkdir()
        (tmp_path / ".kompend" / "config.toml").write_text("", encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        runner = CliRunner()
        result = runner.invoke(app, ["--wiki-dir", str(tmp_path), "doctor"])
        assert "not a kompend vault root" not in result.output
        assert "checks ·" in result.output

    @pytest.fixture(autouse=True)
    def _no_global_config(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Keep the tmp-vault doctor run off the developer's global config.

        Layer 4 reads ``~/.config/kompend/config.toml`` regardless of the CWD,
        so a CLI-level doctor run here otherwise resolves the host's real
        default model and pings Ollama through the transient-retry loop. With
        the global layer gone, the empty vault config and the stripped
        environment resolve to no model at all — every connectivity check takes
        its skip path, and the catalogue refresh stays pinned to the local
        cache.
        """
        monkeypatch.setattr(_precedence, "find_global_config", lambda: None)
        monkeypatch.setattr(providers.catalog, "ensure_fresh", lambda ttl_hours=None: False)


class TestCollectStats:
    def test_no_dirs(self) -> None:
        stats = collect_stats()
        assert stats["sources"]["count"] == 0
        assert stats["articles"]["count"] == 0
        assert stats["last_compile"] is None

    def test_with_source_files(self, tmp_path: Path) -> None:
        """Source count reflects files in the sources dir."""
        pdf_file = tmp_path / "doc.pdf"
        pdf_file.write_text("test content")
        stats = collect_stats(sources_dir=tmp_path)
        assert stats["sources"]["count"] == 1
        assert stats["sources"]["total_size_bytes"] > 0

    def test_ignored_files_are_not_counted(self, tmp_path: Path) -> None:
        """`[ignore] patterns` exclude a source here exactly as they exclude it.

        A vault whose status says "897 sources" while Tier 0 discovers five is
        a lie the operator acts on.
        """
        vault = tmp_path / "vault"
        (vault / ".kompend").mkdir(parents=True)
        (vault / ".kompend" / "config.toml").write_text('[ignore]\npatterns = ["code-tree/**"]\n', encoding="utf-8")
        sources = vault / "sources"
        (sources / "code-tree").mkdir(parents=True)
        (sources / "paper.pdf").write_text("prose")
        (sources / "code-tree" / "a.c").write_text("int a;")
        (sources / "code-tree" / "b.h").write_text("int b;")

        stats = collect_stats(sources_dir=sources, ignore_patterns=["code-tree/**"])

        assert stats["sources"]["count"] == 1

    def test_with_output_files(self, tmp_path: Path) -> None:
        """Article count from wiki.md."""
        wiki = tmp_path / "wiki.md"
        wiki.write_text("# Title\n\nContent here.\n\n# Another\n\nMore words.")
        stats = collect_stats(output_dir=tmp_path)
        assert stats["articles"]["total_words"] > 0

    def test_pages_counted_from_kind_folders(self, tmp_path: Path) -> None:
        """Pages live in the kind folders - the bundle root files are not pages."""
        (tmp_path / "concepts").mkdir()
        (tmp_path / "concepts" / "speech-intelligibility.md").write_text("# Speech Intelligibility\n\nWords about speech.", encoding="utf-8")
        (tmp_path / "index.md").write_text("# Index\n\nBundle index.", encoding="utf-8")
        (tmp_path / "log.md").write_text("# Log\n\nBundle log.", encoding="utf-8")
        stats = collect_stats(output_dir=tmp_path)
        assert stats["articles"]["count"] == 1
        assert stats["articles"]["total_words"] == 6

    def test_config_file_reported(self, tmp_path: Path) -> None:
        """The vault's own config is reported - not one found in the cwd."""
        config_file = tmp_path / "config.toml"
        config_file.write_text("", encoding="utf-8")
        stats = collect_stats(config_file=config_file)
        assert stats["config_file"] == str(config_file)

    def test_missing_config_file_reported_as_none(self, tmp_path: Path) -> None:
        stats = collect_stats(config_file=tmp_path / "absent.toml")
        assert stats["config_file"] is None

    def test_json_output(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        stats = collect_stats(sources_dir=tmp_path)
        print_status(stats, json_output=True)
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["wiki_name"] == "kompend Wiki"

    def test_compile_status_not_initialized(self, tmp_path: Path) -> None:
        """No state_dir → not-initialized."""
        stats = collect_stats(sources_dir=tmp_path, output_dir=tmp_path, state_dir=None)
        assert stats["compile_status"]["status"] == "not-initialized"

    def test_compile_status_no_sources(self, tmp_path: Path) -> None:
        """state_dir exists but no sources → no-sources."""
        state_dir = tmp_path / ".kompend"
        state_dir.mkdir()
        stats = collect_stats(state_dir=state_dir)
        assert stats["compile_status"]["status"] == "no-sources"

    def test_compile_status_not_indexed(self, tmp_path: Path) -> None:
        """Sources exist but no tier state file → not-indexed."""
        sources = tmp_path / "sources"
        sources.mkdir()
        (sources / "doc.pdf").write_text("x")
        state_dir = tmp_path / ".kompend"
        state_dir.mkdir()
        stats = collect_stats(sources_dir=sources, state_dir=state_dir)
        assert stats["compile_status"]["status"] == "not-indexed"
        assert stats["compile_status"]["total"] == 1

    def test_compile_status_in_progress(self, tmp_path: Path) -> None:
        """Tier state with entries at tier < 4 → in-progress."""
        sources = tmp_path / "sources"
        sources.mkdir()
        (sources / "doc.pdf").write_text("x")
        state_dir = tmp_path / ".kompend"
        state_dir.mkdir()
        state = TierState(
            entries={
                "doc": SourceState(stem="doc", source_file="doc.pdf", content_hash="h", current_tier=1),
            }
        )
        TierStateStore(state_dir / COMPILE_STATE_FILE).save(state)
        stats = collect_stats(sources_dir=sources, state_dir=state_dir)
        assert stats["compile_status"]["status"] == "in-progress"
        assert stats["tier_distribution"] == {1: 1}

    def test_compile_status_compiled(self, tmp_path: Path) -> None:
        """All entries at tier 4 + wiki exists → compiled."""
        sources = tmp_path / "sources"
        sources.mkdir()
        (sources / "doc.pdf").write_text("x")
        output = tmp_path / "wiki"
        output.mkdir()
        (output / "wiki.md").write_text("# Wiki\n\nContent.")
        state_dir = tmp_path / ".kompend"
        state_dir.mkdir()
        state = TierState(
            entries={
                "doc": SourceState(stem="doc", source_file="doc.pdf", content_hash="h", current_tier=4),
            }
        )
        TierStateStore(state_dir / COMPILE_STATE_FILE).save(state)
        stats = collect_stats(sources_dir=sources, output_dir=output, state_dir=state_dir)
        assert stats["compile_status"]["status"] == "compiled"
        assert stats["compile_status"]["compiled"] == 1

    def test_compile_status_broken(self, tmp_path: Path) -> None:
        """Corrupt store → broken."""
        sources = tmp_path / "sources"
        sources.mkdir()
        (sources / "doc.pdf").write_text("x")
        state_dir = tmp_path / ".kompend"
        state_dir.mkdir()
        (state_dir / KOMP_DB_FILE).write_text("not a database {{{", encoding="utf-8")
        stats = collect_stats(sources_dir=sources, state_dir=state_dir)
        assert stats["compile_status"]["status"] == "broken"
        assert stats["compile_status"]["error"]


class TestRunDoctorOrder:
    """Connectivity pings must run before context-window discovery so /api/ps reports the served context (not GGUF metadata)."""

    def test_connectivity_precedes_context_window(self) -> None:
        names = [r.name for r in run_doctor()]
        if "connectivity-llm" in names and "context-window-llm" in names:
            assert names.index("connectivity-llm") < names.index("context-window-llm")
        if "connectivity-vlm" in names and "context-window-vlm" in names:
            assert names.index("connectivity-vlm") < names.index("context-window-vlm")

    def test_output_ceiling_reports_the_protocol_rule(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(models, "build_model", lambda model: object())
        monkeypatch.setattr(models, "requires_output_ceiling", lambda model: True)
        monkeypatch.setattr(models, "resolve_model_limits", lambda model: (1_000_000, 524_288))

        result = models.check_output_ceiling("minimax/MiniMax-M3.1-Flash", "llm")

        assert result.name == "output-ceiling-llm"
        assert result.passed
        assert "524288-token output limit" in result.message

    def test_output_ceiling_absent_for_openai_protocols(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(models, "build_model", lambda model: object())
        monkeypatch.setattr(models, "requires_output_ceiling", lambda model: False)

        result = models.check_output_ceiling("ollama/qwen3", "llm")

        assert result.passed
        assert "provider default" in result.message

    def test_catalog_reports_the_cached_snapshot(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A usable cache is reported with its age and TTL."""
        snapshot = _catalog_snapshot()
        monkeypatch.setattr(providers.catalog, "ensure_fresh", lambda ttl_hours=None: False)
        monkeypatch.setattr(providers.catalog, "snapshot", lambda refresh=False: snapshot)

        result = providers.check_catalogue()

        assert result.passed
        assert "1 providers" in result.message
        assert "cached" in result.message

    def test_catalog_refreshes_a_stale_snapshot(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A stale cache is refreshed once and reported as refreshed."""
        snapshot = _catalog_snapshot()
        called: list[bool] = []
        monkeypatch.setattr(providers.catalog, "ensure_fresh", lambda ttl_hours=None: called.append(True) or True)
        monkeypatch.setattr(providers.catalog, "snapshot", lambda refresh=False: snapshot)

        result = providers.check_catalogue()

        assert called == [True]
        assert result.passed
        assert "refreshed" in result.message

    def test_catalog_without_snapshot_is_a_warning(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """No cache and a failed download must not fail the doctor run."""
        monkeypatch.setattr(providers.catalog, "ensure_fresh", lambda ttl_hours=None: False)
        monkeypatch.setattr(providers.catalog, "snapshot", lambda refresh=False: None)

        result = providers.check_catalogue()

        assert not result.passed
        assert result.warning
        assert "no cached copy" in result.message

    def test_window_fit_reports_a_usable_window(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            models,
            "discover_context_window",
            lambda *a, **k: ContextWindow(max_input=32_768, max_output=32_768, source=ContextSource.OLLAMA),
        )

        result = models.check_window_fit("ollama/test")

        assert result.passed
        assert "8192 answer reserve" in result.message

    def test_window_fit_rejects_a_window_without_input_room(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A window whose answer reserve leaves no room for input cannot compile."""
        monkeypatch.setattr(
            models,
            "discover_context_window",
            lambda *a, **k: ContextWindow(max_input=600, max_output=600, source=ContextSource.OLLAMA),
        )

        result = models.check_window_fit("ollama/test")

        assert not result.passed
        assert "increase the model's context window" in result.message

    def test_window_fit_after_context_window(self) -> None:
        """The window-fit check reads the discovered window, so it must follow it."""
        names = [r.name for r in run_doctor()]
        if "context-window-llm" in names and "window-fit" in names:
            assert names.index("context-window-llm") < names.index("window-fit")

    def test_server_window_warns_when_the_server_serves_less(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A server started with a smaller -c rejects requests kompend planned for."""
        monkeypatch.setattr(models, "_query_ollama_num_ctx", lambda *a, **k: 32_768)
        monkeypatch.setattr(
            models,
            "discover_context_window",
            lambda *a, **k: ContextWindow(max_input=64_000, max_output=32_768, source=ContextSource.OLLAMA),
        )

        result = models.check_server_window("ollama/test")

        assert result.passed
        assert result.warning
        assert "32768" in result.message
        assert "64000" in result.message

    def test_server_window_is_quiet_when_the_window_fits(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(models, "_query_ollama_num_ctx", lambda *a, **k: 32_768)
        monkeypatch.setattr(
            models,
            "discover_context_window",
            lambda *a, **k: ContextWindow(max_input=32_768, max_output=8_192, source=ContextSource.OLLAMA),
        )

        result = models.check_server_window("ollama/test")

        assert result.passed
        assert not result.warning

    def test_server_window_is_skipped_for_a_cloud_model(self) -> None:
        result = models.check_server_window("openai/gpt-4o")
        assert result.passed
        assert "skipped" in result.message

    def test_llm_block_precedes_vlm_block(self) -> None:
        """Per-model blocks: every llm check runs before the vlm block starts."""
        names = [r.name for r in run_doctor()]
        if "structured-output-llm" in names and "connectivity-vlm" in names:
            assert names.index("structured-output-llm") < names.index("connectivity-vlm")

    def test_embed_after_conversation_models(self) -> None:
        """Embedding runs last — loading it evicts llm/vlm from Ollama mid-run."""
        names = [r.name for r in run_doctor()]
        if "connectivity-embed" in names:
            for other in ("connectivity-llm", "structured-output-llm", "connectivity-vlm", "ollama-device"):
                if other in names:
                    assert names.index("connectivity-embed") > names.index(other)


class TestPingModelWarmup:
    """``_ping_model`` discards the cold-start run and reports warm throughput."""

    def test_second_run_is_measured(self, monkeypatch: pytest.MonkeyPatch) -> None:
        runs = 0

        class _FakeTracker:
            completion_tokens = 0

        class _FakeAgent:
            def __init__(self, **kwargs: object) -> None:
                self._tracker: Any = kwargs["usage_tracker"]

            def run(self, _deps: object) -> str:
                nonlocal runs
                runs += 1
                # Cold start emits far more tokens than the warm run; only the
                # warm delta must feed the reported rate.
                self._tracker.completion_tokens += 1000 if runs == 1 else 5
                return "ok"

        ticks = iter([10.0, 11.0])
        monkeypatch.setattr(models, "DoctorAgent", _FakeAgent)
        monkeypatch.setattr(models, "UsageTracker", _FakeTracker)
        monkeypatch.setattr(models, "monotonic", lambda: next(ticks))

        result = models.ping_model("ollama/foo", "llm")

        assert runs == 2  # warm-up + measured run
        assert result.passed is True
        assert "5.0 tok/s" in result.message


class TestCheckOllamaDevice:
    """``ollama-device`` doctor check reports GPU offload status per referenced model."""

    def test_skipped_without_ollama_model(self) -> None:

        result = providers.check_ollama_device(default_model="openai/gpt-4o", vlm_model=None)
        assert result.passed is True
        assert result.warning is False
        assert "skipped" in result.message

    def test_reports_full_gpu_offload(self, monkeypatch: pytest.MonkeyPatch) -> None:

        monkeypatch.setattr(
            providers,
            "ollama_ps_lookup",
            lambda name: providers.OllamaLoadedModel(size=100 * 1024 * 1024, size_vram=100 * 1024 * 1024, context_length=65536, digest="x"),
        )
        result = providers.check_ollama_device("ollama/foo", None)
        assert result.passed is True
        assert result.warning is False
        assert "GPU" in result.message

    def test_warns_on_partial_offload(self, monkeypatch: pytest.MonkeyPatch) -> None:

        monkeypatch.setattr(
            providers,
            "ollama_ps_lookup",
            lambda name: providers.OllamaLoadedModel(size=100 * 1024 * 1024, size_vram=30 * 1024 * 1024, context_length=65536, digest="x"),
        )
        result = providers.check_ollama_device("ollama/foo", None)
        assert result.passed is True
        assert result.warning is True
        assert "partial" in result.message

    def test_warns_on_cpu_only(self, monkeypatch: pytest.MonkeyPatch) -> None:

        monkeypatch.setattr(
            providers,
            "ollama_ps_lookup",
            lambda name: providers.OllamaLoadedModel(size=100 * 1024 * 1024, size_vram=0, context_length=65536, digest="x"),
        )
        result = providers.check_ollama_device("ollama/foo", None)
        assert result.passed is True
        assert result.warning is True
        assert "CPU" in result.message

    def test_reports_not_loaded(self, monkeypatch: pytest.MonkeyPatch) -> None:

        monkeypatch.setattr(providers, "ollama_ps_lookup", lambda name: None)
        result = providers.check_ollama_device("ollama/foo", None)
        assert "not loaded" in result.message

    def test_same_llm_and_vlm_model_merged_into_one_line(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """One model serving both roles is loaded once — report it once."""
        monkeypatch.setattr(
            providers,
            "ollama_ps_lookup",
            lambda name: providers.OllamaLoadedModel(size=100 * 1024 * 1024, size_vram=100 * 1024 * 1024, context_length=65536, digest="d1"),
        )
        result = providers.check_ollama_device("ollama/foo:8b", "ollama/foo:8b")
        assert result.passed is True
        assert result.warning is False
        assert "llm+vlm: GPU (100/100 MiB VRAM, 100%)" in result.message

    def test_distinct_llm_and_vlm_models_not_merged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Different digests keep separate per-role lines."""
        entries = {
            "foo:8b": providers.OllamaLoadedModel(size=100 * 1024 * 1024, size_vram=100 * 1024 * 1024, context_length=65536, digest="d1"),
            "bar:2b": providers.OllamaLoadedModel(size=30 * 1024 * 1024, size_vram=15 * 1024 * 1024, context_length=4096, digest="d2"),
        }
        monkeypatch.setattr(providers, "ollama_ps_lookup", entries.get)
        result = providers.check_ollama_device("ollama/foo:8b", "ollama/bar:2b")
        assert "llm: GPU (100/100 MiB VRAM, 100%)" in result.message
        assert "vlm: partial (15/30 MiB VRAM, 50%)" in result.message

    def test_unloaded_same_name_shared_line(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Not-loaded entries group by name only."""
        monkeypatch.setattr(providers, "ollama_ps_lookup", lambda name: None)
        result = providers.check_ollama_device("ollama/foo:8b", "ollama/foo:8b")
        assert result.message.startswith("llm+vlm: not loaded")

    def test_nvidia_unused_is_flagged(self, monkeypatch: pytest.MonkeyPatch) -> None:

        monkeypatch.setattr(
            providers,
            "ollama_ps_lookup",
            lambda name: providers.OllamaLoadedModel(size=100 * 1024 * 1024, size_vram=0, context_length=65536, digest="x"),
        )
        monkeypatch.setattr(
            providers,
            "nvidia_smi_probe",
            lambda: providers.NvidiaReport(name="RTX 4090", memory_total_mib=24576, memory_used_mib=0),
        )
        result = providers.check_ollama_device("ollama/foo", None)
        assert "RTX 4090" in result.message
        assert "not using it" in result.message

    def _ps(self, models: list) -> object:
        return SimpleNamespace(models=[SimpleNamespace(**m) for m in models])


class TestOllamaPsLookupTagMatching:
    """``ollama_ps_lookup`` matches by full name; bare-name fallback only when untagged."""

    def test_exact_tag_match_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._patch_ps(
            monkeypatch,
            [self._MODEL | {"model": "qwen3:8b", "digest": "d8"}, self._MODEL | {"model": "qwen3:4b", "name": "qwen3:4b", "digest": "d4"}],
        )
        entry = providers.ollama_ps_lookup("qwen3:4b")
        assert entry is not None
        assert entry.digest == "d4"

    def test_tagged_name_does_not_absorb_other_variant(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Configured ``qwen3:4b`` must not report ``qwen3:8b``'s stats."""
        self._patch_ps(monkeypatch, [self._MODEL | {"model": "qwen3:8b", "digest": "d8"}])
        assert providers.ollama_ps_lookup("qwen3:4b") is None

    def test_untagged_name_falls_back_to_base(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._patch_ps(monkeypatch, [self._MODEL | {"model": "qwen3:latest", "digest": "dl"}])
        entry = providers.ollama_ps_lookup("qwen3")
        assert entry is not None
        assert entry.digest == "dl"

    def test_untagged_name_matches_any_loaded_tag(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._patch_ps(monkeypatch, [self._MODEL | {"model": "qwen3:4b", "digest": "d4"}])
        entry = providers.ollama_ps_lookup("qwen3")
        assert entry is not None
        assert entry.digest == "d4"

    def _patch_ps(self, monkeypatch: pytest.MonkeyPatch, entries: list[dict]) -> None:
        ps = SimpleNamespace(models=[SimpleNamespace(**e) for e in entries])
        # Patch the ollama SDK module itself: kompend.diagnostics.providers
        # imports it lazily at the call site, so the SDK singleton is the seam.
        monkeypatch.setattr(ollama, "ps", lambda: ps)

    _MODEL = {"name": "qwen3:8b", "size": 100, "size_vram": 100, "context_length": 65536}


class TestVlmFallbackIndication:
    def test_fallback_reported_without_warning(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """No explicit VLM + vision-capable default → plain info, no warning."""
        calls = []

        def _fake_resolve(default: str | None, vlm: str | None) -> str | None:
            calls.append((default, vlm))
            return "openai/gpt-5.2" if vlm is None else vlm

        monkeypatch.setattr(diag_runner, "resolve_vlm_model", _fake_resolve)
        monkeypatch.setattr(diag_runner, "check_sources_dir", lambda *a, **k: CheckResult("sources", True))
        monkeypatch.setattr(diag_runner, "check_output_dir", lambda *a, **k: CheckResult("output", True))
        monkeypatch.setattr(diag_runner, "check_parsers", lambda *a, **k: CheckResult("parsers", True))
        monkeypatch.setattr(diag_runner, "check_git_repo", lambda *a, **k: CheckResult("git", True))
        monkeypatch.setattr(diag_runner, "check_disk_space", lambda *a, **k: CheckResult("disk", True))
        monkeypatch.setattr(diag_runner, "ping_model", lambda *a, **k: CheckResult("ping", True))
        monkeypatch.setattr(diag_runner, "ping_embed_model", lambda *a, **k: CheckResult("embed", True))
        monkeypatch.setattr(diag_runner, "check_context_window", lambda *a, **k: CheckResult("ctx", True))
        monkeypatch.setattr(diag_runner, "check_window_fit", lambda *a, **k: CheckResult("window-fit", True))
        monkeypatch.setattr(diag_runner, "check_model_capabilities", lambda *a, **k: [CheckResult("struct", True)])
        monkeypatch.setattr(diag_runner, "check_custom_providers", lambda *a, **k: CheckResult("providers", True))
        monkeypatch.setattr(diag_runner, "check_ollama_device", lambda *a, **k: CheckResult("device", True))

        results = run_doctor(default_model="openai/gpt-5.2", vlm_model=None)

        vlm = next(r for r in results if r.name == "connectivity-vlm")
        assert vlm.passed is True
        assert vlm.warning is False
        assert "gpt-5.2" in vlm.message
        assert "vision-capable" in vlm.message
        # The fallback resolution is consulted with the real default model.
        assert calls
        assert calls[-1] == ("openai/gpt-5.2", None)
        # No duplicate probe — the connectivity result IS the informational note.
        assert vlm.message.startswith("No vlm model configured")

    def test_explicit_vlm_still_pinged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Explicit vlm_model keeps the normal ping path (no fallback note)."""
        pings: list[tuple[str, str]] = []

        def _fake_ping(model, model_label, **_kwargs) -> CheckResult:  # noqa: ANN001 — mock signature mirrors _ping_model
            pings.append((model, model_label))
            return CheckResult(f"connectivity-{model_label}", True, f"{model_label} OK")

        monkeypatch.setattr(diag_runner, "resolve_vlm_model", lambda default, vlm: vlm or default)
        monkeypatch.setattr(diag_runner, "check_sources_dir", lambda *a, **k: CheckResult("sources", True))
        monkeypatch.setattr(diag_runner, "check_output_dir", lambda *a, **k: CheckResult("output", True))
        monkeypatch.setattr(diag_runner, "check_parsers", lambda *a, **k: CheckResult("parsers", True))
        monkeypatch.setattr(diag_runner, "check_git_repo", lambda *a, **k: CheckResult("git", True))
        monkeypatch.setattr(diag_runner, "check_disk_space", lambda *a, **k: CheckResult("disk", True))
        monkeypatch.setattr(diag_runner, "ping_model", _fake_ping)
        monkeypatch.setattr(diag_runner, "ping_embed_model", lambda *a, **k: CheckResult("embed", True))
        monkeypatch.setattr(diag_runner, "check_context_window", lambda *a, **k: CheckResult("ctx", True))
        monkeypatch.setattr(diag_runner, "check_window_fit", lambda *a, **k: CheckResult("window-fit", True))
        monkeypatch.setattr(diag_runner, "check_model_capabilities", lambda *a, **k: [CheckResult("struct", True)])
        monkeypatch.setattr(diag_runner, "check_custom_providers", lambda *a, **k: CheckResult("providers", True))
        monkeypatch.setattr(diag_runner, "check_ollama_device", lambda *a, **k: CheckResult("device", True))

        results = run_doctor(default_model="openai/gpt-5.2", vlm_model="ollama/llava")

        vlm = next(r for r in results if r.name == "connectivity-vlm")
        assert ("ollama/llava", "vlm") in pings
        assert "No vlm model configured" not in vlm.message


class TestCheckCustomProviders:
    """`[providers.<name>]` override-only blocks must not require base_url."""

    def test_override_only_block_for_native_provider_passes(self) -> None:
        endpoints = {"ollama": ProviderEndpoint(context_window=65536)}
        result = providers.check_custom_providers(endpoints, {"ollama"})
        assert result.passed is True
        assert "missing base_url" not in result.message

    def test_standalone_provider_without_base_url_fails(self) -> None:
        endpoints = {"totally-unknown-xyz": ProviderEndpoint(context_window=1)}
        result = providers.check_custom_providers(endpoints, {"totally-unknown-xyz"})
        assert result.passed is False
        assert "missing base_url" in result.message

    def test_no_base_url_unreferenced_skipped(self) -> None:
        endpoints = {"ollama": ProviderEndpoint(context_window=65536)}
        result = providers.check_custom_providers(endpoints, {"openai"})
        assert result.passed is True


class TestOllamaShowLookup:
    def test_identity_reads_parent_digest_params_and_dim(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An alias tag reports its parent's digest, not its own manifest entry."""
        details = SimpleNamespace(
            parent_model="sha256:111e84992a04",
            parameter_size="271M",
            family="gemma-embedding2",
            families=None,
            format="gguf",
            quantization_level="Q4_K_M",
        )
        shown = SimpleNamespace(
            details=details,
            modelinfo={"general.parameter_count": 270_000_000, "gemma-embedding2.embedding_length": 512},
        )
        monkeypatch.setattr(ollama, "show", lambda _name: shown)

        identity = providers.ollama_show_lookup("embeddinggemma-2:440m")

        assert identity is not None
        assert identity.digest == "sha256:111e84992a04"
        assert identity.parameter_size == "271M"
        assert identity.native_dim == 512

    def test_digest_falls_back_to_the_local_manifest(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A tag with no parent takes its own digest from ``ollama list``."""
        shown = SimpleNamespace(details=None, modelinfo={"gemma-embedding2.embedding_length": 512})
        entry = SimpleNamespace(model="embeddinggemma-2:270m", digest="sha256:abc123")
        monkeypatch.setattr(ollama, "show", lambda _name: shown)
        monkeypatch.setattr(ollama, "list", lambda: SimpleNamespace(models=[entry]))

        identity = providers.ollama_show_lookup("embeddinggemma-2:270m")

        assert identity is not None
        assert identity.digest == "sha256:abc123"
        assert identity.native_dim == 512

    def test_unreachable_daemon_yields_no_identity(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without Ollama there is nothing to resolve — the caller degrades."""

        def _boom(*_args: object) -> None:
            raise ConnectionError("connection refused")

        monkeypatch.setattr(ollama, "show", _boom)
        monkeypatch.setattr(ollama, "list", _boom)

        assert providers.ollama_show_lookup("embeddinggemma-2:270m") is None


class TestPingEmbedModelIdentity:
    def test_message_reports_digest_params_and_dim(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The embed check names the weights behind the tag, next to the tag."""
        monkeypatch.setattr(models, "ollama_show_lookup", lambda _name: _alias_pair()["embeddinggemma-2:440m"])
        monkeypatch.setattr(models, "build_embedder", lambda _string: _fake_embedder())

        result = models.ping_embed_model("ollama/embeddinggemma-2:440m")

        assert result.passed is True
        assert result.warning is False
        assert "digest sha256:111e84992a04" in result.message
        assert "271M params" in result.message
        assert "native 512 dims" in result.message
        assert "768 dims" in result.message  # the MRL-truncated ping dimension

    def test_same_digest_under_two_tags_warns(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A recorded tag that serves the same weights flags the rebuild as a no-op."""
        pair = _alias_pair()
        monkeypatch.setattr(models, "ollama_show_lookup", lambda name: pair[name])
        monkeypatch.setattr(models, "build_embedder", lambda _string: _fake_embedder())

        result = models.ping_embed_model(
            "ollama/embeddinggemma-2:440m",
            recorded_model="ollama/embeddinggemma-2:270m",
        )

        assert result.passed is True
        assert result.warning is True
        assert "serves the same digest" in result.message
        assert "ollama/embeddinggemma-2:270m" in result.message

    def test_a_genuinely_new_model_does_not_warn(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A different digest is a real rebuild and stays a clean pass."""
        pair = _alias_pair()
        pair["nomic-embed-text"] = providers.OllamaModelIdentity(
            digest="sha256:different",
            parameter_size="137M",
            native_dim=768,
        )
        monkeypatch.setattr(models, "ollama_show_lookup", lambda name: pair[name])
        monkeypatch.setattr(models, "build_embedder", lambda _string: _fake_embedder())

        result = models.ping_embed_model("ollama/embeddinggemma-2:440m", recorded_model="ollama/nomic-embed-text")

        assert result.passed is True
        assert result.warning is False
        assert "serves the same digest" not in result.message

    def test_same_tag_never_warns(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A plain re-index of the same tag needs no digest comparison."""
        pair = _alias_pair()
        monkeypatch.setattr(models, "ollama_show_lookup", lambda name: pair[name])
        monkeypatch.setattr(models, "build_embedder", lambda _string: _fake_embedder())

        result = models.ping_embed_model(
            "ollama/embeddinggemma-2:270m",
            recorded_model="ollama/embeddinggemma-2:270m",
        )

        assert result.warning is False

    def test_unresolvable_recorded_model_does_not_warn(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """When the recorded tag cannot be resolved there is no claim to make."""
        pair = _alias_pair()

        def _lookup(name: str) -> providers.OllamaModelIdentity | None:
            return pair[name] if name.endswith("440m") else None

        monkeypatch.setattr(models, "ollama_show_lookup", _lookup)
        monkeypatch.setattr(models, "build_embedder", lambda _string: _fake_embedder())

        result = models.ping_embed_model(
            "ollama/embeddinggemma-2:440m",
            recorded_model="ollama/gone-model",
        )

        assert result.passed is True
        assert result.warning is False


class TestDoctorRenderer:
    def test_prints_the_last_run_before_the_first_check(self) -> None:
        stream = io.StringIO()
        renderer = DoctorRenderer(Console(file=stream, width=120, no_color=True))
        report = LastRunReport(run_id="09abe43d", command="compile", status="error", rows=574, sources=390)
        results: list[CheckResult] = []

        renderer.header(last_run=report, vault=Path("D:/wiki"))
        renderer.section("Workspace")
        results.append(CheckResult("sources-directory", True, "D:/wiki/sources", duration_s=0.1))
        renderer.result(results[-1])
        renderer.finish(results)

        output = stream.getvalue()
        assert "kompend doctor" in output
        assert output.index("09abe43d") < output.index("Workspace")
        assert "ok" in output
        assert "sources-directory" in output
        assert "1 checks · 1 passed" in output

    def test_a_failure_is_summarised_and_fails_the_command(self) -> None:
        stream = io.StringIO()
        renderer = DoctorRenderer(Console(file=stream, width=120, no_color=True))
        results = [
            CheckResult("sources-directory", True, "fine", duration_s=0.1),
            CheckResult("output-directory", False, "not writable", duration_s=2.0),
        ]

        renderer.header()
        for result in results:
            renderer.result(result)
        code = renderer.finish(results)

        output = stream.getvalue()
        assert code == 1
        assert "fail" in output
        assert "1 failed" in output
        assert "failed: output-directory" in output
        assert "2.0s" in output

    def test_a_warning_does_not_fail_the_command(self) -> None:
        stream = io.StringIO()
        renderer = DoctorRenderer(Console(file=stream, width=120, no_color=True))
        results = [CheckResult("connectivity-vlm", True, "skipped", warning=True, duration_s=0.0)]

        renderer.header()
        renderer.result(results[0])
        code = renderer.finish(results)

        assert code == 0
        assert "warn" in stream.getvalue()
        assert "1 warning(s)" in stream.getvalue()


class TestRunDoctorStreaming:
    def test_sections_and_results_arrive_before_the_run_ends(self, tmp_path: Path) -> None:
        events: list[str] = []
        results = run_doctor(
            sources_dir=tmp_path,
            output_dir=tmp_path,
            on_section=events.append,
            on_result=lambda result: events.append(result.name),
        )

        assert events[0] == "Catalogue & providers"
        assert "Workspace" in events
        assert "Decision model" in events
        assert events.index("Workspace") < events.index("sources-directory")
        assert results[-1].name == events[-1]
        source_check = next(result for result in results if result.name == "sources-directory")
        assert source_check.duration_s is not None


def _catalog_snapshot() -> SimpleNamespace:
    """A minimal catalogue snapshot for the doctor's reporting check."""
    return SimpleNamespace(providers={"acme": object()}, fetched_at=None)


def _fake_embedder(dims: int = 768) -> SimpleNamespace:
    """An embedder double: one ping yields one ``dims``-long vector."""
    return SimpleNamespace(embed_documents_sync=lambda _text: SimpleNamespace(embeddings=[[0.1] * dims]))


def _alias_pair() -> dict[str, providers.OllamaModelIdentity]:
    """Two Ollama tags — ``440m`` is an alias layer over ``270m``'s weights."""
    base = providers.OllamaModelIdentity(digest="sha256:111e84992a04", parameter_size="271M", native_dim=512)
    same_weights = providers.OllamaModelIdentity(digest="sha256:111e84992a04", parameter_size="271M", native_dim=512)
    return {
        "embeddinggemma-2:270m": base,
        "embeddinggemma-2:440m": same_weights,
    }


def test_run_doctor_passes_the_recorded_embed_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """The runner forwards the manifest's recorded embedding string verbatim."""
    captured: dict[str, Any] = {}

    def _fake_ping(model: str | None, *, recorded_model: str | None = None) -> CheckResult:
        captured["model"] = model
        captured["recorded_model"] = recorded_model
        return CheckResult("connectivity-embed", True, "stub")

    monkeypatch.setattr(diag_runner, "ping_embed_model", _fake_ping)
    results = run_doctor(
        embed_model="ollama/embeddinggemma-2:440m",
        recorded_embed_model="ollama/embeddinggemma-2:270m",
    )

    assert captured == {"model": "ollama/embeddinggemma-2:440m", "recorded_model": "ollama/embeddinggemma-2:270m"}
    assert results[-1].name == "connectivity-embed"


def test_provenance_no_wiki() -> None:
    """Kompend provenance without compiled wiki should exit with error."""
    runner = CliRunner()
    result = runner.invoke(app, ["provenance", "test-page"])
    assert result.exit_code != 0
    assert result.exit_code == 1


def test_provenance_multiple_slugs_accepted() -> None:
    """Kompend provenance accepts multiple positional slugs (variadic)."""
    runner = CliRunner()
    # No wiki loaded, but Typer should accept the args without a usage error.
    result = runner.invoke(app, ["provenance", "page-a", "page-b", "page-c"])
    assert result.exit_code != 0  # no wiki → error, but NOT a usage/arg error
    assert "Got unexpected extra argument" not in result.output


def test_write_command_minimal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kompend write creates a file (or errors gracefully)."""
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(app, ["write", "Test Article", "--frontmatter", "lang=en"])
    assert result.exit_code in (0, 1)
    if result.exit_code == 0:
        assert "Written" in result.stdout
        result_file = tmp_path / "wiki" / "write" / "test-article.md"
        assert result_file.exists()
        content = result_file.read_text(encoding="utf-8")
        assert "lang: en" in content

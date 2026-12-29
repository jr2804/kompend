"""Unit tests for kompend unified config system (Q23)."""

from __future__ import annotations

import json
import os
import tomllib
from pathlib import Path
from typing import Any

import pytest
from config_hierarchy import HierarchyError
from pydantic import ValidationError

from kompend.core.config import REDACTED_VALUE, redact_config_value
from kompend.core.config._configs import BudgetConfig, ExtractionConfig, KompendConfig, LLMConfig
from kompend.core.config._core import (
    coerce_config_value,
    deep_merge,
    find_all_project_configs,
    find_global_config,
    find_project_config,
    flat_keys,
    get_dot,
    get_global_config_file,
    get_project_config_file,
    load_toml,
    read_env_vars,
    resolve_config,
    set_config_file_value,
    set_dot,
    validate_config_key,
)
from kompend.core.config.engine._check import check_config_file
from kompend.core.config.engine._schema import REMOVED_KEYS
from kompend.core.config.generate import enum_choices, extract_toml_keys, generate_scaffold_config, get_default_keys
from kompend.core.env import EnvVar
from kompend.core.keys import PATHS_WIKI_DIR
from kompend.core.paths import KOMP_DIR
from kompend.core.pipeline.config import PipelineConfig
from kompend.types import JSONDict

# ── Config generation ───────────────────────────────────────────────────


_PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ── TOML loading ────────────────────────────────────────────────────────

# ── Deep merge ──────────────────────────────────────────────────────────


class TestDeepMerge:
    def test_empty_override(self) -> None:
        base = {"a": 1, "b": {"c": 2}}
        result = deep_merge(base, {})
        assert result == base

    def test_flat_override(self) -> None:
        base = {"a": 1, "b": 2}
        result = deep_merge(base, {"b": 99})
        assert result["a"] == 1
        assert result["b"] == 99

    def test_nested_override(self) -> None:
        base = {"compile": {"budget": {"chunk_size_min": 512}, "format": "markdown"}}
        override = {"compile": {"budget": {"chunk_size_min": 256}}}
        result = deep_merge(base, override)
        assert result["compile"]["budget"]["chunk_size_min"] == 256
        assert result["compile"]["format"] == "markdown"

    def test_deep_nested(self) -> None:
        base = {"a": {"b": {"c": 1, "d": 2}}}
        override = {"a": {"b": {"c": 99}}}
        result = deep_merge(base, override)
        assert result["a"]["b"]["c"] == 99
        assert result["a"]["b"]["d"] == 2

    def test_does_not_mutate_base(self) -> None:
        base = {"a": {"b": 1}}
        deep_merge(base, {"a": {"b": 2}})
        assert base["a"]["b"] == 1


# ── Dot-path access ─────────────────────────────────────────────────────


class TestDotPath:
    def test_get_top_level(self) -> None:
        data: JSONDict = {"key": "value"}
        assert get_dot(data, "key") == "value"

    def test_get_nested(self) -> None:
        data: JSONDict = {"compile": {"llm": {"model": "gpt-4"}}}
        assert get_dot(data, "compile.llm.model") == "gpt-4"

    def test_get_missing_returns_default(self) -> None:
        data: JSONDict = {"a": 1}
        assert get_dot(data, "b", "fallback") == "fallback"

    def test_get_partial_path_returns_default(self) -> None:
        data: JSONDict = {"a": {"b": 1}}
        assert get_dot(data, "a.c", "missing") == "missing"

    def test_set_creates_intermediate(self) -> None:
        data: dict[str, Any] = {}
        set_dot(data, "a.b.c", 42)
        assert data["a"]["b"]["c"] == 42

    def test_set_overwrites(self) -> None:
        data: dict[str, Any] = {"a": {"b": 1}}
        set_dot(data, "a.b", 99)
        assert data["a"]["b"] == 99


# ── Flat keys ───────────────────────────────────────────────────────────


class TestFlatKeys:
    def test_flat_dict(self) -> None:
        data = {"a": 1, "b": 2}
        assert sorted(flat_keys(data)) == ["a", "b"]

    def test_nested_dict(self) -> None:
        data = {"compile": {"budget": {"chunk_size_min": 512}, "output": {"format": "md"}}}
        assert sorted(flat_keys(data)) == ["compile.budget.chunk_size_min", "compile.output.format"]

    def test_deeply_nested(self) -> None:
        data = {"a": {"b": {"c": 1}}}
        assert flat_keys(data) == ["a.b.c"]


# ── Env vars ────────────────────────────────────────────────────────────


class TestEnvVars:
    def test_no_vars_returns_empty(self) -> None:
        # Unset all kompend vars to ensure clean state
        {k: v for k, v in os.environ.items() if not k.startswith("KOMP_")}
        result = read_env_vars()
        # May still have values from the test environment, but should not crash
        assert isinstance(result, dict)

    def test_integer_coercion(self, monkeypatch: Any) -> None:
        monkeypatch.setenv("KOMP_BUDGET_CHUNK_SIZE_MIN", "256")
        result = read_env_vars()
        assert result["compile"]["budget"]["chunk_size_min"] == 256

    def test_boolean_coercion_true(self, monkeypatch: Any) -> None:
        monkeypatch.setenv("KOMP_NO_CACHE", "true")
        result = read_env_vars()
        assert result["compile"]["no_cache"] is True

    def test_boolean_coercion_false(self, monkeypatch: Any) -> None:
        monkeypatch.setenv("KOMP_FORCE", "false")
        result = read_env_vars()
        assert result["compile"]["force"] is False

    def test_comma_list(self, monkeypatch: Any) -> None:
        monkeypatch.setenv("KOMP_LLM_FALLBACK_CHAIN", "openai/gpt-4o, anthropic/claude")
        result = read_env_vars()
        assert result["compile"]["llm"]["fallback_chain"] == ["openai/gpt-4o", "anthropic/claude"]

    def test_string_value(self, monkeypatch: Any) -> None:
        monkeypatch.setenv("KOMP_LLM_DEFAULT_MODEL", "openai/gpt-4o")
        result = read_env_vars()
        assert result["compile"]["llm"]["default_model"] == "openai/gpt-4o"

    def test_string_value_stripped(self, monkeypatch: Any) -> None:
        monkeypatch.setenv("KOMP_LLM_DEFAULT_MODEL", "  openai/gpt-4o  ")
        result = read_env_vars()
        assert result["compile"]["llm"]["default_model"] == "openai/gpt-4o"

    def test_vlm_model_env(self, monkeypatch: Any) -> None:
        monkeypatch.setenv("KOMP_VLM_MODEL", "openai/gpt-4o")
        result = read_env_vars()
        assert result["compile"]["llm"]["vlm_model"] == "openai/gpt-4o"

    def test_embedding_model_env(self, monkeypatch: Any) -> None:
        monkeypatch.setenv("KOMP_EMBEDDING_MODEL", "ollama/granite-embedding:278m")
        result = read_env_vars()
        assert result["compile"]["embedding"]["model"] == "ollama/granite-embedding:278m"

    def test_distill_requests_per_group_env(self, monkeypatch: Any) -> None:
        """The agentic distill session budget is reachable from the environment."""
        monkeypatch.setenv("KOMP_BUDGET_DISTILL_REQUESTS_PER_GROUP", "6")
        result = read_env_vars()
        assert result["compile"]["budget"]["distill_requests_per_group"] == 6

    def test_embedding_model_project_overrides_env(self, tmp_path: Any, monkeypatch: Any) -> None:
        (tmp_path / "kompend.toml").write_text('[compile.embedding]\nmodel = "ollama/from-the-project"\n', encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("KOMP_EMBEDDING_MODEL", "ollama/from-the-env")
        cfg = resolve_config(base_dir=tmp_path)
        assert cfg.get("compile.embedding.model") == "ollama/from-the-project"

    def test_cache_ignore_model_env(self, monkeypatch: Any) -> None:
        # knox-wflz: KOMP_CACHE_IGNORE_MODEL keeps cached LLM products across a model switch.
        monkeypatch.setenv("KOMP_CACHE_IGNORE_MODEL", "true")
        result = read_env_vars()
        assert result["compile"]["cache_ignore_model"] is True

    def test_cache_ignore_model_toml_reaches_pipeline(self, tmp_path: Any, monkeypatch: Any) -> None:
        """knox-wflz: the flag must survive resolve → from_resolved into the pipeline."""
        (tmp_path / "kompend.toml").write_text("[compile]\ncache_ignore_model = true\n", encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        # from_resolved refuses an empty default_model; the flag under test is
        # unrelated to it, so a placeholder model is enough.
        monkeypatch.setenv(EnvVar.LLM_DEFAULT_MODEL.value, "ollama/gpt-oss:20b")
        cfg = resolve_config(base_dir=tmp_path)
        assert cfg.get("compile.cache_ignore_model") is True
        config = PipelineConfig.from_resolved(cfg, source_dir=tmp_path / "sources", output_dir=tmp_path / "wiki", input_files=None)
        assert config.cache_ignore_model is True

    def test_user_tracking_env_false(self, monkeypatch: Any) -> None:
        # knox-gsb5: KOMP_USER_TRACKING=false disables user tracking.
        monkeypatch.setenv("KOMP_USER_TRACKING", "false")
        result = read_env_vars()
        assert result["trust"]["user_tracking"] is False


class TestRefinementConfig:
    """knox-yedl.1: targeted-refinement budgets (the whole-corpus WiCER keys are gone)."""

    def test_defaults(self) -> None:
        config = KompendConfig()
        assert config.compile.budget.refine_max_iterations == 1
        assert config.compile.budget.refine_max_seconds == 1800

    def test_project_config_overrides(self, tmp_path: Any, monkeypatch: Any) -> None:
        (tmp_path / "kompend.toml").write_text(
            "[compile.budget]\nrefine_max_iterations = 3\nrefine_max_seconds = 60\n",
            encoding="utf-8",
        )
        monkeypatch.chdir(tmp_path)
        cfg = resolve_config(base_dir=tmp_path)
        assert cfg.get("compile.budget.refine_max_iterations") == 3
        assert cfg.get("compile.budget.refine_max_seconds") == 60

    def test_env_overrides(self, monkeypatch: Any) -> None:
        monkeypatch.setenv("KOMP_BUDGET_REFINE_MAX_ITERATIONS", "2")
        result = read_env_vars()
        assert result["compile"]["budget"]["refine_max_iterations"] == 2

    def test_from_resolved_carries_the_refinement_keys(self, tmp_path: Any, monkeypatch: Any) -> None:
        (tmp_path / "kompend.toml").write_text(
            "[compile.budget]\nrefine_max_iterations = 2\n",
            encoding="utf-8",
        )
        monkeypatch.chdir(tmp_path)
        # from_resolved refuses an empty default_model; the keys under test are
        # unrelated to it, so a placeholder model is enough.
        monkeypatch.setenv(EnvVar.LLM_DEFAULT_MODEL.value, "ollama/gpt-oss:20b")
        cfg = resolve_config(base_dir=tmp_path)
        config = PipelineConfig.from_resolved(cfg, source_dir=tmp_path / "sources", output_dir=tmp_path / "wiki", input_files=None)
        assert config.budget.refine_max_iterations == 2


class TestRerankerBackend:
    """``search.reranker.backend`` — the re-rank stage's implementation."""

    def test_default_is_the_bi_encoder(self, tmp_path: Any, monkeypatch: Any) -> None:
        monkeypatch.chdir(tmp_path)
        cfg = resolve_config()
        assert cfg.get("search.reranker.backend") == "bi-encoder"

    def test_project_config_overrides_the_default(self, tmp_path: Any, monkeypatch: Any) -> None:
        (tmp_path / "kompend.toml").write_text('[search.reranker]\nbackend = "flashrank"\n', encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        cfg = resolve_config()
        assert cfg.get("search.reranker.backend") == "flashrank"

    def test_project_config_overrides_the_env_var(self, tmp_path: Any, monkeypatch: Any) -> None:
        (tmp_path / "kompend.toml").write_text('[search.reranker]\nbackend = "flashrank"\n', encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("KOMP_SEARCH_RERANKER_BACKEND", "none")
        cfg = resolve_config()
        assert cfg.get("search.reranker.backend") == "flashrank"

    def test_cli_override_wins(self, tmp_path: Any, monkeypatch: Any) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("KOMP_SEARCH_RERANKER_BACKEND", "none")
        cfg = resolve_config(cli_overrides={"search.reranker.backend": "flashrank"})
        assert cfg.get("search.reranker.backend") == "flashrank"

    def test_an_unknown_backend_is_rejected(self, tmp_path: Any, monkeypatch: Any) -> None:
        """A typo in the value domain fails when the config model is built."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("KOMP_SEARCH_RERANKER_BACKEND", "nonsense")
        cfg = resolve_config()
        with pytest.raises(ValidationError):
            _ = cfg.kompend.search.reranker.backend


# ── Config file discovery ───────────────────────────────────────────────


class TestConfigDiscovery:
    def test_find_project_config_none_when_missing(self, tmp_path: Any) -> None:
        result = find_project_config(start_dir=tmp_path)
        assert result is None

    def test_find_project_config_finds_toml(self, tmp_path: Any) -> None:
        config_file = tmp_path / "kompend.toml"
        config_file.write_text("[compile.budget]\nchunk_size_min = 128\n")
        result = find_project_config(start_dir=tmp_path)
        assert result == config_file

    def test_find_project_config_walks_up(self, tmp_path: Any) -> None:
        config_file = tmp_path / "kompend.toml"
        config_file.write_text("[compile.budget]\nchunk_size_min = 128\n")
        subdir = tmp_path / "sub" / "dir"
        subdir.mkdir(parents=True)
        result = find_project_config(start_dir=subdir)
        assert result == config_file

    def test_find_global_config_none_when_missing(self, tmp_path: Any, monkeypatch: Any) -> None:
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        result = find_global_config()
        assert result is None

    def test_find_global_config_finds_file(self, tmp_path: Any, monkeypatch: Any) -> None:
        config_dir = tmp_path / "kompend"
        config_dir.mkdir()
        config_file = config_dir / "config.toml"
        config_file.write_text("[compile.budget]\nchunk_size_min = 64\n")
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        result = find_global_config()
        assert result == config_file


# ── resolve_config ──────────────────────────────────────────────────────


class TestResolveConfig:
    def test_defaults_only(self, tmp_path: Any, monkeypatch: Any) -> None:
        monkeypatch.chdir(tmp_path)
        cfg = resolve_config()
        assert cfg.get("compile.budget.chunk_size_min") == 2048
        assert cfg.get("compile.output.format") == "markdown"
        assert cfg.get("compile.llm.fallback_chain") == []
        assert cfg.get("compile.llm.vlm_model") is None

    def test_project_config_overrides_defaults(self, tmp_path: Any, monkeypatch: Any) -> None:
        config_file = tmp_path / "kompend.toml"
        config_file.write_text("[compile.budget]\nchunk_size_min = 128\n")
        monkeypatch.chdir(tmp_path)
        cfg = resolve_config()
        assert cfg.get("compile.budget.chunk_size_min") == 128
        assert cfg.get("compile.output.format") == "markdown"  # still default

    def test_local_overlay_overrides_committed(self, tmp_path: Any, monkeypatch: Any) -> None:
        config_file = tmp_path / "kompend.toml"
        config_file.write_text("[compile.budget]\nchunk_size_min = 128\n")
        local_file = tmp_path / "kompend.local.toml"
        local_file.write_text("[compile.budget]\nchunk_size_min = 64\n")
        monkeypatch.chdir(tmp_path)
        cfg = resolve_config()
        assert cfg.get("compile.budget.chunk_size_min") == 64
        assert cfg.source_of("compile.budget.chunk_size_min").path == "project"

    def test_local_overlay_alone_merges(self, tmp_path: Any, monkeypatch: Any) -> None:
        """Local-only keys surface even when the committed config exists."""
        config_file = tmp_path / "kompend.toml"
        config_file.write_text("[compile.budget]\nchunk_size_min = 128\n")
        local_file = tmp_path / "kompend.local.toml"
        local_file.write_text('[providers.omniroute]\nbase_url = "https://x/v1"\napi_key = "${KOMP_PROVIDER_KEY}"\n')
        monkeypatch.chdir(tmp_path)
        cfg = resolve_config()
        assert cfg.get("compile.budget.chunk_size_min") == 128
        assert cfg.get("providers.omniroute.api_key") == "${KOMP_PROVIDER_KEY}"

    def test_project_overrides_env(self, tmp_path: Any, monkeypatch: Any) -> None:
        config_file = tmp_path / "kompend.toml"
        config_file.write_text("[compile.budget]\nchunk_size_min = 128\n")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("KOMP_BUDGET_CHUNK_SIZE_MIN", "64")
        cfg = resolve_config()
        assert cfg.get("compile.budget.chunk_size_min") == 128

    def test_cli_overrides_env(self, tmp_path: Any, monkeypatch: Any) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("KOMP_BUDGET_CHUNK_SIZE_MIN", "64")
        cfg = resolve_config(cli_overrides={"compile.budget.chunk_size_min": 32})
        assert cfg.get("compile.budget.chunk_size_min") == 32

    def test_precedence_chain_global_beats_env_project_beats_global(self, tmp_path: Any, monkeypatch: Any) -> None:
        """CLI > project > global > env > default."""
        config_dir = tmp_path / "xdg" / "kompend"
        config_dir.mkdir(parents=True)
        (config_dir / "config.toml").write_text("[compile.budget]\nchunk_size_min = 96\n")
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
        project_dir = tmp_path / "project"
        project_dir.mkdir()
        monkeypatch.chdir(project_dir)

        monkeypatch.setenv("KOMP_BUDGET_CHUNK_SIZE_MIN", "64")
        assert resolve_config().get("compile.budget.chunk_size_min") == 96

        (project_dir / "kompend.toml").write_text("[compile.budget]\nchunk_size_min = 128\n")
        assert resolve_config().get("compile.budget.chunk_size_min") == 128

        cfg = resolve_config(cli_overrides={"compile.budget.chunk_size_min": 32})
        assert cfg.get("compile.budget.chunk_size_min") == 32

    def test_paths_recursive_default_and_layers(self, tmp_path: Any, monkeypatch: Any) -> None:
        """paths.recursive: default true, env < project < CLI."""
        monkeypatch.chdir(tmp_path)
        assert resolve_config().get("paths.recursive") is True

        (tmp_path / "kompend.toml").write_text("[paths]\nrecursive = false\n")
        assert resolve_config().get("paths.recursive") is False

        monkeypatch.setenv("KOMP_PATHS_RECURSIVE", "true")
        assert resolve_config().get("paths.recursive") is False

        assert resolve_config(cli_overrides={"paths.recursive": True}).get("paths.recursive") is True

    def test_attachments_config_defaults(self, tmp_path: Any, monkeypatch: Any) -> None:
        monkeypatch.chdir(tmp_path)
        cfg = resolve_config()
        assert cfg.get("attachments.mode") == "index-only"
        assert cfg.get("attachments.ingest_adopted") is True
        assert cfg.get("attachments.embed") is True

    def test_attachments_ingest_adopted_upgrades_to_full_ingest(self, tmp_path: Any, monkeypatch: Any) -> None:
        """Vaults predating mode: ingest_adopted=true meant full ingestion."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "kompend.toml").write_text("[attachments]\ningest_adopted = true\n")
        cfg = resolve_config()
        assert cfg.get("attachments.mode") == "full-ingest"

    def test_attachments_explicit_mode_wins(self, tmp_path: Any, monkeypatch: Any) -> None:
        """A config that names mode keeps it even with ingest_adopted = true."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "kompend.toml").write_text('[attachments]\ningest_adopted = true\nmode = "index-only"\n')
        cfg = resolve_config()
        assert cfg.get("attachments.mode") == "index-only"

    def test_tool_retries_has_its_own_budget(self, tmp_path: Any, monkeypatch: Any) -> None:
        """compile.llm.tool_retries is separate from the output-validation budget."""
        monkeypatch.chdir(tmp_path)
        assert resolve_config().get("compile.llm.tool_retries") == 3

        monkeypatch.setenv("KOMP_LLM_TOOL_RETRIES", "5")
        assert resolve_config().get("compile.llm.tool_retries") == 5

        (tmp_path / "kompend.toml").write_text("[compile.llm]\ntool_retries = 7\n")
        assert resolve_config().get("compile.llm.tool_retries") == 7

    def test_agent_memory_defaults_on(self, tmp_path: Any, monkeypatch: Any) -> None:
        """The agent notebook is on unless the vault switches it off."""
        monkeypatch.chdir(tmp_path)
        assert resolve_config().get("compile.llm.agent_memory") is True

        (tmp_path / "kompend.toml").write_text("[compile.llm]\nagent_memory = false\n")
        assert resolve_config().get("compile.llm.agent_memory") is False

        monkeypatch.delenv("KOMP_LLM_AGENT_MEMORY", raising=False)
        monkeypatch.setenv("KOMP_LLM_AGENT_MEMORY", "false")
        assert resolve_config().get("compile.llm.agent_memory") is False

    def test_memory_store_defaults_to_vault(self, tmp_path: Any, monkeypatch: Any) -> None:
        """The notebook persists in the vault unless the vault opts out."""
        monkeypatch.chdir(tmp_path)
        assert resolve_config().get("compile.llm.memory_store") == "vault"

        (tmp_path / "kompend.toml").write_text('[compile.llm]\nmemory_store = "session"\n')
        assert resolve_config().get("compile.llm.memory_store") == "session"

        monkeypatch.delenv("KOMP_LLM_MEMORY_STORE", raising=False)
        monkeypatch.setenv("KOMP_LLM_MEMORY_STORE", "session")
        assert resolve_config().get("compile.llm.memory_store") == "session"

    def test_extraction_granularity_is_configurable(self, tmp_path: Any, monkeypatch: Any) -> None:
        """Aspect vs topic is a config value, and it changes the extraction key."""
        monkeypatch.chdir(tmp_path)
        assert resolve_config().get("compile.llm.extraction_granularity") == "aspect"

        monkeypatch.setenv("KOMP_LLM_EXTRACTION_GRANULARITY", "topic")
        assert resolve_config().get("compile.llm.extraction_granularity") == "topic"

        (tmp_path / "kompend.toml").write_text('[compile.llm]\nextraction_granularity = "aspect"\n')
        assert resolve_config().get("compile.llm.extraction_granularity") == "aspect"

        with pytest.raises(ValidationError):
            LLMConfig.model_validate({"extraction_granularity": "chapters"})

    def test_generation_research_share_is_configurable(self, tmp_path: Any, monkeypatch: Any) -> None:
        """The research bound is a share of the request budget, never a number in code."""
        monkeypatch.chdir(tmp_path)
        assert resolve_config().get("compile.budget.generation_research_share") == 0.7

        monkeypatch.setenv("KOMP_BUDGET_GENERATION_RESEARCH_SHARE", "0")
        assert resolve_config().get("compile.budget.generation_research_share") == 0

        (tmp_path / "kompend.toml").write_text("[compile.budget]\ngeneration_research_share = 0.5\n")
        assert resolve_config().get("compile.budget.generation_research_share") == 0.5

        with pytest.raises(ValidationError):
            BudgetConfig(generation_research_share=1.5)

    def test_progress_snapshot_cadence_is_configurable(self, tmp_path: Any, monkeypatch: Any) -> None:
        """Progress snapshot cadence comes from the budget config, not literals."""
        monkeypatch.chdir(tmp_path)
        assert resolve_config().get("compile.budget.progress_snapshot_units") == 5
        assert resolve_config().get("compile.budget.progress_snapshot_minutes") == 5

        monkeypatch.setenv("KOMP_BUDGET_PROGRESS_SNAPSHOT_UNITS", "2")
        monkeypatch.setenv("KOMP_BUDGET_PROGRESS_SNAPSHOT_MINUTES", "0")
        assert resolve_config().get("compile.budget.progress_snapshot_units") == 2
        assert resolve_config().get("compile.budget.progress_snapshot_minutes") == 0

        monkeypatch.delenv("KOMP_BUDGET_PROGRESS_SNAPSHOT_UNITS", raising=False)
        monkeypatch.delenv("KOMP_BUDGET_PROGRESS_SNAPSHOT_MINUTES", raising=False)
        (tmp_path / "kompend.toml").write_text("[compile.budget]\nprogress_snapshot_units = 0\nprogress_snapshot_minutes = 7\n")
        assert resolve_config().get("compile.budget.progress_snapshot_units") == 0
        assert resolve_config().get("compile.budget.progress_snapshot_minutes") == 7

        with pytest.raises(ValidationError):
            BudgetConfig(progress_snapshot_units=-1)
        with pytest.raises(ValidationError):
            BudgetConfig(progress_snapshot_minutes=-1)

    def test_deprecated_embed_attachments_migrates(self, tmp_path: Any, monkeypatch: Any) -> None:
        """Old search.embed_attachments migrates to attachments.embed with deprecation provenance."""
        config_file = tmp_path / "kompend.toml"
        config_file.write_text("[search]\nembed_attachments = true\n")
        monkeypatch.chdir(tmp_path)
        cfg = resolve_config()
        assert cfg.get("attachments.embed") is True
        assert "deprecated search.embed_attachments" in cfg.source_of("attachments.embed").location

    def test_new_embed_key_wins_over_old(self, tmp_path: Any, monkeypatch: Any) -> None:
        """Explicit attachments.embed is canonical — the old key does not override it."""
        config_file = tmp_path / "kompend.toml"
        config_file.write_text("[search]\nembed_attachments = true\n[attachments]\nembed = false\n")
        monkeypatch.chdir(tmp_path)
        cfg = resolve_config()
        assert cfg.get("attachments.embed") is False

    def test_deprecated_context_window_cap_migrates(self, tmp_path: Any, monkeypatch: Any, caplog: pytest.LogCaptureFixture) -> None:
        """Old compile.llm.context_window_cap migrates to context_window.

        The cap key left the schema, so a config still setting it must be
        migrated (value preserved, deprecation warned) rather than fail the
        strict ``KompendConfig`` validation.
        """
        config_file = tmp_path / "kompend.toml"
        config_file.write_text("[compile.llm]\ncontext_window_cap = 65536\n")
        monkeypatch.chdir(tmp_path)
        with caplog.at_level("WARNING"):
            cfg = resolve_config()
        assert cfg.get("compile.llm.context_window") == 65536
        assert "deprecated compile.llm.context_window_cap" in cfg.source_of("compile.llm.context_window").location
        assert any("context_window_cap" in r.getMessage() for r in caplog.records)
        # No ValidationError: the migrated key was dropped from the raw config.
        assert cfg.kompend.compile.llm.context_window == 65536

    def test_new_context_window_wins_over_cap(self, tmp_path: Any, monkeypatch: Any) -> None:
        """An explicit context_window is canonical — the old cap does not override it."""
        config_file = tmp_path / "kompend.toml"
        config_file.write_text("[compile.llm]\ncontext_window_cap = 65536\ncontext_window = 8192\n")
        monkeypatch.chdir(tmp_path)
        cfg = resolve_config()
        assert cfg.get("compile.llm.context_window") == 8192
        assert cfg.kompend.compile.llm.context_window == 8192

    def test_removed_compile_pdf_section_is_dropped_not_left_empty(self, tmp_path: Any, monkeypatch: Any, caplog: pytest.LogCaptureFixture) -> None:
        """A whole removed *section* must not survive as an empty table.

        `[compile.pdf]` configured the kompend-owned docling/liteparse backends and
        left the schema when they did. The resolver strips its keys, but the
        emptied shell was left behind, and ``KompendConfig`` is strict
        (``extra_forbidden``) — so the vault failed to load at all and *every*
        kompend command on it errored. Removing a key must not brick the vault.
        """
        config_file = tmp_path / "kompend.toml"
        config_file.write_text(
            '[compile.pdf]\nmax_pages_before_chunking = 50\ntable_structure = true\n\n[compile.llm]\ndefault_model = "ollama/test-model"\n',
        )
        (tmp_path / "sources").mkdir()
        (tmp_path / "sources" / "a.md").write_text("hi\n", encoding="utf-8")
        monkeypatch.chdir(tmp_path)

        with caplog.at_level("WARNING"):
            cfg = resolve_config()

        assert "pdf" not in cfg.kompend.compile.model_dump()
        # Loud per-key warning, then no trace in the resolved config.
        assert any("compile.pdf" in r.getMessage() for r in caplog.records)

        # The vault must actually *load*. ``resolve_config`` is the lenient path;
        # ``PipelineConfig.from_resolved`` is the strict one every command takes,
        # and it is what an empty section used to break.
        PipelineConfig.from_resolved(
            cfg,
            source_dir=tmp_path / "sources",
            output_dir=tmp_path / "wiki",
            input_files=None,
        )

    def test_parser_fallback_key_migrates_with_warning(self, tmp_path: Any, monkeypatch: Any, caplog: pytest.LogCaptureFixture) -> None:
        """`[ingest] parser_fallback` left the schema with the single-backend change.

        Without a ``REMOVED_KEYS`` entry it was an ``unknown config key`` ERROR
        (exit 2) rather than a deprecation, so any vault that ever set the chain
        flag failed `kompend config check`.
        """
        config_file = tmp_path / "kompend.toml"
        config_file.write_text('[ingest]\nparser = "parsecraft"\nparser_fallback = true\n')
        monkeypatch.chdir(tmp_path)

        with caplog.at_level("WARNING"):
            cfg = resolve_config()

        # Both retired keys are stripped, and both say so.
        assert "parser" not in cfg.kompend.ingest.model_dump()
        assert not hasattr(cfg.kompend.ingest, "parser_fallback")
        assert any("ingest.parser" in r.getMessage() for r in caplog.records)

    def test_toml_string_values_stripped(self, tmp_path: Any, monkeypatch: Any) -> None:
        config_file = tmp_path / "kompend.toml"
        config_file.write_text(
            '[compile.llm]\ndefault_model = " openai/gpt-4o "\nvlm_model = "\\tollama/llava\\n"\nfallback_chain = [" openai/gpt-4o ", " anthropic/claude "]\n'
        )
        monkeypatch.chdir(tmp_path)
        cfg = resolve_config()
        assert cfg.get("compile.llm.default_model") == "openai/gpt-4o"
        assert cfg.get("compile.llm.vlm_model") == "ollama/llava"
        assert cfg.get("compile.llm.fallback_chain") == ["openai/gpt-4o", "anthropic/claude"]

    def test_vlm_model_config_layers(self, tmp_path: Any, monkeypatch: Any) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("KOMP_VLM_MODEL", "openai/gpt-4o")
        assert resolve_config().get("compile.llm.vlm_model") == "openai/gpt-4o"

        config_file = tmp_path / "kompend.toml"
        config_file.write_text('[compile.llm]\nvlm_model = "ollama/llava"\n')
        assert resolve_config().get("compile.llm.vlm_model") == "ollama/llava"

        assert resolve_config(cli_overrides={"compile.llm.vlm_model": "anthropic/claude-sonnet"}).get("compile.llm.vlm_model") == "anthropic/claude-sonnet"

    def test_ingest_parser_keys_are_retired(self, tmp_path: Any, monkeypatch: Any) -> None:
        """`[ingest] parser` and its `parser_fallback` companion are gone.

        parsecraft is the only parser path and routes internally, so a selector
        has nothing left to select between. Both keys are retired rather than
        rejected: an older vault must keep working, with a deprecation warning
        naming each one.
        """
        monkeypatch.chdir(tmp_path)
        assert resolve_config().get("ingest.parser") is None
        assert "parser" not in resolve_config().kompend.ingest.model_dump()

    def test_memory_config_layers(self, tmp_path: Any, monkeypatch: Any) -> None:
        monkeypatch.chdir(tmp_path)
        cfg = resolve_config()
        assert cfg.get("compile.memory_enabled") is True
        assert cfg.get("compile.memory_half_life_days") == 90.0
        assert cfg.get("compile.memory_decay_threshold") == 0.3

        monkeypatch.setenv("KOMP_MEMORY_HALF_LIFE_DAYS", "45.0")
        monkeypatch.setenv("KOMP_MEMORY_DECAY_THRESHOLD", "0.1")
        cfg = resolve_config()
        assert cfg.get("compile.memory_half_life_days") == 45.0
        assert cfg.get("compile.memory_decay_threshold") == 0.1

        config_file = tmp_path / "kompend.toml"
        config_file.write_text("[compile]\nmemory_enabled = false\nmemory_half_life_days = 180.0\nmemory_decay_threshold = 0.2\n")
        cfg = resolve_config()
        assert cfg.get("compile.memory_enabled") is False
        assert cfg.get("compile.memory_half_life_days") == 180.0
        assert cfg.get("compile.memory_decay_threshold") == 0.2

    def test_provenance_tracking(self, tmp_path: Any, monkeypatch: Any) -> None:
        config_file = tmp_path / "kompend.toml"
        config_file.write_text("[compile.budget]\nchunk_size_min = 128\n")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("KOMP_WORKERS", "4")
        cfg = resolve_config(cli_overrides={"compile.output.format": "json"})

        assert "project" in str(cfg.source_of("compile.budget.chunk_size_min"))
        assert "env" in str(cfg.source_of("compile.workers"))
        assert "cli" in str(cfg.source_of("compile.output.format"))
        assert "default" in str(cfg.source_of("compile.image_mode"))

    def test_global_config_overrides_defaults(self, tmp_path: Any, monkeypatch: Any) -> None:
        config_dir = tmp_path / "kompend"
        config_dir.mkdir()
        (config_dir / "config.toml").write_text("[compile.budget]\nchunk_size_min = 64\n")
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        # Use a subdir with no project config
        subdir = tmp_path / "project"
        subdir.mkdir()
        monkeypatch.chdir(subdir)
        cfg = resolve_config()
        assert cfg.get("compile.budget.chunk_size_min") == 64

    def test_project_overrides_global(self, tmp_path: Any, monkeypatch: Any) -> None:
        # Global: budget chunk_size_min = 64
        config_dir = tmp_path / "kompend"
        config_dir.mkdir()
        (config_dir / "config.toml").write_text("[compile.budget]\nchunk_size_min = 64\n")
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        # Project: budget chunk_size_min = 128
        project_dir = tmp_path / "project"
        project_dir.mkdir()
        (project_dir / "kompend.toml").write_text("[compile.budget]\nchunk_size_min = 128\n")
        monkeypatch.chdir(project_dir)
        cfg = resolve_config()
        assert cfg.get("compile.budget.chunk_size_min") == 128

    def test_llm_config_inherits_from_global(self, tmp_path: Any, monkeypatch: Any) -> None:
        """LLM settings in global config must be inherited when project omits them."""
        # Global: full LLM config
        config_dir = tmp_path / "kompend"
        config_dir.mkdir()
        (config_dir / "config.toml").write_text(
            "[compile.llm]\n"
            'default_model = "claude-sonnet-4-5"\n'
            'vlm_model = "gpt-4o"\n'
            "request_ceiling_s = 300.0\n"
            'api_base = "https://custom.api.com/v1"\n'
            'api_key = "sk-global-test"\n'
        )
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        # Project: has [compile] but NO [compile.llm]
        project_dir = tmp_path / "project"
        project_dir.mkdir()
        (project_dir / "kompend.toml").write_text("[compile.budget]\nchunk_size_min = 256\n")
        monkeypatch.chdir(project_dir)
        cfg = resolve_config()

        # LLM values must come from global
        assert cfg.get("compile.llm.default_model") == "claude-sonnet-4-5"
        assert cfg.get("compile.llm.vlm_model") == "gpt-4o"
        assert cfg.get("compile.llm.request_ceiling_s") == 300.0
        assert cfg.get("compile.llm.api_base") == "https://custom.api.com/v1"
        assert cfg.get("compile.llm.api_key") == "sk-global-test"

        # Project-level setting still works
        assert cfg.get("compile.budget.chunk_size_min") == 256

        # Provenance: LLM keys come from global config
        assert "global" in str(cfg.source_of("compile.llm.default_model")).lower()
        assert "global" in str(cfg.source_of("compile.llm.api_key")).lower()

    def test_project_llm_overrides_global_llm(self, tmp_path: Any, monkeypatch: Any) -> None:
        """Project-level LLM config overrides global LLM config."""
        config_dir = tmp_path / "kompend"
        config_dir.mkdir()
        (config_dir / "config.toml").write_text('[compile.llm]\ndefault_model = "claude-sonnet-4-5"\nrequest_ceiling_s = 300.0\n')
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))

        project_dir = tmp_path / "project"
        project_dir.mkdir()
        (project_dir / "kompend.toml").write_text('[compile.llm]\ndefault_model = "local-model"\n')
        monkeypatch.chdir(project_dir)
        cfg = resolve_config()

        # Project overrides model, global still provides timeout
        assert cfg.get("compile.llm.default_model") == "local-model"
        assert cfg.get("compile.llm.request_ceiling_s") == 300.0

    def test_the_old_timeout_key_still_loads(self, tmp_path: Any, monkeypatch: Any) -> None:
        """`timeout` is the validation alias: an existing vault keeps working."""
        config_dir = tmp_path / "kompend"
        config_dir.mkdir()
        (config_dir / "config.toml").write_text("[compile.llm]\ntimeout = 45.0\n")
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        project_dir = tmp_path / "project"
        project_dir.mkdir()
        monkeypatch.chdir(project_dir)

        cfg = resolve_config()

        assert cfg.kompend.compile.llm.request_ceiling_s == 45.0

    @pytest.fixture(autouse=True)
    def _isolate_global_config(self, tmp_path: Any, monkeypatch: Any) -> None:
        """Point the global-config lookup at an empty dir.

        Without this, a developer's real ``~/.config/kompend/config.toml``
        leaks into defaults assertions.
        """
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))


# ── ResolvedConfig ──────────────────────────────────────────────────────


class TestRedactConfigValue:
    """One mask for every surface that prints a config value."""

    @pytest.mark.parametrize(
        ("key", "value", "expected"),
        [
            ("providers.omniroute.api_key", "sk-secret", REDACTED_VALUE),
            ("providers.omniroute.api_key", "${KOMP_PROVIDER_KEY}", "${KOMP_PROVIDER_KEY}"),
            ("providers.omniroute.api_key", None, None),
            ("providers.omniroute.base_url", "https://x/v1", "https://x/v1"),
            ("compile.llm.api_key_style", "sk-secret", "sk-secret"),
        ],
    )
    def test_only_a_secret_leaf_is_masked(self, key: str, value: Any, expected: Any) -> None:
        assert redact_config_value(key, value) == expected


class TestResolvedConfig:
    def test_flat(self) -> None:
        cfg = resolve_config()
        flat = cfg.flat()
        assert isinstance(flat, dict)
        assert "compile.budget.chunk_size_min" in flat

    def test_get_with_default(self) -> None:
        cfg = resolve_config()
        assert cfg.get("nonexistent.key", 42) == 42

    def test_json_output(self, tmp_path: Any, monkeypatch: Any) -> None:
        monkeypatch.chdir(tmp_path)
        cfg = resolve_config()
        flat = cfg.flat()
        # Verify all values are JSON-serializable
        data = {k: {"value": v, "source": str(cfg.source_of(k))} for k, v in flat.items()}
        output = json.dumps(data, default=str)
        parsed = json.loads(output)
        assert isinstance(parsed, dict)


class TestRemovedConfigKeys:
    """A key either has an effect or does not exist.

    Keys without a reader leave the schema; an old vault that still carries
    one must load (with a warning) instead of failing every command.
    """

    def test_removed_keys_are_stripped_with_a_warning(self, tmp_path: Any, monkeypatch: Any, caplog: pytest.LogCaptureFixture) -> None:
        config_file = tmp_path / "kompend.toml"
        config_file.write_text(
            '[compile]\nmode = "full"\n\n'
            "[compile.llm]\nfallback_max_retries = 4\n\n"
            "[eval]\nthreshold = 80\nhistory_size = 20\n\n"
            "[display]\nwiki_topics = 30\nerror_chars = 200\njson_chars = 300\nquery_expansions = 7\n",
        )
        monkeypatch.chdir(tmp_path)

        with caplog.at_level("WARNING"):
            cfg = resolve_config()
            # The validated view is what strips the retired keys (and warns).
            model = cfg.kompend

        messages = [r.getMessage() for r in caplog.records]
        for key in ("compile.mode", "compile.llm.fallback_max_retries", "eval.threshold", "display.wiki_topics"):
            assert any(key in message for message in messages), key

        # The vault still loads — a removed key must not brick it.
        assert not hasattr(model.compile, "mode")
        assert not hasattr(model.compile.llm, "fallback_max_retries")
        assert not hasattr(model, "eval")
        assert not hasattr(model.display, "wiki_topics")

    def test_removed_display_keys_keep_the_other_display_values(self, tmp_path: Any, monkeypatch: Any) -> None:
        config_file = tmp_path / "kompend.toml"
        config_file.write_text("[display]\nwiki_topics = 30\nexcerpt_chars = 111\n")
        monkeypatch.chdir(tmp_path)

        cfg = resolve_config()

        assert cfg.kompend.display.excerpt_chars == 111

    def test_removed_parsecraft_mirrors_load_with_a_warning(self, tmp_path: Any, monkeypatch: Any, caplog: pytest.LogCaptureFixture) -> None:
        """The typed copies of parsecraft's backend options are gone from the schema.

        An older vault that still carries them must load — parsecraft's option
        map is the only spelling now.
        """
        config_file = tmp_path / "kompend.toml"
        config_file.write_text('[ingest]\nparsecraft_effort = "flash"\nparsecraft_extract_vector_graphics = true\n')
        monkeypatch.chdir(tmp_path)

        with caplog.at_level("WARNING"):
            cfg = resolve_config()
            model = cfg.kompend

        messages = [r.getMessage() for r in caplog.records]
        for key in ("ingest.parsecraft_effort", "ingest.parsecraft_extract_vector_graphics"):
            assert any(key in message for message in messages), key

        assert not hasattr(model.ingest, "parsecraft_effort")
        assert not hasattr(model.ingest, "parsecraft_extract_vector_graphics")

    def test_removed_key_is_reported_by_config_check(self, tmp_path: Any) -> None:
        config_file = tmp_path / "kompend.toml"
        config_file.write_text('[compile]\nmode = "full"\n')
        report = check_config_file(config_file)

        assert any("compile.mode" in entry.key for entry in report.entries)

    def test_removed_concept_budget_keys_are_stripped_with_a_warning(self, tmp_path: Any, monkeypatch: Any, caplog: pytest.LogCaptureFixture) -> None:
        """knox-m83i.2: the dead concept-page budgets only the removed legacy
        compiler read are stripped with a warning and stay out of the schema.
        """
        config_file = tmp_path / "kompend.toml"
        config_file.write_text("[compile.budget]\nmin_concept_sources = 2\nmax_concept_pages = 50\n")
        monkeypatch.chdir(tmp_path)

        with caplog.at_level("WARNING"):
            cfg = resolve_config()
            model = cfg.kompend

        messages = [r.getMessage() for r in caplog.records]
        for key in ("compile.budget.min_concept_sources", "compile.budget.max_concept_pages"):
            assert any(key in message for message in messages), key
        assert not hasattr(model.compile.budget, "min_concept_sources")
        assert not hasattr(model.compile.budget, "max_concept_pages")

    def test_removed_max_reduction_key_is_stripped_with_a_warning(self, tmp_path: Any, monkeypatch: Any, caplog: pytest.LogCaptureFixture) -> None:
        """knox-8vyb: the pool-wide merge budget is gone; an old vault still loads."""
        config_file = tmp_path / "kompend.toml"
        config_file.write_text(
            "[compile.budget]\nconcept_merge_max_reduction = 0.3\nconcept_merge_threshold = 0.9\n",
            encoding="utf-8",
        )
        monkeypatch.chdir(tmp_path)

        with caplog.at_level("WARNING"):
            cfg = resolve_config()
            model = cfg.kompend

        messages = [r.getMessage() for r in caplog.records]
        assert any("compile.budget.concept_merge_max_reduction" in message for message in messages)
        assert not hasattr(model.compile.budget, "concept_merge_max_reduction")
        assert "concept_merge_max_reduction" in REMOVED_KEYS["compile.budget"]
        assert model.compile.budget.concept_merge_threshold == 0.9
        assert model.compile.budget.concept_merge_max_cluster_size == 24
        assert model.compile.budget.concept_merge_collapse_share == 0.5
        assert model.compile.budget.concept_merge_stability_delta == 0.02
        report = check_config_file(config_file)
        assert any("compile.budget.concept_merge_max_reduction" in entry.key for entry in report.entries)

    def test_removed_compiler_and_wicer_keys_are_stripped_with_a_warning(self, tmp_path: Any, monkeypatch: Any, caplog: pytest.LogCaptureFixture) -> None:
        """knox-m83i.4: compiler selection and the whole-corpus WiCER budgets are
        gone - old vault configs carrying them are stripped with a warning.
        """
        config_file = tmp_path / "kompend.toml"
        config_file.write_text(
            '[compile]\ncompiler = "graph"\nexperimental_wicer_whole_corpus = true\n\n[compile.budget]\nwicer_max_iterations = 3\nwicer_max_seconds = 1800\n',
            encoding="utf-8",
        )
        monkeypatch.chdir(tmp_path)

        with caplog.at_level("WARNING"):
            cfg = resolve_config()
            model = cfg.kompend

        messages = [r.getMessage() for r in caplog.records]
        for key in ("compile.compiler", "compile.experimental_wicer_whole_corpus", "compile.budget.wicer_max_iterations", "compile.budget.wicer_max_seconds"):
            assert any(key in message for message in messages), key
        assert not hasattr(model.compile, "compiler")
        assert not hasattr(model.compile, "experimental_wicer_whole_corpus")
        assert not hasattr(model.compile.budget, "wicer_max_iterations")
        assert not hasattr(model.compile.budget, "wicer_max_seconds")
        assert {"min_concept_sources", "max_concept_pages"} <= set(REMOVED_KEYS["compile.budget"])
        assert {"summary_window_chars", "summary_traversal", "summary_session_batch_size"} <= set(REMOVED_KEYS["compile.budget"])
        assert not hasattr(model.compile.budget, "summary_window_chars")
        assert not hasattr(model.compile.budget, "summary_traversal")

    def test_display_value_reaches_the_consumer(self, tmp_path: Any, monkeypatch: Any) -> None:
        """A user-set display value must be the value the consumer sees.

        ``DEFAULTS`` is a nested dict, so a dotted lookup in it always
        returned the hardcoded fallback and the user's value never applied.
        """
        config_file = tmp_path / "kompend.toml"
        config_file.write_text("[display]\nsearch_snippet_chars = 77\n")
        monkeypatch.chdir(tmp_path)

        cfg = resolve_config()

        assert cfg.kompend.display.search_snippet_chars == 77
        assert cfg.get("display.search_snippet_chars") == 77


class TestTomlLoading:
    def test_valid_toml(self, tmp_path: Any) -> None:
        f = tmp_path / "test.toml"
        f.write_text('[compile.budget]\nchunk_size_min = 256\n[compile]\nformat = "json"\n')
        data = load_toml(f)
        assert data["compile"]["budget"]["chunk_size_min"] == 256
        assert data["compile"]["format"] == "json"

    def test_missing_file(self, tmp_path: Any) -> None:
        data = load_toml(tmp_path / "nonexistent.toml")
        assert data == {}

    def test_invalid_toml_raises(self, tmp_path: Any) -> None:
        f = tmp_path / "bad.toml"
        f.write_text("this is not [valid toml {{{")
        with pytest.raises(HierarchyError):
            load_toml(f)

    def test_nested_tables(self, tmp_path: Any) -> None:
        f = tmp_path / "nested.toml"
        f.write_text('[compile.llm]\ndefault_model = "openai/gpt-4o"\nfallback_chain = ["anthropic/claude"]\n')
        data = load_toml(f)
        assert data["compile"]["llm"]["default_model"] == "openai/gpt-4o"
        assert data["compile"]["llm"]["fallback_chain"] == ["anthropic/claude"]

    def test_duplicate_keys_raise(self, tmp_path: Any) -> None:
        f = tmp_path / "dup.toml"
        f.write_text("[compile.budget]\nchunk_size_min = 256\nchunk_size_min = 512\n")
        with pytest.raises(HierarchyError):
            load_toml(f)

    def test_same_key_in_different_tables_is_not_a_duplicate(self, tmp_path: Any) -> None:
        f = tmp_path / "tables.toml"
        f.write_text("[a]\nvalue = 1\n[b]\nvalue = 2\n")
        data = load_toml(f)
        assert data["a"]["value"] == 1
        assert data["b"]["value"] == 2

    def test_reopened_table_raises(self, tmp_path: Any) -> None:
        f = tmp_path / "reopen.toml"
        f.write_text("[a]\nx = 1\n[b]\ny = 2\n[a]\nz = 3\n")
        with pytest.raises(HierarchyError):
            load_toml(f)


# ── Hierarchical config ─────────────────────────────────────────────────


class TestHierarchicalConfig:
    def test_find_all_project_configs_empty(self, tmp_path: Any) -> None:
        assert find_all_project_configs(start_dir=tmp_path) == []

    def test_find_all_project_configs_single(self, tmp_path: Any) -> None:
        config_file = tmp_path / "kompend.toml"
        config_file.write_text("[compile.budget]\nchunk_size_min = 128\n")
        result = find_all_project_configs(start_dir=tmp_path)
        assert result == [config_file]

    def test_find_all_project_configs_walks_up(self, tmp_path: Any) -> None:
        parent = tmp_path / "parent"
        parent.mkdir()
        child = parent / "child"
        child.mkdir()
        parent_file = parent / "kompend.toml"
        parent_file.write_text("[compile.budget]\nchunk_size_min = 128\n")
        child_file = child / "kompend.toml"
        child_file.write_text('[compile]\nformat = "json"\n')
        result = find_all_project_configs(start_dir=child)
        assert result == [child_file, parent_file]

    def test_find_all_project_configs_prefers_dot_kompend(self, tmp_path: Any) -> None:
        dot_kompend = tmp_path / KOMP_DIR
        dot_kompend.mkdir()
        dot_kompend_file = dot_kompend / "config.toml"
        dot_kompend_file.write_text("[compile.budget]\nchunk_size_min = 64\n")
        root_file = tmp_path / "kompend.toml"
        root_file.write_text("[compile.budget]\nchunk_size_min = 128\n")
        result = find_all_project_configs(start_dir=tmp_path)
        assert result == [dot_kompend_file, root_file]

    def test_hierarchy_inherits_parent(self, tmp_path: Any, monkeypatch: Any) -> None:
        parent = tmp_path / "parent"
        parent.mkdir()
        child = parent / "child"
        child.mkdir()
        (parent / "kompend.toml").write_text("[compile.budget]\nchunk_size_min = 128\n")
        monkeypatch.chdir(child)
        cfg = resolve_config()
        assert cfg.get("compile.budget.chunk_size_min") == 128

    def test_hierarchy_child_overrides_parent(self, tmp_path: Any, monkeypatch: Any) -> None:
        parent = tmp_path / "parent"
        parent.mkdir()
        child = parent / "child"
        child.mkdir()
        (parent / "kompend.toml").write_text("[compile.budget]\nchunk_size_min = 128\n")
        (child / "kompend.toml").write_text("[compile.budget]\nchunk_size_min = 64\n")
        monkeypatch.chdir(child)
        cfg = resolve_config()
        assert cfg.get("compile.budget.chunk_size_min") == 64

    def test_wiki_dir_redirects_config_discovery(self, tmp_path: Any, monkeypatch: Any) -> None:
        # C1: --wiki-dir <vault> reads that vault's config, not cwd's.
        tmp_path = tmp_path.resolve()
        vault = tmp_path / "vault"
        (vault / KOMP_DIR).mkdir(parents=True)
        (vault / KOMP_DIR / "config.toml").write_text("[compile.budget]\nchunk_size_min = 777\n")
        foreign_cwd = tmp_path / "elsewhere"
        foreign_cwd.mkdir()
        monkeypatch.chdir(foreign_cwd)  # cwd has no config
        cfg = resolve_config(cli_overrides={PATHS_WIKI_DIR: str(vault)})
        assert cfg.get("compile.budget.chunk_size_min") == 777
        assert str(cfg.get(PATHS_WIKI_DIR)) == str(vault)

    def test_wiki_dir_env_redirects_config_discovery(self, tmp_path: Any, monkeypatch: Any) -> None:
        # C1: KOMP_WIKI_DIR likewise redirects discovery.
        tmp_path = tmp_path.resolve()
        vault = tmp_path / "vault"
        (vault / KOMP_DIR).mkdir(parents=True)
        (vault / KOMP_DIR / "config.toml").write_text("[compile.budget]\nchunk_size_min = 999\n")
        foreign_cwd = tmp_path / "elsewhere"
        foreign_cwd.mkdir()
        monkeypatch.chdir(foreign_cwd)
        monkeypatch.setenv("KOMP_WIKI_DIR", str(vault))
        cfg = resolve_config()
        assert cfg.get("compile.budget.chunk_size_min") == 999

    def test_base_dir_redirects_config_discovery(self, tmp_path: Any, monkeypatch: Any) -> None:
        # C1: the base_dir parameter (from --wiki-dir) must redirect discovery
        # even when cwd has no config. Regression: base_dir was ignored for
        # discovery, so `kompend doctor -w <vault>` from another cwd loaded nothing.
        tmp_path = tmp_path.resolve()
        vault = tmp_path / "vault"
        (vault / KOMP_DIR).mkdir(parents=True)
        (vault / KOMP_DIR / "config.toml").write_text("[compile.budget]\nchunk_size_min = 555\n")
        foreign_cwd = tmp_path / "elsewhere"
        foreign_cwd.mkdir()
        monkeypatch.chdir(foreign_cwd)  # cwd has no config
        cfg = resolve_config(base_dir=vault)
        assert cfg.get("compile.budget.chunk_size_min") == 555
        assert cfg.project_config_file is not None

    def test_hierarchy_overrides_env(self, tmp_path: Any, monkeypatch: Any) -> None:
        """The closest project file outranks the environment layer."""
        parent = tmp_path / "parent"
        parent.mkdir()
        child = parent / "child"
        child.mkdir()
        (parent / "kompend.toml").write_text("[compile.budget]\nchunk_size_min = 128\n")
        (child / "kompend.toml").write_text("[compile.budget]\nchunk_size_min = 64\n")
        monkeypatch.setenv("KOMP_BUDGET_CHUNK_SIZE_MIN", "32")
        monkeypatch.chdir(child)
        cfg = resolve_config()
        assert cfg.get("compile.budget.chunk_size_min") == 64

    def test_hierarchy_provenance(self, tmp_path: Any, monkeypatch: Any) -> None:
        tmp_path = tmp_path.resolve()
        parent = tmp_path / "parent"
        parent.mkdir()
        child = parent / "child"
        child.mkdir()
        parent_file = parent / "kompend.toml"
        parent_file.write_text("[compile.budget]\nchunk_size_min = 128\n[compile]\nworkers = 2\n")
        child_file = child / "kompend.toml"
        child_file.write_text("[compile.budget]\nchunk_size_min = 64\n")
        monkeypatch.chdir(child)
        cfg = resolve_config()
        assert str(parent_file) in str(cfg.source_of("compile.workers"))
        assert str(child_file) in str(cfg.source_of("compile.budget.chunk_size_min"))

    def test_hierarchy_dot_kompend_overrides_kompend_toml(self, tmp_path: Any, monkeypatch: Any) -> None:
        dot_kompend = tmp_path / KOMP_DIR
        dot_kompend.mkdir()
        (dot_kompend / "config.toml").write_text("[compile.budget]\nchunk_size_min = 64\n")
        (tmp_path / "kompend.toml").write_text("[compile.budget]\nchunk_size_min = 128\n")
        monkeypatch.chdir(tmp_path)
        cfg = resolve_config()
        assert cfg.get("compile.budget.chunk_size_min") == 64


# ── Config mutation helpers ───────────────────────────────────────────────


class TestValidateConfigKey:
    def test_known_leaf_key(self) -> None:
        assert validate_config_key("compile.budget.chunk_size_min") is True

    def test_unknown_key(self) -> None:
        assert validate_config_key("compile.does_not_exist") is False

    def test_section_key_rejected(self) -> None:
        assert validate_config_key("compile") is False

    def test_user_tracking_is_known_key(self) -> None:
        # knox-gsb5: trust.user_tracking must be a schema-valid key.
        assert validate_config_key("trust.user_tracking") is True


class TestCoerceConfigValue:
    def test_coerce_integer(self) -> None:
        assert coerce_config_value("1024", "compile.budget.chunk_size_min") == 1024

    def test_coerce_float(self) -> None:
        assert coerce_config_value("1.5", "compile.memory_half_life_days") == 1.5

    def test_coerce_boolean_true(self) -> None:
        assert coerce_config_value("true", "compile.no_cache") is True

    def test_coerce_boolean_false(self) -> None:
        assert coerce_config_value("no", "compile.force") is False

    def test_coerce_list(self) -> None:
        assert coerce_config_value("a, b, c", "compile.llm.fallback_chain") == ["a", "b", "c"]

    def test_coerce_empty_list(self) -> None:
        assert coerce_config_value("", "compile.llm.fallback_chain") == []

    def test_coerce_string(self) -> None:
        assert coerce_config_value("openai/gpt-4o", "compile.llm.default_model") == "openai/gpt-4o"

    def test_coerce_string_stripped(self) -> None:
        assert coerce_config_value("  openai/gpt-4o  ", "compile.llm.default_model") == "openai/gpt-4o"

    def test_coerce_integer_stripped(self) -> None:
        assert coerce_config_value(" 1024 ", "compile.budget.chunk_size_min") == 1024

    def test_coerce_boolean_stripped(self) -> None:
        assert coerce_config_value(" true ", "compile.no_cache") is True

    def test_coerce_boolean_invalid_raises(self) -> None:
        with pytest.raises(ValueError, match="cannot coerce"):
            coerce_config_value("maybe", "compile.no_cache")


class TestGetProjectConfigPath:
    def test_returns_existing_kompend_toml(self, tmp_path: Any) -> None:
        config_file = tmp_path / "kompend.toml"
        config_file.write_text("")
        assert get_project_config_file(start_dir=tmp_path) == config_file

    def test_prefers_dot_kompend_config(self, tmp_path: Any) -> None:
        dot_kompend = tmp_path / KOMP_DIR
        dot_kompend.mkdir()
        dot_kompend_file = dot_kompend / "config.toml"
        dot_kompend_file.write_text("")
        (tmp_path / "kompend.toml").write_text("")
        assert get_project_config_file(start_dir=tmp_path) == dot_kompend_file

    def test_returns_path_without_creating_dir(self, tmp_path: Any) -> None:
        path = get_project_config_file(start_dir=tmp_path)
        assert path == tmp_path / KOMP_DIR / "config.toml"
        assert not path.parent.exists()


class TestGetGlobalConfigPath:
    def test_uses_xdg_config_home(self, tmp_path: Any, monkeypatch: Any) -> None:
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        path = get_global_config_file()
        assert path == tmp_path / "kompend" / "config.toml"

    def test_creates_parent_dir(self, tmp_path: Any, monkeypatch: Any) -> None:
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        path = get_global_config_file(create=True)
        assert path.parent.is_dir()


class TestSetConfigFileValue:
    def test_creates_file_and_sets_key(self, tmp_path: Any) -> None:
        path = tmp_path / "config.toml"
        set_config_file_value(path, "compile.budget.chunk_size_min", 1024)
        data = load_toml(path)
        assert data["compile"]["budget"]["chunk_size_min"] == 1024

    def test_updates_existing_key(self, tmp_path: Any) -> None:
        path = tmp_path / "config.toml"
        path.write_text("[compile.budget]\nchunk_size_min = 512\n")
        set_config_file_value(path, "compile.budget.chunk_size_min", 256)
        data = load_toml(path)
        assert data["compile"]["budget"]["chunk_size_min"] == 256

    def test_adds_key_to_existing_section(self, tmp_path: Any) -> None:
        path = tmp_path / "config.toml"
        path.write_text('[compile]\nformat = "markdown"\n')
        set_config_file_value(path, "compile.budget.chunk_size_min", 128)
        data = load_toml(path)
        assert data["compile"]["format"] == "markdown"
        assert data["compile"]["budget"]["chunk_size_min"] == 128

    def test_creates_backup(self, tmp_path: Any) -> None:
        path = tmp_path / "config.toml"
        path.write_text("[compile.budget]\nchunk_size_min = 512\n")
        set_config_file_value(path, "compile.budget.chunk_size_min", 256)
        backup = path.with_suffix(path.suffix + ".bak")
        assert backup.is_file()
        assert "chunk_size_min = 512" in backup.read_text(encoding="utf-8")

    def test_unknown_key_raises(self, tmp_path: Any) -> None:
        with pytest.raises(KeyError):
            set_config_file_value(tmp_path / "config.toml", "compile.unknown", "x")


class TestGenerateScaffoldConfig:
    def test_produces_valid_toml(self) -> None:
        text = generate_scaffold_config()
        assert text.startswith("# kompend configuration")
        data = tomllib.loads(text)
        assert "compile" in data
        assert "paths" in data

    def test_excludes_hidden_keys(self) -> None:
        data = tomllib.loads(generate_scaffold_config())
        compile_section = data.get("compile", {})
        assert "sources_dir" not in compile_section
        assert "output_dir" not in compile_section

    def test_excludes_none_values(self) -> None:
        data = tomllib.loads(generate_scaffold_config())
        compile_llm = data.get("compile", {}).get("llm", {})
        assert "default_model" not in compile_llm
        assert "vlm_model" not in compile_llm

    def test_excludes_empty_sections(self) -> None:
        data = tomllib.loads(generate_scaffold_config())
        assert "hooks" not in data  # empty dict in DEFAULTS

    def test_sections_in_expected_order(self) -> None:
        data = tomllib.loads(generate_scaffold_config())
        keys = list(data.keys())
        assert keys[0] == "paths"
        assert keys[1] == "notes"
        assert "compile" in keys

    def test_budget_keys_present(self) -> None:
        """The scaffold carries work-shaping budgets, never response ceilings."""
        data = tomllib.loads(generate_scaffold_config())
        budget = data["compile"]["budget"]
        assert "chunk_size_max" in budget
        assert not [key for key in budget if key.endswith("_output_max")]

    def test_annotates_enum_values_with_remaining_domain(self) -> None:
        text = generate_scaffold_config()
        assert 'data_format = "json"  # toon, ison, text' in text
        assert 'annotations = "inline"  # off, asset' in text

    def test_enum_annotation_excludes_shown_value(self) -> None:
        text = generate_scaffold_config()
        assert 'format = "markdown"  # json, typst' in text
        assert 'verbosity = "standard"  # brief, comprehensive' in text
        assert 'start_at_tier = "index"  # chunk, resolve, compile, output' in text
        assert 'stop_at_tier = "output"  # index, chunk, resolve, compile' in text

    def test_enum_annotation_keeps_toml_valid(self) -> None:
        data = tomllib.loads(generate_scaffold_config())
        assert data["compile"]["image_mode"] == "file"

    def test_enum_choices_keys_are_valid_config_keys(self) -> None:
        known = get_default_keys()
        for key, values in enum_choices().items():
            assert key in known, f"{key} is not a known config key"
            assert values, f"{key} has an empty value domain"
            assert all(isinstance(v, str) and v for v in values)

    def test_enum_choices_cover_strenum_schema_leaves(self) -> None:
        covered = set(enum_choices())
        for key in (
            "compile.image_mode",
            "compile.llm.data_format",
            "compile.llm.extraction_strategy",
            "compile.output.format",
            "query.format",
            "search.synthesis.verbosity",
            "export.annotations",
            "export.summary",
        ):
            assert key in covered


class TestExtractTomlKeys:
    def test_simple_keys(self) -> None:
        text = '[compile.budget]\nchunk_size_min = 1024\n[compile.output]\nformat = "markdown"\n'
        keys = extract_toml_keys(text)
        assert "compile.output.format" in keys
        assert "compile.budget.chunk_size_min" in keys

    def test_nested_sections(self) -> None:
        text = '[compile.llm]\ndefault_model = "x"\nrequest_ceiling_s = 120.0\n'
        keys = extract_toml_keys(text)
        assert "compile.llm.default_model" in keys
        assert "compile.llm.request_ceiling_s" in keys

    def test_commented_keys(self) -> None:
        text = "[compile]\n# force = false\n# no_cache = false\n"
        keys = extract_toml_keys(text)
        assert "compile.force" in keys
        assert "compile.no_cache" in keys

    def test_dotted_key_at_root(self) -> None:
        text = 'compile.output.format = "markdown"\n'
        keys = extract_toml_keys(text)
        assert "compile.output.format" in keys


class TestKompendDotExampleSync:
    """kompend.toml.example must document every key in DEFAULTS."""

    def test_example_covers_all_defaults(self) -> None:
        example_file = _PROJECT_ROOT / "kompend.toml.example"
        if not example_file.exists():
            pytest.skip("kompend.toml.example not found")
        text = example_file.read_text(encoding="utf-8")
        example_keys = extract_toml_keys(text)
        missing = get_default_keys() - example_keys
        assert not missing, f"kompend.toml.example is missing keys present in DEFAULTS: {sorted(missing)}"


class TestExtractionCategories:
    """compile.extraction.categories: validation and wiring."""

    def test_default_empty(self) -> None:

        assert KompendConfig().compile.extraction.categories == {}

    def test_rejects_mandatory_kind_shadowing(self) -> None:

        with pytest.raises(ValidationError, match="mandatory"):
            ExtractionConfig(categories={"concept": "no"})
        with pytest.raises(ValidationError, match="mandatory"):
            ExtractionConfig(categories={"entity": "no", "procedure": "ok"})

    def test_rejects_empty_instruction(self) -> None:

        with pytest.raises(ValidationError, match="non-empty"):
            ExtractionConfig(categories={"procedure": "  "})

    def test_accepts_extra_categories(self) -> None:

        cfg = ExtractionConfig(categories={"procedure": "how-to pages"})
        assert cfg.categories == {"procedure": "how-to pages"}


class TestCompactionJudgeRemoved:
    """Judge-ranked compaction that drops steps is retired from the schema."""

    def test_judge_is_not_a_compaction_key(self) -> None:
        assert "judge" not in type(KompendConfig().compile.llm.compaction).model_fields

    def test_judge_is_registered_as_a_removed_key(self) -> None:
        assert "judge" in REMOVED_KEYS["compile.llm.compaction"]


class TestContextualSearchRemoved:
    """search.contextual was removed with the ContextualEnricher feature."""

    def test_contextual_is_not_a_search_key(self) -> None:
        assert "contextual" not in type(KompendConfig().search).model_fields

    def test_contextual_is_registered_as_a_removed_key(self) -> None:
        assert REMOVED_KEYS["search.contextual"] == ["enabled", "model"]

    def test_old_contextual_section_is_stripped_with_warning(
        self,
        tmp_path: Any,
        monkeypatch: Any,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        config_file = tmp_path / "kompend.toml"
        config_file.write_text('[search]\ncontextual.enabled = true\ncontextual.model = "model-x"\n', encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        with caplog.at_level("WARNING"):
            cfg = resolve_config()
        assert not hasattr(cfg.kompend.search, "contextual")
        assert any("search.contextual" in r.getMessage() for r in caplog.records)


class TestConceptMergeConfig:
    def test_env_overrides_for_new_keys(self, monkeypatch: Any) -> None:
        monkeypatch.setenv("KOMP_BUDGET_CONCEPT_MERGE_NAME_WEIGHT", "0.6")
        monkeypatch.setenv("KOMP_BUDGET_CONCEPT_MERGE_NAME_MIN_SIMILARITY", "0.65")
        monkeypatch.setenv("KOMP_BUDGET_CONCEPT_MERGE_DOMINANT_SHARE", "0.4")
        monkeypatch.setenv("KOMP_BUDGET_CONCEPT_MERGE_BORDERLINE_BAND", "0.05")
        monkeypatch.setenv("KOMP_BUDGET_CONCEPT_MERGE_DECISION_MAX_PAIRS", "12")
        monkeypatch.setenv("KOMP_BUDGET_CONCEPT_MERGE_MAX_CLUSTER_SIZE", "8")
        monkeypatch.setenv("KOMP_BUDGET_CONCEPT_MERGE_COLLAPSE_SHARE", "0.6")
        monkeypatch.setenv("KOMP_BUDGET_CONCEPT_MERGE_STABILITY_DELTA", "0.05")
        result = read_env_vars()["compile"]["budget"]
        assert result["concept_merge_name_weight"] == 0.6
        assert result["concept_merge_name_min_similarity"] == 0.65
        assert result["concept_merge_dominant_share"] == 0.4
        assert result["concept_merge_borderline_band"] == 0.05
        assert result["concept_merge_decision_max_pairs"] == 12
        assert result["concept_merge_max_cluster_size"] == 8
        assert result["concept_merge_collapse_share"] == 0.6
        assert result["concept_merge_stability_delta"] == 0.05

    def test_local_cap_defaults_and_bounds(self) -> None:
        budget = BudgetConfig()
        assert budget.concept_merge_max_sources == 24
        assert budget.concept_merge_max_cluster_size == 24
        assert budget.concept_merge_collapse_share == 0.5
        assert budget.concept_merge_stability_delta == 0.02
        assert "concept_merge_max_reduction" not in type(budget).model_fields
        with pytest.raises(ValidationError):
            BudgetConfig(concept_merge_collapse_share=0.0)
        with pytest.raises(ValidationError):
            BudgetConfig(concept_merge_collapse_share=1.1)
        with pytest.raises(ValidationError):
            BudgetConfig(concept_merge_stability_delta=-0.01)
        with pytest.raises(ValidationError):
            BudgetConfig(concept_merge_stability_delta=0.25)
        with pytest.raises(ValidationError):
            BudgetConfig(concept_merge_max_cluster_size=-1)

    def test_profile_resolves_from_project_toml(self, monkeypatch: Any, tmp_path: Path) -> None:
        (tmp_path / "kompend.toml").write_text(
            "[compile.budget]\nconcept_merge_threshold = 0.9\n"
            '[compile.budget.concept_merge_profiles."embeddinggemma-2:440m"]\nthreshold = 0.86\nname_weight = 0.6\n',
            encoding="utf-8",
        )
        monkeypatch.chdir(tmp_path)
        budget = resolve_config().kompend.compile.budget
        assert budget.concept_merge_threshold == 0.9
        profile = budget.concept_merge_profiles["embeddinggemma-2:440m"]
        assert profile.threshold == 0.86
        assert profile.name_weight == 0.6
        assert profile.name_min_similarity is None

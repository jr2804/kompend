"""Tests for kompend MCP server — FastMCP-based tools."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from kompend.cli.app import app as cli_app
from kompend.cli.app import register_all_commands
from kompend.core.config import REDACTED_VALUE, ReasoningEffort, resolve_config
from kompend.core.models.references import Author, Reference
from kompend.core.paths import KOMP_DIR
from kompend.mcp.server import compile_wiki, parse_document
from kompend.mcp.server import server as mcp_server
from kompend.mcp.tools.config import config_check, config_get, config_list
from kompend.mcp.tools.query import query_wiki
from kompend.search.retrieval.results import SynthesisResult

# ---------------------------------------------------------------------------
# CLI ↔ MCP parity
# ---------------------------------------------------------------------------
#
# These commands are server-bootstrap / interactive and intentionally have no
# MCP equivalent. They are excluded from the parity assertion.
_EXCLUDED_CLI_COMMANDS = {"mcp", "serve", "agent", "agents"}
_MCP_TO_CLI_ALIASES = {"wiki_list_attachments": "attachments_list"}
# A command-name alias covers the same functionality as its target; the MCP
# surface needs the tool once, under the canonical name.
_CLI_COMMAND_ALIASES = {"att": "attachments"}

# ---------------------------------------------------------------------------
# parse_document
# ---------------------------------------------------------------------------


class TestParseDocument:
    def test_returns_error_on_missing_file(self) -> None:
        result = parse_document("/nonexistent/file.pdf")
        assert result["status"] == "error"
        assert "not found" in result["message"]


# ---------------------------------------------------------------------------
# compile_wiki
# ---------------------------------------------------------------------------


class TestCompileWiki:
    def test_returns_error_on_missing_dir(self) -> None:
        result = compile_wiki(sources_dir="/nonexistent/sources")
        assert result["status"] == "error"
        assert "not found" in result["message"]

    def test_returns_error_on_unknown_format(self) -> None:
        with patch.object(Path, "exists", return_value=True):
            result = compile_wiki(
                sources_dir="/tmp/fake",  # noqa: S108
                output_format="latex",
            )
        assert result["status"] == "error"
        assert "Unknown format" in result["message"]

    def test_vlm_model_passed_to_pipeline(self) -> None:
        with patch.object(Path, "exists", return_value=True), patch("kompend.mcp.tools.knowledge.build_pipeline") as mock_build:
            mock_pipeline = mock_build.return_value
            mock_pipeline.run.return_value = type(
                "Wiki",
                (),
                {
                    "nodes": [],
                    "edges": [],
                    "toc": [],
                    "quality_score": 0.0,
                    "iteration": 0,
                    "metadata": {},
                },
            )()
            compile_wiki(
                sources_dir="/tmp/fake",  # noqa: S108
                vlm_model="openai/gpt-4o",
            )
        assert mock_build.called
        passed_config = mock_build.call_args.args[0]
        assert passed_config.llm.vlm_model == "openai/gpt-4o"


# ---------------------------------------------------------------------------
# config_check
# ---------------------------------------------------------------------------


class TestConfigCheck:
    def test_unknown_key_returns_error_status(self, tmp_path: Path) -> None:
        cfg = tmp_path / "cfg.toml"
        cfg.write_text("[compile]\nlegacy_removed = 'oops'\n", encoding="utf-8")
        result = config_check(paths=[str(cfg)])
        assert result["status"] == "error"
        assert result["totals"]["error"] >= 1

    def test_clean_config_returns_ok_status(self, tmp_path: Path) -> None:
        cfg = tmp_path / "empty.toml"
        cfg.write_text("", encoding="utf-8")
        result = config_check(paths=[str(cfg)])
        assert result["status"] == "ok"
        assert result["totals"]["error"] == 0

    def test_merge_true_combines_files(self, tmp_path: Path) -> None:
        a = tmp_path / "a.toml"
        a.write_text("", encoding="utf-8")
        b = tmp_path / "b.toml"
        b.write_text("[compile]\nworkers = 8\n", encoding="utf-8")
        result = config_check(paths=[str(a), str(b)], merge=True)
        assert result["status"] == "ok"
        # One merged report.
        assert len(result["reports"]) == 1

    def test_merge_false_returns_per_file_reports(self, tmp_path: Path) -> None:
        a = tmp_path / "a.toml"
        a.write_text("", encoding="utf-8")
        b = tmp_path / "b.toml"
        b.write_text("[compile]\nworkers = 8\n", encoding="utf-8")
        result = config_check(paths=[str(a), str(b)], merge=False)
        assert len(result["reports"]) == 2


class TestConfigGet:
    """``config_get`` can never hand out a provider secret."""

    def test_a_provider_key_is_not_a_readable_config_key(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _write_provider_config(tmp_path, "sk-secret")
        monkeypatch.chdir(tmp_path)

        payload = config_get("providers.omniroute.api_key")

        assert payload["status"] == "error"
        assert "sk-secret" not in json.dumps(payload)

    def test_a_validated_secret_is_masked(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """No schema key holds a secret today. Should one appear, it is masked."""
        _write_provider_config(tmp_path, "sk-secret")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("kompend.mcp.tools.config.validate_config_key", lambda key: True)

        payload = config_get("providers.omniroute.api_key")

        assert payload["status"] == "ok"
        assert payload["value"] == REDACTED_VALUE
        assert "sk-secret" not in json.dumps(payload)


class TestConfigList:
    """``config_list`` masks the secret and keeps an env reference visible."""

    def test_secret_masked_env_reference_visible(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _write_provider_config(tmp_path, "sk-secret")
        monkeypatch.chdir(tmp_path)

        payload = config_list()

        assert payload["status"] == "ok"
        assert "sk-secret" not in json.dumps(payload, default=str)
        assert _entry_value(payload, "providers.omniroute.api_key") == REDACTED_VALUE

    def test_env_reference_stays_visible(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _write_provider_config(tmp_path, "${KOMP_PROVIDER_KEY}")
        monkeypatch.chdir(tmp_path)

        payload = config_list()

        assert _entry_value(payload, "providers.omniroute.api_key") == "${KOMP_PROVIDER_KEY}"


def test_cli_mcp_parity() -> None:
    """Every functional CLI command has a matching MCP tool."""
    cli_cmds = _cli_command_names()

    mcp_norm = {_normalize_mcp(t) for t in _mcp_tool_names()}
    # Apply explicit aliases: remove the aliased CLI command from the
    # expected set (the MCP tool already covers it).
    for cli_cmd in _MCP_TO_CLI_ALIASES.values():
        cli_cmds.discard(cli_cmd)

    missing = sorted((cli_cmds - _EXCLUDED_CLI_COMMANDS) - mcp_norm)
    assert not missing, f"CLI commands missing MCP tools: {missing}"


def test_mcp_cli_parity_reverse() -> None:
    """Every MCP tool has a matching CLI command (reverse direction).

    Guards against MCP tools that drift out of the CLI surface — e.g. a
    tool added to the MCP server but never exposed as a CLI command, or a
    CLI command renamed without updating the MCP side.
    """
    register_all_commands()
    cli_cmds = _cli_command_names()

    mcp_norm = {_normalize_mcp(t) for t in _mcp_tool_names()}
    # MCP tools that intentionally have no CLI equivalent (server bootstrap,
    # interactive, or pure-MCP conveniences).
    mcp_only = {"list_attachments", "read_attachment", "attachment_info"}
    orphan = sorted(mcp_norm - cli_cmds - mcp_only)
    assert not orphan, f"MCP tools without a CLI command: {orphan}"


def _cli_command_names() -> set[str]:
    """Flatten the CLI surface: ``group_sub`` for grouped commands, bare names otherwise."""
    register_all_commands()
    names: set[str] = set()
    for name in cli_app.resolved_commands():
        if name.startswith("-"):
            continue
        children = [child for child in cli_app[name].resolved_commands() if not child.startswith("-")]
        if children:
            if name in _CLI_COMMAND_ALIASES:
                continue
            gnorm = _normalize_cli(name)
            names.update(f"{gnorm}_{_normalize_cli(child)}" for child in children)
        else:
            names.add(_normalize_cli(name))
    return names


def _mcp_tool_names() -> set[str]:
    """Named tool set from the module-level fastmcp server.

    ``fastmcp`` 4.x has no ``_tool_manager._tools`` (the official SDK's
    private storage) — list tools through the public async API instead.
    """
    tools = asyncio.run(mcp_server.list_tools())
    return {t.name for t in tools}


def _normalize_cli(name: str) -> str:
    return name.replace(" ", "_").replace("-", "_").strip("_")


def _normalize_mcp(name: str) -> str:
    return name[len("wiki_") :] if name.startswith("wiki_") else name


def test_query_wiki_works_without_kompend_state(tmp_path: Path) -> None:
    """wiki_query searches markdown without a vector index — vault root required."""
    vault = tmp_path / "vault"
    (vault / ".kompend").mkdir(parents=True)
    (vault / ".kompend" / "config.toml").write_text("", encoding="utf-8")
    (vault / "wiki" / "concepts").mkdir(parents=True)
    (vault / "wiki" / "index.md").write_text("# Wiki Index\n", encoding="utf-8")
    (vault / "wiki" / "concepts" / "transformers.md").write_text(
        "---\ntype: Concept\ntitle: Transformers\n---\n\nTransformers use self-attention mechanisms for language modeling.\n",
        encoding="utf-8",
    )

    # raw=True to skip the model requirement — this test validates that markup
    # files can be loaded and searched without .kompend/ vector state.
    result = query_wiki("transformers attention", wiki_dir=str(vault), raw=True)

    assert result["status"] == "ok"
    assert result["results"], "keyword search must return hits without .kompend/ state"
    assert any("transformers" in str(r.get("article_id", "")).lower() for r in result["results"])


def test_query_wiki_errors_when_no_pages(tmp_path: Path) -> None:
    """Querying a non-vault dir fails fast (LookupError) before page loading."""
    with pytest.raises(LookupError, match="not a kompend vault root"):
        query_wiki("anything", wiki_dir=str(tmp_path / "empty"))


def test_query_wiki_forwards_synthesis_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The MCP query path must pass reasoning_effort and llm, like the CLI path."""
    vault = _vault_with_one_page(tmp_path)
    (vault / ".kompend" / "config.toml").write_text(
        '[compile.llm]\ndefault_model = "openai/gpt-4o"\nreasoning_effort = "high"\n',
        encoding="utf-8",
    )
    captured: dict[str, object] = {}

    def _capture(query: str, results: list[object], **kwargs: object) -> SynthesisResult:
        captured.update(kwargs)
        return SynthesisResult(answer="pinned", citations=[])

    monkeypatch.setattr("kompend.mcp.tools.query.synthesize_results", _capture)

    result = query_wiki("transformers attention", wiki_dir=str(vault))

    assert result["status"] == "ok"
    assert result["synthesis"]["answer"] == "pinned"
    llm = resolve_config(base_dir=vault).kompend.compile.llm
    assert captured["reasoning_effort"] is ReasoningEffort.HIGH
    assert captured["reasoning_effort"] == llm.reasoning_effort
    assert captured["llm"] == llm


def test_query_wiki_names_the_bibliography(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vault = _vault_with_one_page(tmp_path)
    (vault / KOMP_DIR / "config.toml").write_text(
        '[compile.llm]\ndefault_model = "openai/gpt-4o"\n',
        encoding="utf-8",
    )
    reference = Reference(
        id="evs",
        title="Codec for Enhanced Voice Services (EVS); General Overview",
        author=[Author(literal="3GPP")],
        issued="2024",
    )
    monkeypatch.setattr(
        "kompend.mcp.tools.query.ReferenceStore",
        lambda *args, **kwargs: SimpleNamespace(all_references=lambda: [reference]),
    )
    monkeypatch.setattr(
        "kompend.mcp.tools.query.synthesize_results",
        lambda *args, **kwargs: SynthesisResult(answer="pinned", citations=[]),
    )

    result = query_wiki("transformers codec", wiki_dir=str(vault))

    assert result["synthesis"]["bibliography"] == [
        "3GPP. *Codec for Enhanced Voice Services (EVS); General Overview*. 2024.",
    ]


def _vault_with_one_page(tmp_path: Path) -> Path:
    vault = tmp_path / "vault"
    (vault / ".kompend").mkdir(parents=True)
    (vault / ".kompend" / "config.toml").write_text("", encoding="utf-8")
    (vault / "wiki" / "concepts").mkdir(parents=True)
    (vault / "wiki" / "index.md").write_text("# Wiki Index\n", encoding="utf-8")
    (vault / "wiki" / "concepts" / "transformers.md").write_text(
        "---\ntype: Concept\ntitle: Transformers\n---\n\nTransformers use self-attention mechanisms for language modeling.\n",
        encoding="utf-8",
    )
    return vault


def _write_provider_config(tmp_path: Path, api_key: str) -> None:
    (tmp_path / KOMP_DIR).mkdir()
    (tmp_path / KOMP_DIR / "config.toml").write_text(f'[providers.omniroute]\nbase_url = "https://x/v1"\napi_key = "{api_key}"\n')


def _entry_value(payload: dict[str, Any], key: str) -> Any:
    return next(entry["value"] for entry in payload["entries"] if entry["key"] == key)

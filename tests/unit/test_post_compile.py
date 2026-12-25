"""Post-compile lint branching: deterministic default, ``--lint-all`` opt-in.

knox-m83i.5: the compile post-pass used to run the full LLM lint pipeline by
default (minutes of semantic rules + remediation per compile). The default path
must be deterministic structural rules only (or nothing when lint is off); the
LLM pipeline runs only when ``--lint-all`` / ``compile.lint_all`` asks for it.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from kompend.cli.workflow import post_compile as pc_module
from kompend.cli.workflow.post_compile import (
    PostCompileOptions,
    post_compile_actions,
    run_post_compile_lint,
)
from kompend.core.config._configs import KompendConfig
from kompend.core.models import CompiledWiki


class TestPostCompileLintBranch:
    def test_default_options_run_no_lint(self, lint_calls: tuple[list[str], Path]) -> None:
        calls, tmp_path = lint_calls
        post_compile_actions(_options(tmp_path, compile_lint=None, compile_lint_all=None))
        assert calls == [], "unset lint flags must not run any post-compile lint"

    def test_lint_only_runs_the_deterministic_pass(self, lint_calls: tuple[list[str], Path]) -> None:
        calls, tmp_path = lint_calls
        post_compile_actions(_options(tmp_path, compile_lint=True, compile_lint_all=None))
        assert calls == ["lint"], "the default --lint path is deterministic structural rules only"

    def test_lint_all_runs_the_full_flow_and_not_the_plain_pass(self, lint_calls: tuple[list[str], Path]) -> None:
        calls, tmp_path = lint_calls
        post_compile_actions(_options(tmp_path, compile_lint=True, compile_lint_all=True))
        assert calls == ["lint_all"], "--lint-all implies the full flow, not the plain pass as well"

    def test_config_default_lint_is_deterministic_only(self, lint_calls: tuple[list[str], Path]) -> None:
        """compile.lint=True (config default) + compile.lint_all unset -> structural pass only."""
        compile_cfg = KompendConfig().compile
        calls, tmp_path = lint_calls
        post_compile_actions(_options(tmp_path, compile_lint=compile_cfg.lint, compile_lint_all=compile_cfg.lint_all))
        assert compile_cfg.lint is True
        assert compile_cfg.lint_all is False
        assert calls == ["lint"]


class TestDeterministicLintRunner:
    def test_run_post_compile_lint_disables_llm_rules(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        seen: dict[str, Any] = {}

        class _StubRunner:
            def __init__(self, **kwargs: Any) -> None:
                seen.update(kwargs)

        report = SimpleNamespace(failures=0)
        monkeypatch.setattr(pc_module, "LintRunner", _StubRunner)
        monkeypatch.setattr(pc_module, "run_runner_with_progress", lambda runner, wiki, show_progress=None: report)
        monkeypatch.setattr(pc_module, "entry_from_report", lambda *args, **kwargs: SimpleNamespace())
        monkeypatch.setattr(pc_module, "save_lint_entry", lambda *args, **kwargs: None)
        monkeypatch.setattr(pc_module, "write_lint_log", lambda *args, **kwargs: tmp_path / "lint-log")
        monkeypatch.setattr(pc_module, "render_report", lambda *args, **kwargs: None)

        run_post_compile_lint(_wiki(), tmp_path, base_dir=tmp_path)

        assert seen.get("enable_llm") is False, "the post-compile lint must never enable LLM rules"


@pytest.fixture
def lint_calls(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[list[str], Path]:
    """Stub every unconditional post-compile side effect; record which lint ran."""
    calls: list[str] = []
    monkeypatch.setattr(pc_module, "write_wiki_cache", lambda *args, **kwargs: None)
    monkeypatch.setattr(pc_module, "print_compile_summary", lambda wiki: None)
    monkeypatch.setattr(pc_module, "write_index", lambda *args, **kwargs: {"index": "index.md"})
    monkeypatch.setattr(pc_module, "run_post_compile_lint_all", lambda *args, **kwargs: calls.append("lint_all"))
    monkeypatch.setattr(pc_module, "run_post_compile_lint", lambda *args, **kwargs: calls.append("lint"))
    return calls, tmp_path


def _options(tmp_path: Path, *, compile_lint: bool | None, compile_lint_all: bool | None) -> PostCompileOptions:
    return PostCompileOptions(
        wiki=_wiki(),
        pipeline_config=_pipeline_config(tmp_path),
        output_dir=tmp_path,
        sources_dir=tmp_path,
        compile_lint=compile_lint,
        compile_lint_all=compile_lint_all,
    )


def _wiki() -> CompiledWiki:
    return CompiledWiki(nodes=[], edges=[], toc=[])


def _pipeline_config(tmp_path: Path) -> Any:
    """Minimal stand-in: post_compile only reads ``resolved_base_dir`` and the embedding model."""
    return SimpleNamespace(
        resolved_base_dir=lambda: tmp_path,
        embedding=SimpleNamespace(model=None),
        display=SimpleNamespace(description_max_chars=200),
    )

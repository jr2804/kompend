"""Regression: lint consumers read the compiled wiki from the vault store.

Previously ``run_full_lint_flow`` gated on ``.kompend/last_wiki.json`` existing, and
``_load_degree_map`` parsed that file — but nothing writes it since the store
migration, so ``kompend lint all`` raised "No compiled wiki found" even after a
successful compile, and the gap degree map was permanently empty. These tests
seed a wiki snapshot through the real writer and assert the store path is used.
"""

from __future__ import annotations

import types
from pathlib import Path

import pytest

from kompend.core.cache.wiki import write_wiki_cache
from kompend.core.models import CompiledWiki, WikiNode
from kompend.core.models.enums import NodeType
from kompend.core.paths import VaultPaths
from kompend.lint.flow import LintPlanStep, LintStep, run_full_lint_flow
from kompend.lint.gap_analysis import load_degree_map
from kompend.lint.runner import LintReportPayload


def test_load_degree_map_reads_store_snapshot(tmp_path: Path) -> None:
    """The degree map is built from the store's compiled-wiki snapshot.

    Fails against the old file-based implementation, which returned ``None``
    because ``.kompend/last_wiki.json`` is never written.
    """
    _seed_wiki(tmp_path)
    assert load_degree_map(tmp_path) == {"a": 1, "b": 1}


def test_load_degree_map_absent_store_is_none(tmp_path: Path) -> None:
    assert load_degree_map(tmp_path) is None


def test_run_full_lint_flow_succeeds_on_seeded_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The flow reaches its body (no bogus "No compiled wiki found") when the
    store holds a snapshot. Phases are stubbed so this tests the gate, not lint rules.
    """
    _seed_wiki(tmp_path)
    monkeypatch.setattr("kompend.lint.flow._make_lint_agent", lambda cfg: (None, None))
    monkeypatch.setattr("kompend.lint.flow._plan", lambda *args, **kwargs: [])
    result = run_full_lint_flow(VaultPaths(tmp_path), types.SimpleNamespace(raw={}), show_progress=False, json_output=True)
    assert isinstance(result, LintReportPayload)


def test_no_fix_formats_check_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--no-fix must not rewrite markdown during the format step."""
    _seed_wiki(tmp_path)
    calls: list[dict[str, object]] = []
    monkeypatch.setattr("kompend.lint.flow._make_lint_agent", lambda cfg: (None, None))
    monkeypatch.setattr(
        "kompend.lint.flow._plan",
        lambda *args, **kwargs: [LintPlanStep(name=LintStep.FORMAT, weight=1, items=1)],
    )
    monkeypatch.setattr("kompend.lint.flow.resolve_rumdl_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        "kompend.lint.flow.format_output",
        lambda *args, **kwargs: calls.append(kwargs) or [],
    )
    cfg = types.SimpleNamespace(
        raw={},
        kompend=types.SimpleNamespace(
            compile=types.SimpleNamespace(
                output=types.SimpleNamespace(flavor="gfm", rumdl_config=None),
            ),
        ),
    )
    run_full_lint_flow(VaultPaths(tmp_path), cfg, fix=False, show_progress=False, json_output=True)
    assert calls == [{"flavor": "gfm", "rumdl_config": None, "extra_files": None, "check_only": True}]


def _seed_wiki(base_dir: Path) -> None:
    wiki = CompiledWiki(
        nodes=[
            WikiNode(id="a", title="A", content="a", node_type=NodeType.CONCEPT),
            WikiNode(id="b", title="B", content="b", node_type=NodeType.CONCEPT),
        ],
        edges=[{"source": "a", "target": "b", "type": "related"}],
        toc=[],
    )
    write_wiki_cache(wiki, base_dir)


def test_run_full_lint_flow_raises_without_wiki(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        run_full_lint_flow(VaultPaths(tmp_path), types.SimpleNamespace(raw={}), show_progress=False, json_output=True)

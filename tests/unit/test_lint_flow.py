"""Regression: lint consumers read the compiled wiki from the vault store.

Previously ``run_full_lint_flow`` gated on ``.kompend/last_wiki.json`` existing, and
``_load_degree_map`` parsed that file — but nothing writes it since the store
migration, so ``kompend lint all`` raised "No compiled wiki found" even after a
successful compile, and the gap degree map was permanently empty. These tests
seed a wiki snapshot through the real writer and assert the store path is used.
"""

from __future__ import annotations

import re
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from kompend.cli.workflow.post_compile import run_post_compile_lint
from kompend.core.cache.wiki import write_wiki_cache
from kompend.core.config._configs import LlmDataFormat
from kompend.core.models import CompiledWiki, WikiNode
from kompend.core.models.enums import NodeType
from kompend.core.paths import VaultPaths
from kompend.lint.base import BaseLintRule, LintReport, LintResult, LintRuleOutcome, Severity
from kompend.lint.details import LintField
from kompend.lint.flow import LintPlanStep, LintStep, _merge_results, _plan, run_full_lint_flow
from kompend.lint.gap_analysis import load_degree_map
from kompend.lint.llm_rules import LLM_RULE_BY_NAME
from kompend.lint.runner import LintReportPayload, LintRunner
from kompend.lint.structural import RULE_BY_NAME, STRUCTURAL_RULES, DuplicateReferencesRule, RumdlRule

_ORPHAN_MSG = "attachment foo.pdf belongs to no live source"


class TestMergeResults:
    """knox-a8lo's second line of defence: the merge drops exact duplicates."""

    def test_exact_duplicates_merge_and_the_first_occurrence_wins(self) -> None:
        first = _orphan_finding()
        duplicate = _orphan_finding()
        other = _orphan_finding("bar.pdf belongs to no live source")
        unique, raw = _merge_results(LintReport(results=[first, other]), LintReport(results=[duplicate]))
        assert raw == 3
        assert unique == [first, other]
        assert unique[0] is first

    def test_details_key_order_does_not_split_a_duplicate(self) -> None:
        a = LintResult(
            rule="broken-wikilinks",
            outcome=LintRuleOutcome.FAIL,
            severity=Severity.ERROR,
            message="m",
            page_id="n1",
            details={LintField.TARGET: "x", LintField.ALIAS_OF: "y"},
        )
        b = LintResult(
            rule="broken-wikilinks",
            outcome=LintRuleOutcome.FAIL,
            severity=Severity.ERROR,
            message="m",
            page_id="n1",
            details={LintField.ALIAS_OF: "y", LintField.TARGET: "x"},
        )
        unique, raw = _merge_results(LintReport(results=[a]), LintReport(results=[b]))
        assert raw == 2
        assert unique == [a]

    def test_a_difference_anywhere_keeps_both(self) -> None:
        variants = [
            _orphan_finding(),
            _orphan_finding(page_id="n2"),
            LintResult(rule="orphan-attachments", outcome=LintRuleOutcome.FAIL, severity=Severity.ERROR, message=_ORPHAN_MSG),
        ]
        unique, raw = _merge_results(LintReport(results=variants), None)
        assert raw == 3
        assert unique == variants

    def test_absent_passes_merge_to_nothing(self) -> None:
        assert _merge_results(None, None) == ([], 0)


class _FakeTask:
    def __init__(self, total: float | None) -> None:
        self.total = total


class _FakeProgress:
    """Records every bar mutation so the tick contract is observable."""

    def __init__(self) -> None:
        self.tasks: dict[int, _FakeTask] = {}
        self.updates: list[dict[str, Any]] = []
        self.refreshes = 0
        self.starts = 0
        self._next = 0

    def start(self) -> None:
        self.starts += 1

    def add_task(self, description: str, total: float | None = None) -> int:
        self._next += 1
        self.tasks[self._next] = _FakeTask(total)
        return self._next

    def update(self, task_id: int, **fields: Any) -> None:
        self.updates.append(dict(fields))
        if fields.get("total") is not None:
            self.tasks[task_id].total = fields["total"]

    def refresh(self) -> None:
        self.refreshes += 1

    def stop(self) -> None:
        pass


class _ProgressReportingRule(BaseLintRule):
    name = "progress-reporting"
    description = "test rule that reports item progress"

    def check(self, wiki: CompiledWiki, *, sources_dir: str | None = None) -> list[LintResult]:
        self.report_progress(1, 2)
        self.report_progress(2, 2)
        return []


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


def test_run_full_lint_flow_raises_without_wiki(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        run_full_lint_flow(VaultPaths(tmp_path), types.SimpleNamespace(raw={}), show_progress=False, json_output=True)


def test_full_flow_runs_each_structural_rule_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """knox-a8lo: the SEMANTIC pass re-ran every structural rule.

    ``_resolve_rules`` extended STRUCTURAL_RULES before appending the LLM
    rules, so a ``rules=None, enable_llm=True`` pass repeated the deterministic
    one: every finding twice (807 duplicates on one vault), the structural work
    twice, and the health score computed over the inflated count. With the passes
    scoped, each structural rule's ``check()`` runs exactly once even though the
    plan carries a SEMANTIC step.
    """
    _seed_wiki(tmp_path)
    monkeypatch.setattr("kompend.lint.flow._make_lint_agent", lambda cfg: (None, None))
    monkeypatch.setattr(
        "kompend.lint.flow._plan",
        lambda *args, **kwargs: [
            LintPlanStep(name=LintStep.CHECK, weight=1, items=2),
            LintPlanStep(name=LintStep.SEMANTIC, weight=100, items=2),
        ],
    )
    counts: dict[str, int] = {}

    def make_spy(rule_cls: type, orig: Callable[..., list[LintResult]]) -> Callable[..., list[LintResult]]:
        def spy(self: Any, wiki: CompiledWiki, *, sources_dir: str | None = None) -> list[LintResult]:
            counts[rule_cls.__name__] = counts.get(rule_cls.__name__, 0) + 1
            return orig(self, wiki, sources_dir=sources_dir)

        return spy

    for cls in {type(rule) for rule in STRUCTURAL_RULES} | {RumdlRule, DuplicateReferencesRule}:
        monkeypatch.setattr(cls, "check", make_spy(cls, cls.check))

    payload = run_full_lint_flow(VaultPaths(tmp_path), _cfg_stub(), fix=False, show_progress=False, json_output=True)

    assert counts, "no structural rule ran"
    assert set(counts.values()) == {1}, counts
    # The semantic pass ran (the LLM rules reported their no-agent SKIP) ...
    assert any(r.rule in LLM_RULE_BY_NAME for r in payload.results)
    # ... and with the passes scoped, nothing had to be merged away.
    assert payload.raw_findings == len(payload.results)


def _orphan_finding(message: str = _ORPHAN_MSG, *, page_id: str = "") -> LintResult:
    return LintResult(rule="orphan-attachments", outcome=LintRuleOutcome.FAIL, severity=Severity.WARNING, message=message, page_id=page_id)


def test_full_flow_progress_renders_once_per_transition(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """knox-6ut8: every bar update is paired with exactly one refresh and the
    renders follow the step transitions - a long step cannot emit timer frames.
    """
    _seed_wiki(tmp_path)
    monkeypatch.setattr("kompend.lint.flow._make_lint_agent", lambda cfg: (None, None))
    monkeypatch.setattr(
        "kompend.lint.flow._plan",
        lambda *args, **kwargs: [
            LintPlanStep(name=LintStep.CHECK, weight=1, items=2),
            LintPlanStep(name=LintStep.SEMANTIC, weight=100, items=2),
        ],
    )
    fake = _FakeProgress()
    monkeypatch.setattr("kompend.lint.flow._build_progress", lambda: fake)
    run_full_lint_flow(VaultPaths(tmp_path), _cfg_stub(), fix=False, show_progress=True, json_output=True)
    descriptions = [update.get("description") for update in fake.updates]
    assert descriptions == ["lint [check]", "lint [check] done", "lint [semantic]", "lint [semantic] done", "lint complete"]
    assert fake.refreshes == len(fake.updates)
    assert fake.starts == 1, "the progress display must be started or rich renders nothing"


def test_full_flow_progress_ticks_per_semantic_rule_and_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A long semantic pass ticks per LLM rule and per page, not only per step."""
    _seed_wiki(tmp_path)
    monkeypatch.setattr("kompend.lint.flow._make_lint_agent", lambda cfg: (types.SimpleNamespace(usage=None), "test/model"))
    monkeypatch.setattr(
        "kompend.lint.flow._plan",
        lambda *args, **kwargs: [LintPlanStep(name=LintStep.SEMANTIC, weight=100, items=4)],
    )
    seen: dict[str, object] = {}

    def _run_pass(wiki: Any, vp: Any, cfg: Any, **kwargs: Any) -> tuple[LintReport, float]:
        seen.update(kwargs)
        kwargs["on_rule"]("clarity-score", 1, 2)
        kwargs["on_item"]("clarity-score", 3, 4)
        return LintReport(results=[]), 0.0

    monkeypatch.setattr("kompend.lint.flow._run_pass", _run_pass)
    fake = _FakeProgress()
    monkeypatch.setattr("kompend.lint.flow._build_progress", lambda: fake)
    run_full_lint_flow(VaultPaths(tmp_path), _cfg_stub(), fix=False, show_progress=True, json_output=True)

    assert seen["on_rule"] is not None
    assert seen["on_item"] is not None
    descriptions = [update.get("description") for update in fake.updates]
    assert "lint [semantic: clarity-score] (1/2)" in descriptions
    assert "lint [semantic: clarity-score] 3/4" in descriptions
    assert fake.refreshes == len(fake.updates)
    assert fake.starts == 1


def test_plan_counts_real_wiki_nodes_not_node_asterisk_files(tmp_path: Path) -> None:
    """Vault pages are slug-named; the old node_*.md rglob always fell back to 1."""
    _seed_wiki(tmp_path)
    plan = _plan(VaultPaths(tmp_path), None, object(), node_count=7)
    by_name = {step.name: step for step in plan}
    assert by_name[LintStep.CHECK].items == 7
    assert by_name[LintStep.SEMANTIC].items == 7
    fallback = _plan(VaultPaths(tmp_path), None, None)
    assert {step.name for step in fallback} == {LintStep.CHECK, LintStep.FORMAT, LintStep.GAPS}


def test_runner_hands_the_item_callback_to_the_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(RULE_BY_NAME, "progress-reporting", _ProgressReportingRule)
    seen: list[tuple[str, int, int]] = []
    LintRunner(rules=["progress-reporting"]).run(
        CompiledWiki(nodes=[], edges=[], toc=[]),
        on_item=lambda name, current, total: seen.append((name, current, total)),
    )
    assert seen == [("progress-reporting", 1, 2), ("progress-reporting", 2, 2)]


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


def _cfg_stub() -> Any:
    """The config surface the flow reads on a CHECK+SEMANTIC-only plan."""
    return types.SimpleNamespace(
        raw={},
        kompend=types.SimpleNamespace(
            lint=types.SimpleNamespace(fuzzy_threshold=0.8, llm_timeout=300.0, model=None),
            compile=types.SimpleNamespace(
                output=types.SimpleNamespace(rumdl_config=None),
                llm=types.SimpleNamespace(
                    data_format=LlmDataFormat.JSON,
                    batch_failure_threshold_ratio=0.5,
                    batch_failure_threshold_min=3,
                    default_model=None,
                ),
            ),
        ),
    )


def test_quiet_post_compile_lint_output_is_bounded(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """knox-6ut8: a QUIET run states the verdict once - M findings do not
    produce M lines; the summary and the report pointer stay.
    """
    wiki = CompiledWiki(
        nodes=[
            WikiNode(
                id="a",
                title="A",
                content="See [[missing-one]], [[missing-two]], [[missing-three]], [[missing-four]] and [[missing-five]].",
                node_type=NodeType.CONCEPT,
            ),
            WikiNode(id="b", title="B", content="Back to [[a]].", node_type=NodeType.CONCEPT),
        ],
        edges=[],
        toc=[],
    )
    run_post_compile_lint(wiki, tmp_path / "sources", base_dir=tmp_path)
    out = capsys.readouterr().out
    lines = [line for line in out.splitlines() if line.strip()]
    assert "Lint:" in out
    match = re.search(r"(\d+) fail", out)
    assert match is not None
    assert int(match.group(1)) >= 5
    assert 0 < len(lines) < 20

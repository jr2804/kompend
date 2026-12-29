"""Unit tests for kompend lint rules."""

from __future__ import annotations

import ast
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from kompend.agents.lint import LintRuleAgent
from kompend.agents.remediate import RemediationAgent
from kompend.agents.types import RemediationDeps, RemediationPageResult
from kompend.compilation.schema import Concept, Entity
from kompend.compilation.two_phase import Extraction
from kompend.core.config import DisplayConfig, OutputConfig
from kompend.core.config._configs import LlmDataFormat
from kompend.core.config.rumdl import _shipped_hash, resolve_rumdl_config
from kompend.core.models import CompiledWiki, WikiNode
from kompend.core.models.enums import MetadataField, NodeType
from kompend.core.models.metadata import meta_dict, meta_str
from kompend.core.paths import ATTACHMENTS_DIR_NAME, KOMP_DIR, VaultPaths
from kompend.core.pipeline.state import SourceState, TierState, TierStateStore
from kompend.core.utils.exceptions import LLMOutputError, LLMTransientError
from kompend.lint import _remediation_gaps as gaps_module
from kompend.lint.base import BaseLintRule, LintReport, LintResult, LintRuleOutcome, RemediationStatus, Severity
from kompend.lint.details import LintField
from kompend.lint.flow import CHECK_STEP_RULES, persist_lint_fixes
from kompend.lint.history import LintRunOptions, entry_from_report, report_from_dict
from kompend.lint.llm_rules import (
    LLM_RULE_BY_NAME,
    Contradiction,
    ContradictionOutput,
    CoverageGap,
    CoverageGapOutput,
    CoverageGapRule,
)
from kompend.lint.remediation import remediate
from kompend.lint.runner import LintRunner, _build_report, report_to_json, report_to_payload, report_to_text
from kompend.lint.structural import (
    RULE_BY_NAME,
    STRUCTURAL_RULES,
    BrokenWikilinksRule,
    DuplicateTitleRule,
    EmptyPageRule,
    HeadingSkipRule,
    ImageEmbedRule,
    KompendReferenceRule,
    MissingFrontmatterRule,
    OrphanAttachmentsRule,
    OrphanPageRule,
    RumdlFinding,
    RumdlRule,
    SourceNotFoundRule,
    StalePageRule,
)
from kompend.lint.structural.markdown import _EXCLUDED_ROOT_DIRS, _RUMDL_FINDINGS
from kompend.output import make_markdown_writer, vault_writer_options

# ── Rule 1: broken-wikilinks ────────────────────────────────────────────


class TestBrokenWikilinksRule:
    def test_clean_wiki_passes(self) -> None:
        nodes = [
            _make_node("n1", "Alpha", "Link to [[Beta]]"),
            _make_node("n2", "Beta", "Link to [[Alpha]]"),
        ]
        wiki = _make_wiki(nodes)
        rule = BrokenWikilinksRule()
        results = rule.check(wiki)
        assert all(r.outcome == LintRuleOutcome.PASS for r in results)

    def test_broken_link_detected(self) -> None:
        node = _make_node("n1", "Alpha", "See [[Missing Page]] for details")
        wiki = _make_wiki([node])
        rule = BrokenWikilinksRule()
        results = rule.check(wiki)
        failures = [r for r in results if r.outcome == LintRuleOutcome.FAIL]
        assert len(failures) == 1
        assert failures[0].details["target"] == "Missing Page"

    def test_fix_removes_broken_link(self) -> None:
        node = _make_node("n1", "Alpha", "See [[Missing]] here")
        wiki = _make_wiki([node])
        rule = BrokenWikilinksRule()
        results = rule.check(wiki)
        failures = [r for r in results if r.outcome == LintRuleOutcome.FAIL]
        fixed = rule.fix(wiki, failures)
        assert all(r.fix_applied for r in fixed)
        assert "[[Missing]]" not in node.content
        assert "Missing" in node.content

    def test_fix_rewrites_alias_link_to_resolved_path(self) -> None:
        """Alias-resolvable links are rewritten to real markdown links, not stripped."""
        node = _make_node("n1", "Alpha", "See [[POLQA (Perceptual Objective Listening Quality Analysis)|the standard]] for details")
        target = _make_node("polqa", "POLQA (Perceptual Objective Listening Quality Assessment)", "Body", metadata={})
        # Use the actual page id 'polqa' as alias target.
        wiki = _make_wiki([node, target])
        rule = BrokenWikilinksRule()
        results = rule.check(wiki)
        failures = [r for r in results if r.outcome == LintRuleOutcome.FAIL]
        assert len(failures) == 1
        assert failures[0].details.get("alias_of") == "polqa"
        fixed = rule.fix(wiki, failures)
        assert all(r.fix_applied for r in fixed)
        assert "[[POLQA" not in node.content
        assert "[the standard](concepts/polqa.md)" in node.content

    def test_multiple_broken_links(self) -> None:
        node = _make_node("n1", "Alpha", "[[A]] and [[B]] and [[C]]")
        wiki = _make_wiki([node])
        rule = BrokenWikilinksRule()
        results = rule.check(wiki)
        failures = [r for r in results if r.outcome == LintRuleOutcome.FAIL]
        assert len(failures) == 3

    def test_empty_wiki_passes(self) -> None:
        wiki = _make_wiki([])
        rule = BrokenWikilinksRule()
        results = rule.check(wiki)
        assert all(r.outcome == LintRuleOutcome.PASS for r in results)

    def test_no_links_in_content(self) -> None:
        node = _make_node("n1", "Alpha", "No links here, just text.")
        wiki = _make_wiki([node])
        rule = BrokenWikilinksRule()
        results = rule.check(wiki)
        assert all(r.outcome == LintRuleOutcome.PASS for r in results)

    def test_image_embeds_not_flagged(self) -> None:
        """Correct ``![[img.png]]`` and wrong ``[[img.png]]`` are not broken page links."""
        node = _make_node("n1", "Alpha", "See ![[diagram.png]] and [[photo.jpg]]")
        wiki = _make_wiki([node])
        rule = BrokenWikilinksRule()
        results = rule.check(wiki)
        assert all(r.outcome == LintRuleOutcome.PASS for r in results)

    def test_acronym_alias_resolves(self) -> None:
        """``[[PESQ]]`` resolves to the page whose title starts with ``PESQ (``."""
        node = _make_node(
            "n1",
            "Alpha",
            "See [[PESQ]] for details",
        )
        target = _make_node(
            "pesq-...",
            "PESQ (Perceptual Evaluation of Speech Quality)",
            "Definition of PESQ",
        )
        wiki = _make_wiki([node, target])
        rule = BrokenWikilinksRule()
        results = rule.check(wiki)
        assert all(r.outcome == LintRuleOutcome.PASS for r in results)

    def test_slug_resolves(self) -> None:
        """``[[some-kebab-slug]]`` resolves directly to that page id."""
        node = _make_node("n1", "Alpha", "See [[some-kebab-slug]] here")
        target = _make_node("some-kebab-slug", "Some Page", "Body")
        wiki = _make_wiki([node, target])
        rule = BrokenWikilinksRule()
        results = rule.check(wiki)
        assert all(r.outcome == LintRuleOutcome.PASS for r in results)

    def test_near_alias_marked_as_alias(self) -> None:
        """A wikilink that doesn't exactly match but is a clear substring
        of an existing page is reported as broken *and* tagged with
        ``alias_of`` so gap analysis can recommend the right fix.
        """
        node = _make_node(
            "n1",
            "Alpha",
            "Implementation in [[P.863]]-based tools",
        )
        target = _make_node(
            "p863-eval",
            "Full-scale database (P.863 evaluation)",
            "Definition",
        )
        wiki = _make_wiki([node, target])
        rule = BrokenWikilinksRule()
        results = rule.check(wiki)
        failures = [r for r in results if r.outcome == LintRuleOutcome.FAIL]
        assert len(failures) == 1
        assert failures[0].details["target"] == "P.863"
        assert failures[0].details.get("alias_of") == "p863-eval"

    def test_genuine_missing_topic_has_no_alias(self) -> None:
        """A wikilink to a topic with no nearby existing page fails at ERROR
        severity (no helpful alias marker) — gap analysis will recommend
        adding a source.
        """
        node = _make_node("n1", "Alpha", "See [[No Such Topic XYZ]] here")
        wiki = _make_wiki([node])
        rule = BrokenWikilinksRule()
        results = rule.check(wiki)
        failures = [r for r in results if r.outcome == LintRuleOutcome.FAIL]
        assert len(failures) == 1
        # Genuinely missing → no alias suggestion (alias_of absent) +
        # ERROR severity so the user notices.
        assert "alias_of" not in failures[0].details
        assert failures[0].severity == Severity.ERROR
        assert "Broken wikilink" in failures[0].message


# ── Rule 1b: image-embed ─────────────────────────────────────────────────


class TestImageEmbedRule:
    def test_detects_missing_embed_prefix(self) -> None:
        node = _make_node("n1", "Alpha", "See [[diagram.png]] here")
        wiki = _make_wiki([node])
        rule = ImageEmbedRule()
        results = rule.check(wiki)
        failures = [r for r in results if r.outcome == LintRuleOutcome.FAIL]
        assert len(failures) == 1
        assert failures[0].details["target"] == "diagram.png"

    def test_correct_embed_passes(self) -> None:
        node = _make_node("n1", "Alpha", "See ![[diagram.png]] here")
        wiki = _make_wiki([node])
        rule = ImageEmbedRule()
        results = rule.check(wiki)
        assert all(r.outcome == LintRuleOutcome.PASS for r in results)

    def test_fix_adds_embed_prefix(self) -> None:
        node = _make_node("n1", "Alpha", "See [[diagram.png]] and [[chart.svg]]")
        wiki = _make_wiki([node])
        rule = ImageEmbedRule()
        failures = [r for r in rule.check(wiki) if r.outcome == LintRuleOutcome.FAIL]
        fixed = rule.fix(wiki, failures)
        assert all(r.fix_applied for r in fixed)
        assert node.content == "See ![[diagram.png]] and ![[chart.svg]]"

    def test_fix_does_not_touch_correct_embeds(self) -> None:
        node = _make_node("n1", "Alpha", "Already ![[ok.png]] here")
        wiki = _make_wiki([node])
        rule = ImageEmbedRule()
        results = rule.check(wiki)
        assert all(r.outcome == LintRuleOutcome.PASS for r in results)
        assert "![[ok.png]]" in node.content


class TestKompendReferenceRule:
    def test_detects_kompend_links(self) -> None:
        node = _make_node("n1", "Alpha", "See ![fig](.kompend/cache/images/f.png) and [x](../../.kompend/cache/y.json)")
        wiki = _make_wiki([node])
        rule = KompendReferenceRule()
        results = rule.check(wiki)
        failures = [r for r in results if r.outcome == LintRuleOutcome.FAIL]
        assert len(failures) == 2
        assert all(r.rule == "kompend-reference" for r in failures)

    def test_detects_kompend_image_metadata(self) -> None:
        node = _make_node("n1", "Alpha", "Body")
        node.metadata["images"] = [{"path": ".kompend/cache/images/f.png", "caption": "", "element_type": "image"}]
        wiki = _make_wiki([node])
        rule = KompendReferenceRule()
        failures = [r for r in rule.check(wiki) if r.outcome == LintRuleOutcome.FAIL]
        assert len(failures) == 1
        assert failures[0].details["target"].endswith("f.png")

    def test_portable_links_pass(self) -> None:
        node = _make_node("n1", "Alpha", "![fig](../attachments/report/f.png) and [ Concepts](concepts/c.md)")
        wiki = _make_wiki([node])
        rule = KompendReferenceRule()
        results = rule.check(wiki)
        assert all(r.outcome == LintRuleOutcome.PASS for r in results)


# ── Rule 2: missing-frontmatter ─────────────────────────────────────────


class TestMissingFrontmatterRule:
    def test_page_with_frontmatter_passes(self) -> None:
        node = _make_node("n1", "Alpha", "Content", frontmatter={"title": "Alpha"})
        wiki = _make_wiki([node])
        rule = MissingFrontmatterRule()
        results = rule.check(wiki)
        assert all(r.outcome == LintRuleOutcome.PASS for r in results)

    def test_page_without_frontmatter_fails(self) -> None:
        node = _make_node("n1", "Alpha", "Content")
        wiki = _make_wiki([node])
        rule = MissingFrontmatterRule()
        results = rule.check(wiki)
        failures = [r for r in results if r.outcome == LintRuleOutcome.FAIL]
        assert len(failures) == 1
        assert "title" in failures[0].details["missing_fields"]

    def test_fix_adds_title(self) -> None:
        node = _make_node("n1", "Alpha", "Content")
        wiki = _make_wiki([node])
        rule = MissingFrontmatterRule()
        results = rule.check(wiki)
        failures = [r for r in results if r.outcome == LintRuleOutcome.FAIL]
        rule.fix(wiki, failures)
        assert meta_str(meta_dict(node.metadata.get("frontmatter")).get("title")) == "Alpha"

    def test_empty_wiki_passes(self) -> None:
        wiki = CompiledWiki(nodes=[], edges=[], toc=[])
        rule = MissingFrontmatterRule()
        results = rule.check(wiki)
        failures = [r for r in results if r.outcome == LintRuleOutcome.FAIL]
        assert len(failures) == 0


# ── Rule 3: orphan-page ─────────────────────────────────────────────────


class TestOrphanPageRule:
    def test_linked_pages_pass(self) -> None:
        nodes = [
            _make_node("n1", "Alpha", "See [[Beta]]"),
            _make_node("n2", "Beta", "See [[Alpha]]"),
        ]
        wiki = _make_wiki(nodes)
        rule = OrphanPageRule()
        results = rule.check(wiki)
        assert all(r.outcome == LintRuleOutcome.PASS for r in results)

    def test_orphan_detected(self) -> None:
        nodes = [
            _make_node("n1", "Alpha", "Content of Alpha"),
            _make_node("n2", "Beta", "Content of Beta"),
            _make_node("n3", "Gamma", "See [[Alpha]]"),
        ]
        wiki = _make_wiki(nodes)
        rule = OrphanPageRule()
        results = rule.check(wiki)
        failures = [r for r in results if r.outcome == LintRuleOutcome.FAIL]
        # Beta has no incoming links, Gamma also has no incoming links
        assert any(r.page_id == "n2" for r in failures)

    def test_single_page_wiki_no_orphans(self) -> None:
        wiki = _make_wiki([_make_node("n1", "Alpha", "Content")])
        rule = OrphanPageRule()
        results = rule.check(wiki)
        # Single page => orphans are meaningless, should pass or be empty
        failures = [r for r in results if r.outcome == LintRuleOutcome.FAIL]
        assert len(failures) == 0

    def test_cannot_fix(self) -> None:
        rule = OrphanPageRule()
        results = [LintResult(rule="orphan-page", outcome=LintRuleOutcome.FAIL)]
        fixed = rule.fix(_make_wiki(), results)
        assert not any(r.fix_applied for r in fixed)


# ── Rule 4: duplicate-title ─────────────────────────────────────────────


class TestDuplicateTitleRule:
    def test_unique_titles_pass(self) -> None:
        nodes = [
            _make_node("n1", "Alpha", "Content"),
            _make_node("n2", "Beta", "Content"),
        ]
        wiki = _make_wiki(nodes)
        rule = DuplicateTitleRule()
        results = rule.check(wiki)
        assert all(r.outcome == LintRuleOutcome.PASS for r in results)

    def test_duplicate_detected(self) -> None:
        nodes = [
            _make_node("n1", "Alpha", "Content A"),
            _make_node("n2", "Alpha", "Content B"),
        ]
        wiki = _make_wiki(nodes)
        rule = DuplicateTitleRule()
        results = rule.check(wiki)
        failures = [r for r in results if r.outcome == LintRuleOutcome.FAIL]
        assert len(failures) == 2

    def test_case_insensitive(self) -> None:
        nodes = [
            _make_node("n1", "Alpha", "Content"),
            _make_node("n2", "alpha", "Content"),
        ]
        wiki = _make_wiki(nodes)
        rule = DuplicateTitleRule()
        results = rule.check(wiki)
        failures = [r for r in results if r.outcome == LintRuleOutcome.FAIL]
        assert len(failures) == 2

    def test_cannot_fix(self) -> None:
        rule = DuplicateTitleRule()
        results = [LintResult(rule="duplicate-title", outcome=LintRuleOutcome.FAIL)]
        fixed = rule.fix(_make_wiki(), results)
        assert not any(r.fix_applied for r in fixed)


# ── Rule 5: empty-page ──────────────────────────────────────────────────


class TestEmptyPageRule:
    def test_page_with_content_passes(self) -> None:
        wiki = _make_wiki([_make_node("n1", "Alpha", "Has content")])
        rule = EmptyPageRule()
        results = rule.check(wiki)
        assert all(r.outcome == LintRuleOutcome.PASS for r in results)

    def test_empty_page_detected(self) -> None:
        wiki = _make_wiki([_make_node("n1", "Alpha", "")])
        rule = EmptyPageRule()
        results = rule.check(wiki)
        failures = [r for r in results if r.outcome == LintRuleOutcome.FAIL]
        assert len(failures) == 1

    def test_whitespace_only_detected(self) -> None:
        wiki = _make_wiki([_make_node("n1", "Alpha", "   \n  ")])
        rule = EmptyPageRule()
        results = rule.check(wiki)
        failures = [r for r in results if r.outcome == LintRuleOutcome.FAIL]
        assert len(failures) == 1

    def test_none_content_detected(self) -> None:
        node = WikiNode(id="n1", title="Alpha", content="", node_type=NodeType.SECTION)
        wiki = _make_wiki([node])
        rule = EmptyPageRule()
        results = rule.check(wiki)
        failures = [r for r in results if r.outcome == LintRuleOutcome.FAIL]
        assert len(failures) == 1


# ── Rule 6: heading-skip ────────────────────────────────────────────────


class TestHeadingSkipRule:
    def test_sequential_headings_pass(self) -> None:
        content = "# Title\n## Section\n### Subsection"
        wiki = _make_wiki([_make_node("n1", "Alpha", content)])
        rule = HeadingSkipRule()
        results = rule.check(wiki)
        assert all(r.outcome == LintRuleOutcome.PASS for r in results)

    def test_heading_skip_detected(self) -> None:
        content = "# Title\n### Skipped h2"
        wiki = _make_wiki([_make_node("n1", "Alpha", content)])
        rule = HeadingSkipRule()
        results = rule.check(wiki)
        failures = [r for r in results if r.outcome == LintRuleOutcome.FAIL]
        assert len(failures) == 1
        assert failures[0].details.get(LintField.START) == 1
        assert failures[0].details.get(LintField.STOP) == 3

    def test_no_headings_passes(self) -> None:
        wiki = _make_wiki([_make_node("n1", "Alpha", "No headings here")])
        rule = HeadingSkipRule()
        results = rule.check(wiki)
        assert all(r.outcome == LintRuleOutcome.PASS for r in results)

    def test_decreasing_levels_ok(self) -> None:
        content = "### Deep\n## Back up\n# Top"
        wiki = _make_wiki([_make_node("n1", "Alpha", content)])
        rule = HeadingSkipRule()
        results = rule.check(wiki)
        failures = [r for r in results if r.outcome == LintRuleOutcome.FAIL]
        assert len(failures) == 0


# ── Rule 7: stale-page ──────────────────────────────────────────────────


class TestStalePageRule:
    def test_no_sources_dir_passes_with_no_memory(self) -> None:
        wiki = _make_wiki([_make_node("n1", "Alpha", "Content")])
        rule = StalePageRule()
        results = rule.check(wiki)
        assert all(r.outcome == LintRuleOutcome.PASS for r in results)

    def test_nonexistent_sources_dir_passes_with_no_memory(self, tmp_path: Any) -> None:
        wiki = _make_wiki([_make_node("n1", "Alpha", "Content")])
        rule = StalePageRule()
        results = rule.check(wiki, sources_dir=str(tmp_path / "nonexistent"))
        assert all(r.outcome == LintRuleOutcome.PASS for r in results)

    def test_source_file_not_found(self, tmp_path: Any) -> None:
        node = _make_node("n1", "Alpha", "Content", metadata={"source_file": "missing.pdf"})
        wiki = _make_wiki([node])
        rule = StalePageRule()
        results = rule.check(wiki, sources_dir=str(tmp_path))
        failures = [r for r in results if r.outcome == LintRuleOutcome.FAIL]
        assert len(failures) == 1
        assert failures[0].details.get(LintField.SOURCE_FILE) == Path("missing.pdf"), "the finding names a file as a Path"

    def test_source_file_exists_passes(self, tmp_path: Any) -> None:
        (tmp_path / "exists.pdf").write_text("pdf content")
        node = _make_node("n1", "Alpha", "Content", metadata={"source_file": "exists.pdf"})
        wiki = _make_wiki([node])
        rule = StalePageRule()
        results = rule.check(wiki, sources_dir=str(tmp_path))
        assert all(r.outcome == LintRuleOutcome.PASS for r in results)

    def test_superseded_node_flagged(self) -> None:
        node = _make_node("n1", "Old Page", "Content")
        wiki = _make_wiki([node])
        wiki.metadata["memory"] = {"superseded": ["n1"]}
        rule = StalePageRule()
        results = rule.check(wiki)
        failures = [r for r in results if r.outcome == LintRuleOutcome.FAIL]
        assert len(failures) == 1
        assert failures[0].details.get("reason") == "superseded"

    def test_decayed_node_flagged(self) -> None:
        node = _make_node("n1", "Stale Page", "Content")
        wiki = _make_wiki([node])
        wiki.metadata["memory"] = {"stale": ["n1"]}
        rule = StalePageRule()
        results = rule.check(wiki)
        failures = [r for r in results if r.outcome == LintRuleOutcome.FAIL]
        assert len(failures) == 1
        assert failures[0].details.get("reason") == "decayed"
        assert failures[0].severity.value == "info"


# ── Rule 8: source-not-found ────────────────────────────────────────────


class TestSourceNotFoundRule:
    def test_no_sources_dir_skips(self) -> None:
        wiki = _make_wiki([_make_node("n1", "Alpha", "Content", source_chunks=["chunk_1"])])
        rule = SourceNotFoundRule()
        results = rule.check(wiki)
        assert all(r.outcome == LintRuleOutcome.SKIP for r in results)

    def test_missing_source_detected(self, tmp_path: Any) -> None:
        node = _make_node(
            "n1",
            "Alpha",
            "Content",
            source_chunks=["chunk_1"],
            metadata={"source_file": "gone.pdf"},
        )
        wiki = _make_wiki([node])
        rule = SourceNotFoundRule()
        results = rule.check(wiki, sources_dir=str(tmp_path))
        failures = [r for r in results if r.outcome == LintRuleOutcome.FAIL]
        assert len(failures) == 1
        assert failures[0].details.get(LintField.SOURCE_FILE) == Path("gone.pdf")


# ── LintRunner ───────────────────────────────────────────────────────────


class TestLintRunner:
    def test_default_runs_all_structural(self) -> None:
        wiki = _make_wiki([_make_node(frontmatter={"title": "Test"})])
        runner = LintRunner()
        report = runner.run(wiki)
        # Orphan-page produces no results for a single-page wiki (orphans meaningless)
        rule_names = {r.rule for r in report.results}
        assert len(rule_names) >= 7  # orphan-page may not produce a result for 1 page

    def test_specific_rules_only(self) -> None:
        wiki = _make_wiki([_make_node()])
        runner = LintRunner(rules=["broken-wikilinks"])
        report = runner.run(wiki)
        rule_names = {r.rule for r in report.results}
        assert rule_names == {"broken-wikilinks"}

    def test_unknown_rule_warning(self) -> None:
        wiki = _make_wiki([_make_node()])
        runner = LintRunner(rules=["nonexistent-rule"])
        report = runner.run(wiki)
        # Should produce no results since the rule doesn't exist
        assert len(report.results) == 0

    def test_fix_mode(self) -> None:
        node = _make_node(content="[[Missing]]")
        wiki = _make_wiki([node])
        runner = LintRunner(rules=["broken-wikilinks"], fix=True)
        report = runner.run(wiki)
        fixed = [r for r in report.results if r.fix_applied]
        assert len(fixed) >= 1

    def test_health_score_calculation(self) -> None:
        wiki = _make_wiki([_make_node(frontmatter={"title": "Test"})])
        runner = LintRunner(rules=["empty-page"])
        report = runner.run(wiki)
        assert report.health_score > 0

    def test_empty_wiki(self) -> None:
        wiki = _make_wiki([])
        runner = LintRunner()
        report = runner.run(wiki)
        assert report.health_score > 0

    def test_llm_rules_skip_without_client(self) -> None:
        wiki = _make_wiki([_make_node()])
        runner = LintRunner(rules=["clarity-score"])
        report = runner.run(wiki)
        assert all(r.outcome == LintRuleOutcome.SKIP for r in report.results)


class _MixedOutcomeRule(BaseLintRule):
    """One passing and one failing finding — a fix must keep both."""

    name = "mixed-outcome"
    description = "test rule"

    def check(self, wiki: CompiledWiki, *, sources_dir: str | None = None) -> list[LintResult]:
        return [
            LintResult(rule=self.name, outcome=LintRuleOutcome.PASS, message="nothing to fix"),
            LintResult(rule=self.name, outcome=LintRuleOutcome.FAIL, message="broken link", page_id="n1"),
        ]

    def fix(self, wiki: CompiledWiki, results: list[LintResult], *, sources_dir: str | None = None) -> list[LintResult]:
        for result in results:
            result.fix_applied = True
        return list(results)


class _DroppingRule(_MixedOutcomeRule):
    """A rule that loses a finding while fixing — the runner must not lose it too."""

    name = "dropping-rule"

    def fix(self, wiki: CompiledWiki, results: list[LintResult], *, sources_dir: str | None = None) -> list[LintResult]:
        return []


class _SourcesDirRule(_MixedOutcomeRule):
    """A rule that records the directory the runner handed it."""

    name = "sources-dir-rule"
    seen: ClassVar[list[str | None]] = []

    def fix(self, wiki: CompiledWiki, results: list[LintResult], *, sources_dir: str | None = None) -> list[LintResult]:
        type(self).seen.append(sources_dir)
        return list(results)


class TestLintRunnerFixResults:
    """A fix must not drop the results the rule did not fix."""

    def test_the_passing_result_survives_the_fix(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(RULE_BY_NAME, "mixed-outcome", _MixedOutcomeRule)
        wiki = _make_wiki([_make_node()])
        report = LintRunner(rules=["mixed-outcome"], fix=True).run(wiki)
        assert report.passes == 1
        # A FAIL with fix_applied is resolved: counted in `fixed`, not `failures`.
        assert report.failures == 0
        assert report.fixed == 1
        assert report.total_checks == 2
        # The counts must add up - the health score is computed over them.
        assert report.passes + report.skips + report.failures + report.fixed == report.total_checks

    def test_the_fixed_finding_is_reported_as_fixed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(RULE_BY_NAME, "mixed-outcome", _MixedOutcomeRule)
        wiki = _make_wiki([_make_node()])
        report = LintRunner(rules=["mixed-outcome"], fix=True).run(wiki)
        failed = [r for r in report.results if r.outcome == LintRuleOutcome.FAIL]
        assert [r.fix_applied for r in failed] == [True]

    def test_a_rule_that_drops_a_finding_keeps_it_and_says_so(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.setitem(RULE_BY_NAME, "dropping-rule", _DroppingRule)
        wiki = _make_wiki([_make_node()])
        with caplog.at_level(logging.ERROR, logger="kompend.lint.runner"):
            report = LintRunner(rules=["dropping-rule"], fix=True).run(wiki)
        assert report.total_checks == 2
        assert report.failures == 1
        errors = [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR]
        assert any("dropping-rule" in message for message in errors)

    def test_the_fix_sees_the_directory_the_scan_saw(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """A fix acts on the vault the scan looked at — not a remembered one."""
        monkeypatch.setitem(RULE_BY_NAME, "sources-dir-rule", _SourcesDirRule)
        _SourcesDirRule.seen.clear()
        wiki = _make_wiki([_make_node()])
        runner = LintRunner(rules=["sources-dir-rule"], fix=True, sources_dir=str(tmp_path / "sources"))
        runner.run(wiki)
        assert _SourcesDirRule.seen == [str(tmp_path / "sources")]


# ── Report formatting ───────────────────────────────────────────────────


class TestReportFormatting:
    def test_json_output_is_valid_json(self) -> None:
        wiki = _make_wiki([_make_node(frontmatter={"title": "Test"})])
        runner = LintRunner(rules=["broken-wikilinks"])
        report = runner.run(wiki)
        output = report_to_json(report)
        data = json.loads(output)
        assert "health_score" in data
        assert "results" in data

    def test_text_output_includes_score(self) -> None:
        wiki = _make_wiki([_make_node(frontmatter={"title": "Test"})])
        runner = LintRunner(rules=["broken-wikilinks"])
        report = runner.run(wiki)
        text = report_to_text(report)
        assert "Health Score" in text

    def test_json_structure(self) -> None:
        wiki = _make_wiki([_make_node()])
        runner = LintRunner(rules=["empty-page"])
        report = runner.run(wiki)
        output = report_to_json(report)
        data = json.loads(output)
        for result in data["results"]:
            assert "rule" in result
            assert "outcome" in result
            assert "severity" in result


# ── entry_from_report (history serialization) ───────────────────────────
class TestEntryFromReport:
    def test_entry_from_report_survives_uncomputed_summary(self) -> None:
        """Regression: flow.py builds a LintReport without summary fields and
        passes it to entry_from_report -> report_to_payload, which must not crash
        (previously the narrow base.LintReport had no health_score:
        AttributeError) and must keep defaults.
        """
        entry = entry_from_report(
            LintReport(
                results=[
                    LintResult(
                        rule="broken-wikilinks",
                        outcome=LintRuleOutcome.FAIL,
                        message="m",
                        page_id="n1",
                    )
                ],
            ),
            duration_seconds=0.0,
            options=LintRunOptions(context="check", fix=False),
            config={},
            node_count=1,
        )
        report = entry.report
        assert report.health_score == 0.0  # no crash: field exists
        assert report.total_checks == 0  # summary defaults when not computed
        assert report.results[0].rule == "broken-wikilinks"
        assert report.results[0].outcome == "fail"

    def test_report_payload_round_trips_every_field(self) -> None:
        """report_to_payload -> report_from_dict keeps severity and fix_applied.

        Both used to be lost on the way back from history, because the
        deserializer built a narrower finding type that has neither.
        """
        report = LintReport(
            results=[
                LintResult(
                    rule="broken-wikilinks",
                    outcome=LintRuleOutcome.FAIL,
                    severity=Severity.ERROR,
                    message="m",
                    page_id="n1",
                    fix_applied=True,
                    details={LintField.TARGET: "x"},
                )
            ],
            total_checks=1,
            failures=0,
            fixed=1,
            health_score=100.0,
            raw_findings=2,
        )

        data = report_to_payload(report)
        assert data.results[0].outcome == "fail"
        assert data.results[0].severity == "error"
        assert data.results[0].fix_applied is True
        assert data.fixed == 1
        assert data.raw_findings == 2

        restored = report_from_dict(data)
        assert restored.total_checks == 1
        assert restored.failures == 0
        assert restored.fixed == 1
        assert restored.raw_findings == 2
        assert restored.results[0] == report.results[0]

    def test_raw_findings_reads_as_zero_for_a_row_that_lacks_it(self) -> None:
        """A lint_runs row written before raw_findings existed must parse."""
        legacy = report_to_payload(LintReport(results=[])).model_dump(mode="json")
        del legacy["raw_findings"]
        assert report_from_dict(legacy).raw_findings == 0

    def test_fixed_reads_as_zero_for_a_row_that_lacks_it(self) -> None:
        """A lint_runs row written before fixed existed must parse."""
        legacy = report_to_payload(LintReport(results=[])).model_dump(mode="json")
        del legacy["fixed"]
        assert report_from_dict(legacy).fixed == 0


# ── _build_report ────────────────────────────────────────────────────────


class TestBuildReport:
    def test_raw_findings_defaults_to_the_result_count(self) -> None:
        """A single-pass report saw every finding it holds - nothing merged."""
        report = _build_report([LintResult(rule="a", outcome=LintRuleOutcome.PASS)])
        assert report.raw_findings == 1

    def test_all_pass_100_score(self) -> None:
        results = [
            LintResult(rule="a", outcome=LintRuleOutcome.PASS),
            LintResult(rule="b", outcome=LintRuleOutcome.PASS),
        ]
        report = _build_report(results)
        assert report.health_score == 100.0
        assert report.passes == 2

    def test_half_fail_weighted_score(self) -> None:
        # 1 PASS + 1 FAIL(WARNING): penalty=2, max_possible=2*3=6 → 1-2/6=66.7
        results = [
            LintResult(rule="a", outcome=LintRuleOutcome.PASS),
            LintResult(rule="b", outcome=LintRuleOutcome.FAIL, severity=Severity.WARNING),
        ]
        report = _build_report(results)
        assert report.health_score == 66.7
        assert report.failures == 1

    def test_fixed_finding_counts_as_resolved_not_failed(self) -> None:
        """A fixed FAIL costs no penalty and is not counted in failures."""
        results = [
            LintResult(rule="a", outcome=LintRuleOutcome.PASS),
            LintResult(rule="b", outcome=LintRuleOutcome.FAIL, severity=Severity.ERROR, fix_applied=True),
        ]
        report = _build_report(results)
        assert report.failures == 0
        assert report.fixed == 1
        assert report.passes == 1
        assert report.total_checks == 2
        assert report.health_score == 100.0

    def test_open_and_fixed_failures_split(self) -> None:
        results = [
            LintResult(rule="a", outcome=LintRuleOutcome.FAIL, severity=Severity.WARNING),
            LintResult(rule="b", outcome=LintRuleOutcome.FAIL, severity=Severity.WARNING, fix_applied=True),
        ]
        report = _build_report(results)
        assert report.failures == 1
        assert report.fixed == 1
        assert report.total_checks == 2
        # Only the open WARNING costs 2 of max_possible 6 -> 66.7.
        assert report.health_score == 66.7

    def test_empty_results(self) -> None:
        report = _build_report([])
        assert report.health_score == 0.0


# ── Edge cases from task requirements ────────────────────────────────────


class TestRumdlRule:
    """Filesystem-based rule — uses real tmp vaults, real rumdl subprocess."""

    def test_checks_wiki_and_notes_but_not_sources(self, tmp_path: Path) -> None:
        base = self._vault(tmp_path)
        # Sources file with issues — must never be reported.
        (base / "sources" / "s.md").write_text("# Bad\n\n## X\n\n## X\n", encoding="utf-8")
        # Wiki output page with issues.
        (base / "wiki" / "page.md").write_text("# Bad\n\n## Y\n\n## Y\n", encoding="utf-8")
        # Self-written note with issues.
        (base / "note.md").write_text("# Bad\n\n## Z\n\n## Z\n", encoding="utf-8")

        results = RumdlRule().check(_make_wiki([]), sources_dir=str(base / "sources"))
        failures = [r for r in results if r.outcome == LintRuleOutcome.FAIL]
        checked_files = {r.details.get(LintField.MARKDOWN_FILE) for r in failures}
        named = [f for f in checked_files if f is not None]
        assert len(named) == len(failures), "every finding names the file it came from"
        assert all(f.is_absolute() is False for f in named), "a persisted finding keeps a vault-relative path"
        assert all("sources" not in f.parts for f in named)
        assert any(f.name == "page.md" for f in named)
        assert any(f.name == "note.md" for f in named)
        assert all(r.details.get(LintField.RUMDL_RULE) for r in failures)

    def test_clean_vault_passes(self, tmp_path: Path) -> None:
        base = self._vault(tmp_path)
        (base / "wiki" / "ok.md").write_text("# Ok\n\n## One\n\n### Two\n", encoding="utf-8")
        results = RumdlRule().check(_make_wiki([]), sources_dir=str(base / "sources"))
        assert all(r.outcome == LintRuleOutcome.PASS for r in results)

    def test_excluded_folders_come_from_the_path_author(self, tmp_path: Path) -> None:
        """The excluded vault folders are the canonical names, not local copies.

        The scan skips tool state and user attachments. Spelling those names
        here made a rename in :mod:`kompend.core.paths` silently start checking
        (and, on ``--fix``, rewriting) tool state. The filter must read the
        authority, and must still exclude exactly those two folders.
        """
        assert frozenset({KOMP_DIR, ATTACHMENTS_DIR_NAME}) == _EXCLUDED_ROOT_DIRS

        base = self._vault(tmp_path)
        (base / KOMP_DIR / "state.md").write_text("# State\n", encoding="utf-8")
        (base / ATTACHMENTS_DIR_NAME).mkdir()
        (base / ATTACHMENTS_DIR_NAME / "note.md").write_text("# Note\n", encoding="utf-8")
        (base / "notes").mkdir()
        (base / "notes" / "kept.md").write_text("# Kept\n", encoding="utf-8")

        files = {Path(p).name for p in RumdlRule._md_files(str(base / "sources"))}
        assert files == {"kept.md"}

    def test_fix_reformats_self_written_note(self, tmp_path: Path) -> None:
        base = self._vault(tmp_path)
        note = base / "note.md"
        # MD012 (multiple trailing blank lines) is auto-fixable; MD024 is not.
        note.write_text("# Note\n\nText.\n\n\n\n", encoding="utf-8")
        rule = RumdlRule()
        results = rule.check(_make_wiki([]), sources_dir=str(base / "sources"))
        fixable = [r for r in results if r.outcome == LintRuleOutcome.FAIL and r.details.get(LintField.FIXABLE)]
        assert fixable, "expected at least one fixable finding"
        fixed = rule.fix(_make_wiki([]), results, sources_dir=str(base / "sources"))
        assert all(r.fix_applied for r in fixed if r.details.get(LintField.FIXABLE))
        assert note.read_text(encoding="utf-8").endswith("Text.\n")

    def test_skips_when_rumdl_missing(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        base = self._vault(tmp_path)
        monkeypatch.setattr("kompend.lint.structural.markdown.shutil.which", lambda _: None)
        results = RumdlRule().check(_make_wiki([]), sources_dir=str(base / "sources"))
        assert all(r.outcome == LintRuleOutcome.SKIP for r in results)

    def test_skips_without_sources_dir(self) -> None:
        results = RumdlRule().check(_make_wiki([]), sources_dir=None)
        assert all(r.outcome == LintRuleOutcome.SKIP for r in results)

    def test_config_forwarded_to_rumdl(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """compile.output.rumdl_config is passed as --config to rumdl."""
        captured: list[list[str]] = []

        def fake_run_rumdl(exe: str, cmd: list[str]) -> list[dict]:
            captured.append(cmd)
            return []

        monkeypatch.setattr(RumdlRule, "_run_rumdl", staticmethod(fake_run_rumdl))
        base = self._vault(tmp_path)
        (base / "note.md").write_text("# Note\n", encoding="utf-8")
        cfg_file = base / ".rumdl.toml"
        results = RumdlRule(rumdl_config=cfg_file).check(_make_wiki([]), sources_dir=str(base / "sources"))
        assert all(r.outcome == LintRuleOutcome.PASS for r in results)
        assert captured
        assert "--config" in captured[0]
        assert str(cfg_file) in captured[0]

    def test_shipped_default_allows_anchor_html_but_flags_div(self, tmp_path: Path) -> None:
        """The shipped config allows <a id> anchors but still flags other inline HTML."""
        base = self._vault(tmp_path)
        page = base / "wiki" / "references.md"
        page.write_text('# References\n\n## One\n\n<a id="ref-a"></a>Entry\n', encoding="utf-8")
        cfg = resolve_rumdl_config(base)
        clean = RumdlRule(rumdl_config=cfg).check(_make_wiki([]), sources_dir=str(base / "sources"))
        assert not [r for r in clean if r.outcome == LintRuleOutcome.FAIL and r.details.get(LintField.RUMDL_RULE) == "MD033"]

        page.write_text('# References\n\n## One\n\n<a id="ref-a"></a>Entry\n\n<div>bad</div>\n', encoding="utf-8")
        noisy = RumdlRule(rumdl_config=cfg).check(_make_wiki([]), sources_dir=str(base / "sources"))
        md033 = [r for r in noisy if r.outcome == LintRuleOutcome.FAIL and r.details.get(LintField.RUMDL_RULE) == "MD033"]
        assert len(md033) == 1
        assert "div" in md033[0].message.lower()

    def test_shipped_default_guards_footnote_ordering(self, tmp_path: Path) -> None:
        """MD067 stays enabled in the shipped config for out-of-order footnotes."""
        base = self._vault(tmp_path)
        (base / "wiki" / "notes.md").write_text(
            "# Notes\n\n## One\n\nSee [^b] first and [^a] second.\n\n[^a]: A\n\n[^b]: B\n",
            encoding="utf-8",
        )
        cfg = resolve_rumdl_config(base)
        results = RumdlRule(rumdl_config=cfg).check(_make_wiki([]), sources_dir=str(base / "sources"))
        md067 = [r for r in results if r.outcome == LintRuleOutcome.FAIL and r.details.get(LintField.RUMDL_RULE) == "MD067"]
        assert md067, "the shipped default must keep the footnote ordering check enabled"

    def _vault(self, tmp_path: Path) -> Path:
        (tmp_path / "sources").mkdir()
        (tmp_path / "wiki").mkdir()
        (tmp_path / ".kompend").mkdir()
        return tmp_path


class TestRumdlFindings:
    """The rumdl JSON boundary validates through pydantic, not bare dicts."""

    def test_validate_json_ignores_unknown_keys(self) -> None:
        (finding,) = _RUMDL_FINDINGS.validate_json(
            '[{"file": "a.md", "line": 3, "rule": "MD001", "message": "m", "severity": "error", "fixable": true, "future_key": 1}]'
        )
        assert finding.file == "a.md"
        assert finding.line == 3
        assert finding.fixable is True

    def test_validate_json_rejects_wrong_shape(self) -> None:
        with pytest.raises(ValidationError):
            _RUMDL_FINDINGS.validate_json('[{"line": {"nested": true}}]')

    def test_run_rumdl_returns_empty_on_malformed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "kompend.lint.structural.markdown.subprocess.run",
            lambda *a, **k: SimpleNamespace(stdout="not json"),
        )
        assert RumdlRule._run_rumdl("rumdl", ["check"]) == []

    def test_run_rumdl_returns_empty_on_wrong_shape(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "kompend.lint.structural.markdown.subprocess.run",
            lambda *a, **k: SimpleNamespace(stdout='[{"line": {"nested": true}}]'),
        )
        assert RumdlRule._run_rumdl("rumdl", ["check"]) == []

    def test_to_result_reads_model_attributes(self, tmp_path: Path) -> None:
        base = tmp_path
        (base / "wiki").mkdir()
        result = RumdlRule()._to_result(
            RumdlFinding(file=str(base / "wiki" / "a.md"), line=3, column=1, rule="MD001", message="m", severity="error", fixable=True),
            base,
        )
        assert result.outcome == LintRuleOutcome.FAIL
        assert result.details.get(LintField.MARKDOWN_FILE) == Path("wiki/a.md"), "rumdl echoes an absolute path; the finding keeps a vault-relative one"
        assert result.details.get(LintField.FIXABLE) is True
        assert result.details.get(LintField.RUMDL_RULE) == "MD001"


class TestEdgeCases:
    def test_single_page_all_violations(self) -> None:
        """A single page with broken links, no frontmatter, empty content."""
        node = _make_node("n1", "Alpha", "[[Missing]]\n### Skip")
        wiki = _make_wiki([node])
        runner = LintRunner(rules=["broken-wikilinks", "missing-frontmatter", "empty-page", "heading-skip"])
        report = runner.run(wiki)
        failures = [r for r in report.results if r.outcome == LintRuleOutcome.FAIL]
        # heading-skip: h1 missing before h3 — but "[[Missing]]\n### Skip" has no h1,
        # just h3. That's a skip from implicit level 0 to 3? Actually heading-skip
        # checks consecutive headings within a page. Only h3 exists, so no skip.
        # The 2 failures are: broken-wikilinks + missing-frontmatter. That's fine.
        assert len(failures) >= 2
        rule_names = {r.rule for r in failures}
        assert "broken-wikilinks" in rule_names
        assert "missing-frontmatter" in rule_names

    def test_empty_wiki_no_violations(self) -> None:
        """Empty wiki should find no violations."""
        wiki = CompiledWiki(nodes=[], edges=[], toc=[])
        runner = LintRunner()
        report = runner.run(wiki)
        failures = [r for r in report.results if r.outcome == LintRuleOutcome.FAIL]
        assert len(failures) == 0

    def test_structural_rules_registry_complete(self) -> None:
        """All structural rules should be registered.

        ``RumdlRule`` and ``DuplicateReferencesRule`` are NOT singletons —
        they are instantiated by ``LintRunner._resolve_rules`` with config
        values. The singleton list has 12 entries; ``RULE_BY_NAME`` maps all
        14 names.
        """
        assert len(STRUCTURAL_RULES) == 12
        expected = {
            "image-embed",
            "broken-wikilinks",
            "kompend-reference",
            "missing-frontmatter",
            "orphan-page",
            "duplicate-title",
            "empty-page",
            "heading-skip",
            "stale-page",
            "source-not-found",
            "orphan-attachments",
            "unreferenced-attachments",
            "rumdl",
            "duplicate-references",
        }
        assert set(RULE_BY_NAME.keys()) == expected

    def test_check_step_rules_derive_from_registry(self) -> None:
        """``CHECK_STEP_RULES`` is the structural registry plus duplicate-references.

        Pins the derivation, not a literal copy: the ``check`` step runs
        every structural rule except ``rumdl`` (the separate ``format``
        step), and ``duplicate-references`` is appended by ``flow.py``.
        """
        assert [rule.name for rule in STRUCTURAL_RULES] + ["duplicate-references"] == CHECK_STEP_RULES
        assert "rumdl" not in CHECK_STEP_RULES

    def test_golden_health_score_and_counts(self) -> None:
        """Behaviour tripwire: a fixed synthetic wiki scores identically.

        Runs the full structural registry (no LLM, no rumdl, no vault on
        disk) and pins the aggregate numbers. Any split or move of the
        rule code that changes what a rule reports must update these
        numbers deliberately, never silently.
        """
        alpha = _make_node("a", "Alpha", "# Alpha\n\nSee [[Beta]] and [[Ghost]].\n\n### Skipped level\n\n[[img.png]] bad embed.\n")
        beta = _make_node("b", "beta", "# Beta\n\nBack to [[alpha]].\n")
        runner = LintRunner(rules=[rule.name for rule in STRUCTURAL_RULES])
        report = runner.run(_make_wiki([alpha, beta]))
        assert report.total_checks == 13
        assert report.failures == 5
        assert report.fixed == 0
        assert report.passes == 5
        assert report.skips == 3
        assert report.health_score == 71.8


class TestPassScoping:
    """knox-a8lo: the semantic pass must not re-run the structural rules."""

    def test_without_rules_and_without_llm_the_structural_registry_runs(self) -> None:
        wiki = _make_wiki([_make_node()])
        rule_names = {r.rule for r in LintRunner().run(wiki).results}
        assert rule_names
        assert not rule_names & set(LLM_RULE_BY_NAME)

    def test_without_rules_and_with_llm_only_llm_rules_run(self) -> None:
        wiki = _make_wiki([_make_node()])
        rule_names = {r.rule for r in LintRunner(enable_llm=True).run(wiki).results}
        assert rule_names == set(LLM_RULE_BY_NAME)

    def test_explicit_rules_are_never_reshaped(self) -> None:
        wiki = _make_wiki([_make_node()])
        runner = LintRunner(rules=["broken-wikilinks"], enable_llm=True)
        rule_names = {r.rule for r in runner.run(wiki).results}
        assert rule_names == set(LLM_RULE_BY_NAME) | {"broken-wikilinks"}


class TestContradictionDetectionRule:
    def test_skips_without_client(self) -> None:
        wiki = _make_wiki([_make_node("n1", "A", "x"), _make_node("n2", "B", "y")])
        runner = LintRunner(rules=["contradiction-detection"])
        report = runner.run(wiki)
        assert all(r.outcome == LintRuleOutcome.SKIP for r in report.results)

    def test_passes_with_single_page(self) -> None:
        wiki = _make_wiki([_make_node("n1", "A", "x")])
        runner = LintRunner(rules=["contradiction-detection"], lint_agent=_mock_llm_client(ContradictionOutput(contradictions=[])))
        report = runner.run(wiki)
        assert any(r.outcome == LintRuleOutcome.PASS and "at least two pages" in r.message for r in report.results)

    def test_reports_contradictions(self) -> None:
        wiki = _make_wiki(
            [
                _make_node("n1", "Page A", "The sky is blue."),
                _make_node("n2", "Page B", "The sky is green."),
            ]
        )
        client = _mock_llm_client(
            ContradictionOutput(
                contradictions=[
                    Contradiction(
                        page_a="Page A",
                        page_b="Page B",
                        claim_a="The sky is blue.",
                        claim_b="The sky is green.",
                        explanation="Colors differ",
                        confidence=0.9,
                    )
                ]
            )
        )
        runner = LintRunner(rules=["contradiction-detection"], lint_agent=client)
        report = runner.run(wiki)
        failures = [r for r in report.results if r.outcome == LintRuleOutcome.FAIL]
        assert len(failures) == 1
        assert failures[0].page_id == "n1"
        assert failures[0].severity == Severity.ERROR
        assert failures[0].details["page_b_id"] == "n2"

    def test_passes_when_none_found(self) -> None:
        wiki = _make_wiki([_make_node("n1", "A", "x"), _make_node("n2", "B", "y")])
        runner = LintRunner(rules=["contradiction-detection"], lint_agent=_mock_llm_client(ContradictionOutput(contradictions=[])))
        report = runner.run(wiki)
        assert any(r.outcome == LintRuleOutcome.PASS and "No contradictions detected" in r.message for r in report.results)

    def test_handles_llm_failure(self) -> None:
        wiki = _make_wiki([_make_node("n1", "A", "x"), _make_node("n2", "B", "y")])
        client = _mock_llm_client(ContradictionOutput(contradictions=[]))
        runner = LintRunner(rules=["contradiction-detection"], lint_agent=client)
        report = runner.run(wiki)
        assert not any(r.outcome == LintRuleOutcome.SKIP for r in report.results)

    def test_dedup_identical_pairs(self) -> None:
        """LLM returning the same pair N times produces exactly one result."""
        wiki = _make_wiki(
            [
                _make_node("n1", "Page A", "Auditory models required."),
                _make_node("n2", "Page B", "No auditory models needed."),
            ]
        )
        contradiction = Contradiction(
            page_a="Page A",
            page_b="Page B",
            claim_a="uses auditory models",
            claim_b="avoids auditory models",
            explanation="Mutually exclusive methodology",
            confidence=0.95,
        )
        # LLM returns the same contradiction 5 times in one batch.
        client = _mock_llm_client(ContradictionOutput(contradictions=[contradiction] * 5))
        runner = LintRunner(rules=["contradiction-detection"], lint_agent=client)
        report = runner.run(wiki)
        failures = [r for r in report.results if r.outcome == LintRuleOutcome.FAIL]
        assert len(failures) == 1


class TestCoverageGapRemediation:
    """Coverage-gap remediation — concept vs entity lookup, priority."""

    def test_concept_match_generates_page(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setattr(
            gaps_module,
            "load_all_extractions",
            lambda b, s: {"doc1": Extraction(source="doc1", concepts=[Concept(name="Active Noise Control", definition="Noise reduction technique")])},
        )
        wiki = _make_wiki()
        actions = remediate(wiki, LintReport(results=[_gap_result("Active Noise Control")]), base_dir=tmp_path, agent=_mock_remediate_llm())
        applied = [a for a in actions if a.status == RemediationStatus.APPLIED]
        assert len(applied) == 1
        assert "Active Noise Control" in applied[0].description
        assert any(n.title == "Active Noise Control" for n in wiki.nodes)

    def test_entity_match_generates_page(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """Standard extracted as entity (not concept) should still generate a page."""
        monkeypatch.setattr(
            gaps_module,
            "load_all_extractions",
            lambda b, s: {
                "doc1": Extraction(
                    source="doc1",
                    entities=[Entity(name="ITU-T P.57", type="Standard", context="Telephone transmission quality")],
                )
            },
        )
        wiki = _make_wiki()
        actions = remediate(wiki, LintReport(results=[_gap_result("ITU-T P.57")]), base_dir=tmp_path, agent=_mock_remediate_llm())
        applied = [a for a in actions if a.status == RemediationStatus.APPLIED]
        assert len(applied) == 1
        assert "ITU-T P.57" in applied[0].description
        assert any(n.title == "ITU-T P.57" for n in wiki.nodes)

    def test_no_match_produces_no_action(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """Concepts without an extraction match are skipped (gaps shows recommendations)."""
        monkeypatch.setattr(
            gaps_module,
            "load_all_extractions",
            lambda b, s: {"doc1": Extraction(source="doc1")},
        )
        wiki = _make_wiki()
        actions = remediate(wiki, LintReport(results=[_gap_result("POLQA")]), base_dir=tmp_path, agent=_mock_remediate_llm())
        assert actions == []

    def test_concept_takes_priority_over_entity(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """When both a concept and entity exist for the same name, concept data is used."""
        monkeypatch.setattr(
            gaps_module,
            "load_all_extractions",
            lambda b, s: {
                "doc1": Extraction(
                    source="doc1",
                    concepts=[Concept(name="ERP", definition="Equalization-based acoustic metric")],
                    entities=[Entity(name="ERP", type="Metric", context="Entity-only context")],
                )
            },
        )
        wiki = _make_wiki()
        actions = remediate(wiki, LintReport(results=[_gap_result("ERP")]), base_dir=tmp_path, agent=_mock_remediate_llm())
        applied = [a for a in actions if a.status == RemediationStatus.APPLIED]
        assert len(applied) == 1
        assert "ERP" in applied[0].description

    def test_dry_run_skips_generation(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setattr(
            gaps_module,
            "load_all_extractions",
            lambda b, s: {"doc1": Extraction(source="doc1", concepts=[Concept(name="Echo Cancellation", definition="DSP technique")])},
        )
        wiki = _make_wiki()
        actions = remediate(
            wiki,
            LintReport(results=[_gap_result("Echo Cancellation")]),
            base_dir=tmp_path,
            agent=_mock_remediate_llm(),
            dry_run=True,
        )
        skipped = [a for a in actions if a.status == RemediationStatus.SKIPPED]
        assert len(skipped) == 1
        assert not any(n.title == "Echo Cancellation" for n in wiki.nodes)

    def test_existing_page_not_regenerated(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setattr(
            gaps_module,
            "load_all_extractions",
            lambda b, s: {"doc1": Extraction(source="doc1", concepts=[Concept(name="Existing", definition="Already there")])},
        )
        wiki = _make_wiki([_make_node("existing", "Existing", "pre-existing")])
        actions = remediate(wiki, LintReport(results=[_gap_result("Existing")]), base_dir=tmp_path, agent=_mock_remediate_llm())
        assert not actions

    def test_source_summary_seed_included_in_prompt(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """Per-source document summary is passed to the LLM prompt as seed material."""
        unique_summary = "SUMMARY_MARKER_ACTIVE_NOISE_CONTROL_DETAILS"
        monkeypatch.setattr(
            gaps_module,
            "load_all_extractions",
            lambda b, s: {
                "doc1": Extraction(
                    source="doc1",
                    summary=unique_summary,
                    concepts=[Concept(name="Active Noise Control", definition="Noise reduction technique")],
                )
            },
        )
        client = _mock_remediate_llm()
        wiki = _make_wiki()
        remediate(wiki, LintReport(results=[_gap_result("Active Noise Control")]), base_dir=tmp_path, agent=client)
        payload = "\n".join(client.fetched_payloads)
        assert unique_summary in payload

    def test_only_relevant_source_summary_included(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """Summary from a source not mentioning the concept is excluded."""
        monkeypatch.setattr(
            gaps_module,
            "load_all_extractions",
            lambda b, s: {
                "doc_relevant": Extraction(
                    source="doc_relevant",
                    summary="RELEVANT_SUMMARY_MARKER",
                    concepts=[Concept(name="ANC", definition="technique")],
                ),
                "doc_other": Extraction(
                    source="doc_other",
                    summary="UNRELATED_SUMMARY_MARKER",
                ),
            },
        )
        client = _mock_remediate_llm()
        wiki = _make_wiki()
        remediate(wiki, LintReport(results=[_gap_result("ANC")]), base_dir=tmp_path, agent=client)
        payload = "\n".join(client.fetched_payloads)
        assert "RELEVANT_SUMMARY_MARKER" in payload
        assert "UNRELATED_SUMMARY_MARKER" not in payload

    def test_generated_page_appears_once(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """A generated concept is not reported twice."""
        monkeypatch.setattr(
            gaps_module,
            "load_all_extractions",
            lambda b, s: {"doc1": Extraction(source="doc1", concepts=[Concept(name="POLQA", definition="Speech quality metric")])},
        )
        wiki = _make_wiki()
        actions = remediate(wiki, LintReport(results=[_gap_result("POLQA")]), base_dir=tmp_path, agent=_mock_remediate_llm())
        applied = [a for a in actions if a.status == RemediationStatus.APPLIED]
        assert len(applied) == 1

    def test_remediate_writes_md_file(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """Generated concept pages land in concepts/ with OKF frontmatter."""
        monkeypatch.setattr(
            gaps_module,
            "load_all_extractions",
            lambda b, s: {"doc1": Extraction(source="doc1", concepts=[Concept(name="Active Noise Control", definition="Noise reduction technique")])},
        )
        output_dir = tmp_path / "wiki"
        wiki = _make_wiki()
        remediate(
            wiki,
            LintReport(results=[_gap_result("Active Noise Control")]),
            base_dir=tmp_path,
            output_dir=output_dir,
            agent=_mock_remediate_llm(),
        )
        md = output_dir / "concepts" / "active-noise-control.md"
        assert md.exists()
        text = md.read_text(encoding="utf-8")
        assert "title: Active Noise Control" in text
        assert "type: Concept" in text

    def test_remediation_keeps_figure_links_portable(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """Rewriting the wiki must not undo the output writer's figure portability.

        The gap-remediation writer runs over every node; constructed without the
        vault root it cannot copy a figure into ``attachments/``, so the page
        keeps the cache path and the markdown-only invariant is broken by a
        lint pass.
        """
        monkeypatch.setattr(
            gaps_module,
            "load_all_extractions",
            lambda b, s: {"doc1": Extraction(source="doc1", concepts=[Concept(name="Active Noise Control", definition="Noise reduction technique")])},
        )
        image = tmp_path / KOMP_DIR / "cache" / "images" / "doc1__abc123.png"
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(b"png:doc1")
        node = _make_node(
            "polqa",
            "POLQA",
            "Speech quality metric.",
            metadata={
                "provenance": ["sources/doc1.pdf"],
                "images": [{"path": str(image), "source_file": "sources/doc1.pdf"}],
            },
        )
        output_dir = tmp_path / "wiki"

        remediate(
            _make_wiki([node]),
            LintReport(results=[_gap_result("Active Noise Control")]),
            base_dir=tmp_path,
            output_dir=output_dir,
            agent=_mock_remediate_llm(),
        )

        page = next(output_dir.rglob("polqa.md")).read_text(encoding="utf-8")
        assert KOMP_DIR not in page
        assert (tmp_path / ATTACHMENTS_DIR_NAME / "doc1" / image.name).is_file()

    def test_remediate_updates_index(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """index.md links the generated concept page after remediation."""
        monkeypatch.setattr(
            gaps_module,
            "load_all_extractions",
            lambda b, s: {"doc1": Extraction(source="doc1", concepts=[Concept(name="Active Noise Control", definition="Noise reduction technique")])},
        )
        output_dir = tmp_path / "wiki"
        wiki = _make_wiki()
        remediate(
            wiki,
            LintReport(results=[_gap_result("Active Noise Control")]),
            base_dir=tmp_path,
            output_dir=output_dir,
            agent=_mock_remediate_llm(),
        )
        index = (output_dir / "index.md").read_text(encoding="utf-8")
        assert "active-noise-control" in index

    def test_ghost_node_regenerated_not_skipped(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """A lint-remediation ghost node (no .md) is regenerated, not silently skipped."""
        monkeypatch.setattr(
            gaps_module,
            "load_all_extractions",
            lambda b, s: {"doc1": Extraction(source="doc1", concepts=[Concept(name="POLQA", definition="Speech quality metric")])},
        )
        ghost = _make_node("polqa", "POLQA", "stale", metadata={"source": "lint-remediation"})
        wiki = _make_wiki([ghost])
        output_dir = tmp_path / "wiki"
        actions = remediate(
            wiki,
            LintReport(results=[_gap_result("POLQA")]),
            base_dir=tmp_path,
            output_dir=output_dir,
            agent=_mock_remediate_llm("fresh content"),
        )
        applied = [a for a in actions if a.status == RemediationStatus.APPLIED]
        assert len(applied) == 1
        polqa_nodes = [n for n in wiki.nodes if n.id == "polqa"]
        assert len(polqa_nodes) == 1
        assert polqa_nodes[0].content == "fresh content"
        assert (output_dir / "concepts" / "polqa.md").exists()


class TestRemediationPreservesSurfaces:
    """Remediation writes its own pages, never the rest of the bundle."""

    def test_populated_references_page_survives_remediation_unchanged(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """A generated page must not rewrite references.md or untouched pages."""
        monkeypatch.setattr(
            gaps_module,
            "load_all_extractions",
            lambda b, s: {"doc1": Extraction(source="doc1", concepts=[Concept(name="Active Noise Control", definition="Noise reduction technique")])},
        )
        output_dir = tmp_path / "wiki"
        (output_dir / "concepts").mkdir(parents=True)
        references = output_dir / "references.md"
        references_text = '---\ntype: Reference\ntitle: References\n---\n\n# References\n\n<a id="ref-1"></a> Existing entry\n'
        references.write_text(references_text, encoding="utf-8")
        existing = output_dir / "concepts" / "existing.md"
        existing_text = "existing page kept verbatim\n"
        existing.write_text(existing_text, encoding="utf-8")
        existing_node = WikiNode(
            id="existing",
            title="Existing",
            content="existing original body",
            node_type=NodeType.CONCEPT,
            metadata={MetadataField.FRONTMATTER: {"title": "Existing"}},
        )
        wiki = _make_wiki([existing_node])

        remediate(
            wiki,
            LintReport(results=[_gap_result("Active Noise Control")]),
            base_dir=tmp_path,
            output_dir=output_dir,
            agent=_mock_remediate_llm(),
        )

        assert references.read_text(encoding="utf-8") == references_text
        assert existing.read_text(encoding="utf-8") == existing_text
        assert (output_dir / "concepts" / "active-noise-control.md").exists()
        assert "active-noise-control" in (output_dir / "index.md").read_text(encoding="utf-8")


class TestWriterConstructionGuards:
    """Every production MarkdownWriter vault construction carries resolved paths."""

    def test_writer_options_carry_the_resolved_references_path(self, tmp_path: Path) -> None:
        """The shared option builder passes VaultPaths' references and assets paths."""
        vp = VaultPaths(tmp_path)
        options = vault_writer_options(vp, output=OutputConfig(), display=DisplayConfig())
        assert options["references_file"] == vp.references_file
        assert options["assets_file"] == vp.assets_file
        assert options["base_dir"] == vp.base_dir

    def test_markdown_writer_constructions_never_drop_the_references_path(self) -> None:
        """AST guard: no production MarkdownWriter call omits the resolved path."""
        src_root = Path(__file__).resolve().parents[2] / "src" / "kompend"
        offenders: list[str] = []
        for path in sorted(src_root.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
                if name != "MarkdownWriter":
                    continue
                keywords = {kw.arg for kw in node.keywords}
                expanded = any(kw.arg is None for kw in node.keywords)
                if "references_file" not in keywords and not expanded:
                    offenders.append(f"{path.relative_to(src_root)}:{node.lineno}")
        assert not offenders, f"MarkdownWriter construction without resolved references path: {offenders}"


class TestPersistLintFixes:
    """Lint fixes land in the real vault bundle file, not node_<id>.md."""

    def test_wikilink_fix_changes_the_bundle_file(self, tmp_path: Path) -> None:
        """A broken-wikilink fix is re-rendered into concepts/<slug>.md."""
        vp = VaultPaths(tmp_path)
        wiki = _make_wiki(
            [
                WikiNode(
                    id="alpha",
                    title="Alpha",
                    content="See [[Missing Topic]] for details.",
                    node_type=NodeType.CONCEPT,
                    metadata={MetadataField.FRONTMATTER: {"title": "Alpha"}},
                ),
                WikiNode(
                    id="beta",
                    title="Beta",
                    content="Beta body.",
                    node_type=NodeType.CONCEPT,
                    metadata={MetadataField.FRONTMATTER: {"title": "Beta"}},
                ),
            ]
        )
        make_markdown_writer(vp, output=OutputConfig(), display=DisplayConfig()).write(wiki, vp.output_dir)
        alpha_file = vp.output_dir / "concepts" / "alpha.md"
        beta_file = vp.output_dir / "concepts" / "beta.md"
        assert "[[Missing Topic]]" in alpha_file.read_text(encoding="utf-8")
        beta_before = beta_file.read_bytes()

        rule = BrokenWikilinksRule()
        results = rule.check(wiki)
        failures = [r for r in results if r.outcome == LintRuleOutcome.FAIL]
        fixed = rule.fix(wiki, failures)
        fixed_ids = {r.page_id for r in fixed if r.fix_applied}
        assert fixed_ids == {"alpha"}

        updated = persist_lint_fixes(wiki, vp, page_ids=fixed_ids)

        assert updated == 1
        alpha_text = alpha_file.read_text(encoding="utf-8")
        assert "[[Missing Topic]]" not in alpha_text
        assert "Missing Topic" in alpha_text
        assert beta_file.read_bytes() == beta_before

    def test_missing_bundle_file_warns_naming_the_node(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A missing page file is a loud warning, never a silent no-op."""
        vp = VaultPaths(tmp_path)
        wiki = _make_wiki(
            [
                WikiNode(
                    id="ghost",
                    title="Ghost",
                    content="Ghost body.",
                    node_type=NodeType.CONCEPT,
                    metadata={MetadataField.FRONTMATTER: {"title": "Ghost"}},
                )
            ]
        )
        with caplog.at_level(logging.WARNING):
            updated = persist_lint_fixes(wiki, vp, page_ids={"ghost"})
        assert updated == 0
        assert any("ghost" in record.message for record in caplog.records)


class TestAgenticRemediation:
    """Agentic remediation agent: one multi-turn session for all gaps."""

    def test_agentic_one_session_for_all_gaps(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """A single agent.run() call should cover every matched gap."""
        monkeypatch.setattr(
            gaps_module,
            "load_all_extractions",
            lambda b, s: {
                "doc1": Extraction(
                    source="doc1",
                    concepts=[
                        Concept(name="Active Noise Control", definition="ANC"),
                        Concept(name="POLQA", definition="Speech quality"),
                    ],
                )
            },
        )
        agent = _mock_remediation(
            pages=[
                ("Active Noise Control", "# ANC\n..."),
                ("POLQA", "# POLQA\n..."),
            ]
        )
        wiki = _make_wiki([])
        output_dir = tmp_path / "wiki"
        actions = remediate(
            wiki,
            LintReport(
                results=[
                    _gap_result("Active Noise Control"),
                    _gap_result("POLQA"),
                ]
            ),
            base_dir=tmp_path,
            output_dir=output_dir,
            agent=agent,
        )
        # ONE call to agent.run() covers BOTH gaps (collapses N→1).
        assert agent.run.call_count == 1
        applied = [a for a in actions if a.status == RemediationStatus.APPLIED]
        assert {a.details["concept"] for a in applied} == {"Active Noise Control", "POLQA"}
        assert {n.id for n in wiki.nodes} == {"active-noise-control", "polqa"}
        assert (output_dir / "concepts" / "active-noise-control.md").exists()
        assert (output_dir / "concepts" / "polqa.md").exists()

    def test_agentic_records_unfixable(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """Gaps the agent declines land as SKIPPED with the agent's reason."""
        monkeypatch.setattr(
            gaps_module,
            "load_all_extractions",
            lambda b, s: {"doc1": Extraction(source="doc1", concepts=[Concept(name="Active Noise Control", definition="ANC")])},
        )
        agent = MagicMock(spec=RemediationAgent)

        def _run(deps: RemediationDeps) -> None:
            deps.gaps.mark_unfixable("Active Noise Control", "no usable source material")

        agent.run.side_effect = _run
        actions = remediate(
            _make_wiki([]),
            LintReport(results=[_gap_result("Active Noise Control")]),
            base_dir=tmp_path,
            agent=agent,
        )
        skipped = [a for a in actions if a.status == RemediationStatus.SKIPPED]
        assert len(skipped) == 1
        assert skipped[0].details["concept"] == "Active Noise Control"
        assert skipped[0].details["reason"] == "no usable source material"
        assert "unfixable" in skipped[0].category

    def test_agentic_run_failure_does_not_raise(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """An exception inside the agent is caught and surfaced as SKIPPED, not propagated."""
        monkeypatch.setattr(
            gaps_module,
            "load_all_extractions",
            lambda b, s: {"doc1": Extraction(source="doc1", concepts=[Concept(name="POLQA", definition="Speech quality")])},
        )
        agent = MagicMock(spec=RemediationAgent)
        agent.run.side_effect = RuntimeError("boom")
        actions = remediate(
            _make_wiki([]),
            LintReport(results=[_gap_result("POLQA")]),
            base_dir=tmp_path,
            agent=agent,
        )
        # No exception propagated; no applied actions either.
        assert [a for a in actions if a.status == RemediationStatus.APPLIED] == []


class TestCoverageGapRuleDedup:
    """Cross-batch dedup of semantically equivalent coverage gaps."""

    def test_dedup_payload_follows_the_configured_data_format(self) -> None:
        """A compact format reaches the model with its own syntax spec attached."""
        client = MagicMock()
        client.run.return_value = CoverageGapOutput(gaps=[CoverageGap(concept="A", reason="r")])
        rule = CoverageGapRule(agent=client, data_format=LlmDataFormat.TOON)

        rule._dedup_gaps([{"concept": "A", "reason": "r"}, {"concept": "B", "reason": "r"}])

        prompt = client.run.call_args[0][0].text
        assert "TOON" in prompt
        assert "Gaps to merge:" in prompt

    def test_dedup_merges_equivalent_concepts(self) -> None:
        wiki = _make_wiki([_make_node("n1", "A", "content"), _make_node("n2", "B", "content")])
        client = MagicMock()
        client.run.side_effect = [
            CoverageGapOutput(
                gaps=[
                    CoverageGap(concept="ETSI TS 103 558", reason="not discussed"),
                    CoverageGap(concept="ABLE Model", reason="never mentioned"),
                ]
            ),
            CoverageGapOutput(
                gaps=[
                    CoverageGap(concept="ETSI TS 103 558", reason="not discussed", aliases=["ABLE Model"]),
                ]
            ),
        ]
        runner = LintRunner(rules=["coverage-gap"], lint_agent=client)
        report = runner.run(wiki)
        fails = [r for r in report.results if r.outcome == LintRuleOutcome.FAIL]
        assert len(fails) == 1
        assert fails[0].details["concept"] == "ETSI TS 103 558"
        assert "ABLE Model" in fails[0].details["aliases"]

    def test_dedup_falls_back_on_error(self) -> None:
        wiki = _make_wiki([_make_node("n1", "A", "content"), _make_node("n2", "B", "content")])
        client = MagicMock()
        client.run.side_effect = [
            CoverageGapOutput(
                gaps=[
                    CoverageGap(concept="Concept A", reason="missing"),
                    CoverageGap(concept="Concept B", reason="absent"),
                ]
            ),
            Exception("LLM dedup failed"),
        ]
        runner = LintRunner(rules=["coverage-gap"], lint_agent=client)
        report = runner.run(wiki)
        fails = [r for r in report.results if r.outcome == LintRuleOutcome.FAIL]
        assert len(fails) == 2


class TestCoverageGapSuppression:
    """Deterministic suppression of gaps whose page already exists (cross-batch false positives)."""

    def test_existing_page_gap_suppressed(self) -> None:
        wiki = _make_wiki([_make_node("leap-model", "LEAP Model", "content about LEAP")])
        client = MagicMock()
        client.run.side_effect = [
            CoverageGapOutput(
                gaps=[
                    CoverageGap(concept="LEAP Model", reason="not discussed"),
                    CoverageGap(concept="Truly Missing", reason="absent"),
                ]
            ),
            CoverageGapOutput(
                gaps=[
                    CoverageGap(concept="LEAP Model", reason="not discussed"),
                    CoverageGap(concept="Truly Missing", reason="absent"),
                ]
            ),
        ]
        runner = LintRunner(rules=["coverage-gap"], lint_agent=client)
        report = runner.run(wiki)
        fails = [r for r in report.results if r.outcome == LintRuleOutcome.FAIL]
        assert len(fails) == 1
        assert fails[0].details["concept"] == "Truly Missing"


# ── rumdl config resolution ──────────────────────────────────────────────


class TestRumdlConfigResolution:
    """resolve_rumdl_config: default .kompend/rumdl.toml, materialization, overrides."""

    def test_default_materializes_kompend_rumdl_toml(self, tmp_path: Path) -> None:

        resolved = resolve_rumdl_config(tmp_path)
        assert resolved is not None
        assert resolved == tmp_path / ".kompend" / "rumdl.toml"
        assert resolved.exists()
        content = resolved.read_text(encoding="utf-8")
        assert 'disable = ["MD013"]' in content
        assert 'front-matter-title = ""' in content

    def test_existing_config_not_overwritten(self, tmp_path: Path) -> None:
        """A user-edited file WITH a current-hash marker is preserved as-is."""
        target = tmp_path / ".kompend" / "rumdl.toml"
        target.parent.mkdir(parents=True)
        # A user-edited file that already has the current hash marker is
        # treated as up-to-date; the user section is preserved untouched.
        user_section = "[MD013]\nline_length = 999\n"
        current_hash = _shipped_hash()
        target.write_text(
            f"# shipped default content\n# kompend-managed: {current_hash}\n{user_section}",
            encoding="utf-8",
        )

        resolve_rumdl_config(tmp_path)
        assert target.read_text(encoding="utf-8").endswith(user_section)

    def test_explicit_config_wins(self, tmp_path: Path) -> None:

        custom = tmp_path / "custom.toml"
        custom.write_text("", encoding="utf-8")
        assert resolve_rumdl_config(tmp_path, custom) == custom

    def test_relative_explicit_config_resolves_against_base_dir(self, tmp_path: Path) -> None:

        assert resolve_rumdl_config(tmp_path, ".kompend/rumdl.toml") == tmp_path / ".kompend" / "rumdl.toml"


class TestOrphanAttachmentsRule:
    def test_skip_without_compile_state(self, tmp_path: Any) -> None:
        base = tmp_path / "vault"
        (base / "sources").mkdir(parents=True)
        rule = OrphanAttachmentsRule()
        results = rule.check(_make_wiki([]), sources_dir=str(base / "sources"))
        assert results[0].outcome == LintRuleOutcome.SKIP

    def test_orphan_slug_flagged(self, tmp_path: Any) -> None:
        base, sources_dir = self._vault(tmp_path)
        ghost = base / "attachments" / "ghost-source"
        ghost.mkdir(parents=True)
        (ghost / "x.txt").write_text("data")
        rule = OrphanAttachmentsRule()
        results = rule.check(_make_wiki([]), sources_dir=sources_dir)
        failures = [r for r in results if r.outcome == LintRuleOutcome.FAIL]
        assert len(failures) == 1
        assert "attachments/ghost-source" in failures[0].message
        assert failures[0].details.get(LintField.FILES) == ["attachments/ghost-source/x.txt"]

    def test_live_slug_passes(self, tmp_path: Any) -> None:
        base, sources_dir = self._vault(tmp_path)
        slug_dir = base / "attachments" / "report"
        slug_dir.mkdir(parents=True)
        (slug_dir / "notes.txt").write_text("data")
        rule = OrphanAttachmentsRule()
        results = rule.check(_make_wiki([]), sources_dir=sources_dir)
        assert all(r.outcome == LintRuleOutcome.PASS for r in results)

    def test_no_attachments_dir_skips(self, tmp_path: Any) -> None:
        base, sources_dir = self._vault(tmp_path)
        rule = OrphanAttachmentsRule()
        results = rule.check(_make_wiki([]), sources_dir=sources_dir)
        assert results[0].outcome == LintRuleOutcome.SKIP

    def test_runner_includes_rule(self, tmp_path: Any) -> None:
        base, sources_dir = self._vault(tmp_path)
        ghost = base / "attachments" / "ghost-source"
        ghost.mkdir(parents=True)
        (ghost / "x.txt").write_text("data")
        runner = LintRunner(sources_dir=sources_dir, rules=["orphan-attachments"])
        report = runner.run(_make_wiki([]))
        failures = [r for r in report.results if r.outcome == LintRuleOutcome.FAIL]
        assert len(failures) == 1

    def _vault(self, tmp_path: Any) -> tuple[Path, str]:
        """Vault with one source + compile state; returns (base, sources_dir)."""
        base = tmp_path / "vault"
        (base / "sources").mkdir(parents=True)
        (base / "sources" / "report.pdf").write_bytes(b"%PDF fake")
        (base / ".kompend").mkdir()
        store = TierStateStore(base / ".kompend" / "compile_state.json")
        store.save(TierState(entries={"report": SourceState(stem="report", source_file="sources/report.pdf", content_hash="h")}))
        return base, str(base / "sources")


class TestLintCallFailure:
    """A failing rule call raises instead of disappearing.

    The old ``_call_agent`` returned ``None`` on failure, which turned a page
    without a result into a page that simply was not there — the report's
    denominator shrank and the health score went *up*. It now raises, so the
    rule records a SKIP against the unit it was working on.
    """

    def test_a_failed_call_raises_and_is_not_retried_here(self) -> None:
        client = MagicMock()
        client.timeout = 300.0
        client.run.side_effect = LLMTransientError("timeout")
        rule = CoverageGapRule(agent=client)

        with pytest.raises(LLMTransientError, match="timeout"):
            rule._call_agent("lint/coverage-gap-dedup.md.j2", result_type=CoverageGapOutput, gaps_data="[]")
        assert client.run.call_count == 1

    def test_no_agent_raises_instead_of_returning_none(self) -> None:
        rule = CoverageGapRule(agent=None)

        with pytest.raises(LLMOutputError, match="no LLM client"):
            rule._call_agent("lint/coverage-gap-dedup.md.j2", result_type=CoverageGapOutput, gaps_data="[]")

    def test_an_unexpected_return_type_raises(self) -> None:
        client = MagicMock()
        client.timeout = 300.0
        client.run.return_value = "not a coverage-gap payload"
        rule = CoverageGapRule(agent=client)

        with pytest.raises(LLMOutputError, match="expected CoverageGapOutput"):
            rule._call_agent("lint/coverage-gap-dedup.md.j2", result_type=CoverageGapOutput, gaps_data="[]")


def _mock_remediation(pages: list[tuple[str, str]] | None = None) -> MagicMock:
    """Mock RemediationAgent whose ``run`` populates ``deps.pages``."""
    agent = MagicMock(spec=RemediationAgent)
    pages = pages or []

    def _run(deps: RemediationDeps) -> None:
        for name, content in pages:
            deps.pages.append(RemediationPageResult(name=name, content=content))

    agent.run.side_effect = _run
    return agent


def _make_wiki(nodes: list[WikiNode] | None = None, **kwargs: Any) -> CompiledWiki:
    return CompiledWiki(
        nodes=list(nodes or []),
        edges=kwargs.get("edges", []),
        toc=kwargs.get("toc", []),
        metadata=kwargs.get("metadata", {}),
    )


# ── Fixtures ─────────────────────────────────────────────────────────────


def _make_node(
    node_id: str = "node_0",
    title: str = "Test Page",
    content: str = "Some content",
    *,
    source_chunks: list[str] | None = None,
    frontmatter: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> WikiNode:
    meta = dict(metadata or {})
    if frontmatter is not None:
        meta["frontmatter"] = frontmatter
    return WikiNode(
        id=node_id,
        title=title,
        content=content,
        node_type=NodeType.SECTION,
        source_chunks=source_chunks,
        metadata=meta,
    )


# ── LLM rule: contradiction-detection ────────────────────────────────────


def _mock_llm_client(json_data: Any) -> MagicMock:
    agent = MagicMock(spec=LintRuleAgent)
    agent.timeout = 120
    agent.usage = None
    if json_data is not None:
        agent.run.return_value = json_data
    else:
        agent.run.side_effect = Exception("LLM failed")
    return agent


# ── Coverage-gap remediation ────────────────────────────────────────────


def _mock_remediate_llm(content: str = "Generated concept page.") -> MagicMock:
    """Session-contract mock: fetch()es the queue like the ``fetch_gaps`` tool,
    submits one page per gap. Fetched batches are JSON-encoded and kept on
    ``client.fetched_payloads`` so tests can assert on the material the model
    would have seen.
    """
    client = MagicMock(spec=RemediationAgent)
    client.fetched_payloads = []

    def _run(deps: RemediationDeps) -> None:
        batch = deps.gaps.fetch("remediate", limit=20)
        if batch:
            client.fetched_payloads.append(json.dumps(batch))
        for concept in batch:
            deps.pages.append(RemediationPageResult(name=concept["name"], content=content))

    client.run.side_effect = _run
    return client


def _gap_result(concept: str) -> LintResult:
    return LintResult(rule="coverage-gap", outcome=LintRuleOutcome.FAIL, message=f"{concept} — missing", details={"concept": concept})

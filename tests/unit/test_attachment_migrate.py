"""Tests for attachment slug migration (``kompend attachments migrate``)."""

from __future__ import annotations

from pathlib import Path

import pytest

from kompend.cli.app import app
from kompend.core.cache.wiki import write_wiki_cache
from kompend.core.models import CompiledWiki, WikiNode
from kompend.core.models.attachments import Attachment, AttachmentManifest
from kompend.core.models.enums import MetadataField, NodeType
from kompend.core.models.wiki import load_cached_wiki
from kompend.core.paths import VaultPaths
from kompend.core.pipeline.attachment_migrate import migrate_attachment_slug
from kompend.lint.structural import orphan_attachment_dirs
from kompend.mcp.tools._helpers import ToolStatus
from kompend.mcp.tools.attachments import attachments_migrate
from tests.helpers.cli import CliRunner

_cli_runner = CliRunner()


def test_migrate_merges_directory_and_rewrites_bundle_and_cache(tmp_path: Path) -> None:
    base = _vault(tmp_path)
    result = migrate_attachment_slug(base, "legacy", "report", force=True)

    assert result.live_slug == "report"
    assert not (base / "attachments" / "legacy").exists()
    assert (base / "attachments" / "report" / "fig.png").is_file()
    assert (base / "attachments" / "report" / "other.bin").is_file()
    page = (base / "wiki" / "concepts" / "page.md").read_text(encoding="utf-8")
    assert "attachments/legacy/" not in page
    assert "../../attachments/report/fig.png" in page
    assert "![[report/other.bin]]" in page

    manifest = AttachmentManifest(VaultPaths(base).attachments_manifest_file)
    assert "report/fig.png" in manifest.read_all()
    assert "legacy/fig.png" in manifest.deleted_paths()
    assert manifest.read_all()["report/fig.png"].source == "report"

    cached = load_cached_wiki(base)
    assert cached is not None
    node = cached.nodes[0]
    assert "attachments/legacy/" not in node.content
    assert "../../attachments/report/fig.png" in node.content
    assert node.metadata[MetadataField.ATTACHMENTS] == ["attachments/report/fig.png"]
    assert orphan_attachment_dirs(base, base / "sources") == []


def test_cli_migrate_refuses_live_target_without_force(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = _vault(tmp_path)
    monkeypatch.chdir(base)
    refused = _cli_runner.invoke(app, ["attachments", "migrate", "legacy", "report"])
    assert refused.exit_code == 1
    assert (base / "attachments" / "legacy" / "fig.png").is_file()

    forced = _cli_runner.invoke(app, ["attachments", "migrate", "legacy", "report", "--force"])
    assert forced.exit_code == 0, forced.output
    assert not (base / "attachments" / "legacy").exists()
    assert (base / "attachments" / "report" / "fig.png").is_file()


def test_mcp_migrate_refuses_without_force_then_succeeds(tmp_path: Path) -> None:

    base = _vault(tmp_path)
    refused = attachments_migrate(str(base), "legacy", "report")
    assert refused["status"] == ToolStatus.ERROR
    assert (base / "attachments" / "legacy" / "fig.png").is_file()

    ok = attachments_migrate(str(base), "legacy", "report", force=True)
    assert ok["status"] == ToolStatus.OK
    assert ok["live_slug"] == "report"
    assert (base / "attachments" / "report" / "fig.png").is_file()
    assert not (base / "attachments" / "legacy").exists()


def _vault(tmp_path: Path) -> Path:
    base = tmp_path / "vault"
    (base / "sources").mkdir(parents=True)
    (base / "sources" / "report.pdf").write_bytes(b"%PDF fake")
    (base / ".kompend").mkdir()
    (base / ".kompend" / "config.toml").write_text("", encoding="utf-8")
    legacy = base / "attachments" / "legacy"
    legacy.mkdir(parents=True)
    (legacy / "fig.png").write_bytes(b"png-bytes")
    (legacy / "other.bin").write_bytes(b"bin-bytes")
    page_dir = base / "wiki" / "concepts"
    page_dir.mkdir(parents=True)
    (page_dir / "page.md").write_text(
        "# Page\n\n![fig](../../attachments/legacy/fig.png)\n\n![[legacy/other.bin]]\n",
        encoding="utf-8",
    )
    manifest = AttachmentManifest(VaultPaths(base).attachments_manifest_file)
    manifest.append(Attachment(path="legacy/fig.png", source="legacy"))
    wiki = CompiledWiki(
        nodes=[
            WikiNode(
                id="page",
                title="Page",
                content="![fig](../../attachments/legacy/fig.png)\n\n![[legacy/other.bin]]",
                node_type=NodeType.CONCEPT,
                metadata={MetadataField.ATTACHMENTS: ["attachments/legacy/fig.png"]},
            )
        ],
        edges=[],
        toc=[],
    )
    write_wiki_cache(wiki, base)
    return base

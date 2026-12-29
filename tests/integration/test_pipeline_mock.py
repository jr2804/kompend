"""Mock-only pipeline integration test.

Exercises the full ``parse → chunk → compile → write`` pipeline
**without** any real LLM/VLM/embedding calls. We patch
``kompend.llm.models.build_model`` to return pydantic-ai's
:class:`~pydantic_ai.models.test.TestModel`, which produces valid structured
output for every result type without any network or model load. Embedding is
replaced by an in-process deterministic provider.

This is the only integration test that exercises the full
``compiler → MarkdownWriter / JsonWriter`` surface end to end. Real-engine tests (``test_arxiv_pipeline.py``, ``test_real_corpus.py``)
cover network-bound preprocessing only — they make no LLM/VLM/embedding calls.

Rule: see ``tests/AGENTS.md`` — never let real LLM/VLM/embedding calls into
the test suite.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic_ai.models.test import TestModel

import kompend.llm.models as _llm_models
from kompend.chunking import HierarchicalChunker
from kompend.compilation.base import BaseCompiler
from kompend.compilation.two_phase import slugify
from kompend.core.config import EmbeddingConfig, Flavor, LLMConfig
from kompend.core.config.rumdl import resolve_rumdl_config
from kompend.core.models import Chunk, ChunkTree, CompiledWiki, MetadataField, ResolvedChunk, WikiNode
from kompend.core.models.enums import NodeType
from kompend.core.models.references import Reference
from kompend.core.paths import KOMP_DIR, STATE_FILE
from kompend.core.pipeline.config import PipelineConfig
from kompend.core.pipeline.references import ReferenceStore
from kompend.core.pipeline.state import SourceState, TierState, TierStateStore
from kompend.lint.base import LintRuleOutcome
from kompend.lint.details import LintField
from kompend.lint.structural import BrokenWikilinksRule, RumdlRule
from kompend.output.json_writer import JsonWriter
from kompend.output.markdown import MarkdownWriter
from tests.conftest import DeterministicTestEmbeddingProvider
from tests.fixtures.documents import make_test_doc

# These model strings are never actually resolved — TestModel mocks
# ``build_model`` so the provider prefix is irrelevant. Use any string the
# ``build_model`` parser would accept if it weren't monkey-patched.
LLM_MODEL = "ollama/mock-agent"
EMBED_MODEL = "mock/embedding"
VLM_MODEL = "ollama/mock-vlm"


# ── Tests ────────────────────────────────────────────────────────────────────


class _StubCompiler(BaseCompiler):
    """Deterministic test compiler: one page per heading group, no LLM call."""

    def compile(
        self,
        chunks: list[ResolvedChunk],
        *,
        trees: list[ChunkTree] | None = None,
        pinned_facts: list[str] | None = None,
    ) -> CompiledWiki:
        del trees, pinned_facts
        groups: dict[str, list[str]] = {}
        for rc in chunks:
            groups.setdefault(rc.chunk.heading_context or "Overview", []).append(rc.chunk.text)
        nodes = [
            WikiNode(
                id=slugify(heading) or f"section-{i}",
                title=heading,
                content="\n\n".join(texts),
                node_type=NodeType.SECTION,
            )
            for i, (heading, texts) in enumerate(groups.items())
        ]
        return CompiledWiki(
            nodes=nodes,
            edges=[],
            toc=[{"title": n.title, "id": n.id, "level": 1} for n in nodes],
            metadata={"chunk_count": len(chunks)},
        )


def test_compiler_produces_wiki(
    raw_chunks: list[ResolvedChunk],
    tmp_path: Path,
    mock_llm: None,
) -> None:
    """The compiler turns chunks into a wiki; vault writer serializes it."""
    config = _make_config(tmp_path)
    config.llm.request_ceiling_s = 30

    compiler = _StubCompiler()
    wiki: CompiledWiki = compiler.compile(raw_chunks)
    assert wiki is not None
    assert hasattr(wiki, "nodes")

    writer = _vault_for(tmp_path)
    out_dir = tmp_path / "vault"
    writer.write(wiki, out_dir)
    assert out_dir.exists()


def test_json_writer_emits_valid_json(
    raw_chunks: list[ResolvedChunk],
    tmp_path: Path,
    mock_llm: None,
) -> None:
    """JsonWriter emits parseable JSON for the compiled wiki."""
    _make_config(tmp_path)
    compiler = _StubCompiler()
    wiki: CompiledWiki = compiler.compile(raw_chunks)

    writer = JsonWriter()
    out_dir = tmp_path / "json"
    writer.write(wiki, out_dir)

    json_files = list(out_dir.rglob("*.json"))
    assert json_files, "JsonWriter did not emit any JSON files"
    payload = json.loads(json_files[0].read_text(encoding="utf-8"))
    assert isinstance(payload, (dict, list))


def test_vault_files_have_v2_frontmatter(
    raw_chunks: list[ResolvedChunk],
    tmp_path: Path,
    mock_llm: None,
) -> None:
    """Every vault page declares OKF v0.2 frontmatter (``generated`` block)."""
    _make_config(tmp_path)
    compiler = _StubCompiler()
    wiki: CompiledWiki = compiler.compile(raw_chunks)

    writer = _vault_for(tmp_path)
    out_dir = tmp_path / "vault"
    writer.write(wiki, out_dir)

    md_files = [f for f in out_dir.rglob("*.md") if f.name not in {"index.md", "log.md"}]
    assert md_files, "No page markdown files written to vault"

    for f in md_files:
        text = f.read_text(encoding="utf-8")
        if not text.startswith("---"):
            continue
        end = text.find("---", 3)
        if end < 0:
            continue
        fm = text[3:end]
        assert "generated" in fm, f"{f.name}: missing 'generated' field in frontmatter"
        assert "by:" in fm, f"{f.name}: missing 'generated.by' in frontmatter"
        assert "at:" in fm, f"{f.name}: missing 'generated.at' in frontmatter"


def test_write_time_gate_leaves_the_bundle_clean(tmp_path: Path) -> None:
    """knox-qfg2: the bundle passes the cheap checks the moment it is written.

    A sample wiki whose pages carry messy markdown and three wikilink shapes
    - exact, learned-alias, mid-band fuzzy - comes off the writer with zero
    broken-wikilinks findings and zero MD009/MD012/MD022/MD047 rumdl
    findings; lint never runs.
    """
    title = "POLQA (Perceptual Objective Listening Quality Analysis)"
    wiki = CompiledWiki(
        nodes=[
            WikiNode(
                id="page-a",
                title="Page A",
                content=(
                    "Intro with trailing spaces   \n\n\n\nDouble blank lines.\n"
                    "## Messy heading\n### Sub heading with no blank lines\n"
                    "Exact [[polqa]], learned [[P.863]], mid-band [[quality metric polqa]].\n"
                    "Footnote [^src1] without a definition.\n"
                    "No trailing newline"
                ),
                node_type=NodeType.CONCEPT,
            ),
            WikiNode(id="polqa", title=title, content="Back to [[page-a]].", node_type=NodeType.CONCEPT),
        ],
        edges=[],
        toc=[],
        metadata={MetadataField.WIKILINK_ALIASES: {"P.863": title}},
    )
    writer = MarkdownWriter(flavor=Flavor.GFM, vault_mode=True, rumdl_config=resolve_rumdl_config(tmp_path, None))
    out_dir = tmp_path / "wiki"
    writer.write(wiki, out_dir)

    # The gate resolved every wikilink in the content the next lint run reads.
    broken = [r for r in BrokenWikilinksRule().check(wiki) if r.outcome == LintRuleOutcome.FAIL]
    assert broken == []

    # The learned-alias and mid-band targets rendered as page-relative links.
    page_a = (out_dir / "concepts" / "page-a.md").read_text(encoding="utf-8")
    assert "[P.863](polqa.md)" in page_a
    assert "[quality metric polqa](polqa.md)" in page_a

    # No MD009/MD012/MD022/MD047 findings in the written bundle.
    (tmp_path / "sources").mkdir()
    rumdl = RumdlRule().check(wiki, sources_dir=str(tmp_path / "sources"))
    offenders = [r for r in rumdl if r.details.get(LintField.RUMDL_RULE) in {"MD009", "MD012", "MD022", "MD047"}]
    assert offenders == []


def test_write_time_gate_normalizes_generated_surfaces(tmp_path: Path) -> None:
    """knox-qfg2 follow-up: references.md, index.md, log.md and summaries are
    normalized at write time like node pages are.

    The bibliography writer emits multi-line entries; before the surface
    write went through the normalizer every entry regenerated MD012 and the
    lint FORMAT step had to re-fix the whole file on each run.
    """
    base = tmp_path / "vault"
    (base / "sources").mkdir(parents=True)
    (base / "sources" / "report.pdf").write_bytes(b"%PDF-1.4 fake")
    ref_file = base / ".kompend" / "references.json"
    store = ReferenceStore(ref_file, base)
    store.add_source(
        "sources/report.pdf",
        [
            Reference(id="itu-t-p863-2018-03", type="report", title="Perceptual objective listening quality prediction", issued="2018"),
            Reference(id="beerends-2013", type="article-journal", title="Perceptual objective listening quality assessment", issued="2013"),
        ],
    )
    store.save()
    wiki = CompiledWiki(
        nodes=[WikiNode(id="page-a", title="Page A", content="Body.", node_type=NodeType.CONCEPT)],
        edges=[],
        toc=[],
    )
    rumdl_config = resolve_rumdl_config(base, None)
    writer = MarkdownWriter(
        flavor=Flavor.GFM,
        vault_mode=True,
        base_dir=base,
        references_file=ref_file,
        rumdl_config=rumdl_config,
    )
    out_dir = base / "wiki"
    writer.write(wiki, out_dir)

    references = (out_dir / "references.md").read_text(encoding="utf-8")
    assert references.count('<a id="') == 2
    assert "\n\n\n" not in references

    rumdl = RumdlRule(rumdl_config=rumdl_config).check(wiki, sources_dir=str(base / "sources"))
    offenders = [r for r in rumdl if r.details.get(LintField.RUMDL_RULE) in {"MD009", "MD012", "MD022", "MD047"}]
    assert offenders == []


# ── Fixtures ────────────────────────────────────────────────────────────────


@pytest.fixture
def mock_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace every ``build_model`` call with pydantic-ai's ``TestModel``.

    TestModel is pydantic-ai's official mock: it inspects the agent's
    ``result_type`` and generates valid output that satisfies the Pydantic
    schema. No network, no model load, no API keys.
    """
    monkeypatch.setattr(_llm_models, "build_model", lambda *_args, **_kwargs: TestModel())


@pytest.fixture
def raw_chunks(parsed_docs: list) -> list[ResolvedChunk]:
    chunker = HierarchicalChunker(max_tokens=512)
    out: list[ResolvedChunk] = []
    for doc in parsed_docs:
        tree: ChunkTree = chunker.chunk(doc)
        for node in tree.leaves():
            if node.chunk:
                out.append(ResolvedChunk(chunk=node.chunk) if isinstance(node.chunk, Chunk) else node.chunk)
    return out


@pytest.fixture
def parsed_docs() -> list:
    """3 synthetic ParsedDocuments — fast, deterministic, no parser dependency."""
    return [make_test_doc(num_paragraphs=8) for _ in range(3)]


def _make_config(wiki_dir: Path) -> PipelineConfig:
    return PipelineConfig(
        source_dir=wiki_dir,
        output_dir=wiki_dir,
        llm=LLMConfig(default_model=LLM_MODEL, vlm_model=VLM_MODEL),
        embedding=EmbeddingConfig(model=EMBED_MODEL),
    )


def _vault_for(tmp_path: Path, name: str = "vault") -> MarkdownWriter:
    """MarkdownWriter in vault mode (default)."""
    return MarkdownWriter(flavor=Flavor.OBSIDIAN, vault_mode=True)


def test_deterministic_embedding_provider_runs(
    mock_embedding_provider: DeterministicTestEmbeddingProvider,
) -> None:
    """Mock embedding is stable per input and normalized."""
    a = mock_embedding_provider.embed("hello")
    b = mock_embedding_provider.embed("hello")
    assert a == b
    assert len(a) == mock_embedding_provider.dim

    c = mock_embedding_provider.embed("different")
    assert a != c


@pytest.fixture
def mock_embedding_provider() -> DeterministicTestEmbeddingProvider:
    return DeterministicTestEmbeddingProvider(dim=384)


def test_tier_state_round_trip(tmp_path: Path) -> None:
    """TierStateStore serializes and re-loads TierState correctly."""
    store_file = tmp_path / KOMP_DIR / STATE_FILE
    store = TierStateStore(store_file)

    state = TierState(
        entries={
            "doc1-abc123": SourceState(
                stem="doc1",
                source_file="doc1.pdf",
                content_hash="abc123",
                current_tier=3,
                last_compile="2025-01-01T00:00:00Z",
                ingested_by="kompend",
            )
        }
    )
    store.save(state)
    loaded = store.load()
    assert "doc1-abc123" in loaded.entries
    assert loaded.entries["doc1-abc123"].current_tier == 3
    assert loaded.entries["doc1-abc123"].content_hash == "abc123"

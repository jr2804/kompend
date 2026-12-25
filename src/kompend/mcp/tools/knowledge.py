"""Knowledge compilation MCP tools."""

import dataclasses
import time
from pathlib import Path
from typing import Any

from binaryornot.check import is_binary

from kompend.agents.capture import CaptureAgent
from kompend.agents.distill import make_distill_agent
from kompend.capture.capture import capture
from kompend.capture.consolidate import consolidate
from kompend.capture.distill import distill
from kompend.capture.learn import learn
from kompend.compilation import RefinementTargets, TargetedRefiner
from kompend.compilation.two_phase import TwoPhaseCompiler
from kompend.core.cache.wiki import write_wiki_cache
from kompend.core.config import (
    EmbeddingConfig,
    LLMConfig,
    resolve_config,
)
from kompend.core.models import MetadataField, WikiField, load_cached_wiki
from kompend.core.models.attachments import AttachmentManifest
from kompend.core.paths import vault_paths
from kompend.core.pipeline.config import Compiler, ImageMode, OutputConfig, OutputFormat, PipelineConfig
from kompend.core.pipeline.orchestrator import build_pipeline
from kompend.core.pipeline.stages.compile import save_compiled_wiki
from kompend.core.pipeline.stages.factory import build_two_phase_compiler
from kompend.core.pipeline.stages.parse import parse_and_chunk
from kompend.core.pipeline.stages.resolve import resolve_chunks
from kompend.core.text.matching import SemanticMatcher
from kompend.logging import get_logger
from kompend.mcp.tools._helpers import ToolStatus
from kompend.preprocessing.parsers import build_parser
from kompend.rag.embedding_pydantic import make_provider
from kompend.trust import filter_wiki

logger = get_logger(__name__)


def parse_document(file: str) -> dict[str, Any]:
    """Parse a document and return structured elements."""
    doc_file = Path(file)
    if not doc_file.exists():
        return {"status": ToolStatus.ERROR, "message": f"File not found: {file}"}

    parser = build_parser()

    element_limit = resolve_config(base_dir=doc_file.parent).kompend.display.mcp_element_chars
    try:
        doc = parser.parse(doc_file)
        return {
            "status": ToolStatus.OK,
            "title": doc.title or doc_file.name,
            "page_count": doc.page_count,
            "elements": [
                {
                    "type": str(el.type),
                    "content": str(el.content)[:element_limit],
                    "page": el.page,
                    "heading_level": el.heading_level,
                }
                for el in doc.elements
            ],
            "metadata": doc.metadata,
        }
    except Exception as exc:
        return {"status": ToolStatus.ERROR, "message": str(exc)}


def compile_wiki(
    sources_dir: str,
    output: str = "./output",
    output_format: str = "markdown",
    image_mode: str = "file",
    urls: list[str] | None = None,
    compiler: str = "graph",
    vlm_model: str = "",
) -> dict[str, Any]:
    """Compile sources into a knowledge wiki.

    Parameters
    ----------
    compiler:
        Compiler backend: ``"graph"`` (default) or ``"wicer"``.
    """
    source_dir = Path(sources_dir)
    if not source_dir.exists():
        return {"status": ToolStatus.ERROR, "message": f"Sources directory not found: {sources_dir}"}

    try:
        compiler_enum = Compiler(compiler)
    except ValueError:
        return {
            "status": ToolStatus.ERROR,
            "message": f"Unknown compiler: {compiler!r}. Use graph or wicer.",
        }

    try:
        format_enum = OutputFormat(output_format)
    except ValueError:
        return {
            "status": ToolStatus.ERROR,
            "message": f"Unknown format: {output_format}. Use markdown, json, or typst.",
        }

    try:
        image_mode_enum = ImageMode(image_mode)
    except ValueError:
        return {"status": ToolStatus.ERROR, "message": f"Unknown image_mode: {image_mode!r}. Use file or base64."}

    config = PipelineConfig(
        source_dir=source_dir,
        output_dir=Path(output),
        llm=LLMConfig(default_model="", vlm_model=vlm_model),
        embedding=EmbeddingConfig(model=""),
        online_sources=urls or [],
        output=OutputConfig(format=format_enum),
        image_mode=image_mode_enum,
        compiler=compiler_enum,
    )

    pipeline = build_pipeline(config)

    try:
        wiki = pipeline.run()
        ext = "md" if format_enum is OutputFormat.MARKDOWN else format_enum.value
        output_file = Path(output) / f"wiki.{ext}"
        return {
            "status": ToolStatus.OK,
            MetadataField.NODE_COUNT: len(wiki.nodes),
            MetadataField.EDGE_COUNT: len(wiki.edges),
            "toc_count": len(wiki.toc),
            "output_file": str(output_file.resolve()),
            "wiki": {
                WikiField.NODES: [dataclasses.asdict(n) for n in wiki.nodes],
                WikiField.EDGES: list(wiki.edges),
                WikiField.TOC: list(wiki.toc),
                WikiField.QUALITY_SCORE: wiki.quality_score,
                WikiField.ITERATION: wiki.iteration,
                "metadata": dict(wiki.metadata),
            },
        }
    except Exception as exc:
        logger.exception("Compilation failed")
        return {"status": ToolStatus.ERROR, "message": str(exc)}


def refine_wiki(
    pages: list[str] | None = None,
    concepts: list[str] | None = None,
    sources: list[str] | None = None,
    wiki_dir: str | None = None,
) -> dict[str, Any]:
    """Refine selected wiki pages behind the improvement gate (CLI refine parity)."""
    targets = RefinementTargets(
        pages=tuple(pages or ()),
        concepts=tuple(concepts or ()),
        sources=tuple(sources or ()),
    )
    if targets.is_empty:
        return {"status": ToolStatus.ERROR, "message": "refine_wiki needs at least one target page/concept/source."}
    vp = vault_paths(wiki_dir)
    baseline = load_cached_wiki(vp.base_dir)
    if baseline is None:
        return {"status": ToolStatus.ERROR, "message": f"No compiled wiki found at {vp.base_dir}. Run compile first."}
    cfg = resolve_config(base_dir=vp.base_dir)
    pipeline_config = PipelineConfig.from_resolved(
        cfg,
        source_dir=vp.sources_dir,
        output_dir=vp.output_dir,
        input_files=None,
    )
    pipeline = build_pipeline(pipeline_config)
    compiler = pipeline.compiler
    if not isinstance(compiler, TwoPhaseCompiler):
        compiler = build_two_phase_compiler(pipeline_config)
    start = time.monotonic()
    try:
        trees = parse_and_chunk(pipeline, splitting=pipeline.splitter)
        resolved = resolve_chunks(pipeline, trees)
        refiner = TargetedRefiner(pipeline_config, compiler=compiler)
        wiki, report = refiner.refine(baseline, resolved, trees=trees, targets=targets)
        elapsed = time.monotonic() - start
        if pipeline_config.privacy_filter:
            wiki, _ = filter_wiki(wiki)
        write_wiki_cache(wiki, vp.base_dir)
        save_compiled_wiki(pipeline, wiki)
        if pipeline.output_writer is not None:
            pipeline.output_writer.write(wiki, vp.output_dir)
    except Exception as exc:
        logger.exception("Targeted refinement failed")
        return {"status": ToolStatus.ERROR, "message": str(exc)}
    return {
        "status": ToolStatus.OK,
        "accepted": report.accepted,
        "stop_reason": report.stop_reason,
        "duration_s": round(elapsed, 1),
        "scope_pages": report.scope_pages,
        "scope_concepts": report.scope_concepts,
        "pinned_facts": report.pinned_facts,
        "iterations": [
            {
                WikiField.ITERATION.value: item.iteration,
                "probes": item.probes,
                "accepted": item.accepted,
                "reason": item.reason,
                "adjudication": item.adjudication,
                "unevaluated": item.unevaluated,
                "baseline": item.baseline.as_dict(),
                "candidate": item.candidate.as_dict() if item.candidate is not None else None,
            }
            for item in report.iterations
        ],
    }


def wiki_capture(
    text: str,
    sources_dir: str = "./sources",
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """Extract knowledge items from text and save as source files.

    Uses LLM to extract decisions, discoveries, corrections, and references
    from conversation text. Optional tags are attached to each item as a
    baseline (the LLM may add more). Results are written to sources/_captured/.
    """
    source_dir = Path(sources_dir)
    source_dir.mkdir(parents=True, exist_ok=True)

    try:
        cfg = resolve_config()
        model = cfg.kompend.compile.llm.default_model
        try:
            capture_agent = (
                CaptureAgent(
                    model,
                    timeout=float(cfg.kompend.compile.llm.request_ceiling_s),
                    llm=cfg.kompend.compile.llm,
                )
                if model
                else None
            )
        except Exception:
            capture_agent = None
    except Exception:
        capture_agent = None

    try:
        paths = capture(text, sources_dir=source_dir, capture_agent=capture_agent, tags=tags)
        return {
            "status": ToolStatus.OK,
            "count": len(paths),
            "files": [str(p) for p in paths],
        }
    except Exception as exc:
        return {"status": ToolStatus.ERROR, "message": str(exc)}


def wiki_learn(
    text: str,
    sources_dir: str = "./sources",
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """Store a single fact directly as a source file.

    Unlike wiki_capture, this stores the text verbatim without LLM extraction.
    """
    source_dir = Path(sources_dir)
    source_dir.mkdir(parents=True, exist_ok=True)

    try:
        learned_file = learn(text, sources_dir=source_dir, tags=tags)
        return {
            "status": ToolStatus.OK,
            "file": str(learned_file),
        }
    except Exception as exc:
        return {"status": ToolStatus.ERROR, "message": str(exc)}


def wiki_distill(
    wiki_dir: str | None = None,
) -> dict[str, Any]:
    """Synthesize captured notes into coherent wiki pages."""
    try:
        vp = vault_paths(wiki_dir)
        cfg = resolve_config(base_dir=vp.base_dir)
        sources_dir = vp.sources_dir

        try:
            model = cfg.kompend.compile.llm.default_model
            distill_agent = (
                make_distill_agent(
                    model,
                    timeout=float(cfg.kompend.compile.llm.request_ceiling_s),
                    llm=cfg.kompend.compile.llm,
                    memory_dir=vp.agent_memory_dir,
                )
                if model
                else None
            )
        except Exception as exc:
            return {"status": ToolStatus.ERROR, "message": str(exc)}

        paths = distill(sources_dir, distill_agent=distill_agent)
        return {
            "status": ToolStatus.OK,
            "count": len(paths),
            "files": [str(p) for p in paths],
        }
    except Exception as exc:
        return {"status": ToolStatus.ERROR, "message": str(exc)}


def wiki_consolidate(
    wiki_dir: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Find and archive redundant captured/learned/distilled notes.

    Scans sources/_captured/, sources/_learned/ and sources/_distilled/ for
    near-duplicate notes (rapidfuzz token similarity, plus embeddings when
    an embedding model is configured). For each duplicate group the newest
    or longest note is kept; the rest are archived to
    sources/_archive/<kind>/. With dry_run=True nothing is moved.
    """
    try:
        vp = vault_paths(wiki_dir)
        cfg = resolve_config(base_dir=vp.base_dir)
        sources_dir = vp.sources_dir

        matcher: SemanticMatcher | None = None
        embed_model = cfg.kompend.compile.embedding.model
        if embed_model and embed_model != "hash":
            try:
                matcher = SemanticMatcher(embedder=make_provider(embed_model))
            except Exception:
                matcher = None

        groups = consolidate(sources_dir, matcher=matcher, dry_run=dry_run, archive=not dry_run)
        return {
            "status": ToolStatus.OK,
            "groups": [
                {
                    "keeper": g.keeper.source_file.name if g.keeper.source_file else "?",
                    "duplicates": [d.source_file.name if d.source_file else "?" for d in g.duplicates],
                }
                for g in groups
            ],
        }
    except Exception as exc:
        return {"status": ToolStatus.ERROR, "message": str(exc)}


def wiki_list_attachments(
    source: str | None = None,
    *,
    wiki_dir: str | None = None,
) -> dict[str, Any]:
    """List registered attachments for a source (or all sources).

    Args:
        source: Optional source stem to filter by (e.g. ``"report"``).
        wiki_dir: Wiki directory override.

    Returns:
        Dict with ``attachments`` list (each: source, path, ingestible, embed).
    """
    vp = vault_paths(wiki_dir)
    manifest = AttachmentManifest(vp.attachments_manifest_file)
    if not manifest.exists():
        # MCP wire shape, not the metadata field
        return {"status": ToolStatus.OK, "attachments": [], "count": 0}  # nocheck: MCP wire shape  # nocheck: MCP wire shape

    entries = manifest.read_all().values()
    if source:
        entries = [a for a in entries if a.source == source]

    return {
        "status": ToolStatus.OK,
        "count": len(entries),
        # MCP wire shape, not the metadata field
        "attachments": [  # nocheck: MCP wire shape
            {
                "source": a.source,
                "path": a.path,
                "filename": a.filename,
                "ingestible": a.ingestible,
                "embed": a.embed,
                "exists": (vp.attachments_dir / a.path).exists(),
            }
            for a in entries
        ],
    }


def wiki_read_attachment(
    source: str,
    attachment_name: str,
    *,
    wiki_dir: str | None = None,
    max_bytes: int = 100_000,
    offset: int = 0,
) -> dict[str, Any]:
    """Read the text content of an attachment.

    Binary files return metadata only (no content). Text files return
    ``max_bytes`` of characters starting at ``offset``.

    Args:
        source: Source stem the attachment belongs to.
        attachment_name: Attachment filename within the source's attachment directory.
        wiki_dir: Wiki directory override.
        max_bytes: Maximum characters to read for text files.
        offset: Character offset to start reading at. The reply names the
            next offset when the attachment is longer — read it to get the
            rest.

    Returns:
        Dict with ``content`` (text) or ``binary: true``.
    """
    vp = vault_paths(wiki_dir)
    att_file = f"{source}/{attachment_name}"
    att_file = vp.attachments_dir / att_file

    if not att_file.exists():
        return {"status": ToolStatus.ERROR, "message": f"Attachment not found: {att_file}"}

    info = {
        "status": ToolStatus.OK,
        "source": source,
        "path": att_file,
        "size": att_file.stat().st_size,
    }

    if is_binary(str(att_file)):
        info["binary"] = True
        return info

    text = att_file.read_text(errors="replace")
    content = text[offset : offset + max_bytes]
    info["content"] = content
    info["offset"] = offset
    next_offset = offset + len(content)
    if next_offset < len(text):
        info["next_offset"] = next_offset
    return info


def wiki_attachment_info(
    source: str,
    attachment_name: str,
    *,
    wiki_dir: str | None = None,
) -> dict[str, Any]:
    """Return metadata for a single attachment.

    Args:
        source: Source stem the attachment belongs to.
        attachment_name: Attachment filename within the source's attachment directory.
        wiki_dir: Wiki directory override.

    Returns:
        Dict with manifest entry and file existence/size.
    """
    vp = vault_paths(wiki_dir)
    manifest = AttachmentManifest(vp.attachments_manifest_file)
    att_file = f"{source}/{attachment_name}"

    entry = None
    if manifest.exists():
        entry = manifest.read_all().get(att_file)

    att_file = vp.attachments_dir / att_file

    return {
        "status": ToolStatus.OK,
        "source": source,
        "path": att_file,
        "registered": entry is not None,
        "ingestible": entry.ingestible if entry else None,
        "embed": entry.embed if entry else None,
        "exists": att_file.exists(),
        "size": att_file.stat().st_size if att_file.exists() else 0,
    }

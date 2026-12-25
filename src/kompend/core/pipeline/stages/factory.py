"""Pipeline factory - builds WikiPipeline with default components."""

from __future__ import annotations

from kompend.chunking.hierarchical import HierarchicalChunker
from kompend.compilation.base import BaseCompiler
from kompend.compilation.two_phase import TwoPhaseCompiler
from kompend.core.cancel import CancelState
from kompend.core.config.rumdl import resolve_rumdl_config
from kompend.core.pipeline.config import PipelineConfig, Tier
from kompend.core.pipeline.stages.parse import build_resolver_chain
from kompend.core.pipeline.stages.pipeline import WikiPipeline
from kompend.llm.context_window import ContextWindow, discover_context_window
from kompend.logging import get_logger
from kompend.output.base import BaseOutputWriter
from kompend.preprocessing.parsers import build_parser
from kompend.preprocessing.splitting import SourceSplitter
from kompend.preprocessing.splitting._build import build_splitter
from kompend.resolution.base import BaseResolver

logger = get_logger(__name__)


def build_pipeline(
    config: PipelineConfig,
    *,
    cancel: CancelState | None = None,
) -> WikiPipeline:
    """Shared factory used by both CLI and MCP.

    Constructs a WikiPipeline with default components:
    - The parsecraft parser, wired from ``config.parser_options``
    - HierarchicalChunker
    - TwoPhaseCompiler (heading-based extraction): the only compile backend.
      Targeted refinement lives in ``kompend refine``.
    - Output writer selected by ``config.compile_target``

    Parameters
    ----------
    config:
        Pipeline configuration.
    cancel:
        Cooperative cancellation token; when set, progress-emitting loops
        raise ``KompendCancelled`` at unit boundaries after a cancel was
        requested (CLI double-ESC watcher).
    """
    writer_cls = BaseOutputWriter.get(config.output.format)
    if writer_cls is None:
        available = ", ".join(BaseOutputWriter.available_formats())
        msg = f"Unknown output format {config.output.format!r}. Available: {available}"
        raise ValueError(msg)

    parser = build_parser(config.parser_options)

    # Page-range splitting is opt-in and needs no LLM to be *decided about*: a
    # disabled block yields ``None`` and the parse stage keeps its pre-split
    # behaviour exactly (one tree, no split ledger row). An enabled block with
    # no judge reachable still yields a splitter, so the decline is recorded
    # per source instead of the setting silently doing nothing.
    splitter: SourceSplitter | None = build_splitter(
        config.splitting,
        config.decision,
        base_dir=config.paths.base_dir,
    )

    # T0 (index) and T1 (parse) run without an LLM — ``kompend ingest``
    # stops here. T2 (chunk) and beyond need the LLM for context-window
    # discovery and adaptive chunk sizing.
    needs_llm = Tier.level_of(config.stop_at_tier) >= Tier.level_of(Tier.CHUNK)

    resolver: BaseResolver | None = None
    base_compiler: BaseCompiler | None = None
    chunker_context_window = None
    if needs_llm:
        model = config.llm.default_model
        if not model:
            msg = f"LLM model required for tier {config.stop_at_tier}"
            raise ValueError(msg)

        cw = discover_context_window(
            model,
            llm_config=config.llm,
        )
        chunker_context_window = cw
        resolver = build_resolver_chain(config)

        base_compiler = build_two_phase_compiler(config, context_window=cw)

    return WikiPipeline(
        config=config,
        parser=parser,
        cancel=cancel,
        splitter=splitter,
        chunker=HierarchicalChunker(
            context_window=chunker_context_window,
            chunk_size_min=config.budget.chunk_size_min,
            chunk_size_max=config.budget.chunk_size_max,
        ),
        resolver=resolver,
        compiler=base_compiler,
        output_writer=writer_cls(
            flavor=config.output.flavor,
            frontmatter_defaults=config.output.frontmatter or {},
            rumdl_config=resolve_rumdl_config(config.paths.base_dir, config.output.rumdl_config),
            max_related_links=config.output.max_related_links,
            description_max_chars=config.display.description_max_chars,
            references_file=config.paths.references_file,
            assets_file=config.paths.assets_file,
            base_dir=config.paths.base_dir,
            output_dir_name=config.paths.output_dir_name,
        ),
    )


def build_two_phase_compiler(config: PipelineConfig, *, context_window: ContextWindow | None = None) -> TwoPhaseCompiler:
    """The graph-backend compiler: the ``TwoPhaseCompiler``.

    Shared by :func:`build_pipeline` and ``kompend refine`` — refinement always
    regenerates through this flow, whatever backend the vault config selects
    (the experimental whole-corpus WiCER backend wraps it too).
    """
    model = config.llm.default_model
    if not model:
        msg = "LLM model required for the two-phase compiler"
        raise ValueError(msg)
    cw = context_window or discover_context_window(model, llm_config=config.llm)
    return TwoPhaseCompiler(config=config, context_window=cw)

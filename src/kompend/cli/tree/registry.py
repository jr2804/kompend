"""Command registry: every CLI command, its module, and its help panel.

One entry per command, so a command's name, its registering module, and its help
panel cannot drift apart. ``app.py`` reads this module; no other file declares a
command name.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final


class HelpPanel(StrEnum):
    """Workflow panel a command is grouped under in ``kompend --help``."""

    BUILD_PIPELINE = "Build pipeline"
    CAPTURE_SYNTHESIS = "Capture & synthesis"
    KNOWLEDGE_BASE = "Knowledge base"
    QUALITY_INSPECTION = "Quality & inspection"
    SETUP = "Setup"
    SERVING = "Serving"


#: Panel display order for help output — workflow order, not alphabetical.
PANEL_ORDER: Final[tuple[HelpPanel, ...]] = (
    HelpPanel.BUILD_PIPELINE,
    HelpPanel.CAPTURE_SYNTHESIS,
    HelpPanel.KNOWLEDGE_BASE,
    HelpPanel.QUALITY_INSPECTION,
    HelpPanel.SETUP,
    HelpPanel.SERVING,
)


class CommandModule(StrEnum):
    """Import path of the module that defines a command."""

    AGENT = "kompend.cli.cmds.agent"
    AGENTS = "kompend.cli.cmds.agents"
    ATTACHMENTS = "kompend.cli.cmds.knowledge.attachments"
    CAPTURE = "kompend.cli.cmds.knowledge.capture"
    COMPILE = "kompend.cli.cmds.pipeline.compile"
    CONFIG = "kompend.cli.cmds.pipeline.config"
    DOCTOR = "kompend.cli.cmds.quality.doctor_cmd"
    EXPLAIN = "kompend.cli.cmds.quality.explain_cmd"
    GITIGNORE = "kompend.cli.cmds.gitignore"
    INDEX = "kompend.cli.cmds.pipeline.index"
    INGEST = "kompend.cli.cmds.pipeline.ingest"
    INIT = "kompend.cli.cmds.init"
    LINT = "kompend.cli.cmds.quality.lint"
    LIST_PARSERS = "kompend.cli.cmds.quality.list_parsers_cmd"
    LOG = "kompend.cli.cmds.quality.log"
    MEMORY = "kompend.cli.cmds.knowledge.memory"
    ORGANIZE = "kompend.cli.cmds.knowledge.organize"
    PACK = "kompend.cli.cmds.knowledge.pack"
    PARSE = "kompend.cli.cmds.pipeline.parse"
    PROVENANCE = "kompend.cli.cmds.quality.provenance_cmd"
    PURGE = "kompend.cli.cmds.purge"
    QUERY = "kompend.cli.cmds.knowledge.query"
    REFERENCES = "kompend.cli.cmds.knowledge.references"
    REFINE = "kompend.cli.cmds.pipeline.refine"
    REVIEW = "kompend.cli.cmds.quality.review"
    SERVE = "kompend.cli.cmds.serve"
    SOURCES = "kompend.cli.cmds.pipeline.sources"
    STATUS = "kompend.cli.cmds.quality.status_cmd"


class CommandName(StrEnum):
    """CLI-visible command name."""

    AGENT = "agent"
    AGENTS = "agents"
    ATTACHMENTS = "attachments"
    ATT = "att"
    CAPTURE = "capture"
    COMPILE = "compile"
    CONFIG = "config"
    CONSOLIDATE = "consolidate"
    DISTILL = "distill"
    DOCTOR = "doctor"
    EXPLAIN = "explain"
    GITIGNORE = "gitignore"
    INDEX = "index"
    INGEST = "ingest"
    INIT = "init"
    LEARN = "learn"
    LINT = "lint"
    LIST_PARSERS = "list-parsers"
    LOG = "log"
    MCP = "mcp"
    MEMORY = "memory"
    ORGANIZE = "organize"
    PACK_INSTALL = "pack-install"
    PACK_LIST = "pack-list"
    PARSE = "parse"
    PROVENANCE = "provenance"
    PURGE = "purge"
    QUERY = "query"
    REFERENCES = "references"
    REFINE = "refine"
    REVIEW = "review"
    SERVE = "serve"
    SOURCES = "sources"
    STATUS = "status"
    WRITE = "write"


class OnDemandModule(StrEnum):
    """Import path of a module the CLI loads only when it is needed.

    Unlike :class:`CommandModule`, importing one of these registers no command —
    they exist because their cost is real and their work is occasional. The
    telemetry module is the case that motivated this: importing ``logfire``
    costs roughly 700 ms and pulls in ``requests``, so loading it eagerly would
    make ``kompend --version`` and ``--help`` pay for telemetry neither emits.
    The run log is the second: it imports the config engine and the vault store,
    and neither ``--version`` nor ``--help`` records a run.
    """

    TELEMETRY = "kompend.telemetry"
    RUNLOG = "kompend.core.reporting.runlog"
    APP = "kompend.cli.app"


@dataclass(frozen=True, slots=True)
class CommandSpec:
    """Where a command lives, where help lists it, and its one-line summary.

    ``entry`` names the attribute inside :attr:`module` that carries the
    command: a function for a plain command, an ``App`` for a group. The root
    app registers ``"<module>:<entry>"`` as an import path, so importing the
    module — and every dependency it pulls — is deferred until the command is
    actually invoked. ``short_help`` lives here so ``kompend --help`` renders
    without importing anything.
    """

    module: CommandModule
    entry: str
    panel: HelpPanel
    short_help: str


#: Every command kompend exposes. A name absent here is not part of the CLI.
COMMANDS: Final[dict[CommandName, CommandSpec]] = {
    # Build pipeline
    CommandName.COMPILE: CommandSpec(
        CommandModule.COMPILE,
        "compile_cmd",
        HelpPanel.BUILD_PIPELINE,
        "Compile documents into a knowledge wiki.",
    ),
    CommandName.INGEST: CommandSpec(
        CommandModule.INGEST,
        "ingest_cmd",
        HelpPanel.BUILD_PIPELINE,
        "Ingest documents into the knowledge graph without compiling a wiki.",
    ),
    CommandName.PARSE: CommandSpec(
        CommandModule.PARSE,
        "parse_cmd",
        HelpPanel.BUILD_PIPELINE,
        "Parse documents and show their structure.",
    ),
    CommandName.INDEX: CommandSpec(
        CommandModule.INDEX,
        "index_cmd",
        HelpPanel.BUILD_PIPELINE,
        "Rebuild the vector index for semantic search.",
    ),
    CommandName.REFINE: CommandSpec(
        CommandModule.REFINE,
        "refine_cmd",
        HelpPanel.BUILD_PIPELINE,
        "Refine selected wiki pages behind an improvement gate.",
    ),
    # Capture & synthesis
    CommandName.CAPTURE: CommandSpec(
        CommandModule.CAPTURE,
        "capture_cmd",
        HelpPanel.CAPTURE_SYNTHESIS,
        "Extract knowledge items from text via LLM; save each as a source file.",
    ),
    CommandName.CONSOLIDATE: CommandSpec(
        CommandModule.CAPTURE,
        "consolidate_cmd",
        HelpPanel.CAPTURE_SYNTHESIS,
        "Find and archive redundant captured/learned/distilled notes.",
    ),
    CommandName.LEARN: CommandSpec(
        CommandModule.CAPTURE,
        "learn_cmd",
        HelpPanel.CAPTURE_SYNTHESIS,
        "Store a single fact verbatim as a source file — no LLM involved.",
    ),
    CommandName.DISTILL: CommandSpec(
        CommandModule.CAPTURE,
        "distill_cmd",
        HelpPanel.CAPTURE_SYNTHESIS,
        "Merge captured notes into coherent wiki pages via LLM.",
    ),
    CommandName.WRITE: CommandSpec(
        CommandModule.CAPTURE,
        "write_cmd",
        HelpPanel.CAPTURE_SYNTHESIS,
        "Create a wiki page synthesising content from one or more sources.",
    ),
    # Knowledge base
    CommandName.QUERY: CommandSpec(
        CommandModule.QUERY,
        "query_cmd",
        HelpPanel.KNOWLEDGE_BASE,
        "Ask a natural language question against the compiled wiki.",
    ),
    CommandName.MEMORY: CommandSpec(
        CommandModule.MEMORY,
        "memory_app",
        HelpPanel.KNOWLEDGE_BASE,
        "Manage query memory and context synthesis.",
    ),
    CommandName.SOURCES: CommandSpec(
        CommandModule.SOURCES,
        "sources_app",
        HelpPanel.KNOWLEDGE_BASE,
        "Manage ingested source files and their tags.",
    ),
    CommandName.REFERENCES: CommandSpec(
        CommandModule.REFERENCES,
        "references_app",
        HelpPanel.KNOWLEDGE_BASE,
        "Manage extracted bibliographic references.",
    ),
    CommandName.ATTACHMENTS: CommandSpec(
        CommandModule.ATTACHMENTS,
        "attachments_app",
        HelpPanel.KNOWLEDGE_BASE,
        "Manage source attachments (supplementary files).",
    ),
    CommandName.ATT: CommandSpec(
        CommandModule.ATTACHMENTS,
        "att_app",
        HelpPanel.KNOWLEDGE_BASE,
        "Manage source attachments (supplementary files).",
    ),
    CommandName.ORGANIZE: CommandSpec(
        CommandModule.ORGANIZE,
        "organize_cmd",
        HelpPanel.KNOWLEDGE_BASE,
        "Categorise files in ``sources/`` into a hierarchical directory tree.",
    ),
    CommandName.PACK_LIST: CommandSpec(
        CommandModule.PACK,
        "pack_list_cmd",
        HelpPanel.KNOWLEDGE_BASE,
        "List installed contribution packs.",
    ),
    CommandName.PACK_INSTALL: CommandSpec(
        CommandModule.PACK,
        "pack_install_cmd",
        HelpPanel.KNOWLEDGE_BASE,
        "Install a built-in contribution pack.",
    ),
    CommandName.AGENTS: CommandSpec(
        CommandModule.AGENTS,
        "agents_cmd",
        HelpPanel.KNOWLEDGE_BASE,
        "Manage TOML-defined conversational agents.",
    ),
    # Quality & inspection
    CommandName.LINT: CommandSpec(
        CommandModule.LINT,
        "lint_app",
        HelpPanel.QUALITY_INSPECTION,
        "Lint a compiled wiki for quality issues and query lint history.",
    ),
    CommandName.DOCTOR: CommandSpec(
        CommandModule.DOCTOR,
        "doctor_cmd",
        HelpPanel.QUALITY_INSPECTION,
        "Validate configuration and connectivity for a wiki.",
    ),
    CommandName.STATUS: CommandSpec(
        CommandModule.STATUS,
        "status_cmd",
        HelpPanel.QUALITY_INSPECTION,
        "Show per-wiki statistics.",
    ),
    CommandName.LOG: CommandSpec(
        CommandModule.LOG,
        "log_cmd",
        HelpPanel.QUALITY_INSPECTION,
        "Regenerate the pipeline log from structured stores (no LLM calls).",
    ),
    CommandName.EXPLAIN: CommandSpec(
        CommandModule.EXPLAIN,
        "explain_cmd",
        HelpPanel.QUALITY_INSPECTION,
        "Explain what the pipeline did to one source file: stage timings and decisions.",
    ),
    CommandName.REVIEW: CommandSpec(
        CommandModule.REVIEW,
        "review_cmd",
        HelpPanel.QUALITY_INSPECTION,
        "Manage the review queue for compiled pages.",
    ),
    CommandName.PROVENANCE: CommandSpec(
        CommandModule.PROVENANCE,
        "provenance_cmd",
        HelpPanel.QUALITY_INSPECTION,
        "Trace compiled wiki page(s) back to their source chunks.",
    ),
    CommandName.LIST_PARSERS: CommandSpec(
        CommandModule.LIST_PARSERS,
        "list_parsers_cmd",
        HelpPanel.QUALITY_INSPECTION,
        "List all registered parsers (built-in + external + HTTP).",
    ),
    # Setup
    CommandName.INIT: CommandSpec(
        CommandModule.INIT,
        "init",
        HelpPanel.SETUP,
        "Scaffold a new kompend wiki project.",
    ),
    CommandName.CONFIG: CommandSpec(
        CommandModule.CONFIG,
        "config_app",
        HelpPanel.SETUP,
        "Inspect and edit kompend configuration.",
    ),
    CommandName.GITIGNORE: CommandSpec(
        CommandModule.GITIGNORE,
        "gitignore_cmd",
        HelpPanel.SETUP,
        "Write or check the vault's managed .gitignore block.",
    ),
    CommandName.PURGE: CommandSpec(
        CommandModule.PURGE,
        "purge_cmd",
        HelpPanel.SETUP,
        "Remove derived vault state so the vault can be rebuilt from its sources.",
    ),
    # Serving
    CommandName.MCP: CommandSpec(
        CommandModule.SERVE,
        "mcp_cmd",
        HelpPanel.SERVING,
        "Start the kompend MCP server over stdio transport.",
    ),
    CommandName.SERVE: CommandSpec(
        CommandModule.SERVE,
        "serve_cmd",
        HelpPanel.SERVING,
        "Start the kompend web UI server.",
    ),
    CommandName.AGENT: CommandSpec(
        CommandModule.AGENT,
        "agent_cmd",
        HelpPanel.SERVING,
        "Run kompend as an ACP agent on stdio.",
    ),
}

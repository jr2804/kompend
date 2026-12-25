"""Config enum vocabulary: the value types the section models declare.

Split out of :mod:`kompend.core.config._configs` because the section models
import these enums while ``_configs`` re-exports the models — keeping the
vocabulary in its own import-free module breaks that cycle for good, and the
historical import path keeps working through the re-export.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from functools import cache


class AttachmentMode(StrEnum):
    """How far attachments travel through the pipeline.

    - ``off``: register and store only; the source pages mention them in
      their frontmatter, nothing is parsed or indexed.
    - ``index-only``: parsecraft-supported attachments are converted,
      ingested and indexed (vector + lexical when an embedder is
      configured); images are VLM-captioned and the caption text is
      indexed. None of them enter compilation — no summarizer, resolver
      or compiler tier sees them (default).
    - ``full-ingest``: attachments flow through the whole pipeline like
      regular sources (the pre-``mode`` behavior, also the upgrade target
      for vaults that set ``ingest_adopted = true`` without a ``mode``).
    """

    OFF = "off"
    INDEX_ONLY = "index-only"
    FULL_INGEST = "full-ingest"


class Compiler(StrEnum):
    """Compiler backend selection.

    - ``GRAPH``: TwoPhaseCompiler over GraphCompiler (heading-based grouping,
      default) - the only backend the normal compile path selects.
    - ``WICER``: WiCERCompiler (whole-corpus compile-evaluate-refine loop),
      EXPERIMENTAL and benchmark-only: the factory refuses it unless
      ``compile.experimental_wicer_whole_corpus`` is set, because a new pin
      set changes the generation conversation id and invalidates every
      finished transcript. Use ``kompend refine`` for targeted refinement.
    """

    GRAPH = "graph"
    WICER = "wicer"


class ContextManagerPreset(StrEnum):
    """Context-compaction strategy offered to every agent.

    - ``default``: summarizing compaction at 90% of the context window.
    - ``aggressive``: summarizing compaction at 70%, keeping 5 messages.
    - ``sliding``: sliding-window compaction (drop oldest, keep 50).
    """

    DEFAULT = "default"
    AGGRESSIVE = "aggressive"
    SLIDING = "sliding"


class ExtractionStrategy(StrEnum):
    """How per-chunk extractions are combined into one document-level Extraction.

    - ``reduce``: map-reduce — extract each batch independently, then a
      second agent pass merges partial results into a coherent
      document-level Extraction.
    - ``incremental``: rolling — feed chunks sequentially into one agent
      conversation via ``message_history``, so each batch sees the
      accumulated context from prior batches.
    - ``agentic``: stateful — one agent per source walks sections in
      order, accumulating a structured ``ExtractionMemory`` (concepts,
      entities, tags) with compaction-managed digest injection between
      sections. Best coherence for long/high-value sources; sequential
      within a source, not cacheable per-batch.
    """

    REDUCE = "reduce"
    INCREMENTAL = "incremental"
    AGENTIC = "agentic"


class Flavor(StrEnum):
    """Markdown dialect rendered by the output tier.

    Canonical flavors; ``github`` is accepted as an alias for ``gfm`` (see
    :data:`FLAVOR_ALIASES`). ``pandoc``/``kramdown``/``azure_devops`` render
    the closest flavor rumdl supports for those targets.
    """

    OBSIDIAN = "obsidian"
    GFM = "gfm"
    MKDOCS = "mkdocs"
    MDX = "mdx"
    QUARTO = "quarto"
    MYST = "myst"
    STANDARD = "standard"
    PANDOC = "pandoc"
    KRAMDOWN = "kramdown"
    AZURE_DEVOPS = "azure_devops"


class ImageMode(StrEnum):
    """Image handling mode for document parsing.

    - ``FILE``: save images as files (default)
    - ``BASE64``: embed images as base64-encoded data URIs
    - ``NONE``: extract no images — the text layer only
    """

    FILE = "file"
    BASE64 = "base64"
    NONE = "none"


class LlmApiType(StrEnum):
    """Model/protocol prefix for a custom endpoint (pydantic-ai model-class prefix)."""

    OPENAI_CHAT = "openai-chat"
    OPENAI_RESPONSES = "openai-responses"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    SYSTEM_ONE = "system-one"
    TYPESAFE = "typesafe"
    OPENAI_DECISIONS = "openai-decisions"
    GOOGLE_DECISIONS = "google-decisions"


class LlmMemoryStore(StrEnum):
    """Where the agent notebook (``compile.llm.agent_memory``) lives.

    ``SESSION`` keeps the notebook in-process: it is fresh per stage run and
    dies with the process. ``VAULT`` backs the notebook with a persistent
    :class:`~kompend.agents.vault_memory.DirectoryMemoryStore` under the
    vault's :attr:`~kompend.core.paths.VaultPaths.agent_memory_dir` — a
    ``MEMORY.md`` index per agent plus topic files the model reads and
    writes through its memory tools.
    """

    SESSION = "session"
    VAULT = "vault"


class MatcherName(StrEnum):
    """Dedup matcher selection — the ``dedup.matchers`` vocabulary."""

    EMBEDDING = "embedding"
    MINHASH = "minhash"


class OutputFormat(StrEnum):
    """Output format for the compiled wiki.

    OKF (Open Knowledge Format v0.2) is a **compliance spec**, not a format
    — the default markdown output is OKF-compliant by default.

    - ``MARKDOWN``: Markdown vault (OKF v0.2-compliant, default)
    - ``JSON``: JSON file
    - ``TYPST``: Typst file
    """

    MARKDOWN = "markdown"
    JSON = "json"
    TYPST = "typst"


class ReasoningEffort(StrEnum):
    """The generic reasoning ladder: five rungs plus an unset sentinel.

    The levels are backend-independent. Each backend publishes the ordered
    ladder of settings it can actually distinguish and the rung is
    interpolated onto it (see :mod:`kompend.llm.reasoning`), degrading
    downward when the backend offers fewer levels. ``NONE`` is the off rung —
    every backend must be able to express it.

    :attr:`DEFAULT` means "leave the setting unset" — the provider's own
    default applies, nothing is injected.
    """

    DEFAULT = "default"
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    MAX = "max"

    @property
    def level(self) -> int | None:
        """The rung number 0–4, or ``None`` for :attr:`DEFAULT`."""
        return _REASONING_RUNGS.get(self)

    @classmethod
    def _missing_(cls, value: object) -> ReasoningEffort | None:
        """Accept the historical spellings so old configs keep parsing.

        ``minimal`` was rung 1; ``xhigh``/``ultra`` were the top rung. They are
        folded here rather than added as members so the ladder stays exactly
        five levels.
        """
        if not isinstance(value, str):
            return None
        normalized = value.strip().lower()
        if normalized in {"off", "false", "disabled"}:
            return cls.NONE
        if normalized == "minimal":
            return cls.LOW
        if normalized in {"xhigh", "ultra"}:
            return cls.MAX
        return cls.__members__.get(normalized.upper())


#: Rung numbers, lowest first.
_REASONING_RUNGS: dict[ReasoningEffort, int] = {
    ReasoningEffort.NONE: 0,
    ReasoningEffort.LOW: 1,
    ReasoningEffort.MEDIUM: 2,
    ReasoningEffort.HIGH: 3,
    ReasoningEffort.MAX: 4,
}


class RerankerBackend(StrEnum):
    """How the re-rank stage scores the retrieved candidates.

    - ``BI_ENCODER``: re-score with the vector store's own embedding model.
      The candidates were ranked by that model already, so this mostly
      reorders them.
    - ``FLASHRANK``: re-score with a cross-encoder that reads the query and
      the passage together. Needs the ``rerank`` extra.
    - ``NONE``: skip the stage.
    """

    BI_ENCODER = "bi-encoder"
    FLASHRANK = "flashrank"
    NONE = "none"


class Tier(StrEnum):
    """Identifiers for the kompend 5-tier compilation pipeline.

    Tiers are cumulative: running a higher tier first ensures the
    state of every lower tier is up to date.
    """

    INDEX = "index"
    CHUNK = "chunk"
    RESOLVE = "resolve"
    COMPILE = "compile"
    OUTPUT = "output"

    @classmethod
    @cache
    def all_tiers(cls) -> tuple[TierInfo, ...]:
        """Return metadata for every tier in execution order."""
        return (
            TierInfo(
                Tier.INDEX,
                0,
                "Tier 0: index sources — record local files and download online URLs. Inputs: source_dir, online_sources. Outputs: tier_state entries.",
            ),
            TierInfo(
                Tier.CHUNK,
                1,
                "Tier 1: parse documents and split them into chunks. Inputs: indexed source files. Outputs: list of chunks (cached on disk).",
            ),
            TierInfo(
                Tier.RESOLVE,
                2,
                "Tier 2: resolve chunks — extract entities/links (LLM-dependent). Inputs: chunks. Outputs: resolved chunks with entities/relations.",
            ),
            TierInfo(
                Tier.COMPILE,
                3,
                "Tier 3: compile resolved chunks into a knowledge graph (CompiledWiki). Inputs: resolved chunks. Outputs: CompiledWiki snapshot.",
            ),
            TierInfo(
                Tier.OUTPUT,
                4,
                "Tier 4: render the compiled wiki to the output directory. Inputs: CompiledWiki snapshot. Outputs: rendered files (markdown/json/typst).",
            ),
        )

    @classmethod
    def level_of(cls, tier: Tier) -> int:
        """Return the numeric level of a tier."""
        return cls._info_by_tier()[tier].level

    @classmethod
    def description_of(cls, tier: Tier) -> str:
        """Return the human-readable description of a tier."""
        return cls._info_by_tier()[tier].description

    @classmethod
    @cache
    def _info_by_tier(cls) -> dict[Tier, TierInfo]:
        """Return a mapping from tier to its metadata for O(1) lookup."""
        return {ti.tier: ti for ti in cls.all_tiers()}


@dataclass(frozen=True)
class TierInfo:
    """Metadata for a single pipeline tier."""

    tier: Tier
    level: int
    description: str

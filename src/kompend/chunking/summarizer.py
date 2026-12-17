"""NodeSummarizer — bottom-up LLM summaries for hierarchical chunk trees.

Walks a :class:`ChunkTree` bottom-up and generates concise summaries for each
internal node.  These summaries serve as bounded context for parent and sibling
nodes during retrieval (Phase 4) and compilation (Phase 5), allowing the tree
to represent arbitrarily large documents in a compact, multi-resolution form.

Key design decisions:
- SINGLE_PASS trees are skipped entirely (the whole document fits in one
  context window, so summaries add overhead without value).
- Leaf nodes are never summarised — their ``.chunk`` text or ``.structured``
  data is the source of truth.
- Internal nodes with a single child are optionally skipped
  (``skip_single_child``) — a single-child wrapper adds no information.
- One window is one request: the pipeline builds the direct summarizer,
  whose prompt already carries the section, and the answer is that window's
  summary. The tool session stays available for probes and models that batch
  well. The payload is pre-windowed and cached windows are already applied.
- Summaries are cached by content hash + model name so unchanged subtrees
  are not re-summarised across runs. ``cache_ignore_model`` drops the model
  from the key (``compile.cache_ignore_model``): after a model switch the
  previous model's summaries are reused instead of re-derived.
- Sessions are bounded per batch (``SummarizerSessionPolicy``), so a session
  that exhausts its request budget or ends without recording anything only
  loses its own batch; the remaining batches still run.
"""

from __future__ import annotations

import hashlib
import sqlite3
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from time import monotonic
from typing import Final, Protocol

from kompend.agents.context import ContextContract, ContextGovernor, ContextShape
from kompend.agents.failure import AgentFailureKind, classify_agent_failure
from kompend.agents.summarizer import DirectSummarizerAgent, SummarizerAgent
from kompend.agents.types import SummarizerDeps, SummaryNode
from kompend.chunking.outline import OutlineNode, build_outline
from kompend.core.cache.store import CacheStore, summarizer_tree_hash
from kompend.core.config._configs import BudgetConfig
from kompend.core.models import ChunkNode, ChunkStrategy, ChunkTree
from kompend.core.models.structured import structured_to_text
from kompend.core.reporting.ledger import stage_ledger
from kompend.core.reporting.progress import ProgressLog
from kompend.core.templates import get_template_loader
from kompend.core.text.windows import split_text_windows
from kompend.core.types import ReasonCode, StageOutcome
from kompend.llm.context_window import ContextSource, ContextWindow
from kompend.llm.overflow import stated_context_size
from kompend.llm.request_budget import DEFAULT_CHARS_PER_TOKEN
from kompend.logging import get_logger

_CACHE_LAYER = "summary"
#: How far a spent-budget session may shrink its window: the calibrated
#: payload budget divided by this. A fraction rather than an absolute, so the
#: floor scales with the model's window.
_MIN_WINDOW_DIVISOR: Final[int] = 8
#: The derived window is this fraction of the payload budget. A window that
#: fills the whole request leaves the model no room to reason or to answer,
#: so the session returns nothing after spending its budget.
_DEFAULT_WINDOW_DIVISOR: Final[int] = 2
#: Consecutive successful sessions before the batch limit goes back up when
#: no session policy names a value. A limit that only shrinks makes one
#: oversized node the run's speed for the rest of the tree.
_DEFAULT_RECOVERY_SESSIONS: Final[int] = 3

#: One clean retry per session when the run dies on an agent/tool error.
#: A mis-called tool is not a payload-size verdict; the second failure is.
_SESSION_ERROR_RETRIES: Final[int] = 1
#: A session that spends its whole turn budget faster than this never ran a
#: generation worth waiting for: it looped on a tool call (run da2070aa: one
#: node, 16 turns, 17 s, no summary recorded).
_FAST_BUDGET_EXHAUSTION_S: Final[float] = 30.0


logger = get_logger(__name__)


class PlanMode(StrEnum):
    """What the executor does with one planned node.

    Mirrors the planner vocabulary (``kompend.agents.traversal.PlanMode``)
    without importing it: chunking speaks this vocabulary, an adapter in
    the pipeline layer converts the planner's pydantic plan.
    """

    EXPAND = "expand"
    SUMMARIZE = "summarize"
    SKIP = "skip"


class TraversalMode(StrEnum):
    """Whether the summarizer consults a traversal planner.

    ``OFF`` (the default) summarizes every eligible node — today's path,
    byte-identical. ``AUTO`` asks the planner per level top-down and
    executes its plan; a planner failure falls back to the full tree.
    """

    OFF = "off"
    AUTO = "auto"


@dataclass(frozen=True)
class PlanEntry:
    """One planned node: its mode plus the planner's focus and reason.

    ``focus`` scopes a SUMMARIZE branch (rendered as an extra heading line
    in the session prompt, never concatenated into content); ``reason``
    is the planner's fixed skip label, recorded with the skipped node.
    """

    node_id: str
    mode: PlanMode
    focus: str | None = None
    reason: str | None = None


@dataclass(frozen=True)
class LevelPlan:
    """The plan for one tree level: one entry per planned child."""

    entries: tuple[PlanEntry, ...] = ()


@dataclass(frozen=True)
class PlanContext:
    """Tree identity the executor hands to every ``plan_level`` call.

    ``tree_hash`` keys the planner's own cache layer (the same hash the
    summarizer plan cache uses); ``title`` names the document the plan
    is for. The adapter owns task and budget text; the executor owns
    only what it can compute from the tree.
    """

    tree_hash: str
    title: str


@dataclass(frozen=True)
class _PlanView:
    """The executed plan, as the payload builder sees it.

    ``skip_ids`` holds directly SKIP-decided node ids (their content is
    excluded from the parent's payload; the whole subtree leaves the
    worklist). ``focus_by_node`` maps SUMMARIZE nodes to their focus.
    """

    skip_ids: frozenset[str]
    focus_by_node: dict[str, str]


@dataclass
class _SessionStats:
    """Session counters accumulated across one tree's ``_run_sessions`` calls."""

    sessions: int = 0
    windows: int = 0
    chars: int = 0
    unsummarized: int = 0


@dataclass(frozen=True)
class SummarizerSessionPolicy:
    """Batching and retry policy for one agentic summarizer tree.

    Both values come from ``compile.budget`` (``summary_session_batch_size``
    and ``summary_session_stall_retries``). No default lives here, so the
    config schema stays the single source of truth for the numbers.

    Attributes:
        batch_size: Maximum nodes handed to one agentic session.
        stall_retries: Extra attempts a node gets after a session that recorded
            nothing for its payload. ``0`` abandons it on the first stall.
        recovery_sessions: Consecutive successful sessions that restore one
            step of a halved batch limit. ``0`` keeps the halved limit.
        payload_chars: Characters of node content one session payload may
            carry. It is derived from the model's window through the
            governed session budget, not from a configured ceiling: windows
            beyond it stay pending and are asked in the next session, so
            nothing is dropped.
    """

    batch_size: int
    stall_retries: int
    recovery_sessions: int
    payload_chars: int


@dataclass(frozen=True)
class SummarizerContentPolicy:
    """Content shaping policy for one summarizer run.

    Every value comes from ``compile.budget``. No default lives here, so the
    config schema stays the single source of truth for the numbers.

    Attributes:
        window_chars: Characters per payload window. One window costs one
            summarize call, so a bigger window means fewer calls (faster)
            — it never drops content. :meth:`from_config` derives it from the
            model's context window unless the config pins a smaller value, so
            a call carries what the window holds instead of a hand-set
            fraction of it.
        skip_single_child: When ``True``, an internal node with exactly one
            child is skipped — the child's content already represents it.
        traversal: ``OFF`` summarizes every eligible node; ``AUTO`` consults
            the traversal planner (requires a planner on the summarizer —
            without one the run stays on today's path).
        traversal_min_nodes: Smallest eligible-node count the planner is
            consulted for. Below it the planning overhead cannot pay for
            itself and the run stays on today's path.
    """

    window_chars: int
    skip_single_child: bool
    traversal: TraversalMode = TraversalMode.OFF
    traversal_min_nodes: int = 1

    @classmethod
    def from_config(cls, budget: BudgetConfig, *, payload_chars: int) -> SummarizerContentPolicy:
        """Build the policy from ``compile.budget``, sizing the window to the model.

        ``payload_chars`` is the window-derived character budget one session
        payload may carry (see ``factory.py``). ``summary_window_chars = 0``
        means "derive it", and the window then is a fraction of that budget
        (``_DEFAULT_WINDOW_DIVISOR``): a window that fills the whole request
        leaves the model no room to reason or to answer. Pinning a smaller
        number keeps the old behaviour for a model that answers long prompts
        badly: more windows, more calls, the same content.

        Deriving it here rather than at the call sites is what stops a vault
        from silently paying ~10x the calls because a default of 2000 was
        never revisited for a 64k-window model.

        A configured window larger than the payload budget is clamped to it:
        one window that does not fit the request is not a tuning choice, it is
        an impossible request.
        """
        requested = budget.summary_window_chars
        window = min(requested, payload_chars) if requested else max(1, payload_chars // _DEFAULT_WINDOW_DIVISOR)
        if requested and requested > payload_chars:
            logger.warning(
                "summary_window_chars=%d exceeds the model's %d-character input budget - using %d; one window has to fit one request",
                requested,
                payload_chars,
                window,
            )
        return cls(
            window_chars=window,
            skip_single_child=budget.summary_skip_single_child,
            traversal=TraversalMode(budget.summary_traversal),
            traversal_min_nodes=budget.summary_traversal_min_nodes,
        )


@dataclass
class _WindowState:
    """Per-node window bookkeeping for one agentic summarization run.

    A node whose content exceeds the payload window is asked for in several
    windows. The state remembers which payload ids a node has (all of them,
    even the ones already answered) and the summary each window produced, so
    a resumed session only asks for what is still missing and the node
    summary is always the join of *all* its windows.
    """

    entry_ids: dict[str, list[str]] = field(default_factory=dict)
    summaries: dict[str, dict[str, str]] = field(default_factory=dict)
    #: Window ids the cache answered, so progress can name the cached share.
    cached_entries: set[str] = field(default_factory=set)

    def ids_for(self, node_id: str) -> list[str]:
        """All payload ids of ``node_id`` (empty when the node has none)."""
        return self.entry_ids.get(node_id, [])

    def done_for(self, node_id: str) -> dict[str, str]:
        """Window summaries recorded for ``node_id``."""
        return self.summaries.setdefault(node_id, {})

    def is_complete(self, node_id: str) -> bool:
        """True when every window of ``node_id`` has a summary."""
        ids = self.ids_for(node_id)
        if not ids:
            return False
        done = self.summaries.get(node_id, {})
        return all(entry_id in done and done[entry_id].strip() for entry_id in ids)


@dataclass
class _SplitState:
    """Mutable oversize-split budgets for one ``_summarize_tree`` run.

    A provider refusal (input window or output ceiling) is deterministic for
    a byte-identical payload, so the run halves the batch node limit and the
    payload character budget instead of spending a stall retry. ``learned``
    carries a provider-stated window converted to characters; it only ever
    lowers the budget and is announced once.

    ``window_chars`` is the lever that survives a spent request budget: a
    single-node session has no batch left to halve, but its content window can
    still shrink, and a smaller window is also a smaller history inside the
    session (a session that delivers more content than the compaction trigger
    spends its turns reclaiming it).

    ``full_batch_limit`` is the limit the run started with and ``successes``
    counts the sessions that recorded something since the last recovery: a
    limit that only shrinks makes one oversized node the run's speed for the
    rest of the tree.
    """

    batch_limit: int | None
    payload_budget: int
    window_chars: int
    learned_chars: int | None = None
    learned_announced: bool = False
    #: The batch limit the run started with — the ceiling the recovery climbs to.
    full_batch_limit: int | None = None
    #: Sessions that recorded something since the last recovery.
    successes: int = 0
    #: Successful sessions one recovery step needs; ``0`` disables recovery.
    recovery_sessions: int = _DEFAULT_RECOVERY_SESSIONS

    def note_success(self) -> None:
        """Count a session that recorded summaries."""
        self.successes += 1

    def note_failure(self) -> None:
        """Reset the recovery count after a session that failed."""
        self.successes = 0

    def recover_batch_limit(self) -> bool:
        """Put the batch limit back up after consecutive successful sessions.

        A provider refusal halves the limit for the rest of the tree, so one
        oversized node can leave the run at one node per session for hours
        (run 9df83a8a: 246 of 942 nodes in 5h 30m). A session that answered
        shows the model can carry that many nodes again, so the limit climbs
        back — one step at a time, up to the configured limit.

        The payload budget stays where the provider pushed it: a refusal is
        about bytes, and bytes are what a smaller window is for.

        Returns whether the limit moved.
        """
        if self.full_batch_limit is None or self.recovery_sessions <= 0:
            return False
        if self.successes < self.recovery_sessions:
            return False
        self.successes = 0
        if self.batch_limit is None or self.batch_limit >= self.full_batch_limit:
            return False
        self.batch_limit = min(self.full_batch_limit, self.batch_limit * 2)
        logger.info(
            "Summarizer batch limit back up to %d after %d successful session(s)",
            self.batch_limit,
            self.recovery_sessions,
        )
        return True


class TraversalPlanner(Protocol):
    """The executor-facing planner surface.

    ``plan_level`` receives the level's outline entries (one per child,
    in tree order), the level's depth, and the tree's :class:`PlanContext`;
    it returns the per-child decision or ``None`` when it cannot plan (the
    executor then treats the whole tree as unplanned and falls back).
    Title, purpose, task and budgets are the adapter's concern, not the
    executor's.
    """

    def plan_level(self, *, outline: Sequence[OutlineNode], depth: int, context: PlanContext) -> LevelPlan | None: ...


class _PlannerUnavailable(Exception):
    """Raised internally when the planner declines a level."""


class NodeSummarizer:
    """Generate bottom-up summaries for internal nodes of a :class:`ChunkTree`.

    Parameters
    ----------
    agent:
        The summarizer agent. There is no heuristic stand-in: a node summary
        is model output, and a failed call raises.
    cache_store:
        Optional cache for summary persistence across runs.
    content_policy:
        Content shaping policy (:class:`SummarizerContentPolicy`) — the
        characters per summary call, the characters per agentic payload
        window, the target summary length, and whether single-child nodes
        are skipped. It is built from ``compile.budget``; no number is
        duplicated in this module.
    session_policy:
        Batching/retry policy for the agentic summarizer. ``None`` keeps the
        pre-batching behaviour: one session for the whole tree with no stall
        retries. The pipeline always passes the configured policy.
    cache_ignore_model:
        Drop the model from the summary cache key, so summaries produced by
        a previous model are reused after a model switch
        (``compile.cache_ignore_model``). Default off: the model is part of
        the key.
    planner:
        Optional traversal planner (:class:`TraversalPlanner`). Only used
        when ``content_policy.traversal`` is ``AUTO``; a planner failure
        falls back to summarizing the full tree. ``None`` keeps today's
        path.
    ledger_db_path:
        Path of the stage-ledger SQLite file (``vault_db_path`` of the
        vault). When set, the planned path records one traversal row per
        tree (observer only — a ledger failure never affects the run).
        ``None`` (tests, off-path runs) records nothing.
    fallback_agents:
        The models of ``compile.llm.fallback_chain``, in order. They are
        asked for a payload the primary model refused, because the chain the
        agent base builds fails over only on a model-call error — a refused
        payload is raised after the response and never reaches it.
    """

    def __init__(
        self,
        agent: SummarizerAgent | None,
        cache_store: CacheStore | None = None,
        *,
        content_policy: SummarizerContentPolicy,
        session_policy: SummarizerSessionPolicy | None = None,
        cache_ignore_model: bool = False,
        planner: TraversalPlanner | None = None,
        ledger_db_path: Path | None = None,
        fallback_agents: Sequence[SummarizerAgent] = (),
    ) -> None:
        if agent is None:
            raise ValueError("NodeSummarizer requires an agent - summaries are model output, not a heuristic")
        self._agent = agent
        self._fallback_agents = list(fallback_agents)
        self._cache = cache_store
        self._policy = content_policy
        self._session_policy = session_policy
        self._payload_chars = session_policy.payload_chars if session_policy else 0
        self._cache_ignore_model = cache_ignore_model
        self._planner = planner
        self._ledger_db_path = ledger_db_path
        self._loader = get_template_loader()
        self._progress_log = ProgressLog("summary")
        self.on_progress: Callable[[int, int, str], None] | None = None

    def progress_units(self, tree: ChunkTree) -> int:
        """Number of work units the progress bar may expect for *tree*.

        Nodes are the stable unit: unlike LLM windows, their count is known
        before cache lookup or traversal planning. A large tree therefore
        contributes proportionally more than a tiny tree, rather than every
        document advancing the bar by one.
        """
        if tree.strategy == ChunkStrategy.SINGLE_PASS:
            return 0
        return len(self._eligible_nodes(tree))

    def summarize(self, tree: ChunkTree) -> ChunkTree:
        """Summarise all eligible internal nodes in ``tree`` (in-place).

        Returns the same tree object for chaining.
        Trees with ``SINGLE_PASS`` strategy are returned unchanged.
        """
        if tree.strategy == ChunkStrategy.SINGLE_PASS:
            return tree

        return self._summarize_tree(tree)

    def _report_progress(self, current: int, total: int, label: str, *, started: float, sessions: int, cached: int = 0) -> None:
        """Publish node progress, the cached share, and measured session throughput."""
        self._progress_log.report(current, total)
        if self.on_progress is None:
            return
        elapsed_minutes = (monotonic() - started) / 60
        rate = sessions / elapsed_minutes if elapsed_minutes > 0 else 0.0
        rate_text = f" · {rate:.1f} sessions/min" if rate else ""
        cached_text = f" · {cached} cached" if cached else ""
        self.on_progress(current, total, f"{label} · {current}/{total} nodes{cached_text}{rate_text}")

    def _eligible_nodes(self, tree: ChunkTree) -> list[ChunkNode]:
        """Internal nodes awaiting a summary, bottom-up.

        Single-child wrappers inherit their child's summary instead of costing
        a call; they are not eligible themselves.
        """
        eligible: list[ChunkNode] = []
        for node in reversed(list(tree.walk())):
            if node.chunk is not None or node.structured is not None:
                continue
            if self._policy.skip_single_child and len(node.children_ids) <= 1:
                if not node.children_ids:
                    continue
                child = tree.nodes.get(node.children_ids[0])
                if child is not None:
                    node.summary = child.summary or ""
                continue
            eligible.append(node)
        return eligible

    def _summarize_tree(self, tree: ChunkTree) -> ChunkTree:
        """Summarize all eligible internal nodes in bounded session(s).

        With ``traversal=OFF`` (or no planner) every eligible node is
        summarized bottom-up. With ``traversal=AUTO`` and a planner, the
        plan is asked per level top-down first and only the planned nodes
        are summarized (:meth:`_summarize_planned`).
        """
        eligible = self._eligible_nodes(tree)
        if not eligible:
            return tree
        if self._policy.traversal is TraversalMode.AUTO and self._planner is not None and len(eligible) >= self._policy.traversal_min_nodes:
            return self._summarize_planned(tree, eligible)
        self._run_sessions(tree, eligible, plan_view=None, stats=_SessionStats())
        return tree

    def _summarize_planned(self, tree: ChunkTree, eligible: list[ChunkNode]) -> ChunkTree:
        """Execute a traversal plan: plan top-down, summarize bottom-up.

        The root is unconditional work; every level under an EXPAND branch
        is planned in turn. SKIP nodes leave the worklist and, after their
        nearest summarized ancestor exists, inherit that ancestor's summary.
        A planner failure at any point falls back to the full tree with a
        WARNING naming the tree and one FAILED ledger row; a completed plan
        records OK, or PARTIAL when nodes stayed unsummarized.
        """
        context = PlanContext(
            tree_hash=summarizer_tree_hash(tree.root_id, [(node.id, node.heading_chain) for node in tree.walk()]),
            # A tree without a source file (synthetic tests) is named by its root.
            title=tree.source_file.stem if tree.source_file is not None else tree.root_id,
        )
        try:
            work_ids, skip, focus_by_node, expand_count, planner_calls = self._plan_tree(tree, context, frozenset(node.id for node in eligible))
        except Exception as exc:
            logger.warning(
                "Traversal planning failed for tree %s (%s) — summarizing the full tree",
                tree.root_id,
                exc,
            )
            self._run_sessions(tree, eligible, plan_view=None, stats=_SessionStats())
            self._record_traversal_row(tree, planned=0, skipped=0, expanded=0, windows=0, outcome=StageOutcome.FAILED)
            return tree

        work = [node for node in eligible if node.id in work_ids]
        stats = _SessionStats()
        plan_view = _PlanView(skip_ids=frozenset(skip), focus_by_node=focus_by_node)
        self._run_sessions(tree, work, plan_view=plan_view, stats=stats)
        holes = self._inherit_skipped(tree, eligible, work_ids)
        if holes:
            # A skipped node whose whole ancestor chain stayed summary-less
            # is summarized normally — never leave an empty summary behind.
            self._run_sessions(tree, holes, plan_view=plan_view, stats=stats)
        self._record_traversal_row(
            tree,
            planned=len(work),
            skipped=len(skip),
            expanded=expand_count,
            windows=stats.windows,
            outcome=StageOutcome.PARTIAL if stats.unsummarized else StageOutcome.OK,
        )
        logger.info(
            "tree=%s eligible=%d planned=%d expanded=%d skipped=%d sessions=%d windows=%d chars=%d planner_calls=%d",
            tree.root_id,
            len(eligible),
            len(work),
            expand_count,
            len(skip),
            stats.sessions,
            stats.windows,
            stats.chars,
            planner_calls,
        )
        return tree

    def _plan_tree(self, tree: ChunkTree, context: PlanContext, eligible_ids: frozenset[str]) -> tuple[set[str], dict[str, str], dict[str, str], int, int]:
        """Ask the planner per level, top-down from the root.

        Only children that can be summarized are ever consulted: leaves
        carry their chunk, so a verdict about them could decide nothing —
        their content reaches the parent through inlining instead. Children
        the planner is never asked about but that hide summarizable
        descendants (single-child wrappers) are descended through without
        a verdict. Returns the work set (EXPAND and SUMMARIZE nodes plus
        the root), the SKIP decisions as ``node_id -> reason``, the
        SUMMARIZE nodes' focus lines, the EXPAND count, and the number of
        planner calls. A child missing from its level's plan is treated as
        EXPAND — the safe default (work plus descend) — so a partial plan
        can never silently drop a subtree.
        """
        planner = self._planner
        if planner is None:
            raise _PlannerUnavailable("no planner attached")
        outline_by_id = {entry.node_id: entry for entry in build_outline(tree)}
        work_ids: set[str] = {tree.root_id}
        skip: dict[str, str] = {}
        focus_by_node: dict[str, str] = {}
        expand_count = 0
        planner_calls = 0
        frontier: deque[tuple[str, int]] = deque([(tree.root_id, 0)])
        while frontier:
            parent_id, parent_depth = frontier.popleft()
            parent = tree.nodes.get(parent_id)
            if parent is None:
                continue
            child_ids = [cid for cid in parent.children_ids if cid in tree.nodes and cid in outline_by_id]
            ask_ids = [cid for cid in child_ids if cid in eligible_ids]
            for cid in child_ids:
                # A child the planner is never asked about but that hides
                # summarizable descendants is descended through without a
                # verdict (knox-hh2u); a leaf has nothing below to reach.
                if cid not in eligible_ids and tree.nodes[cid].children_ids:
                    expand_count += 1
                    frontier.append((cid, parent_depth + 1))
            if not ask_ids:
                continue
            entries = [outline_by_id[cid] for cid in ask_ids]
            level = planner.plan_level(outline=entries, depth=parent_depth + 1, context=context)
            planner_calls += 1
            if level is None:
                raise _PlannerUnavailable(f"planner declined depth {parent_depth + 1} under {parent_id}")
            by_id: dict[str, PlanEntry] = {}
            for entry in level.entries:
                by_id.setdefault(entry.node_id, entry)
            for child_id in ask_ids:
                entry = by_id.get(child_id)
                if entry is None or entry.mode is PlanMode.EXPAND:
                    work_ids.add(child_id)
                    expand_count += 1
                    frontier.append((child_id, parent_depth + 1))
                elif entry.mode is PlanMode.SUMMARIZE:
                    work_ids.add(child_id)
                    if entry.focus:
                        focus_by_node[child_id] = entry.focus
                else:
                    reason = entry.reason or PlanMode.SKIP.value
                    skip[child_id] = reason
                    logger.debug("Skipping %s by plan (%s)", child_id, reason)
        return work_ids, skip, focus_by_node, expand_count, planner_calls

    def _record_traversal_row(
        self,
        tree: ChunkTree,
        *,
        planned: int,
        skipped: int,
        expanded: int,
        windows: int,
        outcome: StageOutcome,
    ) -> None:
        """Write the one traversal ledger row for ``tree`` (observer only).

        The row correlates with the run through the ``current_run_id``
        ContextVar the ledger already holds. A store failure is swallowed
        — the ledger observes, it never gates.
        """
        if self._ledger_db_path is None:
            return
        source = tree.source_file.as_posix() if tree.source_file is not None else tree.root_id
        try:
            with stage_ledger(self._ledger_db_path) as ledger:
                ledger.record_traversal_plan(
                    source,
                    outcome=outcome,
                    planned=planned,
                    skipped=skipped,
                    expanded=expanded,
                    windows=windows,
                )
        except sqlite3.Error:
            logger.debug("Traversal ledger row for %s not recorded", tree.root_id, exc_info=True)

    def _run_sessions(
        self,
        tree: ChunkTree,
        eligible: list[ChunkNode],
        *,
        plan_view: _PlanView | None,
        stats: _SessionStats,
    ) -> None:
        """Summarize ``eligible`` in bounded session(s), bottom-up.

        Shared by the planned and the unplanned path: ``plan_view`` shapes
        the payload (skipped children excluded, focus lines attached);
        ``stats`` accumulates the tree's session metrics. The session
        mechanics — batching, cache application, stall strikes and the
        oversize split — are identical on both paths.

        Nodes are asked in batches (``session_policy.batch_size``), so a
        session that ends without calling ``summarize_node()`` — a small model
        answering in prose instead of using its tools — strands only its own
        batch. A stalled batch is retried up to
        ``session_policy.stall_retries`` times; the rest of the tree keeps
        going either way. Each session gets its own payload and request budget
        (see ``SummarizerAgent._usage_limits_for``), and only ids in that
        session's payload count as progress, so a model that invents or mangles
        ids cannot spin the loop.
        """
        agent = self._agent
        order = [node.id for node in eligible]
        pending: set[str] = set(order)
        cached_nodes: set[str] = set()
        strikes: dict[str, int] = {}
        state = _WindowState()
        batch_size = self._session_policy.batch_size if self._session_policy else None
        stall_retries = self._session_policy.stall_retries if self._session_policy else 0
        sessions = 0
        last_session_recorded = True
        started = monotonic()
        label = tree.source_file.name if tree.source_file is not None else tree.root_id
        self._report_progress(0, len(order), label, started=started, sessions=sessions)
        # Oversize split state: halving the batch and the payload budget is the
        # remedy for a payload the provider refuses (input window or output
        # ceiling) — a byte-identical re-ask would burn another full session.
        split = _SplitState(
            batch_limit=batch_size,
            payload_budget=self._payload_chars,
            window_chars=self._policy.window_chars,
            full_batch_limit=batch_size,
            recovery_sessions=self._session_policy.recovery_sessions if self._session_policy else 0,
        )

        while pending:
            queue = [tree.nodes[node_id] for node_id in order if node_id in pending]
            limit = split.batch_limit or len(queue)
            for start in range(0, len(queue), limit):
                window = queue[start : start + limit]
                budget = split.payload_budget
                if split.learned_chars is not None and (not budget or split.learned_chars < budget):
                    budget = split.learned_chars
                payload = self._agentic_payload(
                    tree,
                    window,
                    state,
                    payload_chars=budget,
                    window_chars=split.window_chars,
                    plan_view=plan_view,
                )
                payload_ids = {entry["id"] for entry in payload}
                payload_node_ids = {self._base_node_id(entry_id) for entry_id in payload_ids}
                # Nodes the session need not ask about leave the queue: fully
                # cached, or complete from an earlier session. A node the
                # payload budget left unpacked STAYS pending — the payload
                # builder's contract ("the node stays pending, so nothing is
                # lost"); testing payload membership instead silently
                # abandoned every node behind a full budget (run 5861db13
                # lost 2 nodes this way, with no log line naming them).
                pending.difference_update(node.id for node in window if state.is_complete(node.id))
                cached_nodes.update(self._fully_cached_nodes(window, state, cached_nodes))
                self._report_progress(
                    len(order) - len(pending),
                    len(order),
                    label,
                    started=started,
                    sessions=sessions,
                    cached=len(cached_nodes),
                )
                if not payload:
                    continue

                sessions += 1
                stats.sessions += 1
                stats.windows += len(payload)
                stats.chars += sum(len(entry["content"]) for entry in payload)
                session_started = monotonic()
                result, deps, failure = self._run_session(agent, payload, tree.root_id)
                # Apply what the session recorded before acting on its failure:
                # a batch that answered three windows and then hit the reserve
                # keeps those three. The next session asks only the rest.
                progressed = self._apply_agentic_results(window, payload, deps.results, state, single_answer=result)
                completed = {node_id for node_id in payload_node_ids if state.is_complete(node_id)}
                if completed:
                    pending.difference_update(completed)
                if failure is not None:
                    split.note_failure()
                    kind = classify_agent_failure(failure)
                    if kind is AgentFailureKind.REQUEST_BUDGET and not deps.results:
                        # Nothing was refused and the model is not at fault:
                        # the session needed more turns than its budget let it
                        # take. The base already logged the event once, so this
                        # path adds no second line.
                        self._report_fast_exhaustion(payload, deps.turns, monotonic() - session_started)
                        recovered = self._handle_budget_exhaustion(window, payload, failure, limit, split, pending, tree=tree, state=state)
                        pending.difference_update(recovered)
                        progressed = progressed | recovered
                        break
                    if _is_oversize_payload(failure):
                        recovered = self._handle_oversize(
                            window,
                            payload,
                            failure,
                            limit,
                            split,
                            pending,
                            tree=tree,
                            state=state,
                            reason=kind,
                        )
                        pending.difference_update(recovered)
                        progressed = progressed | recovered
                        break
                    if kind is not AgentFailureKind.REQUEST_BUDGET:
                        logger.warning("Agentic summarizer failed: %s", failure)
                self._report_progress(
                    len(order) - len(pending),
                    len(order),
                    label,
                    started=started,
                    sessions=sessions,
                    cached=len(cached_nodes),
                )
                if progressed:
                    last_session_recorded = True
                    # The session produced something: the nodes that are
                    # done leave the queue, the nodes that still miss a
                    # window keep their place. A session that recorded
                    # nothing is a stall — only then do the nodes lose a
                    # retry.
                    split.note_success()
                    split.recover_batch_limit()
                    continue
                last_session_recorded = False
                split.note_failure()
                for node_id in payload_node_ids:
                    strikes[node_id] = strikes.get(node_id, 0) + 1
                pending.difference_update(node_id for node_id in payload_node_ids if strikes.get(node_id, 0) > stall_retries)

        missing = [node for node in eligible if not node.summary]
        if missing:
            stats.unsummarized += len(missing)
            logger.warning(
                "Agentic summarizer left %d node(s) unsummarized after %d session(s): %s%s",
                len(missing),
                sessions,
                ", ".join(node.id for node in missing),
                " (last session recorded nothing for its payload)" if not last_session_recorded else "",
            )
            self._record_unsummarized_row(tree, missing)
        incomplete = [node for node in eligible if node.summary and not state.is_complete(node.id)]
        if incomplete:
            logger.warning(
                "Agentic summarizer summarised %d node(s) partially — some content windows are missing",
                len(incomplete),
            )

    def _record_unsummarized_row(self, tree: ChunkTree, missing: list[ChunkNode]) -> None:
        """Write the ledger row that names the nodes without a summary.

        A dropped node used to live in a log line only: the vault could not
        say which nodes were left, and a later run could not be pointed at
        them. The row carries the count and the node ids, so ``kompend
        explain`` and the doctor show the gap (the ledger caps the detail at
        240 characters).
        """
        if self._ledger_db_path is None:
            return
        source = tree.source_file.as_posix() if tree.source_file is not None else tree.root_id
        detail = f"{len(missing)} node(s) unsummarized: " + ", ".join(node.id for node in missing)
        try:
            with stage_ledger(self._ledger_db_path) as ledger:
                ledger.record(
                    source,
                    "summarize",
                    outcome=StageOutcome.PARTIAL,
                    reason_code=ReasonCode.UNSUMMARIZED_NODES,
                    detail=detail,
                )
        except sqlite3.Error:
            logger.debug("Unsummarized ledger row for %s not recorded", tree.root_id, exc_info=True)

    def _handle_oversize(
        self,
        window: list[ChunkNode],
        payload: list[SummaryNode],
        exc: BaseException,
        limit: int,
        split: _SplitState,
        pending: set[str],
        *,
        tree: ChunkTree,
        state: _WindowState,
        reason: AgentFailureKind = AgentFailureKind.CONTEXT_OVERFLOW,
    ) -> set[str]:
        """Split the batch after a provider refusal instead of re-asking it.

        Halves the batch node limit and the payload character budget (floored
        at one window), learning a tighter budget when the provider stated
        its window. The refusal may be an input-window overflow or the model
        spending its answer window without returning content; both are
        deterministic for a byte-identical payload. A single node that still
        does not fit at the floor is named and dropped from ``pending`` — the
        tail warning then counts it as unsummarized. No stall retry is spent.

        Returns the node ids a fallback model answered, if any.
        """
        return self._halve_session(
            window,
            payload,
            exc,
            limit,
            split,
            pending,
            tree=tree,
            state=state,
            reason=reason,
            oversized="payload",
        )

    def _handle_budget_exhaustion(
        self,
        window: list[ChunkNode],
        payload: list[SummaryNode],
        exc: BaseException,
        limit: int,
        split: _SplitState,
        pending: set[str],
        *,
        tree: ChunkTree,
        state: _WindowState,
    ) -> set[str]:
        """Split the batch after a session spent its request budget.

        Nothing was refused: the session ran out of turns. The budget formula
        (`units x per_unit + overhead + retries`) is per session, so halving
        the batch gives each half a fresh budget and pays the fixed overhead
        once per half instead of once for the whole batch. The payload budget
        stays: the material is not the problem, the session length is.

        Returns the node ids a fallback model answered, if any.
        """
        return self._halve_session(
            window,
            payload,
            exc,
            limit,
            split,
            pending,
            tree=tree,
            state=state,
            reason=AgentFailureKind.REQUEST_BUDGET,
        )

    def _min_window_chars(self) -> int:
        """The smallest window a shrunk session may use.

        A fraction of the calibrated payload budget, so the floor scales with
        the model's window instead of baking in a character count. Without a
        session budget the policy window is the basis.
        """
        basis = self._payload_chars or self._policy.window_chars
        return max(1, min(self._policy.window_chars, basis // _MIN_WINDOW_DIVISOR))

    def _halve_session(
        self,
        window: list[ChunkNode],
        payload: list[SummaryNode],
        exc: BaseException,
        limit: int,
        split: _SplitState,
        pending: set[str],
        *,
        tree: ChunkTree,
        state: _WindowState,
        reason: AgentFailureKind,
        oversized: str = "payload",
    ) -> set[str]:
        """Shrink the next session after a deterministic failure.

        One remedy, two causes - hence the ``reason``:

        - ``CONTEXT_OVERFLOW``: the provider refused the payload size, so both
          the node count and the character budget halve, and a stated window
          is learned;
        - ``REQUEST_BUDGET``: the session ran out of turns, so only the node
          count halves (a shorter session, the same content).

        At the floor a session cannot shrink further: the chain of fallback
        models is asked for the payload once, and the nodes are left
        unsummarized only when no model in the chain answers. The tail
        warning counts what is left.

        Returns the node ids a fallback model answered, if any.
        """
        split.note_failure()
        node_ids = sorted(node.id for node in window)
        exhausted = reason is AgentFailureKind.REQUEST_BUDGET
        if not exhausted:
            stated = stated_context_size(exc)
            if stated is not None:
                clamped = _content_chars_for_window(stated)
                if split.learned_chars is None or clamped < split.learned_chars:
                    split.learned_chars = clamped
                    if not split.learned_announced:
                        split.learned_announced = True
                        logger.warning(
                            "Provider stated a %d-token window — clamping summarizer session payload to ~%d chars",
                            stated,
                            clamped,
                            extra={"reason_code": ReasonCode.PAYLOAD_TOO_LARGE},
                        )
        floor_chars = self._min_window_chars()
        if split.learned_chars is not None:
            # The floor is a fraction of the *configured* budget. A provider
            # that states a smaller window must be able to pull the unit below
            # that floor, or a node that would fit in a smaller window is
            # dropped instead: 400 "prompt of 36656 tokens fills the context"
            # against a server started with a 4096-token slot (run 191e31e6).
            floor_chars = min(floor_chars, split.learned_chars)
        attempt_chars = sum(len(entry["content"]) for entry in payload)
        basis = min(split.payload_budget, attempt_chars) if split.payload_budget else attempt_chars
        new_limit = max(1, limit // 2)
        new_budget = split.payload_budget if exhausted else max(floor_chars, basis // 2)
        if split.learned_chars is not None:
            new_budget = min(new_budget, split.learned_chars)
        if new_limit == limit:
            # The batch cannot shrink any further; the window can. A single
            # node larger than the compaction trigger makes every request
            # fight its own history, so halving the unit is the remedy that
            # is left - and a smaller unit is also a smaller history.
            new_window = max(floor_chars, split.window_chars // 2)
            largest = max((len(entry["content"]) for entry in payload), default=0)
            if split.window_chars > floor_chars and largest > new_window:
                split.window_chars = new_window
                split.payload_budget = new_window
                logger.warning(
                    "Agentic summarizer window for %s shrunk to ~%d chars - the batch cannot shrink further, the unit can (%s)",
                    node_ids,
                    new_window,
                    reason.value,
                )
                return set()
            recovered = self._try_fallback_agents(window, payload, state, tree)
            if recovered:
                return recovered
            if exhausted:
                logger.warning(
                    "Agentic summarizer session for %s spent its request budget even as a single-node session at the ~%d-character window floor - "
                    "raise compile.budget.summary_requests_per_node (currently %d) or the node stays unsummarized",
                    node_ids,
                    floor_chars,
                    self._agent.requests_per_node,
                    extra={"reason_code": ReasonCode.SESSION_BUDGET},
                )
            elif reason is AgentFailureKind.OUTPUT_LIMIT:
                logger.warning(
                    "Agentic summarizer %s for %s spent its answer window reasoning and returned nothing "
                    "even at the split floor (batch 1, ~%d chars) - leaving unsummarized",
                    oversized,
                    node_ids,
                    floor_chars,
                    extra={"reason_code": ReasonCode.PAYLOAD_TOO_LARGE},
                )
            else:
                logger.warning(
                    "Agentic summarizer %s for %s exceeds the provider's input window even at the split floor (batch 1, ~%d chars) - leaving unsummarized",
                    oversized,
                    node_ids,
                    floor_chars,
                    extra={"reason_code": ReasonCode.PAYLOAD_TOO_LARGE},
                )
            pending.difference_update(node_ids)
            return set()
        split.batch_limit = new_limit
        split.payload_budget = new_budget
        if exhausted:
            logger.warning(
                "Agentic summarizer session for %s spent its request budget — splitting without a stall retry (batch limit %d, budget ~%d request(s) per node)",
                node_ids,
                new_limit,
                self._agent.requests_per_node,
                extra={"reason_code": ReasonCode.SESSION_BUDGET},
            )
            return set()
        if reason is AgentFailureKind.OUTPUT_LIMIT:
            logger.warning(
                "Agentic summarizer %s for %s spent its answer window reasoning and returned nothing "
                "— splitting into smaller windows (batch limit %d, payload budget ~%d chars)",
                oversized,
                node_ids,
                new_limit,
                new_budget,
                extra={"reason_code": ReasonCode.PAYLOAD_TOO_LARGE},
            )
        else:
            logger.warning(
                "Agentic summarizer %s for %s exceeds the provider's input window — splitting without a stall retry (batch limit %d, payload budget ~%d chars)",
                oversized,
                node_ids,
                new_limit,
                new_budget,
                extra={"reason_code": ReasonCode.PAYLOAD_TOO_LARGE},
            )
        return set()

    def _try_fallback_agents(
        self,
        window: list[ChunkNode],
        payload: list[SummaryNode],
        state: _WindowState,
        tree: ChunkTree,
    ) -> set[str]:
        """Ask the chain of fallback models for a payload the primary refused.

        ``compile.llm.fallback_chain`` is wired into every agent as a
        pydantic-ai ``FallbackModel``, and that fails over only when the
        model call itself fails. A payload the provider refuses is raised
        after the response (``finish_reason='length'`` with no content), so
        the chain never sees it and the node would simply stay unsummarized
        (run 9df83a8a: 11 nodes dropped, 25-35 minutes each).

        The chain is asked here instead: the same payload, the next model.
        A summary a fallback model wrote is a summary of that node — it is
        stored under the model that wrote it, so the cache stays honest about
        which model answered.
        """
        recovered: set[str] = set()
        if not self._fallback_agents:
            return recovered
        for agent in self._fallback_agents:
            model = agent.model_string
            results: dict[str, str] = {}
            missing: list[SummaryNode] = []
            for entry in payload:
                cached = self._cache_lookup(entry["content"], entry["heading_chain"], model=model)
                if cached is None:
                    missing.append(entry)
                else:
                    results[entry["id"]] = cached
            if missing:
                result, deps, failure = self._run_session(agent, missing, tree.root_id)
                results.update(deps.results)
                if failure is not None:
                    # The windows it did answer are summaries; only the
                    # refusal is a problem. The next model in the chain gets
                    # the rest.
                    logger.warning(
                        "Fallback model %s refused part of the payload: %s",
                        model,
                        failure,
                    )
                if not results and result and len(missing) == 1:
                    results[missing[0]["id"]] = result
            if not results:
                continue
            progressed = self._apply_agentic_results(window, payload, results, state, model=model)
            if progressed:
                logger.info(
                    "Fallback model %s summarized the node(s) %s — the primary model could not carry them",
                    model,
                    ", ".join(sorted(progressed)),
                )
            answered = {node.id for node in window if state.is_complete(node.id)}
            if answered:
                return answered
        return recovered

    def _agentic_payload(
        self,
        tree: ChunkTree,
        nodes: list[ChunkNode],
        state: _WindowState,
        payload_chars: int | None = None,
        window_chars: int | None = None,
        plan_view: _PlanView | None = None,
    ) -> list[SummaryNode]:
        """Build the per-node session payload for ``nodes``.

        Cached summaries are applied to their nodes in place and excluded from
        the payload, so a resumed session never re-asks for finished work.

        Node content is split into windows of at most ``window_chars``
        characters. Every window is asked for separately (the payload id
        carries the window index), so the model sees the whole node instead
        of a truncated head; the per-node summary is the join of its window
        summaries. ``payload_chars`` caps the packed payload; it defaults to
        the session policy budget, and the oversize split passes a smaller
        budget so the next session asks for less.

        ``window_chars`` defaults to the session policy window. A shrunk
        session passes the split state's window, which is never larger than
        the policy: the window is the only unit left once a single node is
        all the batch can hold, and a smaller window is also a smaller
        history in the session that follows.

        ``plan_view`` (planned traversal only) excludes SKIP-decided children
        from the content and attaches a plan focus line to the node's payload
        entries; cache ids stay content-keyed, so a focus change alone cannot
        invalidate stored summaries.
        """
        budget = self._payload_chars if payload_chars is None else payload_chars
        unit = self._policy.window_chars if window_chars is None else min(self._policy.window_chars, window_chars)
        payload: list[SummaryNode] = []
        chars_used = 0
        for node in nodes:
            parts: list[str] = []
            for child_id in node.children_ids:
                child = tree.nodes.get(child_id)
                if child is None:
                    continue
                text = self._planned_child_content(tree, child, plan_view) if plan_view is not None else self._child_content(tree, child)
                if text:
                    parts.append(text)
            content = "\n\n".join(parts)
            heading_chain = " / ".join(node.heading_chain) if node.heading_chain else ""
            windows = split_text_windows(content, unit) or [""]
            entry_ids = self._entry_ids(node.id, len(windows))
            state.entry_ids[node.id] = entry_ids
            done = state.done_for(node.id)
            focus = plan_view.focus_by_node.get(node.id) if plan_view is not None else None
            for entry_id, window in zip(entry_ids, windows, strict=True):
                if entry_id in done:
                    continue
                cached = self._cached_summary(window, heading_chain)
                if cached is not None:
                    done[entry_id] = cached
                    state.cached_entries.add(entry_id)
                    continue
                if budget and payload and chars_used + len(window) > budget:
                    # The payload is full: this window is asked in the next
                    # session (the node stays pending, so nothing is lost).
                    break
                entry = SummaryNode(id=entry_id, heading_chain=heading_chain, content=window)
                if focus:
                    entry["focus"] = focus
                payload.append(entry)
                chars_used += len(window)
            if state.is_complete(node.id):
                node.summary = self._merge_window_summaries(done, entry_ids)
        return payload

    def _apply_agentic_results(
        self,
        nodes: list[ChunkNode],
        payload: list[SummaryNode],
        results: dict[str, str],
        state: _WindowState,
        *,
        single_answer: str | None = None,
        model: str | None = None,
    ) -> set[str]:
        """Copy session summaries onto the batch's nodes and persist them in the cache.

        Returns the ids of the nodes that gained at least one window summary
        in this session — the signal that the session made progress. A session
        with one window may answer in prose instead of calling
        ``summarize_node()``: ``single_answer`` is then that window's summary,
        because the prompt already asked for this node's text and nothing else
        (run e14d5525 dropped nine nodes at the window floor that way).
        """
        if len(payload) == 1 and not results and single_answer and single_answer.strip():
            results[payload[0]["id"]] = single_answer.strip()
        content_by_id = {entry["id"]: entry["content"] for entry in payload}
        progressed: set[str] = set()
        for node in nodes:
            heading_chain = " / ".join(node.heading_chain) if node.heading_chain else ""
            done = state.done_for(node.id)
            for entry_id in state.ids_for(node.id):
                summary = results.get(entry_id, "").strip()
                if not summary:
                    continue
                done[entry_id] = summary
                progressed.add(node.id)
                content = content_by_id.get(entry_id, "")
                if content:
                    self._cache_store(content, heading_chain, summary, model=model)
            node.summary = self._merge_window_summaries(done, state.ids_for(node.id))
        return progressed

    def _cache_lookup(self, content: str, heading_chain: str, *, model: str | None = None) -> str | None:
        if self._cache is None:
            return None
        deps = self._cache_deps(content, heading_chain, model=model)
        result = self._cache.get(_CACHE_LAYER, deps)
        if isinstance(result, str):
            return result
        return None

    def _cache_store(self, content: str, heading_chain: str, summary: str, *, model: str | None = None) -> None:
        if self._cache is None:
            return
        deps = self._cache_deps(content, heading_chain, model=model)
        self._cache.set(_CACHE_LAYER, deps, summary)

    def _cache_deps(self, content: str, heading_chain: str, *, model: str | None = None) -> dict[str, str]:
        resolved = model
        if resolved is None and self._agent is not None:
            resolved = self._agent.model_string
        content_hash = hashlib.sha256(content.encode()).hexdigest()[:16]
        deps = {
            "content_hash": content_hash,
            "heading_chain": hashlib.sha256(heading_chain.encode()).hexdigest()[:16],
        }
        if not self._cache_ignore_model:
            deps["model"] = resolved or ""  # nocheck: summarizer cache deps, not wiki metadata
        return deps

    def _cache_models(self) -> tuple[str, ...]:
        """The model identities a stored summary may carry.

        The primary first, then the chain: a summary a fallback model wrote
        is a summary of that node, so the payload builder has to find it
        instead of asking the primary again for work that is done.
        """
        models = [self._agent.model_string]
        models.extend(agent.model_string for agent in self._fallback_agents)
        if self._cache_ignore_model:
            # The key carries no model, so one lookup covers every identity.
            return (models[0],)
        unique: list[str] = []
        for model in models:
            if model not in unique:
                unique.append(model)
        return tuple(unique)

    def _cached_summary(self, content: str, heading_chain: str) -> str | None:
        """The stored summary for this content, whichever model wrote it."""
        for model in self._cache_models():
            summary = self._cache_lookup(content, heading_chain, model=model)
            if summary:
                return summary
        return None

    def _planned_child_content(self, tree: ChunkTree, child: ChunkNode, plan_view: _PlanView) -> str:
        """Planned-path counterpart of ``_child_content``.

        A SKIP-decided child contributes nothing to its parent's payload —
        that is what the skip means. A child with no decision (a transitive
        skip under a SUMMARIZE branch) has its undecided subtree inlined leaf
        by leaf instead, so summarizing the branch never silently loses the
        skipped-under-it content. Worked children stop at their summary, as
        on the unplanned path.
        """
        if child.id in plan_view.skip_ids:
            return ""
        if child.summary:
            return child.summary
        if child.chunk is not None:
            return child.chunk.text
        if child.structured is not None:
            return structured_to_text(child.structured)
        parts = [self._planned_child_content(tree, tree.nodes[cid], plan_view) for cid in child.children_ids if cid in tree.nodes]
        return "\n\n".join(part for part in parts if part)

    @staticmethod
    def _run_session(
        agent: SummarizerAgent,
        payload: list[SummaryNode],
        root_id: str,
    ) -> tuple[str | None, SummarizerDeps, BaseException | None]:
        """Run one session, retrying a hard failure once with a fresh conversation.

        A tool the model mis-calls ends the run ("Tool 'write_memory' exceeded
        max retries count of 3", run 2026-11-29). That is an error, not
        evidence that the payload is too large, so the first attempt must not
        cost the payload a stall strike: a clean conversation usually escapes
        the loop, and only a second failure reaches the caller's usual remedy.
        A budget or size failure is a property of the payload and is returned
        at once - retrying it would only spend another full request.
        """
        if isinstance(agent, DirectSummarizerAgent):
            return NodeSummarizer._run_direct(agent, payload, root_id)
        deps = SummarizerDeps(nodes=payload, source_id=root_id)
        if len(payload) == 1:
            # A one-window session carries its text in the prompt
            # (summarizer_session_prompt.md.j2), so the peek tool has nothing
            # to add: the node is marked delivered, and a stray next_node()
            # answers with the pointer instead of pasting the same window twice
            # (run e14d5525 burned sixteen requests per single-node session).
            deps.delivered.add(payload[0]["id"])
        attempt = 0
        while True:
            try:
                return agent.run(deps), deps, None
            except Exception as exc:
                kind = classify_agent_failure(exc)
                if kind is AgentFailureKind.REQUEST_BUDGET or _is_oversize_payload(exc):
                    return None, deps, exc
                if attempt >= _SESSION_ERROR_RETRIES or deps.results:
                    return None, deps, exc
                attempt += 1
                logger.warning("Summarizer session failed (%s); retrying once with a fresh conversation", exc)
                deps = SummarizerDeps(nodes=payload, source_id=root_id)
                if len(payload) == 1:
                    deps.delivered.add(payload[0]["id"])

    @staticmethod
    def _run_direct(
        agent: DirectSummarizerAgent,
        payload: list[SummaryNode],
        root_id: str,
    ) -> tuple[None, SummarizerDeps, BaseException | None]:
        """Summarize each payload window in its own request, with no tools.

        A window's text already travels in the prompt, so a tool loop can add
        nothing but failure modes: a ``next_node()`` the model never calls, a
        ``summarize_node()`` with a mangled id, a request budget spent without
        recording anything, and an answer that runs to the reserve while the
        conversation re-sends every window (run 47ecb878: 109 sessions, 8
        nodes left unsummarized). One request per window records one summary,
        and a failure costs one window instead of stranding a batch.

        Measured on a reference tree (a local 35B model, same 7 128-character
        window): 33 s and 679 real summary characters without the tools; 145 s
        and 411 characters of "recorded" acknowledgement through them.
        """
        deps = SummarizerDeps(nodes=payload, source_id=root_id)
        for entry in payload:
            single = SummarizerDeps(nodes=[entry], source_id=root_id)
            attempt = 0
            while True:
                try:
                    text = agent.run(single).strip()
                except Exception as exc:
                    kind = classify_agent_failure(exc)
                    if not _is_oversize_payload(exc) and kind is not AgentFailureKind.REQUEST_BUDGET and attempt < _SESSION_ERROR_RETRIES:
                        attempt += 1
                        logger.warning("Summarizer window for %s failed (%s); retrying once", entry["id"], exc)
                        continue
                    return None, deps, exc
                if text:
                    deps.results[entry["id"]] = text
                break
        return None, deps, None

    @staticmethod
    def _report_fast_exhaustion(
        payload: list[SummaryNode],
        turns: dict[str, int],
        elapsed_s: float,
    ) -> None:
        """Name the loop when a session burns its whole turn budget in seconds.

        A budget-exhausted session that took minutes was generating; one that
        took seconds was repeating a call (run da2070aa: a single node spent
        16 turns in 17 s and recorded nothing). The turn histogram says which
        call it repeated, so the next run does not need a probe to find out.
        """
        if elapsed_s >= _FAST_BUDGET_EXHAUSTION_S:
            return
        histogram = ", ".join(f"{name} x{count}" for name, count in sorted(turns.items())) or "no tool call"
        logger.warning(
            "Summarizer session for %d window(s) spent its turn budget in %.1fs without a summary (%s)",
            len(payload),
            elapsed_s,
            histogram,
        )

    @staticmethod
    def _inherit_skipped(tree: ChunkTree, eligible: list[ChunkNode], work_ids: set[str]) -> list[ChunkNode]:
        """Give every skipped node the nearest summarized ancestor's summary.

        Returns the nodes left without any ancestor summary — they are
        summarized normally instead of staying empty.
        """
        holes: list[ChunkNode] = []
        for node in eligible:
            if node.id in work_ids:
                continue
            inherited = ""
            current = node.parent_id
            while current is not None and not inherited:
                parent = tree.nodes.get(current)
                if parent is None:
                    break
                inherited = parent.summary.strip()
                current = parent.parent_id
            if inherited:
                node.summary = inherited
            else:
                holes.append(node)
        return holes

    @staticmethod
    def _entry_ids(node_id: str, window_count: int) -> list[str]:
        """Payload ids for a node's windows.

        A node with a single window keeps its plain id, so payloads and
        caches stay identical to the un-windowed case; extra windows carry a
        ``#wN`` suffix.
        """
        if window_count <= 1:
            return [node_id]
        return [f"{node_id}#w{index + 1}" for index in range(window_count)]

    @staticmethod
    def _base_node_id(entry_id: str) -> str:
        """Node id behind a payload entry id (``id#wN`` → ``id``)."""
        return entry_id.split("#w", 1)[0]

    @staticmethod
    def _fully_cached_nodes(window: list[ChunkNode], state: _WindowState, already: set[str]) -> set[str]:
        """Nodes whose every window was answered by the cache.

        ``already`` holds the nodes counted by an earlier pass; a node is only
        counted once, and only when the cache answered *all* of its windows —
        a node whose second window still needs the model is model work.
        """
        found: set[str] = set()
        for node in window:
            if node.id in already or node.id in found or not state.is_complete(node.id):
                continue
            if all(entry_id in state.cached_entries for entry_id in state.ids_for(node.id)):
                found.add(node.id)
        return found

    @staticmethod
    def _merge_window_summaries(done: dict[str, str], entry_ids: list[str]) -> str:
        """Join the window summaries of one node in window order."""
        return "\n\n".join(done[entry_id].strip() for entry_id in entry_ids if entry_id in done and done[entry_id].strip())

    @staticmethod
    def _child_content(tree: ChunkTree, child: ChunkNode) -> str:
        """Return text representation of a child node for summary input."""
        if child.summary:
            return child.summary
        if child.chunk is not None:
            return child.chunk.text
        if child.structured is not None:
            return structured_to_text(child.structured)
        return ""


def _content_chars_for_window(tokens: int) -> int:
    """Characters of content one request may carry when the server serves *tokens*.

    A provider states its window, not its payload allowance: the answer
    reserve and the safety margin come off the top before any content is
    sized, exactly as they do for the configured window. Converting the
    stated number straight to characters keeps the request that just failed
    at the same size (a 4096-token window would be given a 10 240-character
    payload with no room to answer), so the governed budget arithmetic is
    applied to the learned window instead.
    """
    window = ContextWindow(max_input=max(1, tokens), max_output=max(1, tokens), source=ContextSource.SERVER)
    contract = ContextContract(stage="summarizer:window", shape=ContextShape.WINDOWED, window=window)
    return ContextGovernor().budget_for(contract).content_chars(DEFAULT_CHARS_PER_TOKEN)


def _is_oversize_payload(exc: BaseException) -> bool:
    """True when *exc* means the session payload exceeded a provider limit.

    A named input-window overflow (:data:`AgentFailureKind.CONTEXT_OVERFLOW`)
    and pydantic-ai's :class:`OutputTokenLimitExceeded` (``finish_reason ==
    'length'`` - the provider's default output ceiling, raised with no usable
    output) are both deterministic for a byte-identical payload, so the caller
    splits the batch instead of spending a stall retry on the same request.
    """
    return classify_agent_failure(exc) in {
        AgentFailureKind.CONTEXT_OVERFLOW,
        AgentFailureKind.OUTPUT_LIMIT,
    }


#: ``structured_to_text`` lives in ``kompend.core.models.structured`` — importing
#: it from here would pull the agent stack into the models layer and re-create
#: the chunking/agents/compilation circular import.

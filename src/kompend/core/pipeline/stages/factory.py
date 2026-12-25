"""Pipeline factory - builds WikiPipeline with default components."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from kompend.agents.base.context import default_trigger_fraction
from kompend.agents.context import ContextContract, ContextGovernor, ContextShape, session_history_chars
from kompend.agents.context_chunk import ContextChunkAgent, make_context_chunk_agent
from kompend.agents.summarizer import SummarizerAgent, make_summarizer_agent
from kompend.agents.traversal import TraversalPlan, decide_traversal_plan
from kompend.chunking.contextual import ContextualEnricher
from kompend.chunking.hierarchical import HierarchicalChunker
from kompend.chunking.outline import OutlineNode
from kompend.chunking.summarizer import (
    LevelPlan,
    NodeSummarizer,
    PlanContext,
    PlanEntry,
    PlanMode,
    SummarizerContentPolicy,
    SummarizerSessionPolicy,
    TraversalPlanner,
)
from kompend.compilation.base import BaseCompiler
from kompend.compilation.graph import GraphCompiler
from kompend.compilation.two_phase import TwoPhaseCompiler
from kompend.compilation.wicer import WiCERCompiler
from kompend.core.cache.store import (
    SUMMARIZER_PLAN_LAYER,
    CacheStore,
    summarizer_plan_deps,
    summarizer_policy_key,
    summarizer_task_hash,
)
from kompend.core.cancel import CancelState
from kompend.core.config._configs import DecisionConfig
from kompend.core.config.rumdl import resolve_rumdl_config
from kompend.core.pipeline.config import Compiler, PipelineConfig, Tier
from kompend.core.pipeline.stages.parse import build_resolver_chain
from kompend.core.pipeline.stages.pipeline import WikiPipeline
from kompend.core.store import vault_db_path
from kompend.core.templates import get_template_loader
from kompend.llm.context_window import ContextWindow, discover_context_window
from kompend.llm.decision import decision_model_string
from kompend.logging import get_logger
from kompend.output.base import BaseOutputWriter
from kompend.preprocessing.parsers import build_parser
from kompend.preprocessing.splitting import SourceSplitter
from kompend.preprocessing.splitting._build import build_splitter
from kompend.resolution.base import BaseResolver
from kompend.types import JSONDict

_TASK_TEMPLATE = "chunking/summarizer_traversal_task.md"

logger = get_logger(__name__)


class _TraversalPlannerAdapter:
    """Executor-side planner backed by the decision model.

    Implements the :class:`TraversalPlanner` protocol from
    ``kompend.chunking.summarizer`` on top of :func:`decide_traversal_plan`:
    one decision-model call per level, the resulting plan cached in the
    ``summarizer_plan`` cache layer keyed on tree identity, level depth,
    task statement, model, and budgets — a recompile of an unchanged tree
    never re-asks the decision model. The adapter owns task text and
    budgets; the executor owns only what it can compute from the tree.

    The tree budget is carried across levels here, not per level: each
    level is decided against the remaining ``budget_nodes`` (planned work
    is EXPAND plus SUMMARIZE — summaries are cheap but they are still
    planned nodes), and the excess over the remaining budget becomes SKIP
    entries with reason ``"budget"`` instead of silently overrunning the
    tree. The model's per-window validator tightens as the tree spends
    (each level is decided against the remaining budget), but verdicts are
    not trusted to hold it — the trim afterwards guarantees the count, so
    the enforcement survives model nondeterminism and cache hits alike. A
    level reached with nothing remaining is skipped without a model call.
    """

    #: SKIP reason for planned work the tree budget cannot hold. Fixed code
    #: text, like the executor's skip labels — never model prose.
    BUDGET_SKIP_REASON: Final = "budget"

    def __init__(
        self,
        *,
        decision: DecisionConfig,
        model: str,
        budget_nodes: int,
        budget_windows: int,
        budget_chars: int,
        cache_store: CacheStore | None,
        include_model: bool,
        task: str,
    ) -> None:
        self._decision = decision
        self._model = model
        self._budget_nodes = budget_nodes
        self._budget_windows = budget_windows
        self._budget_chars = budget_chars
        self._cache = cache_store
        self._include_model = include_model
        self._task = task
        # Remaining tree budget per walk, keyed by tree hash. A walk always
        # opens at depth 1 (the root's children), so a depth-1 call resets
        # the counter; deeper calls spend it down. Entries are small ints,
        # one per tree planned in this pipeline run.
        self._remaining: dict[str, int] = {}

    def plan_level(self, *, outline: Sequence[OutlineNode], depth: int, context: PlanContext) -> LevelPlan | None:
        # A new walk always opens at depth 1, so this resets the tree
        # budget even when an earlier walk of the same tree aborted
        # mid-way (a decline falls back to the full tree, no planner).
        fresh_walk = depth <= 1 or context.tree_hash not in self._remaining
        remaining = self._budget_nodes if fresh_walk else self._remaining[context.tree_hash]
        if remaining <= 0:
            # Nothing left to spend: skip without a model call. Deliberately
            # uncached — this plan is budget state, not a decision, and
            # caching it would lock later walks into the most pessimistic
            # outcome even when their remaining budget is larger.
            return LevelPlan(entries=tuple(PlanEntry(node_id=entry.node_id, mode=PlanMode.SKIP, reason=self.BUDGET_SKIP_REASON) for entry in outline))
        deps = summarizer_plan_deps(
            tree_hash=context.tree_hash,
            task_hash=summarizer_task_hash(self._task, ""),
            model=self._model,
            policy=summarizer_policy_key("auto", max_nodes=self._budget_nodes, max_windows=self._budget_windows),
            include_model=self._include_model,
            depth=depth,
        )
        level: LevelPlan | None = None
        if self._cache is not None:
            cached = self._cache.get_dict(SUMMARIZER_PLAN_LAYER, deps)
            if cached is not None:
                level = _level_plan_from_cache(cached)
        if level is None:
            plan = decide_traversal_plan(
                self._decision,
                title=context.title,
                purpose=f"Compiled wiki for {context.title}",
                task=self._task,
                outline=list(outline),
                depth=depth,
                budget_nodes=remaining,
                budget_windows=self._budget_windows,
                budget_chars=self._budget_chars,
                model=self._model,
            )
            if plan is None:
                return None
            level = _level_plan_from_traversal(plan)
            if self._cache is not None:
                # Cache the decision, not the trimmed plan: the trim below
                # is budget state, and reusing it would lock later walks
                # into a stale outcome.
                self._cache.set(SUMMARIZER_PLAN_LAYER, deps, _cache_payload(level))
        # The trim runs on cached plans too: a hit must spend from, and
        # hold to, the current walk's remaining budget, not the remaining
        # of the walk that populated the entry.
        trimmed, spent = _trim_to_remaining(level.entries, remaining)
        self._remaining[context.tree_hash] = remaining - spent
        return LevelPlan(entries=trimmed) if spent != len(level.entries) else level


def _trim_to_remaining(entries: tuple[PlanEntry, ...], remaining: int) -> tuple[tuple[PlanEntry, ...], int]:
    """Cap one level's planned work at the remaining tree budget.

    Planned work is EXPAND plus SUMMARIZE — summaries are cheap but they
    are still planned nodes. The excess becomes SKIP entries with the
    adapter's budget reason, SUMMARIZE-first and trailing-first: the
    model's EXPAND verdicts mark the dense branches and are kept
    preferentially, so a capped plan keeps full treatment where the model
    judged the content densest. Returns the trimmed entries and the kept
    planned-work count.
    """
    spend = sum(1 for entry in entries if entry.mode is PlanMode.EXPAND or entry.mode is PlanMode.SUMMARIZE)
    over = spend - remaining
    if over <= 0:
        return entries, spend
    trimmed: set[str] = set()
    for mode in (PlanMode.SUMMARIZE, PlanMode.EXPAND):
        for entry in reversed(entries):
            if over <= 0:
                break
            if entry.node_id not in trimmed and entry.mode is mode:
                trimmed.add(entry.node_id)
                over -= 1
        if over <= 0:
            break
    kept = [
        PlanEntry(node_id=entry.node_id, mode=PlanMode.SKIP, reason=_TraversalPlannerAdapter.BUDGET_SKIP_REASON) if entry.node_id in trimmed else entry
        for entry in entries
    ]
    return tuple(kept), spend - len(trimmed)


def _cache_payload(level: LevelPlan) -> JSONDict:
    """Plan entries as a JSON-safe dict for the ``summarizer_plan`` layer.

    Modes are stored as their plain string values — the cache never holds
    enums, so reading it needs no enum registry.
    """
    return {
        "entries": [
            {
                "node_id": entry.node_id,
                "mode": entry.mode.value,
                "focus": entry.focus,
                "reason": entry.reason,
            }
            for entry in level.entries
        ]
    }


def _level_plan_from_cache(payload: JSONDict) -> LevelPlan:
    """Rebuild a level plan from its cached JSON shape.

    Entries that lost their shape (hand-edited cache, older schema) are
    skipped — a degraded plan degrades to EXPAND in the executor, never to
    a dropped subtree.
    """
    raw_entries = payload.get("entries", [])
    entries: list[PlanEntry] = []
    for raw in raw_entries if isinstance(raw_entries, list) else []:
        if not isinstance(raw, dict):
            continue
        node_id = raw.get("node_id")
        mode = raw.get("mode")
        focus = raw.get("focus")
        reason = raw.get("reason")
        if not isinstance(node_id, str) or not isinstance(mode, str):
            continue
        entries.append(
            PlanEntry(
                node_id=node_id,
                mode=PlanMode(mode),
                focus=focus if isinstance(focus, str) else None,
                reason=reason if isinstance(reason, str) else None,
            )
        )
    return LevelPlan(entries=tuple(entries))


def _level_plan_from_traversal(plan: TraversalPlan) -> LevelPlan:
    """Convert the planner's pydantic plan to the executor's dataclass plan."""
    entries = tuple(
        PlanEntry(
            node_id=entry.node_id,
            mode=PlanMode(entry.mode.value),
            focus=entry.focus,
            reason=entry.reason,
        )
        for entry in plan.entries
    )
    return LevelPlan(entries=entries)


def build_pipeline(
    config: PipelineConfig,
    *,
    cancel: CancelState | None = None,
) -> WikiPipeline:
    """Shared factory used by both CLI and MCP.

    Constructs a WikiPipeline with default components:
    - The parsecraft parser, wired from ``config.parser_options``
    - HierarchicalChunker
    - Compiler selected by ``config.compiler``:
      - ``"graph"``: TwoPhaseCompiler wrapping GraphCompiler (default)
      - ``"wicer"``: WiCERCompiler wrapping TwoPhaseCompiler — EXPERIMENTAL,
        benchmark-only whole-corpus mode; refused unless
        ``config.experimental_wicer_whole_corpus`` is set. Targeted
        refinement (the supported path) lives in ``kompend refine``.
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
    summarizer_agent: SummarizerAgent | None = None
    enricher_agent: ContextChunkAgent | None = None
    chunker_context_window = None
    summary_cache: CacheStore | None = None
    planner: TraversalPlanner | None = None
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
        # Characters of node content one request against this window may
        # carry. The summarizer's payload budget, its per-window split and the
        # traversal planner's char budget are the same quantity: a plan can
        # only shape what a session could summarize, and a window bigger than
        # the request simply costs more calls for no gain.
        #
        # Sized through RequestBudget, not `cw.input_budget()`: the answer
        # reserve alone is not enough. The safety margin and the density floor
        # are what keep a planned request inside the window; a payload built
        # from the raw input budget can exceed it, and compaction cannot
        # shrink a single part that large.
        session_contract = ContextContract(
            stage="summarizer:session",
            shape=ContextShape.SESSION,
            window=cw,
            utilization=config.llm.request_utilization,
        )
        session_budget = ContextGovernor().budget_for(session_contract)
        payload_chars = session_budget.content_chars(config.llm.default_chars_per_token)
        # A session's payload becomes the history it then reasons over, so it
        # must stay under the compaction trigger: the trigger is where the
        # harness folds the very content it just received, and a payload at
        # the window's full content budget sits above it. Half the trigger
        # leaves room for the system prompt, the plan view and the answers.
        payload_chars = min(
            payload_chars,
            session_history_chars(
                session_contract,
                chars_per_token=config.llm.default_chars_per_token,
                trigger_fraction=default_trigger_fraction(),
            ),
        )
        summary_cache = CacheStore(config.paths.cache_dir)
        if config.budget.summary_traversal == "auto":
            traversal_model = config.budget.summary_traversal_model or decision_model_string(config.decision)
            if traversal_model is not None:
                planner = _TraversalPlannerAdapter(
                    decision=config.decision,
                    model=traversal_model,
                    budget_nodes=config.budget.summary_traversal_max_nodes,
                    budget_windows=config.budget.summary_traversal_max_windows,
                    budget_chars=payload_chars,
                    cache_store=summary_cache,
                    include_model=not config.cache_ignore_model,
                    task=get_template_loader().get_text(_TASK_TEMPLATE),
                )
        summarizer_agent = make_summarizer_agent(
            model_string=model,
            timeout=config.llm.request_ceiling_s,
            skills=config.skills,
            context_window=cw.max_input,
            requests_per_node=config.budget.summary_requests_per_node,
            llm=config.llm,
            memory_dir=config.paths.agent_memory_dir,
            direct=True,
        )
        # The chain of fallback models is asked for a payload the primary
        # model refused. The pydantic-ai failover covers a failed model call
        # only; a payload the provider refuses is raised after the response
        # (finish_reason='length' with no content), so the chain never sees
        # it and the node stays unsummarized (run 9df83a8a: 11 nodes dropped
        # at 25-35 minutes each). Each fallback agent carries the models
        # after it, so a chain of three tries three models in turn.
        fallback_chain = [entry for entry in config.llm.fallback_chain if entry and entry != model]
        fallback_agents = [
            make_summarizer_agent(
                model_string=fallback_model,
                timeout=config.llm.request_ceiling_s,
                skills=config.skills,
                # The payload is the one the primary refused, so the primary's
                # window is the yardstick: a fallback with a larger window
                # gets room to answer, a fallback with a smaller one refuses
                # quickly instead of being planned for a window it lacks.
                context_window=cw.max_input,
                requests_per_node=config.budget.summary_requests_per_node,
                llm=config.llm.model_copy(update={"fallback_chain": fallback_chain[index + 1 :]}),
                memory_dir=config.paths.agent_memory_dir,
                direct=True,
            )
            for index, fallback_model in enumerate(fallback_chain)
        ]
        if config.search.contextual.enabled:
            enricher_agent = make_context_chunk_agent(
                model_string=model,
                timeout=config.llm.request_ceiling_s,
                skills=config.skills,
                context_window=cw.max_input,
                llm=config.llm,
            )
        resolver = build_resolver_chain(config)

        if config.compiler == Compiler.WICER:
            if not config.experimental_wicer_whole_corpus:
                msg = (
                    'compiler = "wicer" no longer selects a compile backend: whole-corpus WiCER '
                    "recompiles every unit (a new pin set changes the generation conversation id). "
                    "Use 'kompend refine' for targeted refinement, or set "
                    "compile.experimental_wicer_whole_corpus = true to run the experimental "
                    "benchmark-only whole-corpus mode explicitly."
                )
                raise ValueError(msg)
            base_compiler = WiCERCompiler(
                config=config,
                base_compiler=build_two_phase_compiler(config, context_window=cw),
                context_window=cw,
            )
        elif config.compiler == Compiler.GRAPH:
            base_compiler = build_two_phase_compiler(config, context_window=cw)
        else:
            msg = f"Unknown compiler: {config.compiler!r}"
            raise ValueError(msg)

    return WikiPipeline(
        config=config,
        parser=parser,
        cancel=cancel,
        splitter=splitter,
        chunker=HierarchicalChunker(
            context_window=chunker_context_window,
            chunk_size_min=config.budget.chunk_size_min,
            chunk_size_max=config.budget.chunk_size_max,
            summary_chunk_threshold=config.budget.summary_chunk_threshold,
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
        summarizer=NodeSummarizer(
            agent=summarizer_agent,
            cache_store=summary_cache,
            content_policy=SummarizerContentPolicy.from_config(config.budget, payload_chars=payload_chars),
            cache_ignore_model=config.cache_ignore_model,
            session_policy=SummarizerSessionPolicy(
                batch_size=config.budget.summary_session_batch_size,
                stall_retries=config.budget.summary_session_stall_retries,
                recovery_sessions=config.budget.summary_recovery_sessions,
                payload_chars=payload_chars,
            ),
            planner=planner,
            ledger_db_path=vault_db_path(config.paths.cache_dir),
            fallback_agents=fallback_agents,
        ),
        enricher=ContextualEnricher(agent=enricher_agent) if enricher_agent is not None else None,
    )


def build_two_phase_compiler(config: PipelineConfig, *, context_window: ContextWindow | None = None) -> TwoPhaseCompiler:
    """The graph-backend compiler: ``TwoPhaseCompiler`` over ``GraphCompiler``.

    Shared by :func:`build_pipeline` and ``kompend refine`` — refinement always
    regenerates through this flow, whatever backend the vault config selects
    (the experimental whole-corpus WiCER backend wraps it too).
    """
    model = config.llm.default_model
    if not model:
        msg = "LLM model required for the two-phase compiler"
        raise ValueError(msg)
    cw = context_window or discover_context_window(model, llm_config=config.llm)
    return TwoPhaseCompiler(
        config=config,
        base=GraphCompiler(
            model=model,
            min_content_length=config.budget.min_content_length,
            min_concept_sources=config.budget.min_concept_sources,
            max_concept_pages=config.budget.max_concept_pages,
            display=config.display,
        ),
        context_window=cw,
    )

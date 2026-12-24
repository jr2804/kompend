"""Reference-extraction flow — detect and parse bibliographic references.

Extracted from :class:`TwoPhaseCompiler` to keep :mod:`flows` as the home
for all compilation flow logic. Runs before the main extraction phase:

1. Concatenate all chunks for a source into full text.
2. Locate the pieces that carry bibliographic entries with
   :func:`~kompend.compilation.reference_navigation.locate_regions` - the
   decision model answers a typed yes/no per piece (heading path included),
   and an oversized piece is split, never truncated. There is no regex:
   citation styles and section positions do not share a spelling.
3. If a reference section is found, run
   :class:`~kompend.agents.reference_extraction.ReferenceExtractionAgent`
   on it (split into context-window-sized windows when the section
   exceeds the discovered budget) and store results in
   :class:`~kompend.core.pipeline.references.ReferenceStore`. A section
   whose windows all answered is cached as one unit, so a later run that
   splits it differently reuses the merged result; a section with a failed
   window is not cached.
4. Strip the reference section from the chunks so the extraction phase
   sees only substantive content.
"""

from __future__ import annotations

import functools
import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Final, Protocol

from pydantic_ai.exceptions import ModelQuotaExceededError
from pydantic_ai.messages import ModelMessage

from kompend.agents.context import ContextContract, ContextGovernor, ContextShape
from kompend.agents.deps import PipelineAgentDeps
from kompend.agents.failure import UnitFailureLog
from kompend.agents.reference_extraction import ReferenceExtractionAgent
from kompend.compilation.reference_navigation import (
    DecisionModelJudge,
    NavigationQuestion,
    cache_identity,
    locate_regions,
)
from kompend.compilation.two_phase.core import tokens_to_chars
from kompend.compilation.two_phase.state import TwoPhaseRuntime
from kompend.core.cache.store import CacheStore
from kompend.core.models import ResolvedChunk
from kompend.core.models.enums import MetadataField
from kompend.core.models.references import Reference, ReferenceResolutionOutput
from kompend.core.paths import rel_to_vault
from kompend.core.pipeline.references import ReferenceStore
from kompend.core.templates import get_template_loader
from kompend.core.text.windows import split_text_windows
from kompend.llm.context_window import discover_context_window
from kompend.llm.request_budget import DEFAULT_CHARS_PER_TOKEN, calibrated_density_for, chars_to_tokens
from kompend.logging import get_logger

#: System-prompt template of the reference extraction agent. Its rendered
#: length is measured (the same way ``two_phase.py`` measures the
#: extraction/generation system prompts) so the window budget accounts for
#: the fixed per-request cost.
_REFERENCE_SYSTEM_TEMPLATE = "compilation/reference_extraction_system.md.j2"

#: How much larger the parsed reference JSON is than the raw citation text.
#: The schema repeats the original citation in ``raw`` and adds parsed
#: fields (title, authors, year, doi, url, ...), so a window of raw
#: bibliography expands roughly threefold in the response. The window
#: budget divides the output ceiling by this factor — a window whose
#: references do not fit the ceiling truncates the response and fails the
#: extraction with ``Exceeded maximum output retries``.
_REFERENCE_JSON_EXPANSION: float = 3.0

#: How often a failing window may be halved before it is recorded as failed.
_MAX_WINDOW_DEPTH: Final[int] = 2

#: A window below this size is not worth halving: the answer is short already.
_MIN_HALVABLE_WINDOW: Final[int] = 600


#: Cache layer for parsed windows. A window is a pure function of its text,
#: the prompt and the model, so a re-run is free and a cancel keeps every
#: completed window.
_REFERENCE_CACHE_LAYER: Final[str] = "reference"

#: The templates that decide what the extraction prompt says. Their text is
#: hashed into the cache key so an edited prompt misses instead of replaying
#: an answer written for a different question.
_REFERENCE_PROMPT_TEMPLATES: Final[tuple[str, ...]] = (
    "compilation/reference_extraction_prompt.md.j2",
    _REFERENCE_SYSTEM_TEMPLATE,
)

logger = get_logger(__name__)


class ReferenceResolver(Protocol):
    """Minimal resolver surface used by :func:`resolve_unresolved_references`.

    :class:`~kompend.agents.reference_resolver.ReferenceResolverAgent` satisfies
    this structurally; tests use a lightweight stub.
    """

    def run(
        self,
        deps: PipelineAgentDeps,
        *,
        message_history: list[ModelMessage] | None = None,
    ) -> ReferenceResolutionOutput: ...


def run_reference_extraction(  # noqa: PLR0915 — per-window retry ladder; long by design
    compiler: TwoPhaseRuntime,
    chunks: list[ResolvedChunk],
    store: ReferenceStore,
) -> None:
    """Extract bibliographic references from each source.

    For each source, navigate its chunks with the decision model, parse the
    located pieces with the LLM agent, and store results. Mutates *store* in
    place.

    Oversized sections are split into line-aligned windows that fit the
    discovered context-window budget (see ``_reference_char_budget``) and
    parsed window by window; results are merged per source. Every window
    is processed — no window is skipped to save cost — and a failing
    window is skipped so the remaining windows still contribute their
    references.

    Logs a summary at the end. A failing window is retried as two smaller
    windows (twice at most) and only then skipped, so the remaining windows
    still contribute their references; the batch stops
    with an error when more windows failed than
    ``compile.llm.batch_failure_threshold_ratio`` allows.
    """
    model_string = compiler._model  # noqa: SLF001
    timeout = compiler._timeout  # noqa: SLF001
    base_dir = compiler._config.paths.base_dir  # noqa: SLF001

    # Group chunks by source (same pattern as run_extraction). Labels are
    # vault-relative so they persist relocatable in references.json.
    by_source: dict[str, list[ResolvedChunk]] = defaultdict(list)
    for rc in chunks:
        label = rel_to_vault(rc.chunk.source_file or "unknown", base_dir)
        by_source[label].append(rc)

    num_sources = len(by_source)
    total_refs = 0

    # One failure vocabulary for the whole batch: every failed window is
    # recorded with its kind, and the batch fails loudly when more windows
    # failed than the configured ratio allows.
    failures = UnitFailureLog(
        stage="references.extraction",
        ratio=compiler._config.llm.batch_failure_threshold_ratio,
        min_units=compiler._config.llm.batch_failure_threshold_min,
    )

    agent: ReferenceExtractionAgent | None = None
    max_window_chars = 0
    if model_string:
        try:
            agent = ReferenceExtractionAgent(
                model_string=model_string,
                timeout=timeout,
                reasoning_effort=compiler._config.llm.reasoning_effort,
                context_window=compiler._context_window.max_input,
                usage_tracker=compiler._usage_tracker,
                # Salvage a truncated reference list instead of failing the
                # window: the delta-retry hook (enabled by the agent's
                # ``supports_delta_retry`` opt-in) repairs partial JSON and
                # merges it across retries.
                delta_retry_enabled=compiler._config.llm.delta_retry_enabled,
                llm=compiler._config.llm,
            )
            max_window_chars = _reference_char_budget(compiler)
        except Exception as exc:  # agent construction may fail without model
            logger.warning("ReferenceExtractionAgent init failed: %s — skipping reference extraction", exc)
            return

    if agent is None:
        logger.debug("TwoPhase: no model configured - reference extraction skipped")
        return

    decision = compiler._config.decision
    if decision.resolved_model() is None:
        # Without a decision model there is no navigation, and a regex is not
        # a fallback (see reference_navigation). Extract nothing and say why.
        logger.warning(
            "TwoPhase: no decision model configured - reference navigation cannot run, so no references are extracted (enable [decision] with a model)"
        )
        return
    judge = DecisionModelJudge(decision, fallback_models=compiler._config.llm.fallback_chain)
    material_budget = _navigation_material_chars(compiler)
    verdict_identity = cache_identity(decision, ignore_model=compiler._config.cache_ignore_model)
    nav_cache = None if compiler._config.no_cache else compiler._cache_store

    for source_idx, (source, source_chunks) in enumerate(by_source.items(), start=1):
        compiler._report(source_idx - 1, num_sources, f"references · {Path(source).name}")
        regions = locate_regions(
            source_chunks,
            judge=judge,
            material_budget=material_budget,
            cache=nav_cache,
            cache_identity=verdict_identity,
            question=NavigationQuestion.REFERENCE_LIST,
        )
        ref_section = "\n\n".join(region.text for region in regions)

        if not ref_section:
            logger.info("TwoPhase: navigation found no reference list in '%s'", source)
            continue

        logger.info(
            "TwoPhase: references [%d/%d] %s — %d chars",
            source_idx,
            num_sources,
            Path(source).name,
            len(ref_section),
        )

        windows = [ref_section] if len(ref_section) <= max_window_chars else split_text_windows(ref_section, max_window_chars)
        if len(windows) > 1:
            logger.info(
                "TwoPhase: references [%d/%d] %s — %d chars split into %d window(s)",
                source_idx,
                num_sources,
                Path(source).name,
                len(ref_section),
                len(windows),
            )

        refs: list[Reference] = []
        cache_store = None if compiler._config.no_cache else compiler._cache_store
        ignore_model = compiler._config.cache_ignore_model
        # The section is the cache unit, not the window: a window is derived
        # from the model's context/output budget, so a model or budget change
        # re-splits the section and every window hash would miss even though
        # the reference text is unchanged (run 5e1af15a re-read 426 windows
        # that an earlier 538-window run had already parsed).
        section_deps = None if cache_store is None else _reference_cache_deps(source, ref_section, model_string, ignore_model=ignore_model)
        section_cached = cache_store.get_dict(_REFERENCE_CACHE_LAYER, section_deps) if cache_store is not None and section_deps else None
        cached_section_refs: object = section_cached.get("references") if isinstance(section_cached, dict) else None
        source_from_cache = isinstance(cached_section_refs, list)
        if source_from_cache:
            refs = [Reference.model_validate(item) for item in cached_section_refs]
            logger.info(
                "TwoPhase: references for '%s' served from the section cache (%d references)",
                source,
                len(refs),
            )

        def _attempt(
            text: str,
            unit: str,
            depth: int,
            *,
            cache_store: CacheStore | None = cache_store,
            source: str = source,
            ignore_model: bool = ignore_model,
        ) -> tuple[list[Reference], Exception | None]:
            """Parse one window; on a failure re-ask it as two smaller windows.

            A window that a model cannot answer in one response is a size
            signal, not a dead end: the same content split in half gives the
            model a shorter answer to produce. Both halves failing ends the
            window with the failure it reported, recorded once.
            """
            deps = None if cache_store is None else _reference_cache_deps(source, text, model_string, ignore_model=ignore_model)
            cached = cache_store.get_dict(_REFERENCE_CACHE_LAYER, deps) if cache_store is not None and deps else None
            if cached is not None:
                cached_refs = cached.get("references")
                if isinstance(cached_refs, list):
                    return [Reference.model_validate(item) for item in cached_refs], None
            try:
                result = agent.run(PipelineAgentDeps(text=text, source_id=source))
            except ModelQuotaExceededError:
                # The model is tripped for the rest of this run: every later
                # window would be refused before it left the process. Halving
                # and re-asking spends the retry only to collect the same
                # refusal, so the stage stops here instead.
                raise
            except Exception as exc:
                halves = _halve_window(text)
                if depth >= _MAX_WINDOW_DEPTH or halves is None:
                    return [], exc
                logger.info(
                    "TwoPhase: reference window %s failed (%s) - retrying as two smaller windows",
                    unit,
                    type(exc).__name__,
                )
                collected: list[Reference] = []
                failure: Exception | None = None
                for part_idx, half in enumerate(halves, start=1):
                    got, err = _attempt(half, f"{unit}.{part_idx}", depth + 1)
                    collected.extend(got)
                    failure = err or failure
                return collected, failure
            if not result:
                return [], None
            if cache_store is not None and deps is not None:
                cache_store.set(
                    _REFERENCE_CACHE_LAYER,
                    deps,
                    {"references": [ref.model_dump() for ref in result.references]},
                )
            return list(result.references), None

        source_failed = False
        if not source_from_cache:
            for win_idx, window in enumerate(windows, start=1):
                compiler._report(source_idx - 1, num_sources, f"references · {Path(source).name} — window {win_idx}/{len(windows)}")
                failures.attempted()
                parsed, failure = _attempt(window, f"{source}#{win_idx}", 0)
                refs.extend(parsed)
                logger.info(
                    "TwoPhase: references [%d/%d] %s window %d/%d done — %d reference(s)",
                    source_idx,
                    num_sources,
                    Path(source).name,
                    win_idx,
                    len(windows),
                    len(parsed),
                )
                if failure is not None:
                    source_failed = True
                    # One failed planned window, however many retries it took.
                    failures.record(unit=f"{source}#{win_idx}", exc=failure)

        if not source_from_cache and not source_failed and cache_store is not None and section_deps is not None:
            # Only a complete section is worth storing: a partially answered
            # one would be served next run as if all its windows had passed.
            cache_store.set(
                _REFERENCE_CACHE_LAYER,
                section_deps,
                {"references": [ref.model_dump() for ref in refs]},
            )

        # Stamp each reference with the citing source
        for ref in refs:
            ref.citing_source = source
            if not ref.id:
                # Generate a fallback id from the short label
                ref.id = ref.short_label().lower().replace(" ", "_")

        count = store.add_source(source, refs)
        total_refs += count
        logger.info("TwoPhase: extracted %d references from '%s'", count, source)

    if total_refs > 0:
        store.save()
        logger.info(
            "TwoPhase: reference extraction complete — %d references from %d source(s)",
            total_refs,
            store.source_count(),
        )

    failures.check()
    if failures.failures:
        logger.warning("%s", failures.summary())


def _navigation_material_chars(compiler: TwoPhaseRuntime) -> int:
    """Characters one navigation question may carry.

    The judge reads the material plus its own prompt, so the material is
    what a :class:`~kompend.llm.request_budget.RequestBudget` leaves of the
    judge model's window after the system prompt and the answer reserve.
    A window that cannot be discovered degrades to the run's window - the
    cascade then splits more, which costs calls but loses nothing.
    """
    decision = compiler._config.decision  # noqa: SLF001 - flow/runtime contract
    model = decision.resolved_model()
    if model is None:
        return 0
    try:
        cw = discover_context_window(model, llm_config=compiler._config.llm)  # noqa: SLF001
    except (ValueError, LookupError):
        cw = compiler._context_window  # noqa: SLF001 - the run's window is the honest fallback
    chars_per_token = calibrated_density_for(  # noqa: SLF001
        compiler._config.llm,
        compiler._usage_tracker,
        model,
    )
    contract = ContextContract(
        stage="references:navigation",
        shape=ContextShape.SINGLE,
        window=cw,
        reserved={"system": _navigation_system_tokens(chars_per_token)},
        chars_per_token=chars_per_token,
    )
    return ContextGovernor().budget_for(contract).content_chars(chars_per_token)


@functools.lru_cache(maxsize=1)
def _navigation_system_tokens(chars_per_token: float = DEFAULT_CHARS_PER_TOKEN) -> int:
    """Estimated token cost of the larger navigation system prompt."""
    loader = get_template_loader()
    prompts = (
        loader.get_body("decision/reference_navigation_list_system.md.j2"),
        loader.get_body("decision/reference_navigation_citation_system.md.j2"),
    )
    return chars_to_tokens(max(len(prompt) for prompt in prompts), chars_per_token=chars_per_token)


def _halve_window(text: str) -> list[str] | None:
    """Split *text* into two line-aligned halves, or ``None`` when too short."""
    if len(text) < 2 * _MIN_HALVABLE_WINDOW:
        return None
    halves = split_text_windows(text, max(1, len(text) // 2))
    return halves if len(halves) > 1 else None


def _reference_cache_deps(source: str, window: str, model: str | None, *, ignore_model: bool) -> dict[str, str]:
    """Cache identity for one reference window: the text, the prompt, the model."""
    deps = {
        "source": source,
        "window": hashlib.sha256(window.encode("utf-8")).hexdigest(),
        "prompt": _reference_prompt_identity(),
    }
    if not ignore_model:
        deps[MetadataField.MODEL] = model or ""
    return deps


@functools.cache
def _reference_prompt_identity() -> str:
    """A hash of the templates that decide what the extraction prompt says."""
    loader = get_template_loader()
    parts: list[str] = []
    for template in _REFERENCE_PROMPT_TEMPLATES:
        try:
            parts.append(loader.get_text(template))
        except FileNotFoundError:
            # A template missing from the loader's search path still keys the
            # cache - by its name, so the payload cannot masquerade as current.
            parts.append(template)
    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()[:16]


def _reference_char_budget(compiler: TwoPhaseRuntime) -> int:
    """Character budget for one reference-extraction window.

    Two bounds apply and the smaller one wins:

    1. *Context* - the discovered context window minus the estimated system
       prompt, the reserved output and the shared context safety margin.
       Without it a large section can exceed the provider's window.
    2. *Output* — the output ceiling divided by
       :data:`_REFERENCE_JSON_EXPANSION`. The parsed reference list
       repeats the raw citation text, so a window whose references do not
       fit the ceiling produces a truncated response and a failed
       extraction (``Exceeded maximum output retries``).

    The context bound comes from
    :class:`~kompend.llm.request_budget.RequestBudget`, so this stage sizes
    itself the same way every other stage does.
    """
    cw = compiler._context_window  # noqa: SLF001 - flow/runtime contract
    chars_per_token = calibrated_density_for(  # noqa: SLF001
        compiler._config.llm,
        compiler._usage_tracker,
        compiler._model or "",
    )
    sys_tokens = _reference_system_tokens(chars_per_token)
    out_tokens = _reference_answer_tokens(compiler)
    contract = ContextContract(
        stage="references",
        shape=ContextShape.WINDOWED,
        window=cw,
        reserved={"system": sys_tokens},
        answer_tokens=out_tokens,
    )
    budget = ContextGovernor().budget_for(contract)
    context_chars = budget.content_chars(chars_per_token)
    output_chars = tokens_to_chars(
        max(1, int(out_tokens / _REFERENCE_JSON_EXPANSION)),
        chars_per_token=chars_per_token,
    )
    result = min(context_chars, output_chars)
    logger.info(
        "TwoPhase: reference budget (%s) -> %d chars per window (context %d chars, output %d chars)",
        budget.report(),
        result,
        context_chars,
        output_chars,
    )
    return result


def _reference_answer_tokens(compiler: TwoPhaseRuntime) -> int:
    """Tokens one reference-extraction request leaves free for its answer.

    Derived from the model's window (``ContextWindow.answer_reserve``), not
    from a configured ceiling: kompend never sends ``max_tokens``, so the
    window is the only real bound.
    """
    return compiler._context_window.answer_reserve  # noqa: SLF001


@functools.lru_cache(maxsize=1)
def _reference_system_tokens(chars_per_token: float = DEFAULT_CHARS_PER_TOKEN) -> int:
    """Estimated token cost of the reference-extraction system prompt.

    Measured with the configured chars-per-token heuristic
    (``compile.llm.default_chars_per_token``), the same ratio every other
    budget in the pipeline is measured with.
    """
    system = get_template_loader().get_body(_REFERENCE_SYSTEM_TEMPLATE)
    return chars_to_tokens(len(system), chars_per_token=chars_per_token)


def resolve_unresolved_references(
    store: ReferenceStore,
    agent: ReferenceResolver,
    timeout: float,
    *,
    source: str | None = None,
    dry_run: bool = False,
    failure_ratio: float | None = None,
    failure_min_units: int | None = None,
) -> int:
    """Resolve missing DOIs/URLs for references that lack them.

    Iterates references that have neither a DOI nor a URL (optionally
    filtered to a single *source*), asks the resolver *agent* to recover a
    canonical identifier, and writes it back to the store. When *dry_run*
    is true, the store is not saved and nothing is persisted.

    Returns the number of references resolved. A failing entry is skipped
    so the remaining entries still resolve; the batch stops with an error
    when more entries failed than *failure_ratio* allows.

    Parameters
    ----------
    store:
        The reference store to resolve against (mutated in place).
    agent:
        A constructed :class:`~kompend.agents.reference_resolver.ReferenceResolverAgent`.
    timeout:
        Per-call timeout forwarded to the agent's deps.
    source:
        When given, only this source's unresolved references are scanned.
    dry_run:
        When true, do not persist resolved identifiers to disk.
    failure_ratio:
        Share of failed entries that ends the batch. Defaults to the
        shared failure-path default (0.5); pass
        ``compile.llm.batch_failure_threshold_ratio`` to follow the
        configured value.
    failure_min_units:
        Number of entries below which the ratio is not meaningful.
        Defaults to the shared failure-path default (5); pass
        ``compile.llm.batch_failure_threshold_min`` to follow the
        configured value.
    """
    pairs = store.unresolved_indices(source)
    if not pairs:
        return 0

    total = len(pairs)
    resolved = 0

    failures = UnitFailureLog(stage="references.resolution")
    if failure_ratio is not None:
        failures.ratio = failure_ratio
    if failure_min_units is not None:
        failures.min_units = failure_min_units

    for i, (src, idx) in enumerate(pairs, 1):
        refs = store.get_source(src)
        if idx >= len(refs):
            continue
        ref = refs[idx]
        query_text = ref.raw or ref.title or ref.short_label()
        if not query_text:
            continue

        label = ref.short_label() or ref.id or f"entry {idx}"
        logger.info(
            "TwoPhase: resolve [%d/%d] %s — %s",
            i,
            total,
            Path(src).name,
            label,
        )

        deps = PipelineAgentDeps(text=query_text, source_id=src)
        failures.attempted()
        try:
            result = agent.run(deps)
        except Exception as exc:
            failures.record(unit=f"{src}#{idx}", exc=exc)
            continue

        if not result.resolved:
            continue
        if store.update_reference(src, idx, doi=result.doi, url=result.url):
            resolved += 1

    if resolved and not dry_run:
        store.save()
        logger.info(
            "TwoPhase: resolved %d reference(s) (%d of %d left unresolved)",
            resolved,
            total - resolved,
            total,
        )
    elif dry_run and resolved:
        logger.info(
            "TwoPhase: %d reference(s) would be resolved (dry-run, not saved)",
            resolved,
        )

    failures.check()
    if failures.failures:
        logger.warning("%s", failures.summary())

    return resolved

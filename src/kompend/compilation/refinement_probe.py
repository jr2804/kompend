"""Shared probe/evaluate/diagnose mechanics for targeted refinement.

Extracted from the removed whole-corpus WiCER compiler (knox-m83i.4): the
probe batching, the LLM-as-judge evaluation and the failure diagnosis are
one definition shared by :mod:`kompend.compilation.refinement`, which
supplies the target scope, the narrowing, the merge and the gate. The
``probe`` / ``wicer-eval`` cache layers and their prompt identities are
unchanged, so caches written by earlier runs keep replaying.

LLM calls are routed through the PydanticAI agents in
:mod:`kompend.agents.wicer`. When the model is unavailable
(``compile.llm.default_model`` empty), every step degrades to its
deterministic fallback instead of guessing: no probes, an unevaluated
outcome, and diagnosed facts taken from the probes' expected answers.
"""

from __future__ import annotations

import functools
import hashlib
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Final, cast

from pydantic_ai.exceptions import ModelQuotaExceededError

from kompend.agents.context import ContextContract, ContextGovernor, ContextShape
from kompend.agents.deps import WicerDiagnoseDeps, WicerEvaluateDeps, WicerProbeDeps
from kompend.agents.failure import classify_agent_failure
from kompend.agents.wicer import WicerDiagnoseAgent, WicerEvaluateAgent, WicerProbeAgent
from kompend.compilation.base import BaseCompiler
from kompend.compilation.two_phase import chars_to_tokens, tokens_to_chars
from kompend.core.cache.store import CacheStore
from kompend.core.config import ContextManagerPreset
from kompend.core.models import CompiledWiki, MetadataField, ResolvedChunk
from kompend.core.pipeline.config import PipelineConfig
from kompend.core.templates.loader import get_template_loader
from kompend.llm.context_window import ContextWindow, answer_reserve_tokens, discover_context_window
from kompend.llm.format import encode_for_llm, encode_payload
from kompend.llm.request_budget import RequestBudget, calibrated_density_for
from kompend.llm.throughput import Throughput, fits_within
from kompend.llm.usage import UsageTracker
from kompend.logging import get_logger
from kompend.types import JSONDict

# Fraction of the available context window (after reserves) allocated to
# probe input text.  The chars-per-token heuristic (2.5) is too
# optimistic for models like Gemma (actual ~2.0), causing the batch to
# overshoot the real token limit.  A utilization factor leaves headroom
# for tokenizer density variation across model families.
_WICER_CONTEXT_UTILIZATION: Final[float] = 0.50

# Absolute token reserve carved out of the context window for the probe
# and evaluation prompts (system prompt + framing overhead).  Sized for the
# compact JSON-emitting prompts used by ``probe_questions.md.j2`` and
# ``probe_eval.md.j2``; both are short fixed envelopes.
_WICER_PROMPT_RESERVE_TOKENS: Final[int] = 1024

# Cache layers for the refinement probe/eval steps (knox-v6ff.5): a cancelled or
# repeated pass must not re-pay for probes or judgements that nothing changed. A probe
# key covers the batch text, the probe prompt and the model; a judge key
# covers the wiki segment, the probes, the judge prompt and the model - so a
# changed wiki invalidates the verdicts and leaves the probes intact.
_PROBE_CACHE_LAYER: Final[str] = "probe"
_EVAL_CACHE_LAYER: Final[str] = "wicer-eval"
_PROBE_PROMPT_TEMPLATES: Final[tuple[str, ...]] = ("compilation/wicer_probe.md.j2",)
_EVAL_PROMPT_TEMPLATES: Final[tuple[str, ...]] = ("compilation/wicer_evaluate.md.j2",)


logger = get_logger(__name__)


class WicerEvalStatus(StrEnum):
    """Whether an evaluation pass produced judgements or nothing at all.

    Unevaluated and wrong must never share a value: the loop recompiles on
    wrong and stops on unevaluated. A bare ``correct: False`` default said
    the former when it meant the latter, and the loop recompiled the corpus
    with no evaluation behind it.
    """

    EVALUATED = "evaluated"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class EvalOutcome:
    """What one evaluation pass produced.

    ``results`` holds only probes that were actually judged - a probe no
    judge call covered is absent, never marked wrong. ``unevaluated`` counts
    those absent probes so the summary can name them.
    """

    results: list[dict]
    status: WicerEvalStatus
    unevaluated: int = 0
    #: Judge failures by classified kind (``AgentFailureKind.value`` counts),
    #: so the next such log answers what failed instead of only that it failed.
    failure_kinds: dict[str, int] = field(default_factory=dict)


class RefinementProbeLoop:
    """Probe generation, LLM-as-judge evaluation and failure diagnosis.

    One definition of the probe batching, the eval segmentation, the
    ``probe`` / ``wicer-eval`` cache layers and the three judge calls,
    shared by :mod:`kompend.compilation.refinement`. The base compiler
    supplies the run's :class:`CacheStore` (probe batches and judgements
    are the loop's expensive work and depend only on content and prompts,
    so a cancelled pass keeps what it finished); its ``compile()`` is never
    invoked here.

    Parameters
    ----------
    base_compiler:
        The compiler whose cache store serves the probe/eval layers -
        e.g. a :class:`~kompend.compilation.two_phase.TwoPhaseCompiler`.
        Required: there is no implicit fallback compiler.
    """

    def __init__(
        self,
        config: PipelineConfig,
        context_window: ContextWindow | None = None,
        base_compiler: BaseCompiler | None = None,
    ) -> None:
        self._config = config
        if base_compiler is None:
            msg = "RefinementProbeLoop needs an explicit base_compiler (e.g. a TwoPhaseCompiler)"
            raise ValueError(msg)
        self._has_llm = bool(config.llm.default_model)
        # One tracker for the three probe/eval/diagnose agents: every agent of
        # the loop records into it, so the done line reports the provider's
        # numbers instead of a sum of per-agent counters.
        self._usage_tracker = UsageTracker(throughput_window_tokens=config.llm.throughput_window_tokens)
        # Measured answer size per judged probe, learned from this run's own
        # eval calls (completion-token delta per probe sent). Sizes the
        # judge's probe batches; ``None`` until an eval call succeeds.
        self._eval_answer_per_probe: float | None = None
        # The base compiler's cache store, when it has one: probe batches and
        # judgements are the loop's expensive work and depend only on content
        # and prompts, so a cancelled pass keeps what it finished.
        cache = getattr(base_compiler, "_cache_store", None)
        self._cache_store: CacheStore | None = cache if isinstance(cache, CacheStore) else None

        # Input batch sizes adapt to the model's discovered context window.
        # The room left for the answer comes from the window itself
        # (``ContextWindow.answer_reserve``) - kompend sends no ``max_tokens``.
        cw = (
            context_window
            or discover_context_window(
                config.llm.default_model,
                llm_config=config.llm,
            )
            if config.llm.default_model
            else None
        )
        if cw is not None:
            self._context_window: ContextWindow | None = cw
            probe_contract = ContextContract(
                stage="wicer:probe",
                shape=ContextShape.SINGLE,
                window=cw,
                reserved={"prompt": _WICER_PROMPT_RESERVE_TOKENS},
                utilization=_WICER_CONTEXT_UTILIZATION,
            )
            self._probe_budget: RequestBudget | None = ContextGovernor().budget_for(probe_contract)
            logger.info("WiCER: probe budget (%s)", self._probe_budget.report())
        else:
            self._context_window = None
            self._probe_budget = None
            fallback_tokens = answer_reserve_tokens(config.llm.fallback_max_input)
            self._fallback_probe_chars = tokens_to_chars(
                fallback_tokens,
                chars_per_token=config.llm.default_chars_per_token,
            )
            logger.warning(
                "WiCER: no context window discovered - probe budget falls back to %d chars (answer reserve only)",
                self._fallback_probe_chars,
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def usage_tracker(self) -> UsageTracker:
        """Tracker the probe/eval/diagnose agents record into."""
        return self._usage_tracker

    def _input_chars(self) -> int:
        """Characters one probe or evaluation request may carry.

        Sized with the density the run measured, never a fixed assumption:
        a model that packs fewer characters into a token sends more tokens
        than a nominal ratio implies, and the request must still fit.
        """
        if self._probe_budget is None:
            return self._fallback_probe_chars
        density = calibrated_density_for(
            self._config.llm,
            self._usage_tracker,
            self._config.llm.default_model or "",
        )
        return self._probe_budget.content_chars(density)

    def _probe_batches(self, chunks: list[ResolvedChunk]) -> list[str]:
        """Group chunk texts into budget-sized probe batches.

        Single definition of the probe batching: the budget derivation
        and probe generation count the same batches, so the plan and the
        work cannot drift apart. Every non-empty chunk lands in exactly
        one batch - no content is dropped.
        """
        budget_chars = self._input_chars()
        batches: list[str] = []
        batch_parts: list[str] = []
        batch_len = 0
        for rc in chunks:
            if not rc.chunk.text:
                continue
            if batch_len + len(rc.chunk.text) > budget_chars and batch_parts:
                batches.append("\n\n".join(batch_parts))
                batch_parts = []
                batch_len = 0
            batch_parts.append(rc.chunk.text)
            batch_len += len(rc.chunk.text)
        if batch_parts:
            batches.append("\n\n".join(batch_parts))
        return batches

    def _generate_probes(self, wiki: CompiledWiki, chunks: list[ResolvedChunk]) -> list[dict]:
        """Step B: generate probe Q&A pairs from source chunks.

        All chunks are processed in batches of ``_input_chars()`` characters
        so no source content is dropped.
        """
        all_probes: list[dict] = []
        seen_questions: set[str] = set()
        for batch in self._probe_batches(chunks):
            probes = self._probe_batch(batch)
            for p in probes:
                q = p.get("question", "")
                if q not in seen_questions:
                    all_probes.append(p)
                    seen_questions.add(q)
        return all_probes

    def _loop_context_manager(self) -> ContextManagerPreset | bool:
        """Context manager for the probe loop.

        The loop keeps earlier probes in context, so the "aggressive"
        preset (compress at 70%, keep 5 messages) is the safe default.
        Every other configured value (``compile.llm.context_manager``) is
        honored as-is.
        """
        configured = self._config.llm.context_manager
        if configured == ContextManagerPreset.DEFAULT:
            return ContextManagerPreset.AGGRESSIVE
        return configured

    def _probe_batch(self, combined: str) -> list[dict]:
        """Generate probes from a single batch of combined text."""
        if not combined:
            return []

        if not self._has_llm:
            logger.debug("WiCER has no LLM client - skipping probe generation")
            return []

        deps = {"batch": hashlib.sha256(combined.encode("utf-8")).hexdigest(), "policy": _probe_policy_identity()}
        if not self._config.cache_ignore_model:
            deps[MetadataField.MODEL] = self._config.llm.default_model or ""
        cache = None if self._config.no_cache else self._cache_store
        if cache is not None:
            cached = cache.get_dict(_PROBE_CACHE_LAYER, deps)
            probes = cached.get("probes") if cached is not None else None
            if isinstance(probes, list):
                logger.debug("WiCER: probe batch served from the cache")
                return [probe for probe in probes if isinstance(probe, dict)]

        try:
            agent = WicerProbeAgent(
                model_string=self._config.llm.default_model or "",
                skills=self._config.skills,
                usage_tracker=self._usage_tracker,
                timeout=self._config.llm.request_ceiling_s,
                # The probe loop keeps earlier probes in context, so the
                # "aggressive" preset (compress at 70%, keep 5 messages) is
                # the safe default; every other configured value is used
                # as-is.
                context_manager=self._loop_context_manager(),
                context_window=self._context_window.max_input if self._context_window else None,
                llm=self._config.llm,
            )
            output = agent.run(WicerProbeDeps(text=combined, source_id="wicer-probe"))
            probes = [p.model_dump() for p in output.probes]
            if cache is not None:
                cache.set(_PROBE_CACHE_LAYER, deps, cast("JSONDict", {"probes": probes}))
            return probes
        except ModelQuotaExceededError:
            # Run-wide refusal, not a per-batch failure: returning no probes
            # would let the loop "converge" without a single measurement.
            raise
        except Exception as exc:
            logger.warning("WiCER: probe generation failed: %s", exc, exc_info=True)
            return []

    def _eval_segments(self, wiki: CompiledWiki) -> list[str]:
        """Split wiki text into budget-sized evaluation segments.

        Single definition of the eval segmentation: the budget derivation
        and evaluation cover the same segments. An empty wiki yields no
        segments - the caller marks every probe unevaluated.
        """
        wiki_text = "\n\n".join(n.content for n in wiki.nodes if n.content)
        if not wiki_text:
            return []
        budget_chars = self._input_chars()
        return [wiki_text[seg_start : seg_start + budget_chars] for seg_start in range(0, len(wiki_text), budget_chars)]

    def _evaluate(self, wiki: CompiledWiki, probes: list[dict]) -> EvalOutcome:
        """Step B: evaluate wiki against probes using LLM-as-judge.

        Wiki content is processed in segments of ``_input_chars()`` characters
        so the full wiki is checked, not just the first few kilobytes.
        A probe is marked correct if it passes in ANY segment.

        Returns an :class:`EvalOutcome`: probes no judge call covered are
        absent from ``results`` (never marked wrong), and the status is
        ``UNAVAILABLE`` when nothing was judged at all.
        """
        segments = self._eval_segments(wiki)
        if not segments:
            return EvalOutcome(results=[], status=WicerEvalStatus.UNAVAILABLE, unevaluated=len(probes))

        if not self._has_llm:
            logger.debug("WiCER: no LLM client - skipping evaluation")
            return EvalOutcome(results=[], status=WicerEvalStatus.UNAVAILABLE, unevaluated=len(probes))

        # Track probe correctness across segments - a probe passing in any
        # segment is considered passed.
        probe_results: dict[int, dict] = {}
        failure_kinds: dict[str, int] = {}

        for segment in segments:
            for batch in self._eval_probe_batches(segment, probes):
                for probe_index, judged in self._judge_batch(segment, batch, failure_kinds).items():
                    if judged.get("correct", False) or probe_index not in probe_results:
                        probe_results[probe_index] = judged

        evaluated = [probe_results[index] for index in sorted(probe_results)]
        unevaluated = len(probes) - len(probe_results)
        if evaluated:
            if unevaluated:
                logger.warning(
                    "WiCER: evaluation partly unavailable - %d of %d probe(s) judged",
                    len(evaluated),
                    len(probes),
                )
            return EvalOutcome(
                results=evaluated,
                status=WicerEvalStatus.EVALUATED,
                unevaluated=unevaluated,
                failure_kinds=failure_kinds,
            )

        logger.warning("WiCER: evaluation returned no results - no probe was judged")
        return EvalOutcome(
            results=[],
            status=WicerEvalStatus.UNAVAILABLE,
            unevaluated=len(probes),
            failure_kinds=failure_kinds,
        )

    def _eval_probe_batches(self, segment: str, probes: list[dict]) -> list[list[tuple[int, dict]]]:
        """Split probes into judge requests sized from the measured answer throughput.

        The answer grows with the probe count (one verdict per probe), so a
        batch is the largest leading run whose prompt plus expected answer
        still finishes inside the ceiling with slack (:func:`fits_within`).
        The per-verdict size is this run's own measured eval answer per
        judged probe, else the probes' own priced size - a verdict restates
        its probe's question and answer plus a quote, so the probe JSON is
        the measured lower bound of that. The prompt is priced with the
        calibrated density. No fit yet judges everything in one request:
        the first calls are how the fit is learned, so they must not be
        starved by it.
        """
        if not probes:
            return []
        throughput = self._usage_tracker.throughput()
        if throughput is None:
            return [[(index, probe) for index, probe in enumerate(probes)]]
        fmt = self._config.llm.data_format
        payloads = [encode_for_llm(probe, fmt) for probe in probes]
        chars_per_token = calibrated_density_for(self._config.llm, self._usage_tracker, self._config.llm.default_model or "")
        per_verdict = self._eval_answer_per_probe
        if per_verdict is None:
            per_verdict = max(1.0, chars_to_tokens(sum(len(payload) for payload in payloads) // max(1, len(payloads))))
        ceiling_s = self._config.llm.request_ceiling_s
        batches: list[list[tuple[int, dict]]] = []
        start = 0
        while start < len(probes):
            end = start + 1
            while end < len(probes) and self._eval_batch_fits(segment, payloads[start : end + 1], per_verdict, chars_per_token, throughput, ceiling_s):
                end += 1
            batches.append([(index, probes[index]) for index in range(start, end)])
            start = end
        return batches

    def _eval_cache_deps(self, segment: str, probes: list[dict]) -> dict[str, str]:
        """Cache identity of one judge call: the segment, the probes, the prompt."""
        deps = {
            "segment": hashlib.sha256(segment.encode("utf-8")).hexdigest(),
            "probes": hashlib.sha256(encode_payload(probes, self._config.llm.data_format).encode("utf-8")).hexdigest(),
            "prompt": _eval_prompt_identity(),
        }
        if not self._config.cache_ignore_model:
            deps[MetadataField.MODEL] = self._config.llm.default_model or ""
        return deps

    def _judge_batch(self, segment: str, batch: list[tuple[int, dict]], failure_kinds: dict[str, int]) -> dict[int, dict]:
        """Judge one probe batch; retry once smaller, then leave it unevaluated.

        A failed batch is a size signal as well as a model failure: the
        retry covers half the probes, so a validation failure on a long
        structured answer gets a shorter answer to validate. Halves that
        still fail stay unevaluated - a probe no judge call covered is
        absent from the outcome, never marked wrong.
        """
        judged = self._run_judge(segment, batch, failure_kinds)
        if judged is not None:
            return judged
        if len(batch) <= 1:
            return {}
        halfway = max(1, len(batch) // 2)
        retried: dict[int, dict] = {}
        for half in (batch[:halfway], batch[halfway:]):
            half_judged = self._run_judge(segment, half, failure_kinds)
            if half_judged is not None:
                retried.update(half_judged)
        return retried

    def _run_judge(self, segment: str, batch: list[tuple[int, dict]], failure_kinds: dict[str, int]) -> dict[int, dict] | None:
        """Judge one probe batch, or ``None`` when the judge call failed.

        Records the failure's classified kind (``AgentFailureKind``) so the
        log names what failed - an empty answer, a schema mismatch, a
        timeout - instead of only that the budget was spent. A successful
        call teaches the per-verdict answer size the next batch is sized
        from, measured off the shared tracker (a fit, not a second counter).
        """
        batch_probes = [probe for _, probe in batch]
        deps = self._eval_cache_deps(segment, batch_probes)
        cache = None if self._config.no_cache else self._cache_store
        if cache is not None:
            cached = cache.get_dict(_EVAL_CACHE_LAYER, deps)
            verdicts = cached.get("verdicts") if cached is not None else None
            if isinstance(verdicts, dict):
                logger.debug("WiCER: judged %d probe(s) from the cache", len(verdicts))
                return {int(index): verdict for index, verdict in verdicts.items() if isinstance(verdict, dict)}
        try:
            agent = WicerEvaluateAgent(
                model_string=self._config.llm.default_model or "",
                skills=self._config.skills,
                usage_tracker=self._usage_tracker,
                timeout=self._config.llm.request_ceiling_s,
                context_manager=self._config.llm.context_manager,
                context_window=self._context_window.max_input if self._context_window else None,
                llm=self._config.llm,
            )
            completion_before = self._usage_tracker.completion_tokens
            output = agent.run(
                WicerEvaluateDeps(
                    wiki_text=segment,
                    probes_json=encode_payload(batch_probes, self._config.llm.data_format),
                    source_id="wicer-eval",
                )
            )
            answered = self._usage_tracker.completion_tokens - completion_before
            if batch_probes:
                self._eval_answer_per_probe = max(1.0, answered / len(batch_probes))
            judged: dict[int, dict] = {}
            for offset, result in enumerate(output.results):
                if offset >= len(batch):
                    break
                judged[batch[offset][0]] = result.model_dump()
            if cache is not None:
                cache.set(
                    _EVAL_CACHE_LAYER,
                    deps,
                    {"verdicts": {str(index): verdict for index, verdict in judged.items()}},
                )
            return judged
        except ModelQuotaExceededError:
            # Nothing can be judged while the model refuses requests; a
            # "no refusals" result here would be a fabricated convergence.
            raise
        except Exception as exc:
            kind = classify_agent_failure(exc)
            failure_kinds[kind.value] = failure_kinds.get(kind.value, 0) + 1
            logger.warning("WiCER: evaluation of %d probe(s) failed (%s): %s", len(batch), kind.value, exc, exc_info=True)
            return None

    def _diagnose(self, failures: list[dict]) -> list[str]:
        """Step C: extract critical facts from failures using LLM."""
        if not failures:
            return []

        if not self._has_llm:
            logger.debug("WiCER has no LLM client - skipping diagnosis")
            return [f.get("expected_answer", "") for f in failures if f.get("expected_answer")]

        try:
            agent = WicerDiagnoseAgent(
                model_string=self._config.llm.default_model or "",
                skills=self._config.skills,
                usage_tracker=self._usage_tracker,
                timeout=self._config.llm.request_ceiling_s,
                context_manager=self._config.llm.context_manager,
                context_window=self._context_window.max_input if self._context_window else None,
                llm=self._config.llm,
            )
            output = agent.run(
                WicerDiagnoseDeps(
                    failures_json=encode_payload(failures, self._config.llm.data_format),
                    source_id="wicer-diagnose",
                )
            )
            return output.critical_facts
        except Exception as exc:
            logger.warning("WiCER: diagnosis failed: %s", exc, exc_info=True)
            return [f.get("expected_answer", "") for f in failures if f.get("expected_answer")]

    @staticmethod
    def _eval_batch_fits(
        segment: str,
        payloads: list[str],
        per_verdict_tokens: float,
        chars_per_token: float,
        throughput: Throughput,
        ceiling_s: float,
    ) -> bool:
        """Whether a judge batch of this size finishes inside the ceiling with slack."""
        prompt_chars = len(segment) + sum(len(payload) for payload in payloads)
        prompt_tokens = chars_to_tokens(prompt_chars, chars_per_token=chars_per_token)
        answer_tokens = int(len(payloads) * per_verdict_tokens)
        return fits_within(throughput, prompt_tokens, answer_tokens, ceiling_s=ceiling_s)


@functools.cache
def _probe_policy_identity() -> str:
    """Cache identity of probe generation: the prompt text, nothing else."""
    return _prompt_identity(_PROBE_PROMPT_TEMPLATES)


@functools.cache
def _eval_prompt_identity() -> str:
    """Cache identity of the judge prompt."""
    return _prompt_identity(_EVAL_PROMPT_TEMPLATES)


def _prompt_identity(templates: tuple[str, ...]) -> str:
    """A digest of the templates that decide what a prompt says."""
    loader = get_template_loader()
    parts: list[str] = []
    for template in templates:
        try:
            parts.append(loader.get_text(template))
        except FileNotFoundError:
            parts.append(template)
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:16]


__all__ = ["EvalOutcome", "RefinementProbeLoop", "WicerEvalStatus"]

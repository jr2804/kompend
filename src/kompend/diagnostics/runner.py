"""The doctor run: which checks run, in which order.

Order is part of the contract, not an accident of the file layout:

* The catalogue and the provider checks come first - model resolution and the
  ``[providers.<name>]`` cross-check read the same catalogue, and none of them
  loads a model or a wheel.
* Workspace checks (directories, git, disk, the parser) cost nothing and fail
  fast, so a misconfigured vault never waits for a model download.
* The decision checks follow the workspace checks and precede every completion
  model: a decision model speaks a different endpoint family (SystemOne), and
  running it before the completion-model measurements keeps a locally hosted
  decision model from evicting the model those measurements just loaded.
* The model checks run in per-model blocks (llm, then vlm, then embed) so a
  model is never swapped out between two of its own checks: a reload would
  otherwise show up as a bogus cold start in the reported throughput. The
  connectivity ping opens each block because it loads the model, and Ollama
  only reports the context it actually serves once the model is in memory.
* The embedder runs last: loading it evicts the completion models from VRAM.

Each result carries the time its check took, and a caller that passes
``on_section``/``on_result`` sees a section header and every result as it
happens, so a run with three slow models is readable while it is still
running. The returned list is unchanged - streaming is additive.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from kompend.core.config import DecisionConfig, LLMConfig, ResolvedConfig
from kompend.diagnostics.base import CheckResult
from kompend.diagnostics.capabilities import measure_compact_formats
from kompend.diagnostics.decision import check_decision_connectivity, check_decision_schema
from kompend.diagnostics.environment import (
    check_disk_space,
    check_git_repo,
    check_output_dir,
    check_parsers,
    check_sources_dir,
)
from kompend.diagnostics.models import (
    check_context_window,
    check_extended_model_check,
    check_reasoning_sweep,
    check_model_capabilities,
    check_server_window,
    check_window_fit,
    ping_embed_model,
    ping_model,
)
from kompend.diagnostics.providers import (
    check_custom_providers,
    check_ollama_device,
)
from kompend.llm import provider_id_of
from kompend.llm.context_window import ContextWindow, discover_context_window
from kompend.llm.models import resolve_vlm_model


class _Collector(list[CheckResult]):
    """A result list that hands each result to the caller as it lands."""

    def __init__(self, on_result: Callable[[CheckResult], None] | None) -> None:
        super().__init__()
        self._on_result = on_result

    def append(self, result: CheckResult) -> None:
        super().append(result)
        if self._on_result is not None:
            self._on_result(result)

    def extend(self, results: Iterable[CheckResult]) -> None:
        for result in results:
            self.append(result)


def run_doctor(
    *,
    sources_dir: Path | None = None,
    output_dir: Path | None = None,
    default_model: str | None = None,
    vlm_model: str | None = None,
    embed_model: str | None = None,
    recorded_embed_model: str | None = None,
    config: ResolvedConfig | None = None,
    verbose: bool = False,
    extended_model_check: bool = False,
    reasoning_sweep: bool = False,
    on_result: Callable[[CheckResult], None] | None = None,
    on_section: Callable[[str], None] | None = None,
) -> list[CheckResult]:
    """Run every doctor check and return the results in report order.

    Parameters
    ----------
    sources_dir:
        Sources directory to validate, or ``None`` to skip.
    output_dir:
        Output directory to validate, or ``None`` to skip.
    default_model:
        LLM model name (``provider/model`` format) for the connectivity ping.
    vlm_model:
        VLM model name for the connectivity ping.
    embed_model:
        Embedding model name for the connectivity ping.
    recorded_embed_model:
        The embedding string the current vectors were built with (the manifest
        row), so the embed check can flag an alias-tag rebuild that would
        produce byte-identical vectors. ``None`` when there is no manifest.
    config:
        The resolved configuration. When omitted, the LLM defaults apply and no
        ``[providers.<name>]`` block is checked.
    verbose:
        Enable verbose debug logging for the connectivity checks.
    extended_model_check:
        Also run the time-boxed realistic workload probes (prefill rate,
        bibliography extraction, dependent tool loop, window projection).
    on_result:
        Called with each result as it completes, before the next check starts.
    on_section:
        Called with a section title before the first check of that section.
    """
    llm = config.kompend.compile.llm if config is not None else LLMConfig()
    decision = config.kompend.decision if config is not None else DecisionConfig()
    providers = config.kompend.providers if config is not None else {}
    results: list[CheckResult] = _Collector(on_result)
    referenced_providers = {provider for model in (default_model, vlm_model, embed_model) if model and (provider := provider_id_of(model)) is not None}

    _announce(on_section, "Providers")
    results.append(_timed(lambda: check_custom_providers(providers, referenced_providers)))
    results.append(_timed(lambda: check_ollama_device(default_model, vlm_model)))

    _announce(on_section, "Workspace")
    results.append(_timed(lambda: check_sources_dir(sources_dir)))
    results.append(_timed(lambda: check_output_dir(output_dir)))
    results.append(_timed(check_parsers))
    results.append(_timed(check_git_repo))
    results.append(_timed(lambda: check_disk_space(sources_dir)))
    # A wire-format measurement, not a model call: it belongs with the other
    # free workspace checks, not under a model that it does not touch.
    results.append(_timed(_size_probe_result))

    _announce(on_section, "Decision model")
    results.append(_timed(check_decision_schema))
    results.append(_timed(lambda: check_decision_connectivity(decision)))

    _announce(on_section, f"Model · {default_model or 'none configured'}")
    results.append(
        _timed(
            lambda: ping_model(
                default_model,
                "llm",
                verbose=verbose,
                timeout=llm.request_ceiling_s,
                retries=llm.output_retries,
            )
        )
    )
    results.extend(
        _timed_all(
            lambda: check_model_capabilities(
                default_model,
                "llm",
                timeout=llm.request_ceiling_s,
                retries=llm.output_retries,
                data_format=llm.data_format,
            )
        )
    )
    if extended_model_check:
        results.extend(_timed_all(lambda: check_extended_model_check(default_model, "llm", reasoning_effort=llm.reasoning_effort)))
    if reasoning_sweep:
        results.extend(_timed_all(lambda: check_reasoning_sweep(default_model, "llm")))
    # One discovery per model: the three window checks ask the same question,
    # and discovery walks the model catalogue (and, for Ollama, the server).
    llm_window = _discover_window(default_model, llm)
    results.append(_timed(lambda: check_context_window(default_model, "llm", llm.context_window, llm, window=llm_window)))
    results.append(_timed(lambda: check_window_fit(default_model, llm.context_window, llm, window=llm_window)))
    results.append(_timed(lambda: check_server_window(default_model, llm.context_window, window=llm_window)))

    vlm_effective = resolve_vlm_model(default_model, vlm_model)
    _announce(on_section, f"Vision · {vlm_model or vlm_effective or 'none configured'}")
    if vlm_model:
        results.append(
            _timed(
                lambda: ping_model(
                    vlm_model,
                    "vlm",
                    verbose=verbose,
                    timeout=llm.request_ceiling_s,
                    retries=llm.output_retries,
                )
            )
        )
    elif vlm_effective:
        # No explicit VLM, but the default model is vision-capable and is used
        # as the captioning model. An informational note, not a warning: a
        # single configured model is an intentional setup, and its connectivity
        # is already covered by the "llm" ping above.
        results.append(
            CheckResult(
                "connectivity-vlm",
                True,
                f"No vlm model configured - using default ({vlm_effective}) as VLM (vision-capable)",
            )
        )
    else:
        results.append(
            _timed(
                lambda: ping_model(
                    None,
                    "vlm",
                    verbose=verbose,
                    timeout=llm.request_ceiling_s,
                    retries=llm.output_retries,
                )
            )
        )
    results.extend(
        _timed_all(
            lambda: check_model_capabilities(
                vlm_model,
                "vlm",
                timeout=llm.request_ceiling_s,
                retries=llm.output_retries,
                full=False,
            )
        )
    )
    results.append(_timed(lambda: check_context_window(vlm_model, "vlm", llm.context_window, llm, window=_discover_window(vlm_model, llm))))

    _announce(on_section, f"Embeddings · {embed_model or 'none configured'}")
    results.append(_timed(lambda: ping_embed_model(embed_model, recorded_model=recorded_embed_model)))

    return results


def _timed(run: Callable[[], CheckResult]) -> CheckResult:
    """Run one check and stamp the time it took."""
    started = perf_counter()
    result = run()
    return replace(result, duration_s=perf_counter() - started)


def _timed_all(run: Callable[[], list[CheckResult]]) -> list[CheckResult]:
    """Run a check that yields several results; each carries the batch time."""
    started = perf_counter()
    results = run()
    elapsed = perf_counter() - started
    return [replace(result, duration_s=elapsed) for result in results]


def _announce(on_section: Callable[[str], None] | None, title: str) -> None:
    if on_section is not None:
        on_section(title)


def _discover_window(model: str | None, llm: LLMConfig) -> ContextWindow | None:
    """Discover *model*'s window once; the failing check reports the reason.

    ``None`` means "not discoverable here": each check then does its own
    discovery, so the failure it prints is still the specific one.
    """
    if not model:
        return None
    try:
        return discover_context_window(model, llm_config=llm, context_window_cap=llm.context_window)
    except Exception:  # the check that needs the window reports why discovery failed
        return None


def _size_probe_result() -> CheckResult:
    """Measure the compact wire formats; it reports itself as one check."""
    probe = measure_compact_formats()
    return CheckResult(probe.name, probe.ok, probe.detail)


__all__ = ["run_doctor"]

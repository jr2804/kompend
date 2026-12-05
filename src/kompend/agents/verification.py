"""VerificationAgent — one session over every claim in the compiled wiki.

The agent fetches claims via ``get_claim()``, searches the sources via
``search_sources()`` / ``read_page()``, and records verdicts via
``mark_verified()`` / ``mark_contradicted()`` / ``mark_unverifiable()``.
``kompend.verification`` maps the collected verdicts back to report rows.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar, Final

from pydantic_ai import UsageLimits

from kompend.agents.base import UNSET_RETRIES, UNSET_TIMEOUT, AgentSpec, KompendAgentBase
from kompend.agents.factory import build_harness, build_session_agent
from kompend.agents.types import VerificationDeps
from kompend.compilation.verification_tools import build_verification_tools
from kompend.core.config._configs import LLMConfig, RlmConfig

SPEC: Final[AgentSpec] = AgentSpec(
    name="verification",
    result_type=str,
    deps_type=VerificationDeps,
    template_name="verify_session_prompt.md.j2",
    system_template_name="verify_session_system.md.j2",
    template_prefix="verification/",
)


class VerificationAgent(KompendAgentBase[str, VerificationDeps]):
    """Claim-verification agent.

    Discovers claims via ``get_claim()``, searches sources via
    ``search_sources()`` / ``read_page()``, and records verdicts via
    ``mark_verified()`` / ``mark_contradicted()`` / ``mark_unverifiable()``.
    Runs a single multi-turn session over all claims instead of one
    LLM call per claim.
    """

    spec: ClassVar[AgentSpec | None] = SPEC

    #: Requests one claim costs: ``get_claim()``, an optional source read, and
    #: the ``mark_*()`` verdict.
    requests_per_claim: ClassVar[int] = 3

    def _usage_limits_for(self, deps: VerificationDeps) -> UsageLimits | None:
        """Budget the one session that works through every claim.

        A session over 20 claims needs ~60 turns; the pydantic-ai implicit
        default of 50 would abort it mid-run.
        """
        return self._session_limits(units=len(deps.claims), per_unit=self.requests_per_claim)


def make_verification_agent(
    *,
    model_string: str,
    timeout: float = UNSET_TIMEOUT,
    skills: dict[str, str] | None = None,
    retries: int = UNSET_RETRIES,
    output_retries: int | None = None,
    context_window: int | None = None,
    rlm: RlmConfig | None = None,
    llm: LLMConfig | None = None,
    memory_dir: Path | None = None,
) -> VerificationAgent:
    """Factory for :class:`VerificationAgent`.

    Uses :class:`AgenticHarness` for Memory + SlidingWindowCompaction +
    ClampOversizedMessages. Retry budgets are split: ``retries`` governs
    tool-call retries; ``output_retries`` governs output-validation.

    ``memory_dir`` is the vault's agent-memory directory; the notebook
    persists under ``memory_dir/verification/`` when ``llm.memory_store``
    is ``vault``.
    """
    harness = build_harness(
        context_window=context_window,
        llm=llm,
        memory_dir=memory_dir,
        memory_agent_name="verification",
    )
    return build_session_agent(
        VerificationAgent,
        model_string=model_string,
        harness=harness,
        timeout=timeout,
        skills=skills,
        retries=retries,
        output_retries=output_retries,
        context_window=context_window,
        rlm=rlm,
        llm=llm,
        tools=build_verification_tools(),
    )

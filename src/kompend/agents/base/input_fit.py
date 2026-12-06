"""Refuse a model request whose input cannot fit the window.

The send path prices the first request of a run
(:func:`kompend.agents.base.retries.require_input_fit`); a run makes more
than one. pydantic-ai retries a rejected answer inside the same run with
that answer still in the history, so the next request can be larger than
the window. This capability prices every request at the per-request seam
and refuses an oversized one with the typed overflow the stages re-plan on:
extraction halves the batch, generation halves the segment. Nothing is
cropped - the request is refused and the stage splits the payload.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import AgentDepsT, RunContext

from kompend.core.utils.exceptions import LLMContextOverflowError


@dataclass
class RequestFitGuard(AbstractCapability[AgentDepsT]):
    """Refuse each model request whose input alone does not fit the window.

    The agent supplies the estimator; the capability only carries it to the
    per-request seam. An unknown size leaves the request alone - the
    provider's own rejection stays the backstop there.
    """

    agent_name: str
    context_window: int
    tokens_for: Callable[[list[ModelMessage]], int | None]

    async def before_model_request(
        self,
        ctx: RunContext[AgentDepsT] | None,
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Price this request's messages and refuse an oversized one."""
        del ctx  # the estimate depends on the messages, not on the deps
        tokens = self.tokens_for(list(request_context.messages))
        if tokens is not None and tokens > self.context_window:
            raise input_fit_refusal(self.agent_name, tokens, self.context_window)
        return request_context


def input_fit_refusal(agent_name: str, tokens: int, window: int) -> LLMContextOverflowError:
    """The typed refusal both send-path checks raise for an oversized input."""
    return LLMContextOverflowError(
        f"Agent '{agent_name}' refused to send a ~{tokens}-token prompt to a {window}-token window: "
        "the input alone does not fit, so the provider would reject it. Nothing was cropped - split the payload "
        "into smaller requests, or raise the model's context window.",
        stated_limit=window,
    )

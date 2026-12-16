"""KompendModel — thin wrapper adding kompend concerns to any native pydantic-ai Model.

Wraps a native model returned by :func:`kompend.llm.models.build_model` and adds:

- **Usage tracking** — token counts from each response feed the pipeline's
  :class:`~kompend.llm.usage.UsageTracker` so callers (WiCER, lint) can report
  aggregate usage.
- **Debug saving** — when ``KOMP_DEBUG_LLM_DIR`` is set, every LLM call is
  dumped to disk with the message list and response.
- **Thinking** — the configured ``reasoning_effort`` member is mapped to
  pydantic-ai's unified ``thinking`` ``model_settings`` key and forwarded
  to the delegate. See
  https://pydantic.dev/docs/ai/advanced-features/thinking/.

Salvage: small local models frequently produce tool-call arguments with
invalid JSON (truncated output, bad escapes, stray control characters).
We intercept ``ToolCallPart.args`` in :meth:`KompendModel.request` and run
:func:`json_repair.loads` on the raw string before pydantic-ai's strict
validator sees it.  This eliminates ~67% of generation retries that
were caused by repairable JSON syntax errors.

Failover is handled by wrapping multiple :class:`KompendModel` instances in
:class:`pydantic_ai.models.fallback.FallbackModel` at the
:class:`~kompend.agents.base.KompendAgentBase` construction site.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from time import monotonic
from typing import Any, Final, cast

from pydantic import BaseModel
from pydantic_ai import RunContext
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.settings import ModelSettings

from kompend.agents.failure import EmptyAnswerError
from kompend.core.config import ReasoningEffort
from kompend.llm.debug import _DebugSource
from kompend.llm.postprocess import default_pipeline
from kompend.llm.reasoning import ReasoningBackend, detect_backend, render_wire, wire_for
from kompend.llm.usage import UsageTracker
from kompend.logging import get_logger

# kompend config ``reasoning_effort`` → the backend's own setting. The mapping
# lives in :mod:`kompend.llm.reasoning`: five generic rungs interpolated onto
# each backend's ladder, with the off rung as a gate every backend can express.


__all__ = ["KompendModel"]


#: pydantic-ai's output mode for a plain-text request. Every other mode
#: (``tool`` = prompted structured output, ``native`` = provider-native
#: structured output, ``auto`` = the first request of either) is asking for a
#: typed object, so an empty answer there is a failure rather than the caller's
#: business. A text request is the one case where "nothing" is an answer the
#: caller interprets itself (a summariser's empty summary, a tool-using agent's
#: plain reply).
_TEXT_OUTPUT_MODE: Final[str] = "text"

#: How often a blank structured-output answer is resampled before it escalates.
#: Measured on a local 4-bit model (ollama, 2026-11-09): one extraction prompt
#: answered nothing in five of six identical calls and answered cleanly the next
#: time, so a blank answer is sampling noise rather than a request the model
#: cannot satisfy. One resample recovers it; a second blank escalates.
_EMPTY_ANSWER_RESAMPLES: Final[int] = 1

logger = get_logger(__name__)


class KompendModel(Model):
    """Wraps a native pydantic-ai Model with kompend-specific concerns."""

    def __init__(
        self,
        delegate: Model,
        *,
        usage_tracker: UsageTracker | None = None,
        agent: _DebugSource | None = None,
        reasoning_effort: ReasoningEffort | str | None = None,
        backend: ReasoningBackend | None = None,
        explicit_reasoning_effort: str | None = None,
    ) -> None:
        self._delegate = delegate
        self._usage_tracker = usage_tracker
        self._agent = agent
        # Raw strings (tests, direct construction) normalise here — once — so
        # the lookup below only ever sees a validated member. An unrecognised
        # value raises instead of being dropped with a warning: the caller
        # asked for a reasoning level that does not exist.
        self._reasoning_effort = None if reasoning_effort is None else ReasoningEffort(reasoning_effort)
        # The wire family decides which native field carries the level. It is
        # read off the delegate unless the caller names it (tests, a wrapper
        # around a wrapper).
        self._backend: ReasoningBackend = backend or detect_backend(delegate)
        # A per-model raw value that bypasses the generic ladder; see
        # ``providers.<name>.models.<model>.explicit_reasoning_effort``.
        self._explicit_reasoning_effort = explicit_reasoning_effort

        # Build the schema resolver closure for the post-processing pipeline.
        # Lazily resolves the pydantic-ai agent's result type so ToolCallRepair
        # and ThinkingPartRepair can guide JSON repair with the schema.

        def _schema_resolver() -> type[BaseModel] | None:
            if not self._agent:
                return None
            ot = getattr(self._agent, "output_type", None) or getattr(self._agent, "result_type", None)
            if ot is None or ot is str:
                return None
            return ot

        self._schema_resolver = _schema_resolver

    # ── Model ABC interface ─────────────────────────────────────────────

    @property
    def model_name(self) -> str:
        return self._delegate.model_name

    @property
    def system(self) -> str:
        return self._delegate.system

    @property
    def delegate(self) -> Model:
        """The wrapped native model (for inspection/testing)."""
        return self._delegate

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        merged_settings = self._merge_reasoning(model_settings)
        # History compression is handled at the pydantic-ai Agent layer by
        # ``SummarizingCompaction`` (attached in KompendAgentBase._build_agent),
        # which summarises when the conversation nears the context budget. Do
        # not drop ``ModelResponse`` messages here: that loses the model's own
        # output and defeats pydantic-ai's retry feedback loop.
        started = monotonic()
        response = await self._delegate.request(messages, merged_settings, model_request_parameters)
        elapsed_s = monotonic() - started
        empty_resamples = _EMPTY_ANSWER_RESAMPLES
        while empty_resamples and _is_empty_answer(response, model_request_parameters):
            empty_resamples -= 1
            logger.warning(
                "%s answered nothing to a structured request; resampling (%d left)",
                self.model_name,
                empty_resamples,
            )
            started = monotonic()
            response = await self._delegate.request(messages, merged_settings, model_request_parameters)
            elapsed_s = monotonic() - started
        _fail_on_empty_answer(response, model_request_parameters)

        pipeline = default_pipeline(
            schema_resolver=self._schema_resolver_for(model_request_parameters),
            agent=self._agent,
            model_name=self.model_name,
            usage_tracker=self._usage_tracker,
            messages=messages,
            elapsed_s=elapsed_s,
        )
        pipeline(response)
        return response

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        """Stream the delegate's answer, recording usage and wall clock like :meth:`request`.

        pydantic-ai routes any run whose agent listens to events through this
        method (``_ensure_model_supports_streaming``), and the usage gauge is
        exactly such a listener — so before this method existed, every
        usage-tracked agent failed with ``KompendModel does not support
        streamed requests`` (a recorded run 5861db13: 526 reference-extraction
        failures).

        Accepted gap, the same one pydantic-ai's ``FallbackModel`` documents
        for streamed responses: the agent graph assembles the final response
        itself from the events it consumed, so the pipeline below acts on a
        local assembly — the JSON salvage and empty-answer resample of
        :meth:`request` cannot reach the graph's copy. Structured-output
        validation happens in pydantic-ai's own output-retry loop instead; if
        small-model salvage proves necessary on this path, an
        ``after_model_request`` capability hook (which receives the response
        the graph will use) is the durable place for it.
        """
        merged_settings = self._merge_reasoning(model_settings)
        started = monotonic()
        async with self._delegate.request_stream(messages, merged_settings, model_request_parameters, run_context) as streamed:
            try:
                yield streamed
            finally:
                # Runs after the consumer is done (or bailed out). The graph
                # builds its own response from the events, so this local one
                # contributes exactly what this wrapper still owns: the
                # tracker's throughput sample and the debug dump. A stream
                # that ended without the provider reporting usage must not
                # plant a 0-token sample in the measured throughput —
                # ``tracker=None`` makes the recorder a no-op.
                try:
                    response = streamed.get()
                except Exception:
                    # The consumer abandoned the stream mid-iteration - the
                    # provider cut it at its output limit, or a deadline did.
                    # Tear the provider stream down instead of leaving it
                    # suspended: an unclosed httpx iterator surfaces later as
                    # ``ValueError: async generator already executing`` inside
                    # an unraisable finalizer (run 47ecb878).
                    await self._cancel_stream(streamed)
                else:
                    pipeline = default_pipeline(
                        schema_resolver=self._schema_resolver_for(model_request_parameters),
                        agent=self._agent,
                        model_name=self.model_name,
                        usage_tracker=self._usage_tracker if streamed.usage.has_values() else None,
                        messages=messages,
                        elapsed_s=monotonic() - started,
                    )
                    pipeline(response)

    def _schema_resolver_for(self, request_parameters: ModelRequestParameters) -> Callable[[], type[BaseModel] | None]:
        """The output schema of the request being answered, not the parent agent's.

        A nested agent such as the compaction summarizer reuses this model
        while asking for plain text. Repairing that response against the
        parent's structured ``result_type`` turns a JSON fragment inside a
        summary into a ``final_result`` tool call the nested agent does not
        have, or truncates the summary to the fragment. Structured repair
        belongs to structured requests only.
        """
        if request_parameters.output_mode == _TEXT_OUTPUT_MODE:
            return _no_output_schema
        return self._schema_resolver

    def _merge_reasoning(self, model_settings: ModelSettings | None) -> ModelSettings | None:
        """Lay the configured reasoning level over *model_settings*.

        The generic rung is translated for this model's wire family by
        :func:`kompend.llm.reasoning.wire_for`: the unified ``thinking`` key
        plus whatever native field the backend needs (``openai_reasoning_effort``
        and the chat-template gate for OpenAI-compatible servers, ``think`` for
        Ollama). ``None`` (unset) and ``default`` leave the settings untouched
        so the provider's own default applies; a caller that already set a key
        keeps it (``setdefault``).
        """
        wire = wire_for(
            self._reasoning_effort,
            backend=self._backend,
            explicit=self._explicit_reasoning_effort,
        )
        fragment = render_wire(wire, backend=self._backend)
        if not fragment:
            return model_settings
        settings = cast("dict[str, Any]", dict(model_settings or {}))
        extra_body = fragment.pop("extra_body", None)
        for key, value in fragment.items():
            settings.setdefault(key, value)
        if isinstance(extra_body, dict):
            existing = settings.get("extra_body")
            merged = {**(existing if isinstance(existing, dict) else {}), **extra_body}
            settings["extra_body"] = merged
        return cast("ModelSettings", settings)

    @staticmethod
    async def _cancel_stream(streamed: StreamedResponse) -> None:
        """Close a stream the consumer stopped reading before it finished."""
        try:
            await streamed.cancel()
        except Exception as exc:  # pragma: no cover - defensive teardown
            logger.debug("Could not cancel an abandoned stream: %s", exc)


def _no_output_schema() -> type[BaseModel] | None:
    """The output schema of a plain-text request."""
    return None


def _fail_on_empty_answer(response: ModelResponse, request_parameters: ModelRequestParameters) -> None:
    """Raise :class:`EmptyAnswerError` when a structured-output request answered with nothing.

    The check sits in the model wrapper because this is the one place every
    request in kompend passes through. It fires after the resample in
    :meth:`KompendModel.request` and before pydantic-ai's output retry loop, so
    an empty answer costs at most two requests instead of
    ``compile.llm.output_retries`` / ``agentic_output_retries`` of them, and the
    stage receives :class:`EmptyAnswerError` instead of the opaque
    ``Exceeded maximum output retries (4)``. The retry feedback for an empty
    answer is "please return text or include your response in a tool call" — a
    model that just returned nothing does not fail because that feedback was
    missing, so the retries are pure budget burn. A plain resample does help
    (see :data:`_EMPTY_ANSWER_RESAMPLES`), which is why it happens here.

    Args:
        response: The delegate's response, after any JSON salvage.
        request_parameters: What the caller asked for.

    Raises:
        EmptyAnswerError: The request wanted a typed object and got nothing.
    """
    if not _is_empty_answer(response, request_parameters):
        return
    names = ", ".join(tool.name for tool in request_parameters.output_tools)
    expected = f" instead of calling {names}" if names else ""
    repeated = " again" if _EMPTY_ANSWER_RESAMPLES else ""
    raise EmptyAnswerError(
        f"The model returned an empty answer{expected}{repeated}. "
        "Retrying with feedback cannot change a blank answer, so the output retry budget was not spent."
    )


def _is_empty_answer(response: ModelResponse, request_parameters: ModelRequestParameters) -> bool:
    """True when a structured-output request came back with nothing usable.

    A response that made a tool call is never empty: it is the tool that has no
    answer yet. A response with non-blank text is never empty either — in
    prompted mode that text may be the answer itself when the caller allows it.
    A text request has no empty case: "nothing" is an answer the caller
    interprets itself (a summariser's empty summary, a tool-using agent's plain
    reply).

    Args:
        response: The delegate's response, after any JSON salvage.
        request_parameters: What the caller asked for; only its output mode
            decides whether an empty answer counts.

    Returns:
        True when the caller wanted a typed object and got nothing.
    """
    if request_parameters.output_mode == _TEXT_OUTPUT_MODE:
        return False
    if any(isinstance(part, ToolCallPart) for part in response.parts):
        return False
    return not any(isinstance(part, TextPart) and part.content.strip() for part in response.parts)

"""The send path refuses a request whose input does not fit the window.

An oversized *input* is the one failure a stage cannot answer by itself: the
provider rejects the prompt with a 400 that reads like a model failure and
ends the compile. ``require_input_fit`` prices the whole payload before the
send and refuses with a typed overflow, so extraction windows the text and
halves the batch instead of losing the run (run c9e2ada9: one ~113 911-token
prompt went to a 64 000-token window and the 400 aborted the compile).
"""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from pydantic_ai.agent.abstract import AgentRetries
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.test import TestModel

from kompend.agents.base import retries as _retries
from kompend.agents.base.input_fit import RequestFitGuard
from kompend.agents.context.report import ContextCause, ContextOverflow, ContextSizes
from kompend.agents.extraction import ExtractionAgent
from kompend.agents.failure import AgentFailureKind, classify_agent_failure
from kompend.compilation.flows.extraction import flow as ext_module
from kompend.compilation.flows.extraction import units as units_module
from kompend.compilation.schema import ExtractionOutput
from kompend.compilation.two_phase import TwoPhaseCompiler
from kompend.core.config._configs import EmbeddingConfig, ExtractionStrategy, LLMConfig
from kompend.core.pipeline.config import PipelineConfig
from kompend.core.utils.exceptions import LLMContextOverflowError
from kompend.llm.context_window import ContextSource, ContextWindow
from tests.conftest import make_tmp_vault

WINDOW_TOKENS = 1000


_DEPS = SimpleNamespace(source_id="26253-j30.docx:38")


sent: list[str] = []
refusals: list[Exception] = []


class _Host:
    """The slice of ``RetryHost`` the send path reads, with a fixed estimate."""

    def __init__(self, *, tokens: int | None, window: int | None = WINDOW_TOKENS) -> None:
        self.model_string = "test/model"
        self.llm = None
        self.retries: int | AgentRetries = 0
        self.usage_tracker = None
        self.timeout = 60.0
        self.context_window = window
        self._agent = MagicMock()
        self._prompt_cache = False
        self._last_debug_file = None
        self._rlm_usage_limits = None
        self._tokens = tokens
        self.measured: list[ModelMessage] = []

    def _build_agent(self) -> Any:
        return self._agent

    def _transient_retries(self) -> int:
        return 0

    def _transient_backoff(self) -> float:
        return 0.0

    def _usage_limits_for(self, deps: Any) -> None:
        return None

    def _estimate_prompt_tokens(self, messages: Sequence[ModelMessage]) -> int | None:
        self.measured = list(messages)
        return self._tokens


class TestRequireInputFit:
    def test_a_prompt_inside_the_window_is_allowed(self) -> None:
        host = _Host(tokens=WINDOW_TOKENS - 1)

        assert _retries.require_input_fit(host, "question", "system", None) is None

    def test_a_prompt_over_the_window_is_refused_with_both_numbers(self) -> None:
        host = _Host(tokens=WINDOW_TOKENS + 1)

        with pytest.raises(LLMContextOverflowError) as exc_info:
            _retries.require_input_fit(host, "question", "system", None)

        assert exc_info.value.stated_limit == WINDOW_TOKENS
        assert f"~{WINDOW_TOKENS + 1}-token prompt" in str(exc_info.value)
        assert f"{WINDOW_TOKENS}-token window" in str(exc_info.value)
        assert "split the payload" in str(exc_info.value)

    def test_the_gate_prices_instructions_thread_and_the_new_turn(self) -> None:
        host = _Host(tokens=1)
        thread: list[ModelMessage] = [ModelResponse(parts=[TextPart(content="digest")])]

        _retries.require_input_fit(host, "question", "system", thread)

        assert host.measured[:1] == thread
        request = host.measured[-1]
        assert isinstance(request, ModelRequest)
        assert isinstance(request.parts[0], SystemPromptPart)
        assert request.parts[0].content == "system"
        assert isinstance(request.parts[1], UserPromptPart)
        assert request.parts[1].content == "question"

    def test_an_unknown_window_is_not_a_gate(self) -> None:
        host = _Host(tokens=10**9, window=None)

        assert _retries.require_input_fit(host, "question", "system", None) is None

    def test_an_unmeasurable_payload_is_not_a_gate(self) -> None:
        host = _Host(tokens=None)

        assert _retries.require_input_fit(host, "question", "system", None) is None


class TestInvokeAgentRefusesAnOversizedPrompt:
    def test_the_request_is_never_sent(self) -> None:
        host = _Host(tokens=WINDOW_TOKENS + 1)

        with pytest.raises(LLMContextOverflowError):
            _retries.invoke_agent(host, "question", _DEPS, "system", None)

        host._agent.run_sync.assert_not_called()

    def test_a_fitting_prompt_is_sent_once(self) -> None:
        host = _Host(tokens=WINDOW_TOKENS - 1)

        result = _retries.invoke_agent(host, "question", _DEPS, "system", None)

        assert result is host._agent.run_sync.return_value
        host._agent.run_sync.assert_called_once()


class TestTheRefusalReachesTheStage:
    def test_the_boundary_does_not_rewrap_it(self) -> None:
        host = _Host(tokens=1)
        refusal = LLMContextOverflowError("refused", stated_limit=WINDOW_TOKENS)

        assert _retries.failure(host, refusal, _DEPS) is refusal

    def test_the_classifier_calls_it_a_context_overflow(self) -> None:
        refusal = LLMContextOverflowError("refused", stated_limit=WINDOW_TOKENS)

        assert classify_agent_failure(refusal) is AgentFailureKind.CONTEXT_OVERFLOW


class _StubExtractionAgent:
    """Records every payload it is asked to extract; never contacts a model."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def run_with_messages(self, deps: Any, message_history: list[ModelMessage] | None = None) -> tuple[ExtractionOutput, list[ModelMessage]]:
        sent.append(deps.text)
        if refusals:
            raise refusals.pop(0)
        return ExtractionOutput(summary="s"), []


class TestOversizedUnitsAreWindowed:
    def test_an_oversized_text_is_windowed_before_it_is_sent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        compiler = _make_compiler()
        compiler._config.no_cache = True
        monkeypatch.setattr(units_module, "ExtractionAgent", _StubExtractionAgent)
        budget = units_module._extract_payload_budget(compiler)
        oversized = "x" * (budget * 3)

        results, stopped = units_module.extract_incremental(compiler, "doc.md", [oversized], "sys", texts=[oversized])

        assert len(sent) == 3
        assert all(len(text) <= budget for text in sent)
        assert "".join(sent) == oversized
        assert [r is not None for r in results] == [True, True, True]
        assert stopped is False

    def test_a_refused_prompt_halves_the_batch_instead_of_aborting(self, monkeypatch: pytest.MonkeyPatch) -> None:
        compiler = _make_compiler()
        compiler._config.no_cache = True
        monkeypatch.setattr(units_module, "ExtractionAgent", _StubExtractionAgent)
        budget = units_module._extract_payload_budget(compiler)
        refusals.append(LLMContextOverflowError("refused", stated_limit=compiler._context_window.max_input))
        text = "y" * (budget * 3 // 4)

        results, _ = units_module.extract_incremental(compiler, "doc.md", [text], "sys", texts=[text])

        assert len(sent[1]) < len(sent[0])
        # The refusal cost a re-plan, not content: the halved budget windows
        # the text and every character is still extracted.
        assert "".join(sent[1:]) == text
        assert all(result is not None for result in results)

    def test_a_refusal_at_the_chunk_floor_still_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        compiler = _make_compiler()
        compiler._config.no_cache = True
        monkeypatch.setattr(units_module, "ExtractionAgent", _StubExtractionAgent)
        monkeypatch.setattr(units_module, "_shrink_extract_budget", lambda compiler, exc=None, **_: None)
        refusals.append(LLMContextOverflowError("refused", stated_limit=compiler._context_window.max_input))

        with pytest.raises(LLMContextOverflowError):
            units_module.extract_incremental(compiler, "doc.md", ["z" * 10], "sys", texts=["z" * 10])

    def test_the_batch_path_windows_an_oversized_batch_too(self, monkeypatch: pytest.MonkeyPatch) -> None:
        compiler = _make_compiler()
        compiler._config.no_cache = True
        budget = units_module._extract_char_budget(compiler)
        oversized = "w" * (budget * 2)

        def _record(compiler: TwoPhaseCompiler, source: str, text: str, extraction_system: str) -> Any:
            sent.append(text)
            return None

        monkeypatch.setattr(ext_module, "extract_one", _record)

        ext_module._extract_batches(compiler, "doc.md", [oversized], "sys", lambda *args: None, texts=[oversized])

        assert len(sent) == 2
        assert all(len(text) <= budget for text in sent)
        assert "".join(sent) == oversized


class TestRequestFitGuard:
    """Every request of a run is priced, not just the first one.

    pydantic-ai retries a rejected answer inside the same run with that
    answer still in the history, so the retry can outgrow the window. The
    guard refuses it before the send, and the stage re-plans instead of the
    provider aborting the run.
    """

    async def test_a_request_larger_than_the_window_is_refused(self) -> None:
        guard = RequestFitGuard(agent_name="ExtractionAgent", context_window=WINDOW_TOKENS, tokens_for=lambda messages: WINDOW_TOKENS + 1)

        with pytest.raises(LLMContextOverflowError) as exc_info:
            await guard.before_model_request(None, self._context([ModelRequest(parts=[UserPromptPart(content="x")])]))

        assert exc_info.value.stated_limit == WINDOW_TOKENS
        assert "~1001-token prompt" in str(exc_info.value)
        assert "1000-token window" in str(exc_info.value)

    async def test_a_refusal_carries_its_cause_and_sizes(self) -> None:
        sizes = ContextSizes(
            window=WINDOW_TOKENS,
            total=WINDOW_TOKENS + 1,
            pinned=0,
            history=800,
            payload=201,
            largest=800,
            message_count=2,
        )
        guard = RequestFitGuard(
            agent_name="ExtractionAgent",
            context_window=WINDOW_TOKENS,
            tokens_for=lambda messages: WINDOW_TOKENS + 1,
            sizes_for=lambda messages: sizes,
        )

        with pytest.raises(ContextOverflow) as exc_info:
            await guard.before_model_request(None, self._context([ModelRequest(parts=[UserPromptPart(content="x")])]))

        assert exc_info.value.cause is ContextCause.HISTORY
        assert exc_info.value.sizes.history == 800
        assert exc_info.value.stated_limit == WINDOW_TOKENS

    async def test_a_request_that_fits_is_returned_unchanged(self) -> None:
        guard = RequestFitGuard(agent_name="ExtractionAgent", context_window=WINDOW_TOKENS, tokens_for=lambda messages: WINDOW_TOKENS)
        request = self._context()

        assert await guard.before_model_request(None, request) is request

    async def test_an_unmeasurable_request_is_not_a_gate(self) -> None:
        guard = RequestFitGuard(agent_name="ExtractionAgent", context_window=WINDOW_TOKENS, tokens_for=lambda messages: None)
        request = self._context()

        assert await guard.before_model_request(None, request) is request

    def test_the_run_wraps_a_refusal_without_losing_its_type(self) -> None:
        """pydantic-ai may wrap a hook exception; the stage must still see a size verdict."""
        refusal = LLMContextOverflowError("does not fit", stated_limit=WINDOW_TOKENS)
        wrapped = RuntimeError("agent run failed")
        wrapped.__cause__ = refusal

        assert _retries._refused_input(wrapped) is refusal

    @staticmethod
    def _context(messages: list[ModelMessage] | None = None) -> ModelRequestContext:
        return ModelRequestContext(
            model=TestModel(),
            messages=messages or [],
            model_settings=None,
            model_request_parameters=ModelRequestParameters(),
        )


class TestTheGuardIsWiredIntoEveryAgent:
    """The guard is attached at the Agent, so every request of every run is priced."""

    def test_a_built_agent_prices_each_request(self) -> None:
        agent = ExtractionAgent(model_string="ollama/test", context_window=WINDOW_TOKENS)

        capabilities = agent._build_agent().root_capability.capabilities

        guards = [capability for capability in capabilities if isinstance(capability, RequestFitGuard)]
        assert guards, [type(capability).__name__ for capability in capabilities]
        assert guards[0].context_window == WINDOW_TOKENS

    def test_an_agent_without_a_window_carries_no_guard(self) -> None:
        agent = ExtractionAgent(model_string="ollama/test", context_window=None)

        capabilities = agent._build_agent().root_capability.capabilities

        assert not [capability for capability in capabilities if isinstance(capability, RequestFitGuard)]


# ── extraction: a unit larger than the budget is windowed, never sent whole ──


def _make_compiler() -> TwoPhaseCompiler:
    vault = make_tmp_vault()
    config = PipelineConfig(
        source_dir=vault / "sources",
        output_dir=vault / "wiki",
        llm=LLMConfig(default_model="ollama/test", vlm_model="vlm", extraction_strategy=ExtractionStrategy.INCREMENTAL),
        embedding=EmbeddingConfig(model="model"),
    )
    return TwoPhaseCompiler(config=config, context_window=ContextWindow(max_input=8192, max_output=4096, source=ContextSource.FALLBACK))


@pytest.fixture(autouse=True)
def _reset_stub_state() -> None:
    sent.clear()
    refusals.clear()

"""Tests for the doctor capability probes and the compact-format codecs."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace

import pytest

from kompend.core.config._configs import LlmDataFormat
from kompend.diagnostics import capabilities as _capabilities
from kompend.llm.format import decode_from_llm, encode_for_llm

_MODEL = "test/model"


class _FakeRun:
    def __init__(self, output: object) -> None:
        self.output = output


class _FakeAgent:
    """Agent stand-in that replays the outputs the test queued.

    A queued callable is invoked instead of being returned — the tool-use
    probe uses that to pretend the model made the call.
    """

    queued: list[object] = []

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        self._tools: list[Callable[[], str]] = []

    def tool_plain(self, fn: Callable[[], str], *, name: str = "", description: str = "") -> Callable[[], str]:
        self._tools.append(fn)
        return fn

    def run_sync(self, _prompt: str, **_kwargs: object) -> _FakeRun:
        nxt = _FakeAgent.queued.pop(0) if _FakeAgent.queued else ""
        if callable(nxt):
            for tool in self._tools:
                tool()
            return _FakeRun("")
        return _FakeRun(nxt)


class _RaisingAgent(_FakeAgent):
    """Agent stand-in whose run always raises - the endpoint refusal path."""

    def run_sync(self, _prompt: object, **_kwargs: object) -> _FakeRun:
        raise RuntimeError("status_code: 400, body: {'message': 'invalid image input'}")


class TestStructuredOutputProbes:
    def test_native_probe_accepts_a_valid_answer(self, queued: list[object]) -> None:
        queued.append(_capabilities._ProbeAnswer(ok=True, message="hello"))

        probe = _capabilities.probe_native_structured_output(_MODEL, timeout=5.0, retries=1)

        assert probe.ok
        assert probe.name == "structured-output"

    def test_native_probe_rejects_an_invalid_answer(self, queued: list[object]) -> None:
        queued.append(_capabilities._ProbeAnswer(ok=False, message="nope"))

        probe = _capabilities.probe_native_structured_output(_MODEL, timeout=5.0, retries=1)

        assert not probe.ok

    def test_prompted_probe_accepts_a_valid_answer(self, queued: list[object]) -> None:
        queued.append(_capabilities._ProbeAnswer(ok=True, message="hello"))

        probe = _capabilities.probe_prompted_structured_output(_MODEL, timeout=5.0, retries=1)

        assert probe.ok

    def test_tool_use_probe_passes_when_a_tool_is_called(self, queued: list[object]) -> None:
        queued.append(lambda: None)  # the fake runs registered tools on a callable

        probe = _capabilities.probe_tool_use(_MODEL, timeout=5.0, retries=1)

        assert probe.ok
        assert probe.name == "tool-use"

    def test_tool_use_probe_fails_without_a_call(self, queued: list[object]) -> None:
        queued.extend(["plain answer, no tool", "still no tool", "and again"])

        probe = _capabilities.probe_tool_use(_MODEL, timeout=5.0, retries=1)

        assert not probe.ok
        assert "without calling" in probe.detail
        assert "6 attempts" in probe.detail

    def test_tool_use_probe_retries_a_sample_that_skips_the_tool(self, queued: list[object]) -> None:
        """Capability, not luck: one sample that answers from memory is repeated.

        The reference model calls a tool in most samples but not all; a single-sample
        probe reported "model answered without calling the tool" for a model
        that can call tools.
        """
        queued.extend(["plain answer, no tool", lambda: None])  # the fake runs registered tools on a callable

        probe = _capabilities.probe_tool_use(_MODEL, timeout=5.0, retries=1)

        assert probe.ok
        assert "attempt 2" in probe.detail

    def test_tool_use_probe_names_a_tool_call_the_server_never_parsed(self, queued: list[object]) -> None:
        """The chat-template XML leaked as text: say so instead of blaming nothing."""
        queued.extend(["<tool_call>\n<function=ping>"] * 6)

        probe = _capabilities.probe_tool_use(_MODEL, timeout=5.0, retries=1)

        assert not probe.ok
        assert "as text" in probe.detail


class TestVisionProbe:
    """The probe that proves an image crosses the wire.

    The connectivity ping is text only, so it can say "vlm OK" while every
    figure fails on a container the endpoint will not decode.
    """

    def test_vision_probe_passes_when_the_model_answers(self, queued: list[object]) -> None:
        queued.append("OK")

        probe = _capabilities.probe_vision(_MODEL, timeout=5.0, retries=1)

        assert probe.ok
        assert probe.name == "vision"
        assert "accepted" in probe.detail

    def test_vision_probe_fails_with_an_empty_answer(self, queued: list[object]) -> None:
        queued.append("")

        probe = _capabilities.probe_vision(_MODEL, timeout=5.0, retries=1)

        assert not probe.ok
        assert "empty" in probe.detail

    def test_vision_probe_reports_an_endpoint_refusal(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_capabilities, "Agent", _RaisingAgent)

        probe = _capabilities.probe_vision(_MODEL, timeout=5.0, retries=1)

        assert not probe.ok
        assert "invalid image input" in probe.detail


class TestCompactFormatProbe:
    def test_toon_answer_decodes(self, queued: list[object]) -> None:
        queued.append("[2]:\n  - title: alpha\n    score: 4\n  - title: beta\n    score: 5")

        probe = _capabilities.probe_compact_format(_MODEL, LlmDataFormat.TOON, timeout=5.0, retries=1)

        assert probe.ok
        assert "toon" in probe.detail

    def test_undecodable_answer_fails(self, queued: list[object]) -> None:
        queued.append("not a toon document at all")

        probe = _capabilities.probe_compact_format(_MODEL, LlmDataFormat.TOON, timeout=5.0, retries=1)

        assert not probe.ok


class TestMeasureCompactFormats:
    def test_every_format_is_reported(self) -> None:
        probe = _capabilities.measure_compact_formats()

        assert probe.ok
        assert "json" in probe.detail
        assert "toon" in probe.detail
        assert "ison" in probe.detail


class TestFormatRoundTrip:
    @pytest.mark.parametrize("fmt", [LlmDataFormat.JSON, LlmDataFormat.TOON])
    def test_round_trip_keeps_the_records(self, fmt: LlmDataFormat) -> None:
        records = [{"title": "alpha", "score": 4}, {"title": "beta", "score": 5}]

        encoded = encode_for_llm(records, fmt)

        assert decode_from_llm(encoded, fmt) == records

    def test_ison_round_trip_keeps_the_table_rows(self) -> None:
        records = [{"title": "alpha", "score": 4}, {"title": "beta", "score": 5}]

        encoded = encode_for_llm(records, LlmDataFormat.ISON)
        decoded = decode_from_llm(encoded, LlmDataFormat.ISON)

        assert decoded is not None
        assert isinstance(decoded, list)
        first = decoded[0]
        assert isinstance(first, dict)
        assert first["title"] == "alpha"

    def test_broken_text_decodes_to_none(self) -> None:
        assert decode_from_llm("}{ not a format", LlmDataFormat.TOON) is None
        assert decode_from_llm("}{ not a format", LlmDataFormat.ISON) is None
        assert decode_from_llm("", LlmDataFormat.JSON) is None


class _UsageRun:
    """Run result carrying usage, for workload probe tests."""

    def __init__(self, output: object, *, input_tokens: int = 16_000, output_tokens: int = 500) -> None:
        self.output = output
        self._usage = SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens)

    @property
    def usage(self) -> object:
        return self._usage


class _LoopAgent:
    """Agent stand-in that chains the two registered tools dependently."""

    def __init__(self) -> None:
        self._tools: dict[str, Callable[..., str]] = {}

    def tool_plain(self, fn: Callable[..., str]) -> Callable[..., str]:
        self._tools[getattr(fn, "__name__", "tool")] = fn
        return fn

    def run_sync(self, _prompt: str, **_kwargs: object) -> _UsageRun:
        value = self._tools["_first_value"]()
        echoed = self._tools["_echo_value"](value)
        return _UsageRun(echoed)


class TestWorkloadProbes:
    """Extended workload probes: rates, validity, and the projection verdict."""

    def test_prefill_probe_reports_rate(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class _PrefillAgent:
            def run_sync(self, _prompt: str, **_kwargs: object) -> _UsageRun:
                return _UsageRun("ok", input_tokens=16_000, output_tokens=1)

        monkeypatch.setattr(_capabilities, "_agent", lambda *a, **k: _PrefillAgent())
        probe, rate = _capabilities._prefill_measurement(_MODEL)
        assert probe.ok
        assert rate > 0
        assert "tok/s" in probe.detail

    def test_extraction_probe_accepts_complete_bibliography(self, monkeypatch: pytest.MonkeyPatch) -> None:
        entries = [_capabilities._BibliographyEntry(title=f"Signal study {i}", authors=f"Author{i}, A.", year=2020) for i in range(40)]

        class _ExtractionAgent:
            def run_sync(self, _prompt: str, **_kwargs: object) -> _UsageRun:
                return _UsageRun(_capabilities._Bibliography(references=entries), output_tokens=400)

        monkeypatch.setattr(_capabilities, "_agent", lambda *a, **k: _ExtractionAgent())
        probe, rate = _capabilities._extraction_measurement(_MODEL)
        assert probe.ok
        assert rate > 0

    def test_extraction_probe_rejects_missing_entries(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class _ThinAgent:
            def run_sync(self, _prompt: str, **_kwargs: object) -> _UsageRun:
                return _UsageRun(_capabilities._Bibliography(references=[]), output_tokens=10)

        monkeypatch.setattr(_capabilities, "_agent", lambda *a, **k: _ThinAgent())
        probe, rate = _capabilities._extraction_measurement(_MODEL)
        assert not probe.ok
        assert rate == 0.0

    def test_tool_loop_passes_when_chained(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_capabilities, "_agent", lambda *a, **k: _LoopAgent())
        probe = _capabilities.probe_tool_loop(_MODEL)
        assert probe.ok

    def test_projection_fails_slow_decode(self) -> None:
        probe = _capabilities._workload_projection(prefill_tok_s=1000.0, decode_tok_s=2.0, structured_ok=True)
        assert not probe.ok
        assert "decode below" in probe.detail

    def test_projection_warns_on_slow_window(self) -> None:
        probe = _capabilities._workload_projection(prefill_tok_s=1000.0, decode_tok_s=10.0, structured_ok=True)
        assert probe.ok
        assert probe.skipped

    def test_projection_passes_fast_model(self) -> None:
        probe = _capabilities._workload_projection(prefill_tok_s=5000.0, decode_tok_s=60.0, structured_ok=True)
        assert probe.ok
        assert not probe.skipped

    def test_projection_fails_when_extraction_failed(self) -> None:
        probe = _capabilities._workload_projection(prefill_tok_s=5000.0, decode_tok_s=60.0, structured_ok=False)
        assert not probe.ok


class TestReasoningSweep:
    def test_sweep_reports_each_effort_and_stage(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def _ext(model: str, effort: str, **kwargs: object) -> _capabilities.CapabilityProbe:
            return _capabilities.CapabilityProbe(f"reasoning-{effort}-extraction", True, f"effort={effort}: ok")

        def _gen(model: str, effort: str, **kwargs: object) -> _capabilities.CapabilityProbe:
            return _capabilities.CapabilityProbe(f"reasoning-{effort}-generation", True, f"effort={effort}: ok")

        def _tool(model: str, **kwargs: object) -> _capabilities.CapabilityProbe:
            return _capabilities.CapabilityProbe("workload-tool-loop", True, "chained")

        monkeypatch.setattr(_capabilities, "_reasoning_extraction_probe", _ext)
        monkeypatch.setattr(_capabilities, "_reasoning_generation_probe", _gen)
        monkeypatch.setattr(_capabilities, "probe_tool_loop", _tool)
        probes = _capabilities.probe_reasoning_sweep(_MODEL, efforts=("none", "low"))
        names = [p.name for p in probes]
        assert names == [
            "reasoning-none-extraction",
            "reasoning-none-generation",
            "reasoning-none-tool-loop",
            "reasoning-low-extraction",
            "reasoning-low-generation",
            "reasoning-low-tool-loop",
        ]
        assert all(p.ok for p in probes)

    def test_probe_detail_includes_usage_tokens(self) -> None:
        usage = SimpleNamespace(
            input_tokens=120,
            output_tokens=30,
            output_reasoning_tokens=7,
            cache_read_tokens=50,
            cache_write_tokens=10,
        )
        detail = _capabilities._reasoning_probe_detail(usage, 2.5)
        assert "in=120" in detail
        assert "out=30" in detail
        assert "reasoning=7" in detail
        assert "cache_read=50" in detail


@pytest.fixture
def queued() -> list[object]:
    _FakeAgent.queued = []
    return _FakeAgent.queued


@pytest.fixture(autouse=True)
def fake_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_capabilities, "Agent", _FakeAgent)
    monkeypatch.setattr(_capabilities, "build_model", lambda name: None)

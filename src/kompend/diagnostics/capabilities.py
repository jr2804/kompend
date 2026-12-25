"""Model capability probes for ``kompend doctor``.

Each probe answers one narrow question about a model: can it produce the
structured output kompend needs, and in which shape? The results are facts
the doctor prints — never exceptions that abort the run.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from time import monotonic
from typing import Any, Final

from PIL import Image, ImageDraw
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.messages import BinaryContent
from pydantic_ai.output import NativeOutput, OutputSpec, PromptedOutput
from pydantic_ai.settings import ModelSettings

from kompend.core.config._configs import LlmDataFormat, ReasoningEffort
from kompend.llm.format import decode_from_llm, encode_for_llm, format_note
from kompend.llm.models import build_model
from kompend.preprocessing.images import ImageMediaType
from kompend.types import JSONList

#: Longest exception line a probe result carries into the doctor output.
_MAX_DETAIL_CHARS: Final[int] = 160

#: Edge length of the probe image. A vision encoder refuses degenerate sizes
#: (a 1x1 PNG is answered with HTTP 400), so this is small but real.
_PROBE_IMAGE_SIDE: Final[int] = 64

#: The records every compact-format probe asks the model to reproduce.
#: Uniform, short fields — the shape compact formats are built for.
_PROBE_RECORDS: JSONList = [
    {"title": "session affinity", "aliases": ["sticky sessions"], "score": 4},
    {"title": "write-ahead log", "aliases": ["wal"], "score": 5},
    {"title": "read replica", "aliases": [], "score": 3},
    {"title": "leader election", "aliases": ["quorum"], "score": 4},
]


_TOOL_USE_ATTEMPTS = 6
# The wording that models actually act on: a plain "call it, then repeat"
# still lets a model answer from memory, while "no arguments" and
# "do not answer from memory" both provoked a malformed <tool_call> block.
_TOOL_USE_PROMPT = "You must call the ping tool before answering. Then repeat exactly what it returned."

#: Extended workload probes are time-boxed far below a compile's request
#: ceiling: a model that needs longer than this for a few thousand tokens is
#: exactly the model a long compile must be warned about, not waited on.
_EXTENDED_PREFILL_TIMEOUT_S: Final[float] = 120.0
_EXTENDED_EXTRACTION_TIMEOUT_S: Final[float] = 180.0
_EXTENDED_TOOL_LOOP_TIMEOUT_S: Final[float] = 120.0

#: Prefill probe size: roughly 16k tokens of neutral filler text.
_PREFILL_CHARS: Final[int] = 64_000

#: Representative reference-extraction window used for the projection:
#: prompt tokens and expected output tokens of one window at the sizes the
#: reference flow plans (a few thousand characters in, a reference list out).
_REF_WINDOW_PROMPT_TOKENS: Final[float] = 1_700.0
_REF_WINDOW_OUTPUT_TOKENS: Final[float] = 1_500.0

#: Workload verdict thresholds (decode/prefill rates and projected window time).
_DECODE_FAIL_TOK_S: Final[float] = 5.0
_DECODE_WARN_TOK_S: Final[float] = 15.0
_PREFILL_WARN_TOK_S: Final[float] = 200.0
_PROJECTED_WARN_S: Final[float] = 180.0
_PROJECTED_FAIL_S: Final[float] = 600.0

#: Output tokens above which extraction counts as runaway generation.
_RUNAWAY_OUTPUT_TOKENS: Final[int] = 12_000


_REASONING_SWEEP_EFFORTS: Final[tuple[str, ...]] = ("none", "low", "medium")


@dataclass(frozen=True)
class CapabilityProbe:
    """Outcome of a single capability probe."""

    name: str
    ok: bool
    detail: str
    skipped: bool = False


class _ProbeAnswer(BaseModel):
    """Minimal schema every structured-output probe asks for."""

    ok: bool
    message: str


class _BibliographyEntry(BaseModel):
    """One extracted reference in the workload extraction probe."""

    title: str
    authors: str
    year: int


class _ReasoningPage(BaseModel):
    title: str
    content: str
    provenance: list[str] = []


class _Bibliography(BaseModel):
    """Bibliography the extraction probe asks the model to fill."""

    references: list[_BibliographyEntry]


def probe_native_structured_output(model: str, *, timeout: float, retries: int) -> CapabilityProbe:
    """Can the model fill a schema through a native tool call?"""
    name = "structured-output"
    try:
        agent = _agent(
            model,
            NativeOutput(_ProbeAnswer),
            timeout=timeout,
            retries=retries,
            name=f"doctor-{name}",
        )
        output, elapsed = _timed(agent, "Reply with ok=true and message='hello'.")
    except Exception as exc:
        if _is_unsupported_protocol(exc):
            # Not a model defect: the provider's protocol has no native output
            # mode, so pydantic-ai refuses the request before it is sent.
            # kompend then uses the tool/prompted mode, which the next probes
            # verify - report it as information, not as a failure.
            return CapabilityProbe(
                name,
                True,
                "provider has no native structured-output mode; kompend uses tool/prompted output",
                skipped=True,
            )
        return CapabilityProbe(name, False, f"native tool output failed: {_short(exc)}")
    if isinstance(output, _ProbeAnswer) and output.ok:
        return CapabilityProbe(name, True, f"native tool output works ({elapsed:.1f}s)")
    return CapabilityProbe(name, False, f"native tool output returned an invalid answer ({elapsed:.1f}s)")


def _is_unsupported_protocol(exc: BaseException) -> bool:
    """True when pydantic-ai rejects native output for this provider."""
    return "native structured output is not supported" in str(exc).lower()


def probe_prompted_structured_output(model: str, *, timeout: float, retries: int) -> CapabilityProbe:
    """Can the model fill a schema that is described in the prompt?"""
    name = "structured-output-prompted"
    try:
        agent = _agent(
            model,
            PromptedOutput(_ProbeAnswer),
            timeout=timeout,
            retries=retries,
            name=f"doctor-{name}",
        )
        output, elapsed = _timed(agent, "Reply with ok=true and message='hello'.")
    except Exception as exc:
        return CapabilityProbe(name, False, f"schema-in-prompt output failed: {_short(exc)}")
    if isinstance(output, _ProbeAnswer) and output.ok:
        return CapabilityProbe(name, True, f"schema-in-prompt output works ({elapsed:.1f}s)")
    return CapabilityProbe(name, False, f"schema-in-prompt output returned an invalid answer ({elapsed:.1f}s)")


def probe_compact_format(
    model: str,
    fmt: LlmDataFormat,
    *,
    timeout: float,
    retries: int,
) -> CapabilityProbe:
    """Can the model emit the configured compact format, and does it decode?"""
    name = f"structured-output-{fmt.value}"
    spec = format_note(fmt)
    prompt = f"Repeat the following records using exactly this notation. Answer with the records only, no explanation and no code fence.\n\n{spec}"
    try:
        agent = _agent(
            model,
            str,
            timeout=timeout,
            retries=retries,
            name=f"doctor-{name}",
        )
        output, elapsed = _timed(agent, prompt)
    except Exception as exc:
        return CapabilityProbe(name, False, f"{fmt.value} output failed: {_short(exc)}")
    text = output if isinstance(output, str) else str(output)
    decoded = decode_from_llm(text, fmt)
    if decoded is None:
        return CapabilityProbe(name, False, f"{fmt.value} output did not decode ({elapsed:.1f}s)")
    json_len = len(json.dumps(_PROBE_RECORDS, ensure_ascii=False))
    return CapabilityProbe(
        name,
        True,
        f"{fmt.value} output decodes ({len(text)} chars vs {json_len} chars of JSON, {elapsed:.1f}s)",
    )


def probe_vision(model: str, *, timeout: float, retries: int) -> CapabilityProbe:
    """Can the model take an image at all?

    The connectivity ping is text only, so it can pass while every figure
    fails: Ollama's ``/v1/chat/completions`` answers HTTP 400 "invalid image
    input" for a container it will not decode. This probe sends one real
    image part through the same path the captioner uses and asks for anything
    back - the question is acceptance, not caption quality.
    """
    name = "vision"
    try:
        agent: Agent[None, str] = _agent(
            model,
            str,
            timeout=timeout,
            retries=retries,
            name=f"doctor-{name}",
        )
        prompt: list[str | BinaryContent] = [
            "Reply with the single word OK.",
            BinaryContent(_probe_image_png(), media_type=ImageMediaType.PNG.value),
        ]
        start = monotonic()
        result = agent.run_sync(prompt)
        elapsed = monotonic() - start
    except Exception as exc:
        return CapabilityProbe(name, False, f"image input failed: {_short(exc)}")
    if (result.output or "").strip():
        return CapabilityProbe(name, True, f"image input accepted ({elapsed:.1f}s)")
    return CapabilityProbe(name, False, f"image input accepted but the answer was empty ({elapsed:.1f}s)")


def _probe_image_png() -> bytes:
    """A small, non-degenerate PNG for the vision probe.

    Built rather than embedded so the bytes stay readable: 64x64 white with a
    black diagonal. Size matters more than content — Ollama answers a 1x1 PNG
    with HTTP 400 "Failed to load image or audio file", which would make the
    probe a false negative on a perfectly working vision endpoint.
    """
    image = Image.new("RGB", (_PROBE_IMAGE_SIDE, _PROBE_IMAGE_SIDE), (255, 255, 255))
    ImageDraw.Draw(image).line([(0, 0), (_PROBE_IMAGE_SIDE - 1, _PROBE_IMAGE_SIDE - 1)], fill=(0, 0, 0), width=2)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def probe_tool_use(model: str, *, timeout: float, retries: int) -> CapabilityProbe:
    """Can the model call a tool at all?

    One trivial tool, one instruction, one verdict: the probe passes when the
    model made the call. Every kompend session agent (query, write,
    remediation, verification, summariser, distiller, context chunking) needs
    this — a model without it can only run single-request tasks.

    The question is capability, not luck: a model that can call tools still
    skips one now and then (the reference model: two of three samples), so an answer
    from memory is repeated before the check fails. Every attempt is a fresh
    agent — a conversation already holding the tool result would let the model
    answer without calling anything.
    """
    name = "tool-use"
    calls: list[str] = []

    def _ping() -> str:
        # No ``RunContext`` parameter on purpose: ``tool_plain`` registers a
        # context-free tool, and annotating the context here makes pydantic-ai
        # refuse the schema ("RunContext annotations can only be used with
        # tools that take context") - which failed for every model, not the
        # one under test.
        #
        # The schema stays zero-argument: a permissive ``**_ignored`` made
        # the reference model emit a malformed <tool_call> block as plain text in one
        # sample out of five, while the empty schema called the tool every
        # time.
        calls.append("ping")
        return "pong"

    answer = ""
    bad_arguments = False
    for attempt in range(1, _TOOL_USE_ATTEMPTS + 1):
        try:
            # temperature=0: a model that can call tools still skips one at
            # sampling temperature, and the check must answer "can it", not
            # "did it this time".
            agent: Agent[None, str] = _agent(
                model,
                str,
                timeout=timeout,
                retries=retries,
                name=f"doctor-{name}",
                temperature=0.0,
            )
            agent.tool_plain(_ping)
            answer, elapsed = _timed(agent, _TOOL_USE_PROMPT)
        except Exception as exc:
            if "exceeded max retries count" in str(exc):
                # The model called the tool with an argument the schema does
                # not take; the next sample may get the shape right.
                bad_arguments = True
                continue
            return CapabilityProbe(name, False, f"tool call failed: {_short(exc)}")
        if calls:
            suffix = "" if attempt == 1 else f", attempt {attempt}"
            return CapabilityProbe(name, True, f"model called a tool ({elapsed:.1f}s{suffix})")
    if bad_arguments:
        return CapabilityProbe(
            name,
            False,
            "model called the tool with an argument the schema does not take - the tool-call shape is off, not the capability",
        )
    if "<tool_call" in answer or "<function=" in answer:
        return CapabilityProbe(
            name,
            False,
            "model wrote a tool call as text the server never parsed - the chat template and the wire format disagree",
        )
    return CapabilityProbe(name, False, f"model answered without calling the tool in {_TOOL_USE_ATTEMPTS} attempts")


def probe_workload(model: str, *, reasoning_effort: Any = None) -> list[CapabilityProbe]:
    """Realistic, time-boxed workload probes: speed and shape at compile scale.

    The capability probes above ask whether a model can answer at all; these
    ask whether it can sustain a long compile: prefill throughput on a large
    prompt, a bibliography extraction of realistic output size, a dependent
    two-step tool loop, and a projection of one reference window from the
    measured rates. Every probe runs a single attempt under its own timeout
    cap - retries would mask exactly the slowness and invalidity being
    measured.
    """
    thinking = _thinking_setting(reasoning_effort)
    prefill_probe, prefill_tok_s = _prefill_measurement(model, thinking=thinking)
    extraction_probe, decode_tok_s = _extraction_measurement(model, thinking=thinking)
    return [
        prefill_probe,
        extraction_probe,
        probe_tool_loop(model, thinking=thinking),
        _workload_projection(prefill_tok_s, decode_tok_s, structured_ok=extraction_probe.ok),
    ]


def _prefill_measurement(model: str, *, thinking: Any = None) -> tuple[CapabilityProbe, float]:
    """Large-prompt prefill rate: a ~16k-token prompt, a one-word answer."""
    name = "workload-prefill"
    prompt = _filler_prompt(_PREFILL_CHARS)
    try:
        agent = _agent(
            model,
            str,
            timeout=_EXTENDED_PREFILL_TIMEOUT_S,
            retries=0,
            name=f"doctor-{name}",
            temperature=0.0,
            thinking=thinking,
        )
        output, elapsed, usage = _run_with_usage(agent, prompt)
    except Exception as exc:
        return CapabilityProbe(name, False, f"large-prompt call failed: {_short(exc)}"), 0.0
    input_tokens = _usage_tokens(usage, "input_tokens", fallback=len(prompt) // 4)
    rate = input_tokens / elapsed if elapsed > 0 else 0.0
    if not str(output).strip():
        return CapabilityProbe(name, False, f"large-prompt call returned empty ({elapsed:.1f}s)"), rate
    return CapabilityProbe(name, True, f"prefill {input_tokens} tokens in {elapsed:.1f}s ({rate:.0f} tok/s)"), rate


def _extraction_measurement(model: str, *, thinking: Any = None) -> tuple[CapabilityProbe, float]:
    """Bibliography extraction at realistic output size, with decode rate."""
    name = "workload-extraction"
    prompt = (
        "Extract every reference in the text below as structured entries (title, authors, year). Return all of them." + chr(10) + chr(10) + _bibliography_text()
    )
    try:
        agent = _agent(
            model,
            NativeOutput(_Bibliography),
            timeout=_EXTENDED_EXTRACTION_TIMEOUT_S,
            retries=0,
            name=f"doctor-{name}",
            temperature=0.0,
            thinking=thinking,
        )
        output, elapsed, usage = _run_with_usage(agent, prompt)
    except Exception as exc:
        return CapabilityProbe(name, False, f"bibliography extraction failed: {_short(exc)}"), 0.0
    if not isinstance(output, _Bibliography) or len(output.references) < 36:
        found = len(output.references) if isinstance(output, _Bibliography) else 0
        return CapabilityProbe(name, False, f"bibliography extraction found only {found} of 40 references ({elapsed:.1f}s)"), 0.0
    if not any("signal" in entry.title.lower() for entry in output.references):
        return CapabilityProbe(name, False, f"bibliography extraction missed the expected entries ({elapsed:.1f}s)"), 0.0
    output_tokens = _usage_tokens(
        usage,
        "output_tokens",
        fallback=len(json.dumps(output.model_dump(), ensure_ascii=False)) // 4,
    )
    rate = output_tokens / elapsed if elapsed > 0 else 0.0
    if output_tokens > _RUNAWAY_OUTPUT_TOKENS:
        return (
            CapabilityProbe(
                name,
                False,
                f"bibliography extraction produced {output_tokens} output tokens for 40 references ({elapsed:.1f}s) - runaway generation",
            ),
            0.0,
        )
    detail = f"extracted {len(output.references)} references in {elapsed:.1f}s ({rate:.1f} tok/s decode)"
    return CapabilityProbe(name, True, detail), rate


def _workload_projection(prefill_tok_s: float, decode_tok_s: float, *, structured_ok: bool) -> CapabilityProbe:
    """Verdict from measured rates: would one reference window finish in time?"""
    name = "workload-projection"
    projected = _REF_WINDOW_PROMPT_TOKENS / prefill_tok_s + _REF_WINDOW_OUTPUT_TOKENS / decode_tok_s if prefill_tok_s > 0 and decode_tok_s > 0 else float("inf")
    projected_text = f"{projected:.0f}s" if projected != float("inf") else "unbounded"
    detail_head = f"projected reference window ~{projected_text} ({decode_tok_s:.1f} tok/s decode, {prefill_tok_s:.0f} tok/s prefill)"
    if not structured_ok:
        return CapabilityProbe(name, False, f"{detail_head} - structured extraction failed, compile would degrade")
    if decode_tok_s < _DECODE_FAIL_TOK_S:
        return CapabilityProbe(name, False, f"{detail_head} - decode below {_DECODE_FAIL_TOK_S:.0f} tok/s: a long compile takes days")
    if projected > _PROJECTED_FAIL_S:
        return CapabilityProbe(name, False, f"{detail_head} - one window over {_PROJECTED_FAIL_S:.0f}s: pick a faster model for compile")
    warnings: list[str] = []
    if decode_tok_s < _DECODE_WARN_TOK_S:
        warnings.append(f"decode below {_DECODE_WARN_TOK_S:.0f} tok/s")
    if prefill_tok_s < _PREFILL_WARN_TOK_S:
        warnings.append(f"prefill below {_PREFILL_WARN_TOK_S:.0f} tok/s")
    if projected > _PROJECTED_WARN_S:
        warnings.append(f"one window over {_PROJECTED_WARN_S:.0f}s")
    if warnings:
        return CapabilityProbe(name, True, f"{detail_head} - warning: {'; '.join(warnings)}", skipped=True)
    return CapabilityProbe(name, True, f"{detail_head} - suitable for a long compile")


def probe_reasoning_sweep(model: str, *, efforts: tuple[str, ...] | None = None) -> list[CapabilityProbe]:
    """Time-boxed reasoning-effort sweep across extraction, page writing and tools.

    Each effort runs one structured extraction, one page-writing call and one
    dependent tool loop. Details report tokens (including reasoning output
    when the provider exposes it), latency and validity so the user can pick a
    per-stage policy instead of guessing globally.
    """
    probes: list[CapabilityProbe] = []
    for effort in efforts or _REASONING_SWEEP_EFFORTS:
        thinking = _thinking_setting(effort)
        probes.append(_reasoning_extraction_probe(model, effort, thinking=thinking))
        probes.append(_reasoning_generation_probe(model, effort, thinking=thinking))
        tool_probe = probe_tool_loop(model, thinking=thinking)
        probes.append(
            CapabilityProbe(
                f"reasoning-{effort}-tool-loop",
                tool_probe.ok,
                f"effort={effort}: {tool_probe.detail}",
            )
        )
    return probes


def probe_tool_loop(model: str, *, thinking: Any = None) -> CapabilityProbe:
    """Dependent two-step tool loop: the second call needs the first result.

    Session agents chain tool calls the same way (read, then act on what was
    read); a model that only fires single independent calls stalls there.
    """
    name = "workload-tool-loop"
    calls: list[str] = []

    def _first_value() -> str:
        calls.append("first")
        return "alpha-42"

    def _echo_value(value: str) -> str:
        calls.append(f"echo:{value}")
        return value

    for _attempt in (1, 2):
        calls.clear()
        try:
            agent: Agent[None, str] = _agent(
                model,
                str,
                timeout=_EXTENDED_TOOL_LOOP_TIMEOUT_S,
                retries=0,
                name=f"doctor-{name}",
                temperature=0.0,
                thinking=thinking,
            )
            agent.tool_plain(_first_value)
            agent.tool_plain(_echo_value)
            answer, elapsed = _timed(
                agent,
                "Call first_value, then call echo_value with exactly the value it returned, then answer with the echoed value.",
            )
        except Exception as exc:
            return CapabilityProbe(name, False, f"tool loop failed: {_short(exc)}")
        if "echo:alpha-42" in calls and "alpha-42" in str(answer):
            return CapabilityProbe(name, True, f"dependent tool loop works ({elapsed:.1f}s)")
    return CapabilityProbe(name, False, "model did not chain the second tool call from the first result")


def _reasoning_extraction_probe(model: str, effort: str, *, thinking: Any = None) -> CapabilityProbe:
    name = f"reasoning-{effort}-extraction"
    prompt = (
        "Extract every reference in the text below as structured entries (title, authors, year). Return all of them." + chr(10) + chr(10) + _bibliography_text()
    )
    try:
        agent = _agent(
            model,
            NativeOutput(_Bibliography),
            timeout=_EXTENDED_EXTRACTION_TIMEOUT_S,
            retries=0,
            name=f"doctor-{name}",
            temperature=0.0,
            thinking=thinking,
        )
        output, elapsed, usage = _run_with_usage(agent, prompt)
    except Exception as exc:
        return CapabilityProbe(name, False, f"effort={effort}: extraction failed ({_short(exc)})")
    ok = isinstance(output, _Bibliography) and len(output.references) >= 36
    found = len(output.references) if isinstance(output, _Bibliography) else 0
    validity = f"refs={found}/40" if ok else f"invalid: found {found}/40 references"
    return CapabilityProbe(name, ok, f"effort={effort}: {validity}, {_reasoning_probe_detail(usage, elapsed)}")


def _reasoning_generation_probe(model: str, effort: str, *, thinking: Any = None) -> CapabilityProbe:
    name = f"reasoning-{effort}-generation"
    prompt = (
        "Write one short wiki page for the concept 'Listening effort' from this source. "
        "Cite the source in provenance and inline as [sources/demo.md]. Return JSON matching the schema."
        + chr(10)
        + chr(10)
        + "Listening effort is the mental effort needed to understand speech in difficult acoustic conditions. "
        + "Subjective scales and objective measures such as pupil dilation are used to assess it."
    )
    try:
        agent = _agent(
            model,
            NativeOutput(_ReasoningPage),
            timeout=_EXTENDED_EXTRACTION_TIMEOUT_S,
            retries=0,
            name=f"doctor-{name}",
            temperature=0.0,
            thinking=thinking,
        )
        output, elapsed, usage = _run_with_usage(agent, prompt)
    except Exception as exc:
        return CapabilityProbe(name, False, f"effort={effort}: page generation failed ({_short(exc)})")
    ok = isinstance(output, _ReasoningPage) and bool(output.provenance) and len(output.content.strip()) >= 20
    validity = "page ok" if ok else "invalid page (missing provenance/body)"
    return CapabilityProbe(name, ok, f"effort={effort}: {validity}, {_reasoning_probe_detail(usage, elapsed)}")


def _reasoning_probe_detail(usage: Any, elapsed: float) -> str:
    if usage is None:
        return f"{elapsed:.1f}s (usage unavailable)"
    parts: list[str] = []
    for label, attr in (
        ("in", "input_tokens"),
        ("out", "output_tokens"),
        ("reasoning", "output_reasoning_tokens"),
        ("cache_read", "cache_read_tokens"),
        ("cache_write", "cache_write_tokens"),
    ):
        value = getattr(usage, attr, None)
        if isinstance(value, int) and value > 0:
            parts.append(f"{label}={value}")
    return f"{elapsed:.1f}s ({', '.join(parts) or 'usage unavailable'})"


def _run_with_usage(agent: Any, prompt: Any) -> tuple[Any, float, Any]:
    """Run *prompt* and return output, elapsed seconds, and reported usage."""
    start = monotonic()
    result = agent.run_sync(prompt)
    elapsed = monotonic() - start
    # pydantic-ai 2.83: ``result.usage`` is a property (calling it warns).
    usage_attr = getattr(result, "usage", None)
    usage = usage_attr if hasattr(usage_attr, "input_tokens") else None
    return result.output, elapsed, usage


def _usage_tokens(usage: Any, attr: str, *, fallback: int) -> int:
    """Token count *attr* from a usage object, or the caller's estimate."""
    value = getattr(usage, attr, None) if usage is not None else None
    return int(value) if isinstance(value, int) and value > 0 else fallback


def _filler_prompt(chars: int) -> str:
    """Neutral filler text of about *chars* characters, plus the instruction."""
    sentence = "The quick brown fox jumps over the lazy dog near the river bank. "
    repeats = max(1, chars // len(sentence))
    return (sentence * repeats)[:chars] + "\n\nReply with exactly: ok"


def _thinking_setting(reasoning_effort: Any) -> Any:
    """Map configured ``reasoning_effort`` to the native ``thinking`` setting."""
    if reasoning_effort is None:
        return None
    try:
        member = reasoning_effort if isinstance(reasoning_effort, ReasoningEffort) else ReasoningEffort(str(reasoning_effort))
    except ValueError:
        return str(reasoning_effort)
    if member is ReasoningEffort.DEFAULT:
        return None
    if member is ReasoningEffort.NONE:
        return False
    return member.value


def _bibliography_text() -> str:
    """Forty synthetic references at reference-window scale (~40 entries)."""
    topics = [
        "signal enhancement for hearing aids",
        "listening effort measurement methods",
        "speech intelligibility testing",
        "binaural hearing models",
        "noise reduction algorithms",
        "auditory scene analysis",
        "headphone calibration procedures",
        "psychoacoustic masking experiments",
    ]
    lines = []
    for index in range(1, 41):
        topic = topics[(index - 1) % len(topics)]
        lines.append(
            f"[{index}] Author{index}, A. ({2018 + (index % 8)}). {topic.capitalize()} - study {index}. "
            f"Journal of Example Studies, {index}(2), {index}0-{index}9."
        )
    return chr(10).join(lines)


def _agent[OutputT](
    model: str,
    output_type: OutputSpec[OutputT],
    *,
    timeout: float,
    retries: int,
    name: str,
    temperature: float | None = None,
    thinking: Any = None,
) -> Agent[None, OutputT]:
    """Build a probe agent bounded only by its timeout.

    No ``max_tokens``: a reply is bounded by the model's context window, and
    the probe asks for a tiny answer anyway (see ``_PROBE_RECORDS``). The one
    construction path for every probe - ``probe_vision`` and ``probe_tool_use``
    included - so a probe cannot drift on timeout or sampling settings.
    """
    settings: dict[str, Any] = {"timeout": timeout, "request_timeout": timeout}
    if temperature is not None:
        settings["temperature"] = temperature
    if thinking is not None:
        settings["thinking"] = thinking
    return Agent(
        build_model(model),
        output_type=output_type,
        retries=retries,
        model_settings=ModelSettings(**settings),
        name=name,
    )


def _timed[OutputT](agent: Agent[None, OutputT], prompt: str) -> tuple[OutputT, float]:
    """Run *prompt* and return the output plus the elapsed seconds."""
    start = monotonic()
    result = agent.run_sync(prompt)
    return result.output, monotonic() - start


def measure_compact_formats() -> CapabilityProbe:
    """Compare the encoded size of a representative payload per format.

    Deterministic — no model call. It answers "how much context does the
    configured format save?" even for a model that cannot be reached.
    """
    name = "input-format-size"
    sizes = {fmt.value: len(encode_for_llm(_PROBE_RECORDS, fmt)) for fmt in (LlmDataFormat.JSON, LlmDataFormat.TOON, LlmDataFormat.ISON)}
    json_size = sizes[LlmDataFormat.JSON.value]
    detail = ", ".join(f"{fmt} {size} chars" for fmt, size in sizes.items())
    best = min(sizes, key=lambda key: sizes[key])
    saving = 0 if json_size == 0 else round(100 * (json_size - sizes[best]) / json_size)
    return CapabilityProbe(name, True, f"{detail} — {best} saves {saving}% over JSON")


def _short(exc: BaseException) -> str:
    """One-line rendering of an exception for a probe result.

    Every non-empty line is kept, joined by ``" / "``: a pydantic-ai error
    reads ``Error generating schema for _ping:`` on its first line and puts
    the actual reason on the second, so keeping only the head would print a
    colon and nothing else.
    """
    lines = [line.strip() for line in str(exc).strip().splitlines() if line.strip()]
    rendered = " / ".join(lines) if lines else exc.__class__.__name__
    return rendered[:_MAX_DETAIL_CHARS]

"""Generation recovery over the harness step store.

Replaces the retired hand-rolled generation checkpoint
(``kompend.compilation._checkpoints``): instead of re-serializing the
produced node list after every segment, the generation agent's own
conversation is persisted by the harness :class:`StepPersistence`
capability (``AgenticHarness.step_store``), and this module reads those
transcripts back:

- A segment whose latest snapshot is *complete* carries its
  ``final_result`` tool call - the produced pages are extracted from the
  transcript and the segment is skipped without an LLM call.
- A segment whose latest snapshot is *interrupted* (process died
  mid-conversation) is resumed from its message history: the next pass
  continues the existing conversation instead of starting over.

The store keeps every attempt; run ids are single-shot per store, so a
recovered segment continues under a fresh attempt suffix while staying
inside the same conversation (``generation_conversation``).
"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypeVar

from pydantic import BaseModel, ValidationError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart, repair_messages
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, StepStore

from kompend.compilation.schema import GenerationPage
from kompend.core.cache.store import make_cache_key

#: pydantic-ai's implicit structured-output tool name
#: (``pydantic_ai._output.DEFAULT_OUTPUT_TOOL_NAME`` — not exported publicly).
_FINAL_RESULT_TOOL: str = "final_result"

ResultT = TypeVar("ResultT", bound=BaseModel)


@dataclass(frozen=True)
class SegmentRecovery:
    """What the step store knows about one segment before it runs.

    ``snapshot`` is the newest continuable snapshot across all attempts;
    ``interrupted`` marks a rescue point (a crash mid-tool-cycle) as
    opposed to a settled complete history.
    """

    snapshot: ContinuableSnapshot | None
    interrupted: bool
    attempts: int

    @property
    def history(self) -> list[ModelMessage] | None:
        """Messages to continue from, pairing-repaired; ``None`` = fresh run."""
        if self.snapshot is None:
            return None
        return repair_messages(list(self.snapshot.messages))


def generation_conversation(deps: Mapping[str, str]) -> str:
    """The conversation id shared by every segment of one generation run.

    The caller passes the *unit scope* (model, chunk sizes, pinned facts),
    not the whole generation deps: the extraction set changes on almost
    every run, and hashing it discarded every finished unit with it. Unit
    identity inside the conversation is :func:`unit_run_prefix`, keyed by
    the material the unit works on.
    """
    return f"gen-{make_cache_key(dict(deps))[:16]}"


def pass_run_id(prefix: str, attempt: int, passes: int) -> str:
    """A single-shot run id for one pass of one segment."""
    return f"{prefix}-a{attempt:02d}p{passes}"


def scan_segment(store: StepStore, conversation: str, seg_idx: int) -> SegmentRecovery:
    """Recover the newest state of one segment from the step store."""
    return scan_prefix(store, conversation, segment_run_prefix(conversation, seg_idx))


def scan_prefix(store: StepStore, conversation: str, prefix: str) -> SegmentRecovery:
    """Recover the newest state of one work unit by its run-id prefix.

    Loop-1 sub-segments carry derived prefixes (``"<seg-prefix>/sh<depth>-<sub>"``);
    they recover exactly like their parent — a finished sub-transcript
    replays, an interrupted one resumes.
    """
    runs = asyncio.run(store.list_runs(conversation_id=conversation))
    mine = [r for r in runs if r.run_id.startswith(prefix)]
    if not mine:
        return SegmentRecovery(snapshot=None, interrupted=False, attempts=0)
    # newest attempt last (list_runs is started_at-ascending)
    for run in reversed(mine):
        for include_interrupted in (False, True):
            snapshot = asyncio.run(store.latest_snapshot(run_id=run.run_id, include_interrupted=include_interrupted))
            if snapshot is not None:
                return SegmentRecovery(snapshot=snapshot, interrupted=include_interrupted, attempts=len(mine))
    return SegmentRecovery(snapshot=None, interrupted=False, attempts=len(mine))


def unit_run_prefix(conversation: str, segment: Sequence[tuple[str, str]], concept_names: Sequence[str]) -> str:
    """Run-id prefix of one work unit, keyed by what it works on.

    The unit's identity is its source text plus the concepts assigned to it,
    never its position in the plan. A re-run that extracts a few new texts
    elsewhere therefore keeps every unit whose own material did not change,
    and that unit's finished transcript still replays (run bc53b419: three
    restarts discarded 191 finished pages because the conversation, and with
    it every segment key, was derived from the whole corpus).

    A unit whose segment or concepts changed gets a new prefix, so a stale
    transcript can never be replayed against material it was not written for.
    """
    segment_text = "\n\n".join(f"{label}\n{content}" for label, content in segment)
    payload = {
        "segment": hashlib.sha256(segment_text.encode("utf-8")).hexdigest(),
        "concepts": hashlib.sha256("\n".join(sorted(concept_names)).encode("utf-8")).hexdigest(),
    }
    return f"{conversation}-u{make_cache_key(payload)[:16]}"


def segment_run_prefix(conversation: str, seg_idx: int) -> str:
    """Positional run-id prefix, kept for transcripts written by older runs.

    The generation flow keys units by :func:`unit_run_prefix` now; this form
    still identifies a segment of a conversation that was written before the
    content-keyed scheme, so :func:`scan_segment` keeps reading it.
    """
    return f"{conversation}-seg{seg_idx:03d}"


def extract_final_output[ResultT: BaseModel](messages: Sequence[ModelMessage], result_type: type[ResultT]) -> ResultT | None:
    """Rebuild the structured output from a completed conversation.

    Scans backwards for the last ``final_result`` tool call and validates
    its payload. Returns ``None`` when the transcript carries none (an
    interrupted segment) or when the payload no longer matches
    ``result_type`` (schema drifted between attempts) - the caller then
    resumes with an LLM turn instead of trusting the transcript.
    """
    for message in reversed(messages):
        if not isinstance(message, ModelResponse):
            continue
        for part in reversed(message.parts):
            if isinstance(part, ToolCallPart) and part.tool_name == _FINAL_RESULT_TOOL:
                try:
                    return result_type.model_validate(part.args_as_dict())
                except ValidationError:
                    # The transcript predates a schema change — the caller
                    # resumes the conversation with an LLM turn instead.
                    return None
    return None


def extract_saved_pages(messages: Sequence[ModelMessage]) -> list[GenerationPage]:
    """Rebuild pages submitted through save_page() from a stored transcript.

    Only calls that completed with the tool's success confirmation count;
    a rejected placeholder attempt (ModelRetry) never enters the wiki. This
    is the durable per-page resume record: pages saved before a crash or
    output-limit still replay without re-calling the model.
    """
    returns: dict[str, ToolReturnPart] = {}
    for message in messages:
        if isinstance(message, ModelRequest):
            for part in message.parts:
                if isinstance(part, ToolReturnPart):
                    returns[part.tool_call_id] = part
    pages: list[GenerationPage] = []
    for message in messages:
        if not isinstance(message, ModelResponse):
            continue
        for part in message.parts:
            if not (isinstance(part, ToolCallPart) and part.tool_name == "save_page"):
                continue
            result = returns.get(part.tool_call_id)
            if result is None or not str(result.content).startswith(("Saved page", "Updated page")):
                continue
            try:
                args = part.args_as_dict()
                if not isinstance(args, dict):
                    continue
                pages.append(GenerationPage.model_validate(args))
            except (ValidationError, ValueError, TypeError):
                continue
    return pages

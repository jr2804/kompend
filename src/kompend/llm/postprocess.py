"""Pure response repair helpers applied by kompend's model runtime hooks.

Small local models can emit lone UTF-16 surrogates, malformed JSON tool-call
arguments, or structured JSON in text/thinking parts instead of a tool call.
These functions scrub and repair those responses before pydantic-ai validates
them; they never touch free-text answers or ``DecisionModel`` responses.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
)

from kompend.llm.format import salvage_json
from kompend.logging import get_logger
from kompend.types import JSON, JSONDict

_SURROGATE_TABLE: dict[int, None] = dict.fromkeys(range(0xD800, 0xE000))

logger = get_logger(__name__)


def repair_structured_response(response: ModelResponse, schema: type[BaseModel] | None) -> None:
    """Repair surrogates and malformed/ mis-shaped structured output in place.

    With ``schema=None`` only surrogate scrubbing runs (free-text answers are
    never re-encoded or converted into tool calls).
    """
    scrub_surrogates(response)
    if schema is None:
        return

    for part in response.parts:
        if isinstance(part, ToolCallPart) and isinstance(part.args, dict):
            repaired = salvage_json(json.dumps(part.args, ensure_ascii=False), schema=schema)
            if isinstance(repaired, dict):
                part.args = repaired

    parts = list(response.parts)
    for i, part in enumerate(parts):
        if isinstance(part, ThinkingPart) and part.content:
            repaired = salvage_json(part.content)
            if isinstance(repaired, (dict, list)):
                parts[i] = TextPart(content=json.dumps(repaired, ensure_ascii=False))

    has_tool_call = any(isinstance(p, ToolCallPart) for p in parts)
    for i, part in enumerate(parts):
        if not isinstance(part, TextPart) or not isinstance(part.content, str) or not part.content:
            continue
        repaired = salvage_json(part.content)
        if not isinstance(repaired, (dict, list)):
            continue
        if not has_tool_call and isinstance(repaired, dict):
            parts[i] = ToolCallPart(tool_name="final_result", args=repaired)
            has_tool_call = True
        else:
            part.content = json.dumps(repaired, ensure_ascii=False)
    response.parts = parts


def scrub_surrogates(response: ModelResponse) -> None:
    """Remove lone UTF-16 surrogates from text and tool-call strings in place."""
    for part in response.parts:
        if isinstance(part, ToolCallPart) and isinstance(part.args, dict):
            part.args = _scrub_dict_strings(part.args)
        elif isinstance(part, (TextPart, ThinkingPart)):
            part.content = _scrub_text(part.content)


def is_blank_structured(response: ModelResponse) -> bool:
    """True when a response carries neither a tool call nor non-blank text."""
    if any(isinstance(part, ToolCallPart) for part in response.parts):
        return False
    return not any(isinstance(part, TextPart) and part.content.strip() for part in response.parts)


def prompt_text_chars(messages: Sequence[ModelMessage]) -> int:
    """Raw string-content character count across *messages* (for density fit)."""
    total = 0
    for message in messages:
        for part in getattr(message, "parts", []):
            content = getattr(part, "content", None)
            if isinstance(content, str):
                total += len(content)
            elif isinstance(content, list):
                total += sum(len(item) for item in content if isinstance(item, str))
    return total


def result_schema(result_type: type) -> type[BaseModel] | None:
    """The pydantic schema for structured repair, or ``None`` for free-text agents."""
    if isinstance(result_type, type) and issubclass(result_type, BaseModel):
        return result_type
    return None


def _scrub_text(text: str) -> str:
    return text.translate(_SURROGATE_TABLE)


def _scrub_dict_strings(data: JSONDict) -> JSONDict:
    out: dict[str, Any] = {}
    for key, value in data.items():
        out[key] = _scrub_value(value)
    return out


def _scrub_value(value: JSON) -> JSON:
    if isinstance(value, str):
        return _scrub_text(value)
    if isinstance(value, dict):
        return _scrub_dict_strings(value)
    if isinstance(value, list):
        return [_scrub_value(item) for item in value]
    return value

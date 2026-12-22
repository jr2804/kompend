"""Tests for pure response repair helpers (no registry, no wrapper)."""

from __future__ import annotations

from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, ThinkingPart, ToolCallPart, UserPromptPart

from kompend.compilation.schema import GenerationOutput
from kompend.llm.postprocess import is_blank_structured, prompt_text_chars, repair_structured_response, scrub_surrogates


class TestRepairStructuredResponse:
    def test_invalid_escape_answer_becomes_result_call(self) -> None:
        content = "x " + chr(92) + "left( y"
        answer = '{"pages": [{"title": "M", "content": "' + content + '"}]}'
        response = ModelResponse(parts=[TextPart(content=answer)])

        repair_structured_response(response, GenerationOutput)

        part = response.parts[0]
        assert isinstance(part, ToolCallPart)
        assert part.tool_name == "final_result"
        assert part.args == {"pages": [{"title": "M", "content": content}]}

    def test_free_text_is_never_converted(self) -> None:
        response = ModelResponse(parts=[TextPart(content='{"pages": []}')])

        repair_structured_response(response, None)

        assert isinstance(response.parts[0], TextPart)
        assert response.parts[0].content == '{"pages": []}'

    def test_thinking_json_becomes_text_then_call(self) -> None:
        response = ModelResponse(parts=[ThinkingPart(content='{"pages": []}')])

        repair_structured_response(response, GenerationOutput)

        assert isinstance(response.parts[0], ToolCallPart)

    def test_surrogates_scrubbed_before_repair(self) -> None:
        response = ModelResponse(parts=[TextPart(content="bad \ud800 text")])

        scrub_surrogates(response)

        part = response.parts[0]
        assert isinstance(part, TextPart)
        assert "\ud800" not in part.content


class TestBlankAndChars:
    def test_blank_structured_detection(self) -> None:
        assert is_blank_structured(ModelResponse(parts=[TextPart(content="  ")])) is True
        assert is_blank_structured(ModelResponse(parts=[TextPart(content="x")])) is False
        assert is_blank_structured(ModelResponse(parts=[ToolCallPart(tool_name="t", args={})])) is False

    def test_prompt_text_chars_counts_strings_only(self) -> None:

        messages = [ModelRequest(parts=[UserPromptPart(content="hello")])]
        assert prompt_text_chars(messages) == 5

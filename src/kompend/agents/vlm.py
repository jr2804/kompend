"""VlmAgent — PydanticAI agent for VLM image captioning.

Routes through the unified :class:`KompendAgentBase` → :class:model runtime hooks →
``build_model()`` path like every other agent, passing image bytes via a
:class:`pydantic_ai.messages.BinaryContent` part in the user prompt.

Reasoning is forced off (``reasoning_effort="none"``) — image captioning
never benefits from thinking traces, and uncontrolled reasoning was the
root cause of VLM timeouts and reasoning-polluted captions.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Final

from pydantic_ai.messages import BinaryContent

from kompend.agents.base import AgentSpec, KompendAgentBase
from kompend.core.config import ReasoningEffort
from kompend.core.templates.loader import get_template_loader
from kompend.core.utils.exceptions import LLMOutputError
from kompend.llm.debug import save_debug_prompt
from kompend.llm.format import strip_reasoning
from kompend.logging import get_logger
from kompend.preprocessing.images import to_wire_image

logger = get_logger(__name__)


@dataclass
class VlmDeps:
    """Deps for VLM captioning.

    Attributes:
        image_file: The image to caption.
        context: What surrounds the image — the section it sits in, the
            neighbouring text, and (when the contextual enricher ran) the
            LLM-written summary of its neighbourhood. The caption prompt
            renders it, so the model describes the figure *in place* instead
            of guessing what it shows.
        source_id: Identity of the unit being captioned, for the debug dump.
    """

    image_file: str
    context: str = ""
    source_id: str = "vlm"


SPEC: Final[AgentSpec] = AgentSpec(
    name="vlm",
    result_type=str,
    deps_type=VlmDeps,
    template_name="caption.md.j2",
    system_template_name="",
    template_prefix="vlm/",
)

_CAPTION_PROMPT_TEMPLATES: Final[tuple[str, ...]] = ("vlm/caption.md.j2", "vlm/context.md.j2")
"""Templates whose text decides what the caption instruction says."""


class VlmAgent(KompendAgentBase[str, VlmDeps]):
    """PydanticAI agent for VLM image captioning.

    Overrides :meth:`run` to attach the image as a ``BinaryContent`` part
    alongside the text prompt, since the standard single-string user
    prompt cannot carry image bytes.
    """

    spec: ClassVar[AgentSpec | None] = SPEC

    def __post_init__(self) -> None:
        # Image captioning never benefits from reasoning — force it off so
        # the model doesn't burn time on thinking traces that pollute
        # captions and cause timeouts on slow local vision models.
        self.reasoning_effort = ReasoningEffort.NONE
        super().__post_init__()

    def run(
        self,
        deps: VlmDeps,
        *,
        message_history: list[Any] | None = None,
        user_prompt: str | None = None,
        conversation_id: str | None = None,
        run_id: str | None = None,
    ) -> str:  # noqa: PLR6301
        """Run VLM captioning with image input via the unified model path.

        The transcript kwargs exist for the base signature; the VLM agent is
        single-turn and never persists.
        """
        self._current_source_id = deps.source_id
        image_file = Path(deps.image_file)
        if not image_file.is_file():
            msg = f"Image not found: {image_file}"
            raise FileNotFoundError(msg)

        # The transport container is not the figure's business: a vision
        # endpoint may accept PNG/JPEG/WEBP and refuse GIF/BMP/TIFF (Ollama's
        # /v1/chat/completions answers HTTP 400 "invalid image input" for a
        # single-frame GIF), so anything outside the wire set is converted
        # here instead of failing at the model. The vault keeps the original.
        image_bytes, media_type = to_wire_image(image_file)

        # The prompt lives in a template (``templates/vlm/caption.md.j2``),
        # so the instruction and the surrounding context are one resource.
        instruction = self.render_user_prompt(deps)

        # User prompt is a sequence: instruction text + image part. pydantic-ai
        # forwards the BinaryContent to the native model's image handling.
        user_prompt: list[str | BinaryContent] = [
            instruction,
            BinaryContent(image_bytes, media_type=media_type),
        ]

        if self._agent is None:
            self._agent = self._build_agent()

        try:
            result = self._agent.run_sync(user_prompt, deps=deps)
        except Exception as exc:
            logger.warning("VLM call failed for '%s': %s", deps.image_file, exc)
            raise LLMOutputError(f"VLM failed for model '{self.model_string}': {exc}") from exc

        caption = strip_reasoning(result.output).strip()

        save_debug_prompt(
            self,
            self.model_string,
            [{"role": "user", "parts": [{"type": "text", "content": instruction}]}],
            {"model": self.model_string, "image_bytes": len(image_bytes)},  # nocheck: debug log dict, not wiki metadata
            caption,
            "stop",
        )
        return caption


def caption_prompt_identity() -> str:
    """A stable hash of the caption templates, for the caption cache key.

    Prompt text is part of what a caption *is*: editing the instruction must
    not replay captions written under the old one. The hash covers the raw
    template text (frontmatter included), so both the wording and the declared
    variables participate. A missing template degrades to its name, which is
    the same trade the resolve cache makes (``_vlm_prompt_identity``).
    """
    loader = get_template_loader()
    digest = hashlib.sha256()
    for template in _CAPTION_PROMPT_TEMPLATES:
        try:
            digest.update(loader.get_text(template).encode("utf-8"))
        except FileNotFoundError:
            digest.update(template.encode("utf-8"))
    return digest.hexdigest()[:16]

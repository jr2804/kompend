"""Per-page placeholder gate shared by generation tools and the writer.

Kept free of generation-package imports so tool modules can validate a page
as soon as the model saves it without closing an import cycle through the
generation flow.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Final

from kompend.agents.failure import EmptyAnswerError
from kompend.compilation.schema import GenerationPage

_MIN_PAGE_TITLE_CHARS: Final[int] = 2


class PlaceholderMarker(StrEnum):
    """Filler phrases that mark a page body as a placeholder."""

    PLACEHOLDER_REMOVED = "placeholder removed"
    LOREM_IPSUM = "lorem ipsum"
    PLACEHOLDER_TEXT = "placeholder text"
    BODY_TEXT_HERE = "body text here"
    PROSE_TO_TEST = "prose to test"


class PlaceholderPageError(EmptyAnswerError):
    """A submission carried a placeholder page."""


def _placeholder_reasons(page: GenerationPage) -> list[str]:
    """Reasons *page* is a placeholder, empty when the page is legitimate."""
    reasons: list[str] = []
    if not [entry for entry in page.provenance if str(entry).strip()]:
        reasons.append("empty provenance (no source chunks cited)")
    body = (page.content or "").casefold()
    markers = [marker.value for marker in PlaceholderMarker if marker.value in body]
    if markers:
        reasons.append(f"filler body text ({', '.join(markers)})")
    title = (page.title or "").strip()
    if title and len(title) < _MIN_PAGE_TITLE_CHARS:
        reasons.append(f"title '{title}' is shorter than {_MIN_PAGE_TITLE_CHARS} characters")
    return reasons

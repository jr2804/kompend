"""Write-page synthesis shared by the CLI and MCP surfaces.

The agent reads source windows through tools; this module owns the
deterministic orchestration around that session (load related titles,
run the agent, format references). Presentation stays in the caller.
"""

from __future__ import annotations

from pathlib import Path

from kompend.agents.types import WriteDeps
from kompend.agents.write import make_write_agent
from kompend.core.config._configs import LLMConfig
from kompend.core.models import MetadataField, load_cached_wiki
from kompend.core.models.metadata import meta_str_list
from kompend.llm.format import strip_reasoning
from kompend.llm.messages import NO_MODEL_CONFIGURED_MESSAGE


def load_related_titles(
    base_dir: Path,
    source_texts: list[tuple[str, str]],
) -> list[str]:
    """Return titles of wiki nodes that reference any of the given sources."""
    related: list[str] = []
    if not source_texts:
        return related
    wiki = load_cached_wiki(base_dir)
    if wiki is None:
        return related
    source_stems = {s for s, _ in source_texts}
    for node in wiki.nodes:
        prov = meta_str_list((node.metadata or {}).get(MetadataField.PROVENANCE))
        node_sources = {Path(p).stem for p in prov if p}
        if node_sources & source_stems:
            related.append(str(node.title))
    return related


def synthesize_write_page(
    *,
    page_title: str,
    source_texts: list[tuple[str, str]],
    related_titles: list[str],
    model: str | None,
    timeout: float,
    source_char_max: int,
    llm: LLMConfig | None = None,
) -> str:
    """Return continuous prose for the write page.

    When an LLM is available, one session synthesises the body: the
    sources travel in the deps and the agent pulls them through the
    ``read_source`` tools, paging through windows so nothing is
    dropped — ``source_char_max`` sizes a window, it never shortens a
    source. References stay caller-side. Raises when no model is
    configured or the LLM produces no content.
    """
    references_section = build_references_section(source_texts, related_titles)

    if not model:
        raise RuntimeError(NO_MODEL_CONFIGURED_MESSAGE)

    agent = make_write_agent(model_string=model, timeout=timeout, llm=llm)
    deps = WriteDeps(
        page_title=page_title,
        source_texts=source_texts,
        related_titles=related_titles,
        source_id="write",
        source_char_max=source_char_max,
    )
    try:
        content = agent.run(deps)
        content = strip_reasoning(content) if isinstance(content, str) else content
        if content.strip():
            return content.strip() + "\n\n" + references_section
        raise RuntimeError("LLM returned empty content for write page")
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"LLM synthesis failed for write page: {exc}") from exc


def build_references_section(
    source_texts: list[tuple[str, str]],
    related_titles: list[str],
) -> str:
    """Render the References / Related markdown footer for a write page."""
    lines = ["## References\n"]
    for stem, _ in source_texts:
        lines.append(f"- {stem}")
    if related_titles:
        lines.append("\n## Related\n")
        for title in related_titles:
            lines.append(f"- [[{title}]]")
    return "\n".join(lines)

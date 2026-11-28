"""PydanticAI tools for the agentic summarizer agent.

Provides ``build_summarizer_tools()`` returning the toolset the agentic
summarizer uses to walk internal chunk nodes:

- ``next_node()`` — return the next node that needs a summary.
- ``summarize_node(node_id, summary)`` — record the summary for a node.

All tools access their data through ``RunContext[SummarizerDeps]``.
"""

from __future__ import annotations

from typing import Any

from pydantic_ai import ModelRetry, RunContext

from kompend.agents.types import SummarizerDeps


def build_summarizer_tools() -> list[Any]:
    """Return the full toolset for the agentic summarizer agent."""
    return [next_node, summarize_node]


async def next_node(ctx: RunContext[SummarizerDeps]) -> str:
    """Return the next node that still needs a summary.

    The content travels once per node, per session. A second call for a node
    whose window this conversation already carried gets its id and heading
    back with a pointer instead of the text: re-sending an 8000-character
    window on every peek grows the history by a window per request, and a
    model that peeks through a batch before answering spends the session's
    whole request budget without recording a single summary.
    """
    processed = set(ctx.deps.results.keys())
    ctx.deps.turns["next_node"] = ctx.deps.turns.get("next_node", 0) + 1
    pending = [n for n in ctx.deps.nodes if n["id"] not in processed]
    if not pending:
        return "No more nodes to summarize."
    node = pending[0]
    ctx.deps.current_node = node
    heading = node.get("heading_chain", "") or "document root"
    parts = [f"node_id: {node['id']}", f"heading: {heading}"]
    focus = node.get("focus", "")
    if focus:
        # Planned traversal: the plan scopes this summary to a branch. An
        # anchoring instruction, never content — not part of the text.
        parts.append(f"focus: {focus}")
    if node["id"] in ctx.deps.delivered:
        parts.append(
            "content: already provided earlier in this conversation - summarize that text now with "
            f"summarize_node(node_id={node['id']!r}, summary=...). Do not call next_node() for this node again."
        )
    else:
        # The payload is pre-windowed by ``NodeSummarizer`` (one window per
        # payload entry), so the content is handed over in full — never
        # truncated here.
        parts.append(f"content: {node.get('content', '')}")
        ctx.deps.delivered.add(node["id"])
    return "\n".join(parts)


async def summarize_node(ctx: RunContext[SummarizerDeps], node_id: str, summary: str) -> str:
    """Record the summary for a node.

    The id must be one of the session payload nodes; a small model that
    mangles it gets a correction instead of writing a summary nobody reads.
    """
    node_id = node_id.strip()
    ctx.deps.turns["summarize_node"] = ctx.deps.turns.get("summarize_node", 0) + 1
    known = {node["id"] for node in ctx.deps.nodes}
    if node_id not in known:
        raise ModelRetry(f"Unknown node id {node_id!r}. Call next_node() and pass the id it returns verbatim. Nodes awaiting a summary: {sorted(known)}")
    ctx.deps.results[node_id] = summary.strip()
    ctx.deps.current_node = None
    return f"Summary recorded for node {node_id}."

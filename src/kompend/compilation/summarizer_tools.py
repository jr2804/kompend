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


async def next_node(ctx: RunContext[SummarizerDeps], node_id: str | None = None) -> str:
    """Return the next node that still needs a summary.

    ``node_id`` is optional. Small models routinely call
    ``next_node(node_id=...)`` by analogy with ``summarize_node``; without
    this parameter every such call is an argument-validation failure and,
    after three of them, pydantic-ai ends the session with "Tool 'next_node'
    exceeded max retries count of 3" (run e14d5525, 20:18). An explicit id is
    honoured when it names a payload node, so the natural call shape works.

    A node's content travels once per session. An unnamed walk stops when
    every node has been delivered - a model that keeps peeking otherwise
    spends the whole request budget without recording a summary (run
    e14d5525: sixteen requests for one 7 128-character window).
    """
    processed = set(ctx.deps.results.keys())
    ctx.deps.turns["next_node"] = ctx.deps.turns.get("next_node", 0) + 1
    wanted = (node_id or "").strip()
    if wanted:
        known = {node["id"] for node in ctx.deps.nodes}
        if wanted not in known:
            raise ModelRetry(f"Unknown node id {wanted!r}. Call next_node() without an argument, or pass one of: {sorted(known)}")
        if wanted in processed:
            return f"Summary already recorded for node {wanted}."
        node = next(n for n in ctx.deps.nodes if n["id"] == wanted)
    else:
        pending = [n for n in ctx.deps.nodes if n["id"] not in processed and n["id"] not in ctx.deps.delivered]
        if not pending:
            if all(n["id"] in processed for n in ctx.deps.nodes):
                return "No more nodes to summarize."
            return (
                "No more nodes to summarize. Every node's content has already been "
                "provided in this conversation - record the summaries you have with "
                "summarize_node(node_id, summary)."
            )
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

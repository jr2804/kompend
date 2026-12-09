# DOX — kompend.mcp

<!-- on entry: loaded when agent enters src/kompend/mcp -->
<!-- parent: ../../../AGENTS.md | .agents/POLICIES.md, .agents/CODE.md, .agents/FILES.md, .agents/CHECKS.md -->

## Purpose

MCP (Model Context Protocol) server exposing kompend compilation, query,
memory, and configuration operations as MCP tools. Serves over stdio transport.

Framework: Prefect-maintained ``fastmcp`` (built on official mcp SDK 2.x).
Use ``from fastmcp import FastMCP`` — never the SDK's renamed
``MCPServer``, and never pin ``mcp<2``.

## Ownership

- ``src/kompend/mcp/`` — FastMCP server, tool implementations

## Architecture

| Module | Contents |
|--------|----------|
| ``server.py`` | ``FastMCP`` instance, tool registration, ``main()`` entry point |
| ``tools/`` | Tool implementation modules |
| ``tools/config.py`` | ``config_get``, ``config_set``, ``config_check`` — wiki config inspection/mutation/diff; ``init_wiki``; ``gitignore_wiki`` (mirrors ``kompend gitignore``) |
| ``tools/knowledge.py`` | ``wiki_capture``, ``wiki_distill``, ``wiki_learn``, ``query_wiki`` |
| ``tools/memory.py`` | ``memory_add``, ``memory_search``, ``memory_synthesize`` |
| ``tools/purge.py`` | ``wiki_purge`` — removes derived vault state (mirrors ``kompend purge``) |
| ``tools/query.py`` | ``query_wiki`` — markdown-first search (vector search optional, keyword fallback); synthesis carries the answer, wiki citations and the query's bibliography |
| ``tools/quality/`` | Quality & diagnostics family: ``lint_*`` (9 tools), ``doctor``, ``review``, ``provenance``, ``log``, ``list_parsers`` |
| ``tools/_helpers.py`` | Shared tool utilities (wiki dir resolution, error formatting); ``ToolStatus`` — the two-value ``status`` envelope vocabulary every tool answers with |

## Rules

- Tool implementations go in ``tools/``, not in ``server.py``.
- Every tool answers with an envelope whose ``status`` is ``ToolStatus.OK`` or
  ``ToolStatus.ERROR`` — the values (``ok`` / ``error``) are a JSON contract, so
  they are named once in ``tools/_helpers.py`` and never spelled out in a tool
  module. ``tests/unit/test_mcp_tool_status.py`` walks the AST and fails on a
  bare envelope literal.
- ``tools/quality/`` keeps one module per tool family; ``__init__.py`` only
  re-exports, and its ``__all__`` — the 15 tool names — is the MCP contract.
  ``tests/unit/test_mcp_quality.py`` pins the names, the input schemas and the
  payload keys.
- Tool shapes are gated, not just names: ``scripts/checks/check_mcp_parity.py``
  compares the live ``list_tools()`` input schema and the AST-extracted return
  payload keys against ``scripts/checks/snapshots/mcp_tool_surface.json``.
  Regenerate deliberately with
  ``uv run python scripts/checks/check_mcp_parity.py --update-snapshot`` and
  review the snapshot diff in the same commit; never hand-edit it.
- ``doctor`` resolves ``recorded_embed_model`` through
  ``recorded_embedding_model()`` exactly as the CLI does, so both surfaces
  report the vault's actual embed identity.
- ``server.py`` registers tools via function reference, not strings.
- Import: ``from kompend.mcp.server import server`` for the FastMCP instance.
- The ``main()`` entry point is invoked by the ``kompend serve`` CLI command.

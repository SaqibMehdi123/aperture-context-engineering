"""aperture_lite.tools -- the model-facing recall tool (D7).

Re-admission is automatic, but it is harness-driven: it fires on what the
NEWEST user turn references. When the MODEL decides it needs older
evidence ("what did the third test run say?"), it needs a tool it can
call. `bind_tools()` returns an OpenAI-style tool schema plus a dispatch
handler wired to a Curator's archive, so just-in-time retrieval becomes
model-driven instead of harness-driven:

    from aperture_lite import Curator, bind_tools

    ap = Curator(token_budget=8000)
    tools, handle = bind_tools(ap)
    # ... your loop: tools=tools when creating the completion ...
    # when the model calls archive_search:
    result_text = handle("archive_search", '{"query": "test run 3", "top_k": 2}')
    # feed result_text back as the tool result for that call

The handler searches the session's drop-archive and formats the top hits
with their span class and drop reason; full contents are returned (they
left the window precisely so they could be re-sent only when needed).
"""

from __future__ import annotations

import json
from typing import Any, Callable

ARCHIVE_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "archive_search",
        "description": (
            "Search context that was dropped or elided from the current "
            "window (old tool outputs, earlier facts, truncated logs). "
            "Everything removed by curation is archived and searchable. "
            "Call this whenever you need a value, log line, or earlier "
            "message that is no longer visible in the conversation."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What to look for: an id, number, error message, name, or topic.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Maximum number of archived spans to return (default 3).",
                    "default": 3,
                },
            },
            "required": ["query"],
        },
    },
}


def _format_hits(hits: list[Any]) -> str:
    if not hits:
        return "No archived span matches that query."
    parts = []
    for i, h in enumerate(hits, 1):
        parts.append(
            f"[{i}] ({h.span_class}, archived because: {h.reason})\n{h.content}"
        )
    return "\n\n".join(parts)


def bind_tools(curator) -> tuple[list[dict[str, Any]], Callable[[str, str], str]]:
    """Wire the archive-search tool to a Curator.

    Returns (tools, handler): `tools` is the OpenAI tool schema list to
    pass to your client; `handler(tool_name, arguments_json)` returns the
    tool-result text for `archive_search` calls. Unknown tool names raise
    KeyError so your own dispatcher stays in control."""
    archive = curator.archive
    session_id = curator.session_id

    def handler(tool_name: str, arguments_json: str) -> str:
        if tool_name != "archive_search":
            raise KeyError(f"unknown aperture tool {tool_name!r}")
        try:
            args = json.loads(arguments_json or "{}")
        except (ValueError, TypeError):
            args = {}
        query = str(args.get("query", "")).strip()
        top_k = int(args.get("top_k", 3) or 3)
        if not query:
            return "Error: 'query' is required."
        hits = archive.search(session_id, query, top_k=max(1, min(10, top_k)))
        return _format_hits(hits)

    return [ARCHIVE_SEARCH_TOOL], handler

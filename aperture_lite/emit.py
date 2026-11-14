"""aperture_lite.emit -- strict-API-safe message emission.

Curated context is only useful if the endpoint accepts it. Two hazards show
up in real transcripts once curation starts dropping spans:

1. **Orphaned tool messages.** OpenAI-compatible endpoints reject a
   `role:"tool"` message that does not answer a preceding assistant message
   carrying `tool_calls` (HTTP 400). Curation that drops the assistant
   tool-call turn while keeping (or re-admitting) the tool result produces
   exactly that shape.

2. **Scattered system messages.** The Anthropic-native Messages API takes
   ONE system prompt; OpenAI tolerates but discourages mid-list system
   messages. Constraint spans upgraded from user turns used to reappear as
   `role:"system"` in the middle of the conversation.

`spans_to_messages()` fixes both: pairing is reconstructed from
`span.meta["msg_extra"]` (the adapters store `tool_calls` / `tool_call_id`
/ `name` there), unpairable tool results are demoted to `user` messages
with a `[tool result]` provenance prefix, and `merge_system=True`
collapses all system-class content into one leading system message.
"""

from __future__ import annotations

from typing import Any, Iterable

from aperture_lite.engine import (
    SPAN_ASSISTANT,
    SPAN_CONSTRAINT,
    SPAN_CONVERSATION,
    SPAN_FACT,
    SPAN_SUMMARY,
    SPAN_SYSTEM,
    SPAN_TOOL_RESULT,
)

ROLE_MAP = {
    SPAN_SYSTEM: "system",
    SPAN_CONSTRAINT: "system",
    SPAN_FACT: "system",
    SPAN_CONVERSATION: "user",
    SPAN_TOOL_RESULT: "tool",
    SPAN_ASSISTANT: "assistant",
    SPAN_SUMMARY: "system",
}

_SYSTEM_CLASSES = frozenset({SPAN_SYSTEM, SPAN_CONSTRAINT, SPAN_FACT})


def _message_for(span) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": ROLE_MAP.get(span.span_class, "user"), "content": span.content}
    extra = span.meta.get("msg_extra")
    if extra:
        try:
            import json

            data = json.loads(extra)
            if isinstance(data, dict):
                msg.update(data)
        except (ValueError, TypeError):
            pass
    return msg


def spans_to_messages(
    spans: Iterable[Any],
    merge_system: bool = False,
    api_safe: bool = True,
) -> list[dict[str, Any]]:
    """Spans -> OpenAI-style messages, endpoint-safe by construction.

    - `api_safe=True`: no `tool` message is emitted unless it answers a
      preceding assistant `tool_calls` message; unpairable tool content is
      demoted to a `user` message with a `[tool result]` prefix (the model
      still sees the evidence; the endpoint sees a valid shape).
    - `merge_system=True`: all system-class spans collapse into ONE leading
      system message (required by the Anthropic-native Messages API).
    """
    messages = [_message_for(s) for s in spans]

    if merge_system:
        head_parts: list[str] = []
        rest: list[dict[str, Any]] = []
        for m in messages:
            if m.get("role") == "system":
                head_parts.append(str(m.get("content", "")))
            else:
                rest.append(m)
        messages = ([{"role": "system", "content": "\n\n".join(p for p in head_parts if p)}]
                    if head_parts else []) + rest

    if api_safe:
        messages = _demote_orphan_tool_messages(messages)
    return messages


def _demote_orphan_tool_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rebuild the list so every `tool` message answers a live tool call."""
    out: list[dict[str, Any]] = []
    open_calls: set[str] = set()
    for m in messages:
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
            for call in m["tool_calls"]:
                cid = call.get("id") if isinstance(call, dict) else None
                if cid:
                    open_calls.add(cid)
            out.append(m)
            continue
        if role == "tool":
            cid = m.get("tool_call_id")
            if cid and cid in open_calls:
                open_calls.discard(cid)
                out.append(m)  # properly paired: keep full fidelity
                continue
            demoted = {
                "role": "user",
                "content": "[tool result]\n" + str(m.get("content", "")),
            }
            out.append(demoted)
            continue
        out.append(m)
    return out


def has_orphan_tool_message(messages: list[dict[str, Any]]) -> bool:
    """True when any `tool` message lacks a live preceding tool-call id.

    Use this to lint raw transcripts before adopting curation - many
    hand-rolled truncation loops already produce this shape."""
    open_calls: set[str] = set()
    for m in messages:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            for call in m["tool_calls"]:
                cid = call.get("id") if isinstance(call, dict) else None
                if cid:
                    open_calls.add(cid)
        elif m.get("role") == "tool":
            cid = m.get("tool_call_id")
            if not (cid and cid in open_calls):
                return True
            open_calls.discard(cid)
    return False

"""aperture_lite.emit -- strict-API-safe message emission.

Curated context is only useful if the endpoint accepts it. Three hazards
show up in real transcripts once curation starts dropping spans:

1. **Broken tool-call pairing.** OpenAI-compatible endpoints reject a
   `role:"tool"` message that does not answer a preceding assistant message
   carrying `tool_calls` (HTTP 400) - AND strict checkers reject an
   assistant `tool_calls` message that no later `tool` message answers.
   Curation that drops one side of a pair produces exactly those shapes.

2. **Scattered system messages.** The Anthropic-native Messages API takes
   ONE system prompt; OpenAI tolerates but discourages mid-list system
   messages.

3. **Destroyed provider-native structure.** Anthropic `tool_use` /
   `tool_result` content blocks and Responses-API items must round-trip
   verbatim (ids, roles, order) - flattening them to JSON text breaks the
   pairing the API requires (B3).

`spans_to_messages()` fixes all three: pairing is reconstructed from
`span.meta["msg_extra"]` (the adapters store `tool_calls` / `tool_call_id`
/ `name` there), unpairable tool results are demoted to `user` messages
with a `[tool result]` provenance prefix, unanswered assistant tool calls
get a synthetic placeholder answer (masked, never deleted), provider-native
payloads carried in `span.meta["raw_msg"]` are re-emitted verbatim, and
`merge_system=True` collapses all system-class content into one leading
system message.
"""

from __future__ import annotations

import json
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

_ARCHIVED_TOOL_ANSWER = (
    "[tool result no longer in context; the full output is archived and "
    "searchable via the archive_search tool or Curator.archive]"
)


def _message_for(span) -> dict[str, Any]:
    # B3: provider-native payloads round-trip verbatim (ids, roles, order,
    # and block structure preserved; oversized tool_result content was
    # masked at ingest time, never dropped).
    raw = span.meta.get("raw_msg")
    if raw:
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                return dict(data)
        except (ValueError, TypeError):
            pass
    msg: dict[str, Any] = {"role": ROLE_MAP.get(span.span_class, "user"), "content": span.content}
    extra = span.meta.get("msg_extra")
    if extra:
        try:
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

    - `api_safe=True`: every `tool` message answers a preceding assistant
      `tool_calls` message (unpairable tool content is demoted to a `user`
      message with a `[tool result]` prefix), and every assistant
      `tool_calls` message is answered by a later `tool` message (a missing
      answer is synthesized as an archived-placeholder - masked, not
      deleted).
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
        messages = _fix_tool_pairing(messages)
    return messages


def _fix_tool_pairing(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rebuild the list so every tool message answers a live tool call AND
    every tool call gets an answer.

    - a `tool` message whose `tool_call_id` has no live preceding call is
      demoted to `user` with a `[tool result]` prefix (the model still sees
      the evidence; the endpoint sees a valid shape);
    - an assistant `tool_call` that nothing answers (its result was
      dropped/archived by curation) gets a synthetic `tool` answer right
      after the assistant message, so strict endpoints do not return
      HTTP 400 for an unanswered call (B1)."""
    answered_ids = {
        m.get("tool_call_id")
        for m in messages
        if m.get("role") == "tool" and m.get("tool_call_id")
    }
    out: list[dict[str, Any]] = []
    open_calls: set[str] = set()
    for m in messages:
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
            out.append(m)
            for call in m["tool_calls"]:
                cid = call.get("id") if isinstance(call, dict) else None
                if not cid:
                    continue
                open_calls.add(cid)
                if cid not in answered_ids:
                    # B1/B3: synthesize the placeholder answer (mask, never
                    # delete) so the pairing the API requires survives.
                    out.append(
                        {"role": "tool", "tool_call_id": cid, "content": _ARCHIVED_TOOL_ANSWER}
                    )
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
    """True when tool-call pairing is broken in EITHER direction.

    - a `tool` message with no live preceding matching tool call (orphaned
      result), or
    - an assistant `tool_calls` message with no later `tool` answer
      (unanswered call - strict endpoints return HTTP 400 for this too).

    Use this to lint raw transcripts before adopting curation - many
    hand-rolled truncation loops already produce these shapes."""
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
                return True  # orphaned tool result
            open_calls.discard(cid)
    return bool(open_calls)  # unanswered tool calls

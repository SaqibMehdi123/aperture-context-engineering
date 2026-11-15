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
    INJECTION_MARKER,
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
    if span.span_class == SPAN_TOOL_RESULT and span.meta.get("injection_guard"):
        # taint mark (B1 companion): provenance prefix, content verbatim
        msg["content"] = f"{INJECTION_MARKER}\n{span.content}"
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


# --------------------------------------------------------------------------
# P0-2.6: transcript validation as a public helper. The internals existed
# for curation; buyers also need a standalone lint for transcripts that
# arrive from OTHER tools (hand-rolled truncation loops, exports, agents).
# --------------------------------------------------------------------------
_VALID_ROLES = {"system", "developer", "user", "assistant", "tool", "function"}
_VALID_ITEM_TYPES = {"function_call", "function_call_output", "message", "reasoning"}
_VALID_BLOCK_TYPES = {"text", "image", "image_url", "input_image", "tool_use", "tool_result", "thinking", "document", "input_text", "input_json"}


def validate_messages(messages: Any, *, strict: bool = True) -> dict[str, Any]:
    """Validate an OpenAI / Anthropic / Responses-style message list.

    Read-only lint; never mutates and never raises on bad input - garbage
    produces `errors`, not exceptions (mirrors the P0-2.7 fail-open
    philosophy: report, do not crash).

    Checks
    - the container is a list of dicts, each with a recognized `role`
      (or a recognized Responses-API `type`)
    - tool-call pairing in BOTH directions: every `tool` message answers a
      live assistant `tool_call` id; every `tool_call` gets an answer
      (the answer may legitimately arrive later in a live stream, so a
      trailing unanswered call is a `warning`, mid-list gaps are `errors`
      when `strict`)
    - `tool` messages carry `tool_call_id`; `tool_calls` entries carry
      `id`/`type`/`function`; Anthropic `tool_result` blocks reference a
      `tool_use` id seen in the same list
    - content shapes: str, None (assistant tool_calls turns), or a list of
      blocks with recognized types

    Returns {"ok": bool, "n_messages": int, "errors": [...], "warnings": [...]}
    where each finding is {"index": int, "code": str, "detail": str}.
    `ok` is True iff `errors` is empty (warnings alone do not fail).
    """
    findings_e: list[dict[str, Any]] = []
    findings_w: list[dict[str, Any]] = []
    ok_container = isinstance(messages, list)
    if not ok_container:
        return {
            "ok": False,
            "n_messages": 0,
            "errors": [{"index": -1, "code": "not_a_list", "detail": f"expected a list, got {type(messages).__name__}"}],
            "warnings": [],
        }

    open_calls: dict[str, int] = {}  # tool_call id -> index of the assistant msg
    open_tool_uses: dict[str, int] = {}  # anthropic tool_use id -> index
    n = 0
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            findings_e.append({"index": i, "code": "not_a_dict", "detail": f"expected a dict, got {type(m).__name__}"})
            continue
        n += 1
        role = m.get("role")
        mtype = m.get("type")
        if mtype in _VALID_ITEM_TYPES:  # Responses-API item: shape is opaque here
            continue
        if role not in _VALID_ROLES:
            findings_e.append({"index": i, "code": "bad_role", "detail": f"unrecognized role {role!r}"})
            continue

        # -- tool-call bookkeeping (OpenAI shape) -------------------------
        if role == "assistant" and m.get("tool_calls") is not None:
            calls = m["tool_calls"]
            if not isinstance(calls, list):
                findings_e.append({"index": i, "code": "bad_tool_calls", "detail": "tool_calls must be a list"})
            else:
                for call in calls:
                    if not isinstance(call, dict) or not call.get("id") or not isinstance(call.get("function"), dict):
                        findings_e.append({"index": i, "code": "bad_tool_call", "detail": f"tool_call missing id/function: {call!r}"[:120]})
                        continue
                    open_calls[call["id"]] = i
        if role == "tool":
            cid = m.get("tool_call_id")
            if not cid:
                findings_e.append({"index": i, "code": "tool_missing_call_id", "detail": "tool message without tool_call_id"})
            elif cid not in open_calls:
                findings_e.append({"index": i, "code": "orphan_tool_result", "detail": f"tool result answers unknown/removed call {cid!r}"})
            else:
                open_calls.pop(cid)

        # -- content shape ------------------------------------------------
        content = m.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    btype = block.get("type")
                    if btype is not None and btype not in _VALID_BLOCK_TYPES:
                        findings_w.append({"index": i, "code": "unknown_block_type", "detail": f"content block type {btype!r} not in the known set (may still be valid for your provider)"})
                    if btype == "tool_result":
                        tuid = block.get("tool_use_id")
                        if not tuid:
                            findings_e.append({"index": i, "code": "tool_result_missing_use_id", "detail": "tool_result block without tool_use_id"})
                        elif tuid not in open_tool_uses:
                            findings_e.append({"index": i, "code": "orphan_tool_result", "detail": f"tool_result answers unknown/removed tool_use {tuid!r}"})
                        else:
                            open_tool_uses.pop(tuid)
                    if btype == "tool_use" and block.get("id"):
                        open_tool_uses[block["id"]] = i
                elif not isinstance(block, str):
                    findings_w.append({"index": i, "code": "odd_block", "detail": f"content list item is {type(block).__name__}"})
        elif content is not None and not isinstance(content, (str, dict)):
            findings_e.append({"index": i, "code": "bad_content", "detail": f"content must be str/list/dict/None, got {type(content).__name__}"})

    # calls that never got an answer
    for cid, idx in open_calls.items():
        findings_w.append({"index": idx, "code": "unanswered_tool_call", "detail": f"assistant tool_call {cid!r} has no tool answer (fine mid-stream; strict endpoints reject it as a final payload)"})
    for tuid, idx in open_tool_uses.items():
        findings_w.append({"index": idx, "code": "unanswered_tool_use", "detail": f"anthropic tool_use {tuid!r} has no tool_result"})
    if strict:
        # mid-list unanswered calls make the FINAL payload invalid
        for cid, idx in open_calls.items():
            findings_e.append({"index": idx, "code": "unanswered_tool_call_strict", "detail": f"tool_call {cid!r} unanswered (strict mode)"})
        for tuid, idx in open_tool_uses.items():
            findings_e.append({"index": idx, "code": "unanswered_tool_use_strict", "detail": f"tool_use {tuid!r} unanswered (strict mode)"})

    return {
        "ok": not findings_e,
        "n_messages": n,
        "errors": findings_e,
        "warnings": findings_w,
    }

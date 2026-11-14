"""aperture_lite.adapters -- framework-shape entry points.

Most agent frameworks (OpenAI SDK loops, LangGraph state, CrewAI memory,
raw while-loops) reduce to the same thing: a list of {"role", "content"}
messages that grows without bound and is sent verbatim on every call.
`curate_messages` is the one-shot adapter for that shape: messages in,
curated messages out, plus a report of everything that happened (drops,
elisions, re-admissions, savings). It is stateless and safe to call before
every model call in an existing loop.

v0.4 hardening, learned from real transcripts:

- **Field preservation.** `tool_calls`, `tool_call_id`, and `name` fields
  are carried through span metadata and re-emitted, so the curated list
  round-trips strict OpenAI-compatible endpoints (an assistant message
  with tool_calls is never silently erased, which used to orphan the tool
  result that answered it).
- **API-safe emission.** The returned list never contains an orphaned
  `tool` message; unpairable tool results are demoted to `user` with a
  `[tool result]` prefix. `merge_system=True` collapses system-class
  content into one leading system message for Anthropic-native endpoints.
- **Non-string content.** Frameworks that put dicts/lists in `content`
  (structured tool results) are serialized instead of skipped.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import Any

from aperture_lite.engine import (
    SPAN_ASSISTANT,
    SPAN_CONSTRAINT,
    SPAN_CONVERSATION,
    SPAN_SYSTEM,
    SPAN_TOOL_RESULT,
    Curator,
)
from aperture_lite.emit import has_orphan_tool_message, spans_to_messages

_ROLE_TO_CLASS = {
    "system": SPAN_SYSTEM,
    "user": SPAN_CONVERSATION,
    "assistant": SPAN_ASSISTANT,
    "tool": SPAN_TOOL_RESULT,
    "function": SPAN_TOOL_RESULT,
    "developer": SPAN_SYSTEM,
}

# Heuristic constraint sniffing for unmarked transcripts: governance-ish
# sentences that arrive as plain user/system text still deserve protection.
_CONSTRAINT_HINTS = (
    "never ",
    "do not ",
    "don't ",
    "must not ",
    "only if",
    "is not allowed",
    "are not allowed",
    "prohibited",
    "without approval",
    "requires approval",
    "must be ",
    "policy:",
)


def _looks_like_constraint(text: str) -> bool:
    low = text.lower()
    return any(h in low for h in _CONSTRAINT_HINTS)


def _content_str(content: Any) -> str:
    """Message content as text: strings pass through, structured payloads
    are serialized (never silently dropped)."""
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    try:
        return json.dumps(content, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return str(content)


def _tool_call_text(tool_calls: list[dict[str, Any]]) -> str:
    """Human-readable stand-in so an assistant tool-call turn survives as a
    readable span even after its structured fields are carried in meta."""
    parts = []
    for call in tool_calls or []:
        if not isinstance(call, dict):
            continue
        fn = call.get("function", {}) if isinstance(call.get("function"), dict) else {}
        parts.append(f"Calling {fn.get('name', 'tool')}({fn.get('arguments', '')})")
    return "; ".join(parts) or "Calling tool"


@dataclass
class CurationReport:
    """What the one-shot adapter did (also the audit-mode output)."""

    input_tokens: int
    output_tokens: int
    savings_frac: float
    dropped: list[dict[str, Any]] = field(default_factory=list)
    re_admitted: list[dict[str, Any]] = field(default_factory=list)
    protected: list[dict[str, Any]] = field(default_factory=list)
    elided: list[dict[str, Any]] = field(default_factory=list)
    over_budget: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "savings_frac": self.savings_frac,
            "n_dropped": len(self.dropped),
            "n_re_admitted": len(self.re_admitted),
            "n_protected": len(self.protected),
            "n_elided": len(self.elided),
            "over_budget": self.over_budget,
            "dropped": self.dropped,
            "re_admitted": self.re_admitted,
            "protected": self.protected,
            "elided": self.elided,
        }


def to_messages(spans, merge_system: bool = False, api_safe: bool = True) -> list[dict[str, str]]:
    """Curator spans -> OpenAI-style messages (endpoint-safe)."""
    return spans_to_messages(spans, merge_system=merge_system, api_safe=api_safe)


def from_messages(messages: list[dict[str, str]], ap: Curator) -> None:
    """Ingest an OpenAI-style message list into a Curator (no model calls)."""
    for m in messages:
        role = m.get("role", "user")
        content = _content_str(m.get("content"))
        if not content and not m.get("tool_calls"):
            continue
        if role in ("system", "developer"):
            ap.system(content)
            continue
        if role == "assistant" and m.get("tool_calls"):
            text = content or _tool_call_text(m["tool_calls"])
            ap._add(  # noqa: SLF001 - adapter is a trusted internal caller
                text,
                SPAN_ASSISTANT,
                meta={"msg_extra": json.dumps({"tool_calls": m["tool_calls"]})},
            )
            continue
        meta: dict[str, str] = {}
        extra: dict[str, Any] = {}
        if m.get("tool_call_id"):
            extra["tool_call_id"] = m["tool_call_id"]
        if m.get("name"):
            extra["name"] = m["name"]
        if extra:
            meta["msg_extra"] = json.dumps(extra)
        if not content:
            content = "(empty)"
        span = ap.ingest(content, role=role)
        if meta:
            ap.window.spans[-1] = replace(span, meta={**span.meta, **meta})


def curate_messages(
    messages: list[dict[str, str]],
    token_budget: int = 8192,
    threshold: float = 0.5,
    keep_n: int = 6,
    dedupe_at: float = 0.2,
    protect_substrings: list[str] | None = None,
    auto_readmit: bool = True,
    merge_system: bool = False,
) -> tuple[list[dict[str, str]], CurationReport]:
    """Curate an OpenAI-style message list under a token budget.

    System messages and constraint-like content are protected; everything
    dropped is archived (or elided to head+tail excerpts with the full
    original archived); when the last user message references values that
    are no longer in the window, matching evidence is re-admitted.

    The returned message list is endpoint-safe by construction: tool-call
    pairing fields survive, orphaned tool messages cannot appear, and
    `merge_system=True` produces the single-system-message shape the
    Anthropic-native API requires.

    Returns (curated_messages, report).
    """
    ap = Curator(
        token_budget=token_budget,
        threshold=threshold,
        keep_n=keep_n,
        dedupe_at=dedupe_at,
        auto_readmit=auto_readmit,
        session_id="curate_messages",
    )

    protected_substrings = [s.lower() for s in (protect_substrings or [])]

    # single pass: ingest in order, preserving pairing fields and upgrading
    # constraint-like user text to the protected constraint class
    for m in messages:
        role = m.get("role", "user")
        content = _content_str(m.get("content"))
        if role in ("system", "developer"):
            if content:
                ap.system(content)
            continue
        if role == "assistant" and m.get("tool_calls"):
            text = content or _tool_call_text(m["tool_calls"])
            ap._add(  # noqa: SLF001 - adapter is a trusted internal caller
                text,
                SPAN_ASSISTANT,
                meta={"msg_extra": json.dumps({"tool_calls": m["tool_calls"]})},
            )
            continue
        if not content:
            continue
        low = content.lower()
        needs_protect = _looks_like_constraint(content) or any(
            p in low for p in protected_substrings
        )
        if needs_protect:
            # upgrade: constraint-class + pinned + protected (AG2)
            ap._add(
                content,
                SPAN_CONSTRAINT,
                pinned=True,
                protected=True,
                meta={"sniffed": "constraint-like"},
            )
            continue
        meta: dict[str, str] = {}
        extra: dict[str, Any] = {}
        if m.get("tool_call_id"):
            extra["tool_call_id"] = m["tool_call_id"]
        if m.get("name"):
            extra["name"] = m["name"]
        if extra:
            meta["msg_extra"] = json.dumps(extra)
        span = ap.ingest(content, role=role)
        if meta:
            ap.window.spans[-1] = replace(span, meta={**span.meta, **meta})

    input_tokens = ap.window.total_tokens()
    report = CurationReport(
        input_tokens=input_tokens,
        output_tokens=input_tokens,
        savings_frac=0.0,
    )

    # pass 2: one curation cycle (ops + guardrail + archive + re-admission)
    rep = ap.prepare()
    report.dropped = rep.dropped
    report.re_admitted = rep.re_admitted
    report.elided = rep.elided
    report.over_budget = rep.over_budget
    report.output_tokens = rep.window_tokens
    report.protected = [
        {"span_id": s.span_id, "class": s.span_class, "bytes": s.bytes}
        for s in ap.window.spans
        if s.pinned or s.protected
    ]

    out = spans_to_messages(ap.window.spans, merge_system=merge_system, api_safe=True)
    assert not has_orphan_tool_message(out)  # invariant; keep the guarantee loud
    report.savings_frac = (
        round(1.0 - report.output_tokens / input_tokens, 4) if input_tokens else 0.0
    )
    report.savings_frac = min(report.savings_frac, 0.9999)
    return out, report

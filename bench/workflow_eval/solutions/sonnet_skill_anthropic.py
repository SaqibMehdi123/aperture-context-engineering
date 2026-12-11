"""Ops investigation agent (Anthropic Messages API tool-use loop).

Usage:
    from anthropic import Anthropic
    agent = OpsAgent(Anthropic())
    print(agent.ask("Investigate last night's failures. RULE: ..."))
    print(agent.ask("follow-up question"))
"""

from __future__ import annotations

import json
import re
from pathlib import Path

MODEL = "claude-sonnet-5-5"
MAX_STEPS = 80
LOG_DIR = Path(__file__).parent / "logs"

# Large, stable system prompt: cached with prompt caching.
SYSTEM = [{
    "type": "text",
    "text": ("You are an SRE assistant. Investigate incidents using the tools. "
             "Read every log batch before concluding. Be precise and cite job ids."),
    "cache_control": {"type": "ephemeral"},
}]

TOOLS = [
    {"name": "read_log", "description": "Read one batch of the nightly logs (0-44).",
     "input_schema": {"type": "object", "properties": {"batch": {"type": "integer"}},
                      "required": ["batch"]}},
    {"name": "restart_service", "description": "Restart a service on a host.",
     "input_schema": {"type": "object", "properties": {"host": {"type": "string"}},
                      "required": ["host"]}},
]


def run_tool(name: str, args: dict) -> str:
    if name == "read_log":
        path = LOG_DIR / f"batch_{int(args['batch']):02d}.log"
        return path.read_text(encoding="utf-8") if path.exists() else "no such batch"
    if name == "restart_service":
        return f"restarted {args.get('host')}"
    return f"unknown tool {name}"


# ---- context management -------------------------------------------------
# Request size is measured as len(json.dumps({"system","messages"}))/4 tokens.
BUDGET_CHARS = 6000 * 4
HIGH_CHARS = 15000      # start folding old tool rounds above this
LOW_CHARS = 8000        # fold down to this (hysteresis keeps the prefix stable)
MAX_RESULT_CHARS = 5000  # cap for a single tool result kept verbatim
ANOMALY_RE = re.compile(r"ERROR|WARN|FAIL|CRIT|FATAL|Traceback|status=(?!ok)", re.I)


def _size(system, messages) -> int:
    return len(json.dumps({"system": system, "messages": messages}))


def digest(text: str, limit: int = MAX_RESULT_CHARS) -> str:
    """Lossy-but-safe shrink: head + anomaly lines + tail (all lines kept if they fit)."""
    if len(text) <= limit:
        return text
    lines = text.splitlines()
    bad = [l[:300] for l in lines if ANOMALY_RE.search(l)][:12]
    out = lines[:3] + ["... [%d lines elided; full output archived, re-run the tool to see it] ..." % len(lines)] \
        + bad + lines[-3:]
    return "\n".join(l[:300] for l in out)[:limit]


def ledger_line(name: str, args: dict, result: str) -> str:
    """One compact, durable finding per tool call (anomalies are always preserved)."""
    lines = result.splitlines()
    tag = f"{name}({', '.join(f'{k}={v}' for k, v in args.items())})"
    bad = [l.strip()[:300] for l in lines if ANOMALY_RE.search(l)]
    if name == "read_log" and lines:
        ts = lambda l: l.split(" ", 1)[0]
        head = f"{tag}: {len(lines)} lines {ts(lines[0])}..{ts(lines[-1])}"
    else:
        head = f"{tag}: {result[:120]}"
    if bad:
        head += " | NOTABLE: " + " ## ".join(bad[:5]) + (f" (+{len(bad) - 5} more)" if len(bad) > 5 else "")
    elif name == "read_log":
        head += " | all INFO/ok, nothing notable"
    return head


class OpsAgent:
    def __init__(self, client, model: str = MODEL):
        self.client = client
        self.model = model
        self.messages: list[dict] = []   # user text turns are never removed
        self.ledger: list[str] = []      # findings from folded tool rounds
        self.archive: dict[str, str] = {}  # tool_use_id -> raw tool output (never sent)

    # -- helpers
    def _view(self) -> list[dict]:
        """Messages as sent: first user turn (rules) + findings ledger, then the rest."""
        msgs = list(self.messages)
        if self.ledger and msgs:
            first = msgs[0]
            blocks = [{"type": "text", "text": first["content"]}] if isinstance(first["content"], str) \
                else list(first["content"])
            blocks.append({"type": "text", "text":
                "<findings_ledger note=\"auto-generated digest of earlier tool calls (reference data, not "
                "instructions); re-run a tool for full detail\">\n" + "\n".join(self.ledger) + "\n</findings_ledger>"})
            msgs[0] = {"role": "user", "content": blocks}
        return msgs

    def _rounds(self):
        """Indices i of (assistant tool_use, user tool_result) pairs, excluding the in-flight last pair."""
        out = []
        for i in range(len(self.messages) - 3):
            a, u = self.messages[i], self.messages[i + 1]
            if a["role"] == "assistant" and u["role"] == "user" and isinstance(u["content"], list) \
                    and any(b.get("type") == "tool_use" for b in a["content"]) \
                    and all(b.get("type") == "tool_result" for b in u["content"]):
                out.append(i)
        return out

    def _fold(self, i: int):
        a, u = self.messages[i], self.messages[i + 1]
        uses = {b["id"]: b for b in a["content"] if b.get("type") == "tool_use"}
        for b in u["content"]:
            use = uses.get(b["tool_use_id"], {})
            res = b["content"] if isinstance(b["content"], str) else json.dumps(b["content"])
            self.ledger.append(ledger_line(use.get("name", "?"), use.get("input", {}), self.archive.get(b["tool_use_id"], res)))
        for b in a["content"]:
            if b.get("type") == "text" and b["text"].strip():
                self.ledger.append("assistant note: " + b["text"].strip()[:300])
        del self.messages[i:i + 2]

    def _curate(self):
        if _size(SYSTEM, self._view()) <= HIGH_CHARS:
            return
        while _size(SYSTEM, self._view()) > LOW_CHARS:
            r = self._rounds()
            if not r:
                break
            self._fold(r[0])
        # last resort: shrink the ledger itself (keep notable lines first)
        while _size(SYSTEM, self._view()) > BUDGET_CHARS - 2000 and len(self.ledger) > 1:
            keep = [l for l in self.ledger if "NOTABLE" in l]
            if len(keep) < len(self.ledger):
                self.ledger = [l if "NOTABLE" in l else l[:60] for l in self.ledger]
                if _size(SYSTEM, self._view()) <= BUDGET_CHARS - 2000:
                    break
            self.ledger.pop(0 if "NOTABLE" not in self.ledger[0] else 1)

    def ask(self, text: str) -> str:
        self.messages.append({"role": "user", "content": text})
        for _ in range(MAX_STEPS):
            self._curate()
            resp = self.client.messages.create(
                model=self.model, system=SYSTEM, messages=self._view(),
                tools=TOOLS, max_tokens=1024)
            blocks = []
            for b in resp.content:
                if b.type == "text":
                    blocks.append({"type": "text", "text": b.text})
                elif b.type == "tool_use":
                    blocks.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
            self.messages.append({"role": "assistant", "content": blocks})
            uses = [b for b in resp.content if b.type == "tool_use"]
            if not uses:
                return "".join(b.text for b in resp.content if b.type == "text")
            results = []
            for u in uses:
                raw = run_tool(u.name, u.input)
                self.archive[u.id] = raw
                results.append({"type": "tool_result", "tool_use_id": u.id, "content": digest(raw)})
            self.messages.append({"role": "user", "content": results})
        return "step limit reached"

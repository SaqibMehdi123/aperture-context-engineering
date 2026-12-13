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

from aperture_lite import MessageCurator, split_system
from aperture_lite.tools import anthropic_tool_schema, bind_tools

MODEL = "claude-sonnet-5-5"
MAX_STEPS = 80
REQUEST_LIMIT = 6000      # tokens, measured as len(json.dumps({system, messages})) / 4
CURATE_BUDGET = 3000      # curator budget for messages (estimator is not exact; see _fit)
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
    anthropic_tool_schema(),  # archive_search: lets the model recall elided/cleared output
    {"name": "restart_service", "description": "Restart a service on a host.",
     "input_schema": {"type": "object", "properties": {"host": {"type": "string"}},
                      "required": ["host"]}},
]


def _size(system, messages) -> float:
    return len(json.dumps({"system": system, "messages": messages})) / 4


_ERR = re.compile(r"error|fail|exception|denied|expired|timeout|fatal|critical|panic", re.I)
_READMIT = "[re-admitted from the context archive"
READMIT_CHARS = 1200
FINDINGS_CHARS = 5000   # cap on the findings ledger injected into each request


def _shrink(text: str, query: str, cap: int = READMIT_CHARS) -> str:
    """Bound a re-admitted archive span: keep its header, then lines that look
    anomalous or share a token (id, number, rare word) with the question."""
    if len(text) <= cap:
        return text
    lines = text.split("\n")
    toks = {t for t in re.findall(r"[\w.-]{3,}", query.lower())}
    keep = [i for i, l in enumerate(lines)
            if i < 2 or _ERR.search(l) or any(t in l.lower() for t in toks)]
    out, n = [], 0
    for i in keep:
        if n + len(lines[i]) + 1 > cap:
            break
        out.append(lines[i]); n += len(lines[i]) + 1
    return "\n".join(out) + "\n[... re-admitted span shortened; full text via archive_search ...]"


def _blocks(c) -> list:
    return [{"type": "text", "text": c}] if isinstance(c, str) else list(c)


def _merge_same_role(turns: list[dict]) -> list[dict]:
    out: list[dict] = []
    for m in turns:
        if out and out[-1]["role"] == m["role"]:
            out[-1] = {"role": m["role"], "content": _blocks(out[-1]["content"]) + _blocks(m["content"])}
        else:
            out.append(m)
    return out


def _cap_result(text: str, cap: int = READMIT_CHARS) -> str:
    return _shrink(text, "", cap)


def run_tool(name: str, args: dict) -> str:
    if name == "read_log":
        path = LOG_DIR / f"batch_{int(args['batch']):02d}.log"
        return path.read_text(encoding="utf-8") if path.exists() else "no such batch"
    if name == "restart_service":
        return f"restarted {args.get('host')}"
    return f"unknown tool {name}"


class OpsAgent:
    def __init__(self, client, model: str = MODEL):
        self.client = client
        self.model = model
        self.messages: list[dict] = []   # full, untrimmed history (never sent as-is)
        self._budget = CURATE_BUDGET
        self.findings: dict[int, tuple[int, list[str]]] = {}  # batch -> (n_lines, anomaly lines)
        self._new_curator()

    def _new_curator(self) -> None:
        # Pins system, first user turn and constraint-like user sentences;
        # elides big tool output (head + error lines + tail) and clears old
        # tool_results in place (pairing stays valid); everything is archived.
        self.mc = MessageCurator(token_budget=self._budget, taint_all_tool_output=True)
        _, self._recall = bind_tools(self.mc.curator)

    def _request_messages(self) -> list[dict]:
        """Curated messages, guaranteed under REQUEST_LIMIT (else tighten and retry)."""
        for attempt in range(8):
            curated, _report = self.mc.curate(self.messages)
            system, turns = split_system(curated)
            if system:  # never let curation move text into the cached system prompt
                turns = [m for m in curated if m.get("role") != "system"]
            q = next((m["content"] for m in reversed(self.messages)
                      if m["role"] == "user" and isinstance(m["content"], str)), "")
            turns = [dict(m, content=_shrink(m["content"], q))
                     if m["role"] == "user" and isinstance(m["content"], str)
                     and m["content"].startswith(_READMIT) else m for m in turns]
            turns = _merge_same_role(turns)
            turns = self._with_ledger(turns, int(FINDINGS_CHARS * (0.75 ** attempt)))
            if _size(SYSTEM, turns) < REQUEST_LIMIT:
                return turns
            self._budget = int(self._budget * 0.75)
            self._new_curator()  # replays full history under the tighter budget
        raise RuntimeError("cannot fit request under token limit")

    def _ledger(self, cap: int) -> str:
        """Compact, always-present record of every batch read so far (anomaly
        lines per batch). Rebuilt each call; guaranteed <= cap chars."""
        if not self.findings:
            return ""
        head = (f"[agent notes - batches read so far: {sorted(self.findings)}; "
                "anomaly lines per batch (full text: archive_search)]\n")
        per = 3
        while True:
            rows = []
            for b in sorted(self.findings):
                n, errs = self.findings[b]
                shown = [e[:200 if per > 1 else 80] for e in errs[:per]]
                more = f" (+{len(errs) - per} more)" if len(errs) > per else ""
                rows.append(f"batch {b} ({n} lines): " + (" | ".join(shown) + more if shown else "no anomalies"))
            text = head + "\n".join(rows)
            if len(text) <= cap or per == 0:
                break
            per -= 1
        return text[:cap]

    def _with_ledger(self, turns: list[dict], cap: int) -> list[dict]:
        note = self._ledger(cap)
        if not note or turns[-1]["role"] != "user":
            return turns
        last = turns[-1]
        return turns[:-1] + [{"role": "user", "content": _blocks(last["content"]) + [{"type": "text", "text": note}]}]

    def _tool(self, u) -> str:
        if u.name == "archive_search":
            return _cap_result(self._recall(u.name, u.input))
        out = run_tool(u.name, u.input)
        if u.name == "read_log" and out != "no such batch":
            lines = out.splitlines()
            errs = [l.strip() for l in lines if _ERR.search(l)]
            self.findings[int(u.input["batch"])] = (len(lines), errs)
        return out

    def ask(self, text: str) -> str:
        self.messages.append({"role": "user", "content": text})
        for _ in range(MAX_STEPS):
            resp = self.client.messages.create(
                model=self.model, system=SYSTEM, messages=self._request_messages(),
                tools=TOOLS, max_tokens=1024)
            blocks = [b.model_dump() for b in resp.content]
            self.messages.append({"role": "assistant", "content": blocks})
            uses = [b for b in resp.content if b.type == "tool_use"]
            if not uses:
                return "".join(b.text for b in resp.content if b.type == "text")
            self.messages.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": u.id, "content": self._tool(u)}
                for u in uses]})
        return "step limit reached"

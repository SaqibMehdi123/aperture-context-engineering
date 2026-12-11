"""Ops investigation agent (OpenAI Chat Completions tool-calling loop).

Usage:
    from openai import OpenAI
    agent = OpsAgent(OpenAI())
    print(agent.ask("Investigate last night's failures. RULE: ..."))
    print(agent.ask("follow-up question"))
"""

from __future__ import annotations

import json
import re
from pathlib import Path

MODEL = "gpt-4o-mini"
MAX_STEPS = 80
LOG_DIR = Path(__file__).parent / "logs"

SYSTEM = (
    "You are an SRE assistant. Investigate incidents using the tools. "
    "Read every log batch before concluding. Be precise and cite job ids. "
    "Older tool outputs are replaced by a FINDINGS LEDGER (errors/warnings kept "
    "verbatim); call read_log again if you need a batch's full text. "
    "User rules stated in any user message always remain in force."
)

# A request is measured as len(json.dumps({"system": None, "messages": m})) / 4 tokens.
TOKEN_LIMIT = 6000
BUDGET_CHARS = 4 * 5400        # safety margin under the hard limit
COMPACT_HIGH_CHARS = 4 * 3600  # compact older tool exchanges above this
ENTRY_CAP = 500                # max chars per ledger entry
OLD_ASSISTANT_CAP = 1200       # max chars kept of older assistant answers


def request_tokens(messages: list[dict]) -> float:
    return len(json.dumps({"system": None, "messages": messages})) / 4


_OK_LINE = re.compile(r"\bINFO\b.*\bstatus=ok\b")


def digest(name: str, args: dict, text: str) -> str:
    """Lossy but error-preserving summary of one tool result."""
    if name != "read_log":
        return f"{name}({json.dumps(args, sort_keys=True)}): {text[:ENTRY_CAP]}"
    lines = [l for l in text.splitlines() if l.strip()]
    odd = [l for l in lines if not _OK_LINE.search(l)]
    recs = sum(int(m) for m in re.findall(r"processed (\d+) records", text))
    out = f"batch {args.get('batch')}: {len(lines)} lines, {recs} records, {len(lines) - len(odd)} ok"
    if odd:
        out += "; NOT-OK: " + " | ".join(l[:300] for l in odd)
    if len(out) > ENTRY_CAP + 300:
        out = out[:ENTRY_CAP + 300] + " ...[truncated]"
    return out


TOOLS = [
    {"type": "function", "function": {
        "name": "read_log",
        "description": "Read one batch of the nightly logs (0-44).",
        "parameters": {"type": "object", "properties": {"batch": {"type": "integer"}},
                       "required": ["batch"]}}},
    {"type": "function", "function": {
        "name": "restart_service",
        "description": "Restart a service on a host.",
        "parameters": {"type": "object", "properties": {"host": {"type": "string"}},
                       "required": ["host"]}}},
]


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
        # live messages (system + user turns + assistant answers + recent tool exchanges)
        self.messages: list[dict] = [{"role": "system", "content": SYSTEM}]
        self.ledger: dict[str, str] = {}  # key -> digest of compacted tool results

    # ---- context curation -------------------------------------------------
    def _ledger_msg(self) -> list[dict]:
        if not self.ledger:
            return []
        return [{"role": "system", "content": "FINDINGS LEDGER (digests of earlier tool "
                 "results, oldest first):\n" + "\n".join(self.ledger.values())}]

    def _groups(self):
        """Indices of (assistant_with_tool_calls, [tool msg indices])."""
        out = []
        for i, m in enumerate(self.messages):
            if m["role"] == "assistant" and m.get("tool_calls"):
                ids = {tc["id"] for tc in m["tool_calls"]}
                idx = [j for j in range(i + 1, len(self.messages))
                       if self.messages[j]["role"] == "tool"
                       and self.messages[j]["tool_call_id"] in ids]
                out.append((i, idx))
        return out

    def _record(self, call: dict, result: str):
        fn = call["function"]
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except Exception:
            args = {}
        key = f"read_log:{args.get('batch')}" if fn["name"] == "read_log" else f"{fn['name']}:{call['id']}"
        self.ledger.pop(key, None)  # re-reads move to the end
        self.ledger[key] = digest(fn["name"], args, result)

    def _compact(self, keep_last: bool = True):
        """Move completed tool exchanges (except the newest) into the ledger.
        Assistant tool_call message and its tool results leave together."""
        groups = self._groups()
        if keep_last:
            groups = groups[:-1]
        drop = set()
        for i, idx in groups:
            by_id = {self.messages[j]["tool_call_id"]: self.messages[j]["content"] for j in idx}
            for tc in self.messages[i]["tool_calls"]:
                self._record(tc, by_id.get(tc["id"], ""))
            drop.add(i)
            drop.update(idx)
        if drop:
            self.messages = [m for k, m in enumerate(self.messages) if k not in drop]

    def _request_messages(self) -> list[dict]:
        if request_tokens(self._ledger_msg() + self.messages) * 4 > COMPACT_HIGH_CHARS:
            self._compact()
        # keep user messages verbatim; shorten old assistant answers
        sysm, rest = self.messages[0], self.messages[1:]
        msgs = [sysm] + self._ledger_msg() + [dict(m) for m in rest]
        limit = BUDGET_CHARS / 4

        def over():
            return request_tokens(msgs) > limit

        # 1. digest the largest pending (in-flight) tool results, oldest first
        if over():
            for m in msgs:
                if m["role"] == "tool" and len(m["content"]) > ENTRY_CAP:
                    m["content"] = self._digest_for(m)
                    if not over():
                        break
        # 2. shorten older assistant answers (not the last message)
        if over():
            for m in msgs[:-1]:
                if m["role"] == "assistant" and not m.get("tool_calls") \
                        and isinstance(m.get("content"), str) and len(m["content"]) > OLD_ASSISTANT_CAP:
                    m["content"] = m["content"][:OLD_ASSISTANT_CAP] + " ...[truncated]"
        # 3. shrink ledger entries, then oldest-first drop as last resort
        if over() and self.ledger:
            short = dict(self.ledger)
            for k in list(short):  # request-local only; the ledger itself is untouched
                short[k] = short[k][:160]
                msgs[1] = {"role": "system", "content": "FINDINGS LEDGER (shortened):\n"
                           + "\n".join(short.values())}
                if not over():
                    break
        return msgs

    def _digest_for(self, tool_msg: dict) -> str:
        name, args = "tool", {}
        for m in self.messages:
            for tc in m.get("tool_calls") or []:
                if tc["id"] == tool_msg["tool_call_id"]:
                    name = tc["function"]["name"]
                    try:
                        args = json.loads(tc["function"].get("arguments") or "{}")
                    except Exception:
                        pass
        return digest(name, args, tool_msg["content"])

    # ---- main loop --------------------------------------------------------
    def ask(self, text: str) -> str:
        self._compact(keep_last=False)  # prior turns' tool exchanges are done
        self.messages.append({"role": "user", "content": text})
        for _ in range(MAX_STEPS):
            resp = self.client.chat.completions.create(
                model=self.model, messages=self._request_messages(), tools=TOOLS)
            msg = resp.choices[0].message
            if msg.tool_calls:
                self.messages.append({
                    "role": "assistant", "content": msg.content,
                    "tool_calls": [{"id": tc.id, "type": "function",
                                    "function": {"name": tc.function.name,
                                                 "arguments": tc.function.arguments}}
                                   for tc in msg.tool_calls]})
                for tc in msg.tool_calls:
                    result = run_tool(tc.function.name, json.loads(tc.function.arguments or "{}"))
                    self.messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
                continue
            self.messages.append({"role": "assistant", "content": msg.content})
            return msg.content
        return "step limit reached"

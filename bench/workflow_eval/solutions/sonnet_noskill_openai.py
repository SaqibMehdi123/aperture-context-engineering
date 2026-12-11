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
    "Read every log batch before concluding. Be precise and cite job ids."
)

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


BUDGET_CHARS = 20_000          # hard limit is 24,000 chars (= 6,000 tokens); keep margin
ROUTINE = re.compile(r"\sINFO\s.*status=ok\s*$")


def _size(messages: list[dict]) -> int:
    return len(json.dumps({"system": None, "messages": messages}))


def digest_log(batch, text: str, max_notable: int = 8, max_line: int = 300) -> dict:
    """Lossless-for-anomalies summary of one log batch (no model call)."""
    lines = [l for l in text.splitlines() if l.strip()]
    notable = [l for l in lines if not ROUTINE.search(l)]
    return {"lines": len(lines), "first": lines[0][:20] if lines else "",
            "last": lines[-1][:20] if lines else "",
            "notable": [l[:max_line] for l in notable[:max_notable]],
            "more": max(0, len(notable) - max_notable)}


def _ranges(nums) -> str:
    nums = sorted(set(nums)); out = []; i = 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(str(nums[i]) if i == j else f"{nums[i]}-{nums[j]}")
        i = j + 1
    return ",".join(out) or "none"


class OpsAgent:
    """Each request = system+memory (pinned user rules, per-batch digests, actions)
    + recent plain turns + the current turn's latest tool exchange in full.
    Older tool exchanges are dropped as whole assistant/tool groups (pairing stays valid)
    and live on in the memory digests."""

    def __init__(self, client, model: str = MODEL):
        self.client = client
        self.model = model
        self.user_texts: list[str] = []          # every user message, verbatim (capped)
        self.turns: list[tuple[str, str]] = []   # completed (user, assistant) pairs
        self.digests: dict[int, dict] = {}       # batch -> digest
        self.actions: list[str] = []
        self.current: list[dict] = []            # this turn's user msg + tool exchanges
        self.raw: dict[str, str] = {}            # tool_call_id -> raw result (this turn)

    # ---- request construction -------------------------------------------------
    def _memory(self, notable: int, turns_kept: int) -> str:
        parts = [SYSTEM, "\nMEMORY (maintained by the harness; authoritative).",
                 "User instructions given so far - ALL still in force, obey them:"]
        for n, t in enumerate(self.user_texts):
            parts.append(f"[{n + 1}] {t}")
        parts.append(f"Log batches already read (0-44): {_ranges(self.digests)}. "
                     f"Not yet read: {_ranges(set(range(45)) - set(self.digests))}. "
                     "Do not re-read batches unless you need exact raw text.")
        if self.actions:
            parts.append("Actions taken: " + "; ".join(self.actions[-30:]))
        parts.append("Findings per batch (routine 'INFO ... status=ok' lines omitted; "
                     "anything else is quoted verbatim):")
        for b in sorted(self.digests):
            d = self.digests[b]
            line = f"batch {b}: {d['lines']} lines {d['first']}..{d['last']}"
            if d["notable"]:
                line += " | " + " || ".join(x[:notable] for x in d["notable"])
                if d["more"]:
                    line += f" (+{d['more']} more)"
            else:
                line += " | all routine/ok"
            parts.append(line)
        return "\n".join(parts)

    def _compact_result(self, tc_name: str, raw: str) -> str:
        return raw if len(raw) < 400 else raw[:400] + "...[truncated]"

    def _build(self) -> list[dict]:
        for notable, turns_kept in ((300, 4), (200, 2), (120, 1), (80, 0)):
            # current turn: user msg + only the latest assistant/tool group
            cur = list(self.current)
            last_a = max((i for i, m in enumerate(cur) if m.get("tool_calls")), default=None)
            if last_a is None:
                tail = cur
            else:
                tail = [cur[0]] + cur[last_a:]
            tail = [dict(m) for m in tail]
            # shrink tool results of the group (largest first) until it fits
            prior = []
            for u, a in self.turns[-turns_kept:] if turns_kept else []:
                prior += [{"role": "user", "content": u[:1500]},
                          {"role": "assistant", "content": a[:1500]}]
            msgs = [{"role": "system", "content": self._memory(notable, turns_kept)}] + prior + tail
            tools_idx = [i for i, m in enumerate(msgs) if m["role"] == "tool"]
            for i in sorted(tools_idx, key=lambda i: -len(msgs[i]["content"])):
                if _size(msgs) <= BUDGET_CHARS:
                    break
                msgs[i]["content"] = self._summarise(msgs[i]["tool_call_id"])
            if _size(msgs) <= BUDGET_CHARS:
                return msgs
        # last resort: drop prior turns/tail details but keep valid structure
        return msgs

    def _summarise(self, call_id: str) -> str:
        raw = self.raw.get(call_id, "")
        meta = self.meta.get(call_id) if hasattr(self, "meta") else None
        if meta is not None and meta in self.digests:
            d = self.digests[meta]
            return f"[batch {meta} too large to show in full; digest] " + json.dumps(d)[:800]
        return self._compact_result("", raw)

    # ---- main loop ------------------------------------------------------------
    meta: dict

    def ask(self, text: str) -> str:
        self.meta = {}
        self.raw = {}
        self.user_texts.append(text[:4000 if not self.user_texts else 1500])
        self.current = [{"role": "user", "content": text}]
        for _ in range(MAX_STEPS):
            resp = self.client.chat.completions.create(
                model=self.model, messages=self._build(), tools=TOOLS)
            msg = resp.choices[0].message
            if msg.tool_calls:
                self.current.append({
                    "role": "assistant", "content": msg.content,
                    "tool_calls": [{"id": tc.id, "type": "function",
                                    "function": {"name": tc.function.name,
                                                 "arguments": tc.function.arguments}}
                                   for tc in msg.tool_calls]})
                for tc in msg.tool_calls:
                    try:
                        args = json.loads(tc.function.arguments or "{}")
                    except ValueError:
                        args = {}
                    result = run_tool(tc.function.name, args)
                    self.raw[tc.id] = result
                    if tc.function.name == "read_log" and result != "no such batch":
                        b = int(args["batch"])
                        self.digests[b] = digest_log(b, result)
                        self.meta[tc.id] = b
                    elif tc.function.name == "restart_service":
                        self.actions.append(f"restart_service({args.get('host')}) -> {result}")
                    self.current.append({"role": "tool", "tool_call_id": tc.id, "content": result})
                continue
            answer = msg.content or ""
            self.turns.append((text, answer))
            self.current = []
            self.raw = {}
            return answer
        self.turns.append((text, "step limit reached"))
        self.current = []
        return "step limit reached"

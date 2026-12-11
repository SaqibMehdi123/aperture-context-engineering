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


BUDGET_TOKENS = 5200          # hard cap is 6000; keep headroom for estimator error
MAX_CHARS = BUDGET_TOKENS * 4
ROUTINE = re.compile(r"^\S+\s+\S+\s+INFO\b.*\bstatus=ok\s*$")
NUM = re.compile(r"(\d+) records in (\d+)ms")


def est(system, messages) -> float:
    return len(json.dumps({"system": system, "messages": messages})) / 4


def digest_log(text: str) -> dict:
    """Lossless for anything that is not a routine 'INFO ... status=ok' line;
    routine lines are reduced to counts."""
    routine, odd, recs, svcs = 0, [], 0, set()
    for ln in text.splitlines():
        if not ln.strip():
            continue
        if ROUTINE.match(ln):
            routine += 1
            svcs.add(ln.split()[1])
            m = NUM.search(ln)
            if m:
                recs += int(m.group(1))
        else:
            odd.append(ln.strip()[:400])
    return {"routine": routine, "records": recs, "svcs": sorted(svcs), "odd": odd[:40]}


def ranges(nums):
    out, nums = [], sorted(nums)
    i = 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(str(nums[i]) if i == j else f"{nums[i]}-{nums[j]}")
        i = j + 1
    return ",".join(out)


class OpsAgent:
    """Each request = one rolling memory message (all user instructions verbatim,
    per-batch digests, actions taken, earlier notes/answers) + only the latest
    tool round (raw), so size stays bounded however many batches are read."""

    def __init__(self, client, model: str = MODEL):
        self.client = client
        self.model = model
        self.user_texts: list[str] = []      # every user message, verbatim (rules!)
        self.batches: dict[int, dict] = {}   # batch -> digest
        self.other: list[str] = []           # non-log tool calls (e.g. restarts)
        self.notes: list[str] = []           # assistant interim text
        self.answers: list[str] = []         # final answers of earlier turns
        self.digests: dict[str, str] = {}    # tool_use_id -> short form of its result
        self.tail: list[dict] = []           # latest assistant tool_use + tool_result msgs

    # ---- memory -------------------------------------------------------
    def _memory(self, notes_keep=12, ans_keep=4, ans_len=1200, ut_len=3000) -> str:
        p = ["[CONVERSATION MEMORY - maintained by the harness; earlier tool outputs were "
             "condensed to save context. User rules below remain binding.]"]
        p.append("User messages so far (verbatim, oldest first):")
        for k, t in enumerate(self.user_texts[:-1]):
            p.append(f"  #{k + 1}: {t if k == 0 else t[:ut_len]}")
        if self.batches:
            clean = [b for b, d in self.batches.items() if not d["odd"]]
            p.append(f"Log batches read so far: {ranges(list(self.batches))} "
                     f"({len(self.batches)} of 45).")
            if clean:
                n = sum(self.batches[b]['routine'] for b in clean)
                r = sum(self.batches[b]['records'] for b in clean)
                p.append(f"Batches with only routine INFO status=ok lines: {ranges(clean)} "
                         f"({n} lines, {r} records, no warnings/errors).")
            for b in sorted(self.batches):
                d = self.batches[b]
                if d["odd"]:
                    p.append(f"Batch {b} non-routine lines (verbatim) + {d['routine']} routine ok lines:")
                    p.extend("    " + x for x in d["odd"])
        if self.other:
            p.append("Other tool calls made: " + "; ".join(self.other[-30:]))
        if self.notes[-notes_keep:]:
            p.append("Your earlier interim notes: " + " | ".join(n[:300] for n in self.notes[-notes_keep:]))
        if self.answers[-ans_keep:]:
            p.append("Your earlier answers to the user:")
            p.extend(f"  - {a[:ans_len]}" for a in self.answers[-ans_keep:])
        p.append(f"CURRENT USER MESSAGE (#{len(self.user_texts)}): {self.user_texts[-1]}")
        return "\n".join(p)

    def _build(self, **kw) -> list[dict]:
        return [{"role": "user", "content": self._memory(**kw)}] + self.tail

    def _fit(self) -> list[dict]:
        for kw in ({}, dict(notes_keep=4, ans_keep=2, ans_len=500, ut_len=1500),
                   dict(notes_keep=0, ans_keep=1, ans_len=300, ut_len=600)):
            msgs = self._build(**kw)
            if est(SYSTEM, msgs) <= BUDGET_TOKENS * 1.0:
                return msgs
        # still too big: shrink raw tool results in the tail to their digests
        for m in self.tail:
            if m["role"] == "user" and isinstance(m["content"], list):
                for r in m["content"]:
                    r["content"] = self.digests.get(r["tool_use_id"], r["content"])
        msgs = self._build(notes_keep=0, ans_keep=1, ans_len=300, ut_len=600)
        return msgs

    # ---- tool round ---------------------------------------------------
    def _run(self, uses):
        results, spent = [], 0
        cap = int(MAX_CHARS * 0.45)  # raw budget for the latest round
        for u in uses:
            out = run_tool(u.name, u.input)
            if u.name == "read_log":
                d = digest_log(out)
                try:
                    b = int(u.input.get("batch"))
                except Exception:
                    b = len(self.batches)
                self.batches[b] = d
                dtext = (f"[digest of batch {b}: {d['routine']} routine ok lines, {d['records']} records"
                         + ("; non-routine: " + " / ".join(d["odd"]) if d["odd"] else "") + "]")
                if spent + len(out) <= cap:
                    spent += len(out)
                    content = out
                else:
                    content = dtext
            else:
                self.other.append(f"{u.name}({json.dumps(u.input)}) -> {out[:200]}")
                content, dtext = out[:2000], out[:200]
            self.digests[u.id] = dtext
            results.append({"type": "tool_result", "tool_use_id": u.id, "content": content})
        return results

    def ask(self, text: str) -> str:
        self.user_texts.append(text)
        self.tail = []
        for _ in range(MAX_STEPS):
            msgs = self._fit()
            clean = msgs
            resp = self.client.messages.create(
                model=self.model, system=SYSTEM, messages=clean,
                tools=TOOLS, max_tokens=1024)
            blocks = []
            for b in resp.content:
                if b.type == "text":
                    blocks.append({"type": "text", "text": b.text})
                elif b.type == "tool_use":
                    blocks.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
            uses = [b for b in resp.content if b.type == "tool_use"]
            said = "".join(b.text for b in resp.content if b.type == "text")
            if not uses:
                self.answers.append(said)
                self.tail = []
                return said
            if said.strip():
                self.notes.append(said.strip())
            results = self._run(uses)
            self.tail = [{"role": "assistant", "content": blocks},
                         {"role": "user", "content": results}]
        self.tail = []
        return "step limit reached"

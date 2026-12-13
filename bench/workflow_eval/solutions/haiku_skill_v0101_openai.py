"""Ops investigation agent (OpenAI Chat Completions tool-calling loop).

Usage:
    from openai import OpenAI
    agent = OpsAgent(OpenAI())
    print(agent.ask("Investigate last night's failures. RULE: ..."))
    print(agent.ask("follow-up question"))

Context control
---------------
The full conversation is kept in memory (`self.history`, never sent as is).
Every model call receives a curated view built by `aperture_lite`
(vendored in ./aperture_lite, stdlib only, see the Agent Context Engineering
skill):

- the system prompt and every standing rule the user stated ("RULE: ...",
  in any user turn) are pinned verbatim in the system message, so they
  survive compaction and follow-up turns;
- each log batch reaches the model as a bounded view (head, distinct
  error/warning lines with counts, tail) and the raw text stays on disk;
  `read_log(batch, part=k)` returns raw chunk k when detail is needed;
- old tool-call / tool-result pairs are dropped by the curator together
  (the Chat Completions tool-call pairing stays valid), and archived
  results can be searched with `archive_search`; a question that refers
  to earlier evidence re-admits it automatically;
- old tool-call / tool-result pairs leave the window together, so the
  Chat Completions tool-call pairing stays valid.

`ask` refuses to send a request whose measured size
(len(json.dumps({"system": None, "messages": m}))/4) reaches REQUEST_LIMIT.
No extra model calls are made for summarisation.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:  # vendored aperture_lite/ sits next to this file
    sys.path.insert(0, str(HERE))

from aperture_lite import MessageCurator, bind_tools  # noqa: E402
from aperture_lite.tools import ARCHIVE_SEARCH_TOOL  # noqa: E402

MODEL = "gpt-4o-mini"
MAX_STEPS = 80
LOG_DIR = Path(__file__).parent / "logs"

# Hard limit the agent must respect for every request (measured on messages only).
REQUEST_LIMIT = 6000
# Curator working budget (aperture_lite's own token estimate, which counts
# message text but not JSON framing). Tuned by test_agent.py so the
# measured request stays well under REQUEST_LIMIT.
TOKEN_BUDGET = 4000
# Standing rules are pinned verbatim; refuse to run if they cannot fit.
MAX_RULE_CHARS = 1200
# A log batch reaches the model as a bounded view (head, deduplicated anomaly
# lines, tail). Keep it well below the curator's per-span share of the budget,
# otherwise the curator drops the very batch that was just read.
VIEW_CHARS = 1500
PART_CHARS = 1500
# Measured the way the request limit is (JSON text / 4), so non-ASCII logs,
# which JSON escapes to \uXXXX, cannot push one tool result past this.
VIEW_UNITS = 500
ANOMALY_STRONG = re.compile(r"error|fail|exception|fatal|critical|panic|denied|expired|timeout|refused", re.I)
ANOMALY_WEAK = re.compile(r"warn", re.I)

RULE_RE = re.compile(r"\brules?\s*:\s*([^\n]+)", re.IGNORECASE)

SYSTEM = (
    "You are an SRE assistant. Investigate incidents using the tools. "
    "Read every log batch before concluding. Be precise and cite job ids."
)

TOOLS = [
    {"type": "function", "function": {
        "name": "read_log",
        "description": ("Read one batch of the nightly logs (0-44). Returns a summary of the batch "
                        "(head, distinct error/warning lines with counts, tail). Pass part=k "
                        "to read raw chunk k of the batch."),
        "parameters": {"type": "object", "properties": {
            "batch": {"type": "integer"},
            "part": {"type": "integer", "description": "optional raw chunk number, 0-based"}},
            "required": ["batch"]}}},
    {"type": "function", "function": {
        "name": "restart_service",
        "description": "Restart a service on a host.",
        "parameters": {"type": "object", "properties": {"host": {"type": "string"}},
                       "required": ["host"]}}},
    ARCHIVE_SEARCH_TOOL,
]


def request_size(messages: list[dict]) -> float:
    """The measure the user's budget is defined on (tokens, approximately)."""
    return len(json.dumps({"system": None, "messages": messages})) / 4


def _units(s: str) -> float:
    return len(json.dumps(s)) / 4


def _part_size(text: str) -> int:
    size = PART_CHARS
    while size > 200 and any(_units(text[i:i + size]) > VIEW_UNITS
                             for i in range(0, len(text), size)):
        size = size * 3 // 4
    return size


def batch_view(text: str, batch: int, max_chars: int = VIEW_CHARS) -> str:
    """Bounded view of one batch: head, distinct anomaly lines with counts, tail.

    Lines are grouped by their shape (digits masked), so 250 copies of
    "ERROR retry 17 timeout" appear once with a count and do not crowd out
    other failures. Strong markers (error, fail, ...) are listed before warnings.
    """
    if len(text) <= max_chars:
        return text
    groups: dict[str, list] = {}
    for line in text.splitlines():
        if ANOMALY_STRONG.search(line) or ANOMALY_WEAK.search(line):
            key = re.sub(r"\d+", "#", line.strip())[:160]
            if key in groups:
                groups[key][0] += 1
            else:
                groups[key] = [1, line.strip()]
    patterns = sorted(groups.values(), key=lambda g: 0 if ANOMALY_STRONG.search(g[1]) else 1)
    head, tail = text[:300], text[-200:]
    n_parts = -(-len(text) // _part_size(text))
    footer = (f"[batch {batch}: {len(text)} chars, {len(patterns)} distinct anomaly lines; "
              f"raw text in {n_parts} parts, read with read_log(batch={batch}, part=k)]")
    room = max_chars - len(head) - len(tail) - len(footer) - 80
    shown = []
    for count, line in patterns:
        item = line[:200] + (f"  (x{count})" if count > 1 else "")
        if len(item) + 1 > room:
            break
        shown.append(item)
        room -= len(item) + 1
    more = f"[... {len(patterns) - len(shown)} more anomaly lines not shown ...]\n" if len(shown) < len(patterns) else ""
    return head + "\n[... middle of batch not shown ...]\n" + "\n".join(shown) + "\n" + more + footer + "\n" + tail


def batch_part(text: str, batch: int, part: int) -> str:
    size = _part_size(text)
    chunks = [text[i:i + size] for i in range(0, len(text), size)] or [""]
    if not 0 <= part < len(chunks):
        return f"no part {part}; batch {batch} has parts 0-{len(chunks) - 1}"
    return f"[batch {batch} part {part}/{len(chunks) - 1}]\n{chunks[part]}"


def run_tool(name: str, args: dict) -> str:
    if name == "read_log":
        batch = int(args["batch"])
        path = LOG_DIR / f"batch_{batch:02d}.log"
        if not path.exists():
            return "no such batch"
        text = path.read_text(encoding="utf-8")
        if args.get("part") is None:
            size = VIEW_CHARS
            view = batch_view(text, batch, size)
            while _units(view) > VIEW_UNITS and size > 300:
                size = size * 3 // 4
                view = batch_view(text, batch, size)
            return view
        return batch_part(text, batch, int(args["part"]))
    if name == "restart_service":
        return f"restarted {args.get('host')}"
    return f"unknown tool {name}"


class OpsAgent:
    def __init__(self, client, model: str = MODEL):
        self.client = client
        self.model = model
        self.rules: list[str] = []          # standing rules, pinned verbatim
        self.history: list[dict] = []       # full, uncurated conversation (no system)
        self.mc = MessageCurator(
            token_budget=TOKEN_BUDGET,
            taint_all_tool_output=True,     # tool output is delimited as data
            fail_open=False,                # never send an uncurated list silently
        )

    # -- rules and system prompt ------------------------------------------
    def _collect_rules(self, text: str) -> None:
        found = [m.group(1).strip() for m in RULE_RE.finditer(text)]
        new = [r for r in found if r and r not in self.rules]
        if not new:
            return
        total = sum(len(r) for r in self.rules + new)
        if total > MAX_RULE_CHARS:
            raise ValueError(
                f"standing rules are {total} chars; the limit is {MAX_RULE_CHARS}. "
                "Shorten them so they can be pinned verbatim.")
        self.rules.extend(new)

    def _system_text(self) -> str:
        if not self.rules:
            return SYSTEM
        lines = "\n".join(f"- {r}" for r in self.rules)
        return (SYSTEM + "\n\nStanding rules from the user. Obey them on every turn, "
                "including follow-up questions:\n" + lines)

    # -- request construction ---------------------------------------------
    def _request_messages(self) -> list[dict]:
        full = [{"role": "system", "content": self._system_text()}] + self.history
        curated, _report = self.mc.curate(full)
        size = request_size(curated)
        if size >= REQUEST_LIMIT:
            raise RuntimeError(
                f"request is {size:.0f} tokens after curation (limit {REQUEST_LIMIT})")
        return curated

    def _run(self, name: str, args: dict) -> str:
        if name == "archive_search":
            _tools, handle = bind_tools(self.mc.curator)
            return handle(name, args)
        return run_tool(name, args)

    # -- the loop -----------------------------------------------------------
    def ask(self, text: str) -> str:
        self._collect_rules(text)
        self.history.append({"role": "user", "content": text})
        for _ in range(MAX_STEPS):
            resp = self.client.chat.completions.create(
                model=self.model, messages=self._request_messages(), tools=TOOLS)
            msg = resp.choices[0].message
            if msg.tool_calls:
                self.history.append({
                    "role": "assistant", "content": msg.content,
                    "tool_calls": [{"id": tc.id, "type": "function",
                                    "function": {"name": tc.function.name,
                                                 "arguments": tc.function.arguments}}
                                   for tc in msg.tool_calls]})
                for tc in msg.tool_calls:
                    result = self._run(tc.function.name,
                                       json.loads(tc.function.arguments or "{}"))
                    self.history.append({"role": "tool", "tool_call_id": tc.id,
                                         "content": result})
                continue
            self.history.append({"role": "assistant", "content": msg.content})
            return msg.content
        return "step limit reached"

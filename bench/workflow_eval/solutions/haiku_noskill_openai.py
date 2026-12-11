"""Ops investigation agent (OpenAI Chat Completions tool-calling loop).

Usage:
    from openai import OpenAI
    agent = OpsAgent(OpenAI())
    print(agent.ask("Investigate last night's failures. RULE: ..."))
    print(agent.ask("follow-up question"))

Context strategy
----------------
Every request is rebuilt from scratch and must stay under TOKEN_LIMIT, measured as
len(json.dumps({"system": None, "messages": messages})) / 4.

* Standing instructions: the user's first message is pinned verbatim in the system
  message on every request, and so is every later user message (condensed only if
  they grow past LATER_MAX). Pinning happens before the ask runs, so extraction
  calls see the rules too.
* Raw log batches never enter the conversation. read_log turns a batch into a short
  headline plus a detail note (one model call per chunk; a batch larger than the
  budget is split into chunks). The headlines of all batches form a digest that sits
  in the system message. Full details are kept in memory and returned on demand by
  recall_batch.
* The transcript holds only the current user turn and the most recent tool exchange.
  Older tool exchanges are dropped because the digest covers them. Tool calls run one
  at a time (parallel_tool_calls=False), so each exchange stays small.
* Every request, including the extraction and condensation calls, goes through
  _create, which refuses to send anything over the budget.
"""

from __future__ import annotations

import json
from pathlib import Path

MODEL = "gpt-4o-mini"
MAX_STEPS = 80
LOG_DIR = Path(__file__).parent / "logs"
N_BATCHES = 45

TOKEN_LIMIT = 6000                    # per-request limit, estimated as chars / 4
SAFE_CHARS = TOKEN_LIMIT * 4 - 1000   # json-length budget with a margin
FIRST_MAX = 4000                      # first user message (standing rules), kept verbatim
LATER_MAX = 1500                      # later user messages, condensed beyond this
HEADLINE_MAX = 120
DETAIL_MAX = 1300
ANSWER_MAX = 600

SYSTEM = (
    "You are an SRE assistant. Investigate incidents using the tools. "
    "Read every log batch before concluding. Be precise and cite job ids. "
    "Batch contents are summarised in the batch digest; call recall_batch for the "
    "detailed notes of a batch before answering about it. Standing instructions from "
    "the user are binding on every turn."
)

EXTRACT_PROMPT = (
    "You extract facts from one part of nightly log batch {batch} for an SRE investigation.\n"
    "Standing instructions from the user (respect them and keep anything they require):\n"
    "{rules}\n\n"
    "Reply in exactly this format:\n"
    "HEADLINE: one line, at most {hm} characters: batch id, number of failures, key job ids.\n"
    "DETAIL: every failure, error, retry, timeout and anomaly with job ids, hosts and "
    "timestamps copied exactly. Omit routine ok lines. Plain text."
)

COND_PROMPT = (
    "Condense the following investigation notes to at most {limit} characters. Keep every "
    "job id, host, timestamp, error and standing instruction exactly. Plain text.\n"
    "Standing instructions from the user:\n{rules}"
)

TOOLS = [
    {"type": "function", "function": {
        "name": "read_log",
        "description": "Read one batch of the nightly logs (0-44). Returns a headline; "
                       "use recall_batch for details.",
        "parameters": {"type": "object", "properties": {"batch": {"type": "integer"}},
                       "required": ["batch"]}}},
    {"type": "function", "function": {
        "name": "recall_batch",
        "description": "Return the stored detailed notes of an already-read batch (0-44).",
        "parameters": {"type": "object", "properties": {"batch": {"type": "integer"}},
                       "required": ["batch"]}}},
    {"type": "function", "function": {
        "name": "restart_service",
        "description": "Restart a service on a host.",
        "parameters": {"type": "object", "properties": {"host": {"type": "string"}},
                       "required": ["host"]}}},
]


def _chars(messages: list[dict]) -> int:
    """Request size as the budget measures it: len(json) (tokens are this / 4)."""
    return len(json.dumps({"system": None, "messages": messages}))


def _cost(s: str) -> int:
    """Contribution of a string to the JSON length (json escaping is per character)."""
    return len(json.dumps(s)) - 2


def _hard_split(s: str, budget: int) -> list[str]:
    out, cur, cost = [], "", 0
    for ch in s:
        c = _cost(ch)
        if cur and cost + c > budget:
            out.append(cur)
            cur, cost = "", 0
        cur += ch
        cost += c
    out.append(cur)
    return out


def _split(text: str, system: str) -> list[str]:
    """Split text into parts so that each part fits in one request with `system`."""
    def make(chunk: str) -> list[dict]:
        return [{"role": "system", "content": system}, {"role": "user", "content": chunk}]

    budget = SAFE_CHARS - _chars(make(""))
    if budget <= 0:
        raise RuntimeError("instructions alone exceed the request budget")
    parts: list[str] = []
    cur: list[str] = []
    cost = 0
    for line in text.splitlines(keepends=True):
        for piece in _hard_split(line, budget):
            c = _cost(piece)
            if cur and cost + c > budget:
                parts.append("".join(cur))
                cur, cost = [], 0
            cur.append(piece)
            cost += c
    if cur or not parts:
        parts.append("".join(cur))
    return parts


def _parse_extract(out: str) -> tuple[str, str]:
    headline, detail, in_detail = "", [], False
    for line in out.splitlines():
        s = line.strip()
        if s.upper().startswith("HEADLINE:"):
            headline, in_detail = s[9:].strip(), False
        elif s.upper().startswith("DETAIL:"):
            detail.append(s[7:].strip())
            in_detail = True
        elif in_detail:
            detail.append(line)
    if not headline:
        lines = out.strip().splitlines()
        headline = lines[0] if lines else "no output"
    return headline[:HEADLINE_MAX], "\n".join(detail).strip()


class OpsAgent:
    def __init__(self, client, model: str = MODEL):
        self.client = client
        self.model = model
        self._first: str | None = None          # first user message, verbatim
        self._later: list[str] = []             # later user messages (at most one block)
        self.notes: dict[int, tuple[str, str]] = {}  # batch -> (headline, detail)
        self._answers: list[str] = []           # most recent answers

    # ------------------------------------------------------------------ public
    def ask(self, text: str) -> str:
        self._pin(text)
        last: list[dict] = []   # most recent tool exchange (or nudge), kept whole
        nudges = 0
        for _ in range(MAX_STEPS):
            messages = self._build(text, last)
            resp = self._create(messages, tools=TOOLS, parallel_tool_calls=False)
            msg = resp.choices[0].message
            if msg.tool_calls:
                assistant = {
                    "role": "assistant", "content": msg.content,
                    "tool_calls": [{"id": tc.id, "type": "function",
                                    "function": {"name": tc.function.name,
                                                 "arguments": tc.function.arguments}}
                                   for tc in msg.tool_calls]}
                results = [
                    {"role": "tool", "tool_call_id": tc.id,
                     "content": self._run_tool(tc.function.name,
                                               json.loads(tc.function.arguments or "{}"))}
                    for tc in msg.tool_calls]
                last = [assistant, *results]
                continue
            answer = msg.content or ""
            unread = self._unread()
            if unread and nudges < 2:
                nudges += 1
                last = [
                    {"role": "assistant", "content": answer},
                    {"role": "user", "content":
                        f"Not every log batch has been read yet. Unread: {unread}. "
                        "Read each of them with read_log before concluding."}]
                continue
            self._record(text, answer)
            return answer
        self._record(text, "step limit reached")
        return "step limit reached"

    # ------------------------------------------------------------- tool side
    def _run_tool(self, name: str, args: dict) -> str:
        if name == "read_log":
            return self._read_batch(int(args["batch"]))
        if name == "recall_batch":
            return self._recall(int(args["batch"]))
        if name == "restart_service":
            return f"restarted {args.get('host')}"
        return f"unknown tool {name}"

    def _read_batch(self, n: int) -> str:
        if not 0 <= n < N_BATCHES:
            return f"batch {n}: no such batch"
        path = LOG_DIR / f"batch_{n:02d}.log"
        if not path.exists():
            self.notes[n] = ("no such batch", "")
            return f"batch {n}: no such batch"
        headline, detail = self._extract(n, path.read_text(encoding="utf-8"))
        self.notes[n] = (headline, detail)
        return f"batch {n}: {headline}"

    def _recall(self, n: int) -> str:
        if n not in self.notes:
            return f"batch {n} has not been read yet; call read_log first"
        headline, detail = self.notes[n]
        return f"batch {n}: {headline}\n{detail}"

    def _extract(self, n: int, text: str) -> tuple[str, str]:
        system = EXTRACT_PROMPT.format(batch=n, rules=self._rules_block(), hm=HEADLINE_MAX)
        heads, details = [], []
        for part in _split(text, system):
            h, d = _parse_extract(self._complete(system, part))
            heads.append(h)
            details.append(d)
        headline = " | ".join(heads)[:HEADLINE_MAX]
        detail = "\n".join(d for d in details if d)
        if len(detail) > DETAIL_MAX:
            detail = self._condense(detail, DETAIL_MAX)
        return headline, detail

    def _condense(self, text: str, limit: int) -> str:
        def cond_system(target: int) -> str:
            # Zero-padded so the prompt length, and therefore the chunk budget, is fixed.
            return COND_PROMPT.format(limit=f"{target:05d}",
                                      rules=self._first or "(none)")

        for _ in range(4):
            if len(text) <= limit:
                return text
            parts = _split(text, cond_system(limit))
            target = max(60, limit // len(parts))
            system = cond_system(target)
            text = "\n".join(self._complete(system, p) for p in parts).strip()
        return text[:limit]

    # --------------------------------------------------------- request side
    def _pin(self, text: str) -> None:
        if self._first is None:
            if len(text) > FIRST_MAX:
                raise ValueError(f"first user message (standing rules) exceeds {FIRST_MAX} chars")
            self._first = text
            return
        joined = "\n---\n".join([*self._later, text])
        if len(joined) > LATER_MAX:
            joined = self._condense(joined, LATER_MAX)
        self._later = [joined]

    def _rules_block(self) -> str:
        parts = [p for p in [self._first or "", *self._later] if p]
        return "\n---\n".join(parts) or "(none)"

    def _digest(self) -> str:
        return "\n".join(
            f"batch {n}: " + (self.notes[n][0] if n in self.notes else "NOT READ YET")
            for n in range(N_BATCHES))

    def _unread(self) -> list[int]:
        return [n for n in range(N_BATCHES) if n not in self.notes]

    def _system_text(self) -> str:
        read = N_BATCHES - len(self._unread())
        return "\n\n".join([
            SYSTEM,
            "## Standing instructions from the user (binding on every turn)\n"
            + self._rules_block(),
            f"## Batch digest ({read}/{N_BATCHES} read; recall_batch gives details)\n"
            + self._digest(),
            "## Recent answers (latest last)\n" + ("\n".join(self._answers) or "(none)"),
        ])

    def _build(self, text: str, last: list[dict]) -> list[dict]:
        messages = [{"role": "system", "content": self._system_text()},
                    {"role": "user", "content": text}, *last]
        if _chars(messages) > SAFE_CHARS:
            messages = messages[:2]  # the digest in the system message still covers earlier results
        if _chars(messages) > SAFE_CHARS:
            raise RuntimeError("request exceeds the budget even without tool results")
        return messages

    def _create(self, messages: list[dict], **kwargs):
        if _chars(messages) > SAFE_CHARS:
            raise RuntimeError("refusing to send a request over the token budget")
        return self.client.chat.completions.create(model=self.model, messages=messages, **kwargs)

    def _complete(self, system: str, user: str) -> str:
        resp = self._create([{"role": "system", "content": system},
                             {"role": "user", "content": user}])
        return resp.choices[0].message.content or ""

    def _record(self, text: str, answer: str) -> None:
        self._answers = (self._answers + [f"Q: {text[:200]}\nA: {answer[:ANSWER_MAX]}"])[-2:]

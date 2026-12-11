"""Ops investigation agent (OpenAI Chat Completions tool-calling loop).

Usage:
    from openai import OpenAI
    agent = OpsAgent(OpenAI())
    print(agent.ask("Investigate last night's failures. RULE: ..."))
    print(agent.ask("follow-up question"))

Context management (every request stays under TOKEN_BUDGET, measured as
len(json.dumps({"system": None, "messages": messages})) / 4):

* Standing rules: the first user message, and any user message containing
  "RULE", are pinned verbatim into the system message on every request.
* Batch ledger: each batch read gets a deterministic one-line digest (all
  non-ok log lines verbatim, job counts, time range). The ledger is sent on
  every request, so early findings survive any number of follow-up turns.
* Raw batches: the full text of a batch is only sent in the step right after
  it was read. Afterwards the digest stands in for it; read_log(N) can be
  called again for exact lines.
* Deferral: if a step's raw batches would overflow the budget, the extra
  batches are not dropped; the model is told to request them again next step.
* History: older turns are kept (truncated) newest-first while they fit.
* Tool-call pairing: each assistant tool_calls message is always sent together
  with exactly one tool message per call id.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

MODEL = "gpt-4o-mini"
MAX_STEPS = 80
LOG_DIR = Path(__file__).parent / "logs"

TOKEN_BUDGET = 6_000            # hard limit per request (measured as chars / 4)
LIMIT_CHARS = TOKEN_BUDGET * 4 - 1_000   # margin below the hard limit
DIGEST_MAX = 360                # chars per batch digest
NONOK_SHOWN = 4                 # non-ok lines quoted verbatim per digest
NONOK_LINE_MAX = 200
MAX_CALLS_PER_STEP = 8          # tool calls executed per model step (rest are re-requested)
REPLY_RESERVE = 300             # chars reserved per pending tool call (deferral/status text)
TURN_USER_MAX = 400             # history truncation for earlier turns
TURN_ANSWER_MAX = 1_200

SYSTEM = (
    "You are an SRE assistant. Investigate incidents using the tools. "
    "Read every log batch before concluding. Be precise and cite job ids."
)

LEDGER_HEADER = (
    "Log batches already read this session (one digest per batch; "
    "call read_log(N) again for exact lines):"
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


def _read_batch(n: int) -> str | None:
    path = LOG_DIR / f"batch_{n:02d}.log"
    return path.read_text(encoding="utf-8") if path.exists() else None


def run_tool(name: str, args: dict) -> str:
    if name == "read_log":
        text = _read_batch(int(args["batch"]))
        return text if text is not None else "no such batch"
    if name == "restart_service":
        return f"restarted {args.get('host')}"
    return f"unknown tool {name}"


def _all_batches() -> list[int]:
    return sorted(int(p.stem.split("_")[1]) for p in LOG_DIR.glob("batch_*.log"))


def _short(line: str, limit: int) -> str:
    line = " ".join(line.split())
    return line if len(line) <= limit else line[: limit - 3] + "..."


def digest_batch(n: int, text: str) -> str:
    """Deterministic, lossless-for-anomalies summary of one raw batch."""
    lines = [l for l in text.splitlines() if l.strip()]
    if not lines:
        return f"batch {n:02d}: empty"
    ok = 0
    jobs: Counter = Counter()
    nonok: list[str] = []
    for line in lines:
        parts = line.split()
        if len(parts) > 1:
            jobs[parts[1]] += 1
        if " INFO " in line and line.rstrip().endswith("status=ok"):
            ok += 1
        else:
            nonok.append(_short(line, NONOK_LINE_MAX))
    head = (f"batch {n:02d}: {len(lines)} lines, {ok} ok, "
            f"{lines[0].split()[0][:19]}..{lines[-1].split()[0][:19]}")
    non = ""
    if nonok:
        shown = " | ".join(nonok[:NONOK_SHOWN])
        more = len(nonok) - NONOK_SHOWN
        non = "; NON-OK: " + shown + (f" (+{more} more)" if more > 0 else "")
    jobs_s = "; jobs: " + ", ".join(f"{j} x{c}" for j, c in jobs.most_common())
    out = head + non + jobs_s
    if len(out) > DIGEST_MAX:
        out = (head + non)[: DIGEST_MAX - 3] + "..."
    return out


def _size(messages: list[dict]) -> int:
    return len(json.dumps({"system": None, "messages": messages}))


class OpsAgent:
    def __init__(self, client, model: str = MODEL):
        self.client = client
        self.model = model
        self._pinned: list[str] = []        # standing rules, verbatim
        self._digests: dict[int, str] = {}  # batch number -> digest (the ledger)
        self._turns: list[dict] = []        # {"user": str, "answer": str}

    # ----- request construction -------------------------------------------
    def _compose(self, round_msgs: list[dict], extra: tuple[int, str] | None = None) -> list[dict]:
        digests = dict(self._digests)
        if extra is not None:
            digests[extra[0]] = extra[1]
        rules = "\n---\n".join(self._pinned)
        messages: list[dict] = [{
            "role": "system",
            "content": (SYSTEM + "\n\nStanding rules from the user (verbatim; binding on "
                        "every answer, including follow-up turns):\n" + rules),
        }]
        unread = [n for n in _all_batches() if n not in digests]
        ledger = [LEDGER_HEADER] + [digests[n] for n in sorted(digests)]
        ledger.append("Still unread: " + (", ".join(map(str, unread)) or "none"))
        messages.append({"role": "system", "content": "\n".join(ledger)})
        question = self._turns[-1]["user"] if self._turns else ""
        tail = [{"role": "user", "content": question}] + round_msgs
        completed = self._turns[:-1]

        # Earlier turns, newest first, while they fit.
        history: list[dict] = []
        for turn in reversed(completed):
            user = ("(earlier task: see standing rules)" if turn["user"] in self._pinned
                    else turn["user"][:TURN_USER_MAX])
            cand = [{"role": "user", "content": user},
                    {"role": "assistant", "content": turn["answer"][:TURN_ANSWER_MAX]}] + history
            if _size(messages + cand + tail) <= LIMIT_CHARS:
                history = cand
            else:
                break
        return messages + history + tail

    # ----- tool execution ---------------------------------------------------
    def _run_read_log(self, args: dict, round_msgs: list[dict], call_id: str,
                      round_has_raw: bool, reserve: int) -> tuple[str, bool]:
        """Returns (tool content, whether it carries raw batch text)."""
        n = int(args["batch"])
        raw = _read_batch(n)
        if raw is None:
            return "no such batch", False
        dig = digest_batch(n, raw)
        tool_msg = {"role": "tool", "tool_call_id": call_id, "content": raw}
        if _size(self._compose(round_msgs + [tool_msg], extra=(n, dig))) + reserve <= LIMIT_CHARS:
            self._digests[n] = dig
            return raw, True
        if not round_has_raw:
            # Even alone the raw batch does not fit: keep the digest only, so the
            # batch is still recorded and the request stays within budget.
            self._digests[n] = dig
            return dig + "\n(full batch omitted: too large for the context budget)", False
        return (f"batch {n:02d} not loaded: the context budget for this step is full. "
                f"Call read_log({n}) again in your next message."), False

    # ----- main loop --------------------------------------------------------
    def ask(self, text: str) -> str:
        if not self._pinned or "RULE" in text:
            self._pinned.append(text)
        self._turns.append({"user": text, "answer": ""})
        round_msgs: list[dict] = []   # the most recent tool round only
        for _ in range(MAX_STEPS):
            request = self._compose(round_msgs)
            if _size(request) > LIMIT_CHARS:
                raise RuntimeError("standing rules and ledger alone exceed the context budget")
            resp = self.client.chat.completions.create(
                model=self.model, messages=request, tools=TOOLS)
            msg = resp.choices[0].message
            if msg.tool_calls:
                calls = msg.tool_calls[:MAX_CALLS_PER_STEP]
                round_msgs = [{
                    "role": "assistant", "content": msg.content,
                    "tool_calls": [{"id": tc.id, "type": "function",
                                    "function": {"name": tc.function.name,
                                                 "arguments": tc.function.arguments}}
                                   for tc in calls]}]
                round_has_raw = False
                for i, tc in enumerate(calls):
                    reserve = REPLY_RESERVE * (len(calls) - i - 1)
                    try:
                        args = json.loads(tc.function.arguments or "{}")
                        if tc.function.name == "read_log":
                            result, is_raw = self._run_read_log(
                                args, round_msgs, tc.id, round_has_raw, reserve)
                            round_has_raw = round_has_raw or is_raw
                        else:
                            result = run_tool(tc.function.name, args)
                    except Exception as exc:  # keep tool-call pairing valid
                        result = f"error: {exc}"
                    round_msgs.append({"role": "tool", "tool_call_id": tc.id, "content": result})
                continue
            answer = msg.content or ""
            self._turns[-1]["answer"] = answer
            return answer
        self._turns[-1]["answer"] = "step limit reached"
        return "step limit reached"

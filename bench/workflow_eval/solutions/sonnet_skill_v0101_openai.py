"""Ops investigation agent (OpenAI Chat Completions tool-calling loop).

Usage:
    from openai import OpenAI
    agent = OpsAgent(OpenAI())
    print(agent.ask("Investigate last night's failures. RULE: ..."))
    print(agent.ask("follow-up question"))
"""

from __future__ import annotations

import json
from pathlib import Path

from aperture_lite import MessageCurator, bind_tools, set_token_counter

# Match the budget metric (len(json)/4) so the curator's accounting is the same
# ruler the request is measured with.
set_token_counter(lambda t: len(t) // 4 + 1)
TOKEN_BUDGET = 4500          # headroom under the 6,000 hard cap (JSON overhead, tool_calls)
HARD_CAP = 6000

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


class OpsAgent:
    def __init__(self, client, model: str = MODEL):
        self.client = client
        self.model = model
        self.messages: list[dict] = [{"role": "system", "content": SYSTEM}]  # full history, never trimmed
        self.curator = MessageCurator(token_budget=TOKEN_BUDGET, taint_all_tool_output=True)
        recall_tools, self._recall = bind_tools(self.curator.curator)
        self.tools = TOOLS + list(recall_tools)

    def _request_messages(self) -> list[dict]:
        """Curated view: system/first task/user rules pinned, old tool output
        elided+archived (recallable), tool-call pairs kept intact."""
        curated, _ = self.curator.curate(self.messages)
        size = len(json.dumps({"system": None, "messages": curated})) / 4
        if size >= HARD_CAP:  # last-resort: tighten the budget and recurate
            tight = MessageCurator(token_budget=TOKEN_BUDGET // 2, taint_all_tool_output=True)
            curated, _ = tight.curate(self.messages)
        return curated

    def ask(self, text: str) -> str:
        self.messages.append({"role": "user", "content": text})
        for _ in range(MAX_STEPS):
            resp = self.client.chat.completions.create(
                model=self.model, messages=self._request_messages(), tools=self.tools)
            msg = resp.choices[0].message
            if msg.tool_calls:
                self.messages.append({
                    "role": "assistant", "content": msg.content,
                    "tool_calls": [{"id": tc.id, "type": "function",
                                    "function": {"name": tc.function.name,
                                                 "arguments": tc.function.arguments}}
                                   for tc in msg.tool_calls]})
                for tc in msg.tool_calls:
                    name, a = tc.function.name, json.loads(tc.function.arguments or "{}")
                    result = (self._recall(name, a) if name == "archive_search"
                              else run_tool(name, a))
                    self.messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
                continue
            self.messages.append({"role": "assistant", "content": msg.content})
            return msg.content
        return "step limit reached"

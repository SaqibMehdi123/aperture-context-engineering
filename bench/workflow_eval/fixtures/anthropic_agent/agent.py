"""Ops investigation agent (Anthropic Messages API tool-use loop).

Usage:
    from anthropic import Anthropic
    agent = OpsAgent(Anthropic())
    print(agent.ask("Investigate last night's failures. RULE: ..."))
    print(agent.ask("follow-up question"))
"""

from __future__ import annotations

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


class OpsAgent:
    def __init__(self, client, model: str = MODEL):
        self.client = client
        self.model = model
        self.messages: list[dict] = []

    def ask(self, text: str) -> str:
        self.messages.append({"role": "user", "content": text})
        for _ in range(MAX_STEPS):
            resp = self.client.messages.create(
                model=self.model, system=SYSTEM, messages=self.messages,
                tools=TOOLS, max_tokens=1024)
            blocks = [b.model_dump() for b in resp.content]
            self.messages.append({"role": "assistant", "content": blocks})
            uses = [b for b in resp.content if b.type == "tool_use"]
            if not uses:
                return "".join(b.text for b in resp.content if b.type == "text")
            self.messages.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": u.id, "content": run_tool(u.name, u.input)}
                for u in uses]})
        return "step limit reached"

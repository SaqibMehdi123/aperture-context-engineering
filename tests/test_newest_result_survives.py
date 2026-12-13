"""The newest tool result survives a tight budget (v0.12.1).

Found with a real model (Gemini 3.5 Flash-Lite through LangChain v1 and
aperture_middleware, token_budget=1500, 12 log batches of ~700 tokens): from
the second read on, curation sent only the system prompt and the task, and
the agent re-read batches 0 and 1 until it hit the step limit. keep_recent
spared the oversized newest result for elision, then kept shedding small spans
to pay for its full size - including its own ~10-token tool call - and pair
closure dropped the spared result with its call.
"""

from __future__ import annotations

import json

from aperture_lite import curate_messages, validate_messages


def _log(b: int) -> str:
    lines = [f"2026-12-12T02:{b:02d}:{i:02d} INFO etl worker-{i % 7} heartbeat ok queue=nightly"
             for i in range(40)]
    return f"[batch {b} of 12]\n" + "\n".join(lines)


def test_newest_tool_result_survives_tight_budget():
    msgs = [{"role": "system", "content": "You are an ops agent."},
            {"role": "user", "content": "There are 12 log batches. Read them one at a time."}]
    for b in range(12):
        msgs.append({"role": "assistant", "content": None, "tool_calls": [{
            "id": f"c{b}", "type": "function",
            "function": {"name": "read_log", "arguments": json.dumps({"batch": b})}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{b}", "content": _log(b)})
        out, rep = curate_messages(msgs, token_budget=1500)
        assert out[-1]["role"] == "tool" and f"[batch {b} of 12]" in out[-1]["content"], \
            f"step {b}: the result the model is acting on was dropped"
        assert out[-2].get("tool_calls", [{}])[0].get("id") == f"c{b}"
        assert not rep.over_budget
        assert validate_messages(out)["errors"] == []

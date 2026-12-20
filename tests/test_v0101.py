"""v0.10.1 regressions found by the real-workflow evaluation (results/real-workflow-eval.md).

A real-model developer study drove wrapped agents through a 45-tool-call ops
session with held-out log formats. Three runtime bugs surfaced:

1. auto re-admission re-ran on EVERY tool step of a turn: with JSON logs the
   task's words ("batch", "45") matched every archived tool output, so the
   loop kept re-fetching what it had just shed (budget overshoot), and
2. it inserted the recalled text between an assistant tool_calls message and
   its tool results - a request strict endpoints reject; validate_messages
   did not catch that interleaving;
3. provider-native (Anthropic/Bedrock/Gemini/Responses) loops under-counted
   wire tokens (block structure was free) and kept every call/cleared-result
   pair forever, so the floor grew without bound.
"""

from __future__ import annotations

import json

from aperture_lite import Curator, MessageCurator, curate_messages, validate_messages
from aperture_lite.emit import validate_messages as _vm

TASK = "Investigate the nightly failures: read all 45 log batches with read_log. RULE: never restart prod-db."


def _json_log(i: int) -> str:
    rows = [json.dumps({"ts": f"2026-12-0{1 + i % 9}T0{j % 10}:{j:02d}:00Z", "level": "info",
                        "svc": ("billing", "etl", "mailer")[(i + j) % 3], "batch": i, "step": j,
                        "records": 100 + (i * 37 + j * 11) % 900, "ms": (i * 7 + j) % 99, "status": "ok"})
            for j in range(30)]
    if i == 3:
        rows.insert(10, json.dumps({"level": "error", "msg": "job 4471 failed: credential KX-29 expired"}))
    return "\n".join(rows)


def _openai_loop(n=45):
    msgs = [{"role": "system", "content": "You are an SRE agent."}, {"role": "user", "content": TASK}]
    for i in range(n):
        msgs.append({"role": "assistant", "content": None, "tool_calls": [{
            "id": f"call_{i}", "type": "function",
            "function": {"name": "read_log", "arguments": json.dumps({"batch": i})}}]})
        msgs.append({"role": "tool", "tool_call_id": f"call_{i}", "content": _json_log(i)})
    return msgs


def _anthropic_loop(n=45, payload=_json_log):
    msgs = [{"role": "user", "content": TASK}]
    for i in range(n):
        msgs.append({"role": "assistant", "content": [
            {"type": "tool_use", "id": f"t{i}", "name": "read_log", "input": {"batch": i}}]})
        msgs.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": f"t{i}", "content": payload(i)}]})
    return msgs


def test_a_tool_loop_does_not_keep_refetching_its_own_output():
    def run(**options):
        mc, msgs, restored, sent = MessageCurator(token_budget=4500, fail_open=False, **options), _openai_loop(), 0, 0
        for k in range(3, len(msgs) + 1):
            _, rep = mc.curate(msgs[:k])
            restored += len(rep.re_admitted)
            sent += rep.output_tokens
        return restored, sent

    # the task's own words match every log batch: over 90 tool steps that used
    # to bring batches back each time and quadruple the tokens sent
    restored, sent = run()
    assert restored <= 2
    assert sent < 1.15 * run(auto_readmit=False)[1]


def _adjacent_pairs_ok(msgs) -> bool:
    """Independent of validate_messages: a tool_calls message may be followed
    only by its tool answers (OpenAI's adjacency rule)."""
    pending: set[str] = set()
    for m in msgs:
        if m["role"] == "tool":
            if m.get("tool_call_id") not in pending:
                return False
            pending.discard(m["tool_call_id"])
            continue
        if pending:
            return False
        if m["role"] == "assistant" and m.get("tool_calls"):
            pending = {c["id"] for c in m["tool_calls"]}
    return True


def test_every_request_of_a_wrapped_tool_loop_is_strictly_valid_and_in_budget():
    mc = MessageCurator(token_budget=4500, fail_open=False)
    msgs = _openai_loop()
    for k in range(3, len(msgs) + 1, 2):          # each request ends on a tool result
        out, rep = mc.curate(msgs[:k])
        v = validate_messages(out)
        assert v["ok"], (k, v["errors"][:2])
        assert _adjacent_pairs_ok(out), k
        assert not rep.over_budget
    # follow-up question still recovers the early evidence
    out, _ = mc.curate(msgs + [{"role": "assistant", "content": "Done."},
                               {"role": "user", "content": "Which credential made job 4471 fail?"}])
    assert "KX-29" in json.dumps(out)
    assert TASK in json.dumps(out)


def test_validator_flags_message_between_tool_calls_and_results():
    bad = [{"role": "user", "content": "go"},
           {"role": "assistant", "content": None, "tool_calls": [{
               "id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
           {"role": "user", "content": "[re-admitted] something"},
           {"role": "tool", "tool_call_id": "c1", "content": "result"}]
    v = _vm(bad)
    assert not v["ok"] and any(e["code"] == "tool_calls_interrupted" for e in v["errors"])


def test_validator_flags_anthropic_tool_use_not_answered_next():
    bad = [{"role": "user", "content": "go"},
           {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "f", "input": {}}]},
           {"role": "user", "content": "unrelated"},
           {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "r"}]}]
    v = _vm(bad)
    assert not v["ok"] and any(e["code"] == "tool_use_not_answered_next" for e in v["errors"])
    ok = [{"role": "user", "content": "go"},
          {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "f", "input": {}}]},
          {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "r"}]}]
    assert _vm(ok)["ok"]


def test_long_native_loop_is_bounded_and_counts_block_structure():
    for n in (45, 200):
        out, rep = curate_messages(_anthropic_loop(n), token_budget=4500, fail_open=False)
        assert validate_messages(out)["ok"]
        assert not rep.over_budget, n
        wire = len(json.dumps(out)) // 4
        assert wire < 4500 * 1.25, (n, wire)          # estimate tracks the wire
        assert out[0]["content"] == TASK                # the task stays first
        assert any("t%d" % (n - 1) in json.dumps(m) for m in out[-2:])   # newest pair stays


def test_native_stub_tokens_include_structure():
    ap = Curator(token_budget=100_000)
    from aperture_lite.adapters import from_messages
    from_messages(_anthropic_loop(1), ap)
    stub = [s for s in ap.window.spans if s.meta.get("raw_msg") and '"tool_use"' in s.meta["raw_msg"]][0]
    assert stub.extra_tokens > 0


def test_readmit_insertion_never_lands_inside_an_open_tool_group():
    from aperture_lite.adapters import _ingest_message
    ap = Curator(token_budget=100_000)
    for m in [{"role": "user", "content": TASK},
              {"role": "assistant", "content": None, "tool_calls": [{
                  "id": "c1", "type": "function", "function": {"name": "read_log", "arguments": "{}"}}]}]:
        _ingest_message(ap, m, [])
    ap._prev_span_ids = [(s.span_id, s.digest) for s in ap.window.spans]  # question already sent
    stub_index = len(ap.window.spans) - 1
    assert ap._readmit_insert_index() == stub_index     # before the call, not between call and result
    _ingest_message(ap, {"role": "tool", "tool_call_id": "c1", "content": "ok"}, [])
    assert ap._readmit_insert_index() == len(ap.window.spans)   # group closed: append is safe

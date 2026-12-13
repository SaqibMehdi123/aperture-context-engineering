"""Gemini 3 thought signatures survive curation.

Gemini's OpenAI-compatible endpoint returns `extra_content.google.thought_signature`
on every tool call and rejects the next request with HTTP 400 ("Function call is
missing a thought_signature") when one is missing (checked against the live API
on 2026-12-13). A curation layer that rebuilt tool calls from id/name/arguments
would break every Gemini 3 tool loop, so these tests pin that kept tool calls
come back with their provider fields intact.
"""

from __future__ import annotations

from types import SimpleNamespace

from aperture_lite import MessageCurator, curate_messages
from aperture_lite.integrations import wrap_openai


def _session(n: int = 30) -> list[dict]:
    msgs = [{"role": "system", "content": "You are an ops agent."},
            {"role": "user", "content": "Read every log batch. RULE: never restart prod-db."}]
    for i in range(n):
        msgs.append({"role": "assistant", "content": None, "tool_calls": [{
            "id": f"c{i}", "type": "function",
            "function": {"name": "read_log", "arguments": f'{{"batch": {i}}}'},
            "extra_content": {"google": {"thought_signature": f"SIG{i}"}}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"line {i} " * 120})
    msgs.append({"role": "user", "content": "Which credential failed?"})
    return msgs


def _check(out: list[dict], original: list[dict]) -> None:
    by_id = {c["id"]: c for m in original for c in m.get("tool_calls") or []}
    kept = [c for m in out for c in m.get("tool_calls") or []]
    assert kept, "budget too generous: nothing to check"
    for c in kept:
        assert c == by_id[c["id"]], f"tool call {c['id']} changed: {c}"


def test_curate_messages_keeps_thought_signatures():
    msgs = _session()
    out, rep = curate_messages(msgs, token_budget=2000)
    assert len(out) < len(msgs)
    _check(out, msgs)


def test_message_curator_keeps_thought_signatures():
    msgs = _session()
    mc = MessageCurator(token_budget=2000)
    for k in range(10, len(msgs) + 1, 7):
        out, _ = mc.curate(msgs[:k])
        _check(out, msgs)


def test_wrap_openai_sends_thought_signatures():
    sent: list = []

    def create(**kw):
        sent.append(kw["messages"])
        return SimpleNamespace(choices=[], usage=None)

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    msgs = _session()
    wrap_openai(fake, token_budget=2000).chat.completions.create(model="gemini", messages=msgs)
    assert len(sent[0]) < len(msgs)
    _check(sent[0], msgs)

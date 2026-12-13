"""Preserve Cohere v2 tool exchanges while compacting a large result."""

import json
from copy import deepcopy

import pytest

from aperture_lite import curate_messages, validate_messages


@pytest.fixture(params=["blocks", "strings"])
def cohere_messages(request):
    departures = [
        {"train": f"IC{n}", "origin": "Lyon", "destination": "Paris",
         "departs": f"{6 + n // 4:02}:{15 * (n % 4):02}"}
        for n in range(48)
    ]
    messages = [
        {"role": "user", "content": "Find a morning train from Lyon to Paris."},
        {"role": "assistant", "content": "", "tool_plan": "Look up morning departures.",
         "tool_calls": [{"id": "call-departures", "type": "function", "function": {
             "name": "departures", "arguments": '{"origin":"Lyon","destination":"Paris"}'}}]},
        {"role": "tool", "tool_call_id": "call-departures", "content": json.dumps(departures)},
        {"role": "assistant", "content": "IC8 leaves at 08:00."},
        {"role": "user", "content": "Check the platform for IC8."},
        {"role": "assistant", "content": "", "tool_plan": "Look up the selected train's platform.",
         "tool_calls": [{"id": "call-platform", "type": "function", "function": {
             "name": "platform", "arguments": '{"train":"IC8"}'}}]},
        {"role": "tool", "tool_call_id": "call-platform", "content": '{"platform":"B"}'},
    ]
    if request.param == "blocks":
        for message in messages:
            if message["role"] == "tool":
                message["content"] = [{"type": "document", "document": {
                    "id": message["tool_call_id"], "data": message["content"]}}]
            elif message["content"]:
                message["content"] = [{"type": "text", "text": message["content"]}]
    return messages


def test_cohere_v2_tool_calls_survive_compaction(cohere_messages):
    original = deepcopy(cohere_messages)
    out, report = curate_messages(cohere_messages, token_budget=350)
    assert cohere_messages == original
    assert report.savings_frac > 0
    assert original[0] in out
    assert original[2] not in out
    assert original[-1] in out
    validation = validate_messages(out)
    assert validation["ok"], validation["errors"]

    sent, answered = [], []
    original_calls = [call for message in original for call in message.get("tool_calls", [])]
    for message in out:
        # an added note carries Aperture's bracketed marker; a flattened
        # original user turn would not
        assert message in original or (
            message["role"] == "user"
            and isinstance(message["content"], str)
            and message["content"].startswith("[")
        ), message
        if message.get("tool_calls"):
            assert message["tool_plan"]
            assert message in original
            sent.extend(message["tool_calls"])
        elif message["role"] == "tool":
            call_id = message["tool_call_id"]
            assert call_id in [call["id"] for call in sent]
            assert message in original
            answered.append(call_id)
    assert sent
    assert all(call in original_calls for call in sent)
    assert answered == [call["id"] for call in sent]

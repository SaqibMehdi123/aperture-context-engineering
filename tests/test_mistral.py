"""Exercise Mistral chat completion messages under context pressure."""

import json
from copy import deepcopy

import pytest

from aperture_lite import curate_messages, validate_messages


@pytest.fixture(params=["strings", "dict-and-chunks"])
def mistral_messages(request):
    # A timetable search returns many departures before the user picks one.
    departures = [
        {"train": f"IC{n}", "origin": "Lyon", "destination": "Paris",
         "departs": f"{6 + n // 4:02}:{15 * (n % 4):02}"}
        for n in range(48)
    ]
    messages = [
        {"role": "user", "content": "Find a morning train from Lyon to Paris."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "Ab3kT7pQ2", "type": "function", "function": {
                "name": "departures", "arguments": '{"origin":"Lyon","destination":"Paris"}'}}
        ]},
        {"role": "tool", "name": "departures", "tool_call_id": "Ab3kT7pQ2",
         "content": json.dumps(departures)},
        {"role": "assistant", "content": "IC8 leaves at 08:00."},
        {"role": "user", "content": "Check the platform for IC8."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "Xy9mC4hN1", "type": "function", "function": {
                "name": "platform", "arguments": '{"train":"IC8"}'}}
        ]},
        {"role": "tool", "name": "platform", "tool_call_id": "Xy9mC4hN1",
         "content": '{"platform":"B"}'},
    ]
    if request.param == "dict-and-chunks":
        for message in messages:
            for call in message.get("tool_calls", []):
                function = call["function"]
                function["arguments"] = json.loads(function["arguments"])
            if message["content"]:
                message["content"] = [{"type": "text", "text": message["content"]}]
    return messages


def test_mistral_calls_remain_paired_under_a_small_budget(mistral_messages):
    out, report = curate_messages(deepcopy(mistral_messages), token_budget=350)
    assert report.savings_frac > 0
    assert mistral_messages[0] in out
    validation = validate_messages(out)
    assert validation["ok"], validation["errors"]

    calls = [call for message in mistral_messages for call in message.get("tool_calls", [])]
    sent, answered = [], []
    for message in out:
        if message.get("tool_calls"):
            sent.extend(message["tool_calls"])
        elif message["role"] == "tool":
            call_id = message["tool_call_id"]
            assert call_id in [call["id"] for call in sent]
            assert message in mistral_messages
            answered.append(call_id)
    assert sent  # at least one complete exchange remains
    assert all(call in calls for call in sent)
    assert answered == [call["id"] for call in sent]
    assert mistral_messages[-1] in out
    # Same shape: every message is an untouched original, or a plain-text
    # note Aperture added (string content, which Mistral accepts). Every such
    # note starts with a bracketed marker; a flattened original turn would not.
    for message in out:
        assert message in mistral_messages or (
            message["role"] == "user"
            and isinstance(message["content"], str)
            and message["content"].startswith("[")
        ), message
    assert mistral_messages[2] not in out  # the large result really left the window

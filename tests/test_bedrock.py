"""Curated Bedrock Converse histories are valid Converse requests."""

import json

import pytest

from aperture_lite import MessageCurator, curate_messages, split_system
from test_native_results import bedrock

FACT = "Vault KX-7741 belongs to Maria Lopez."


def text(role, words):
    return {"role": role, "content": [{"text": words}]}


def session(question="Who owns vault KX-7741?"):
    msgs = [text("user", "You help with the warehouse. Never restart prod-db."), *bedrock(999, FACT)]
    for i in range(40):
        msgs += bedrock(i, f"batch {i}: " + "routine status nominal " * 40)
    return [*msgs, text("assistant", "All read."), text("user", "Skip the vendor directory."),
            text("assistant", "Noted."), text("user", question)]


def check(messages):
    for a, b in zip(messages, messages[1:]):
        assert a["role"] != b["role"], "Converse requires alternating roles"
    for m in messages:
        assert isinstance(m["content"], list) and m["content"]
    try:
        from botocore.session import Session
        from botocore.validate import ParamValidator
    except ImportError:
        return
    shape = Session().get_service_model("bedrock-runtime").operation_model("Converse").input_shape
    report = ParamValidator().validate({"modelId": "m", "messages": messages}, shape)
    assert not report.has_errors(), report.generate_report()


@pytest.mark.parametrize("budget", [2000, 6000])
def test_every_request_is_valid(budget):
    """Regression: notes and restored evidence were plain strings, next to
    another user turn."""
    msgs, mc = session(), MessageCurator(token_budget=budget)
    for k in range(1, len(msgs) + 1):
        if msgs[k - 1]["role"] == "user":
            out, report = mc.curate(msgs[:k])
            check(out)
            assert not report.over_budget
    body = json.dumps(out)
    assert "re-admitted" in body and "Maria Lopez" in body and "earlier steps" in body


def test_tool_results_come_first_in_a_joined_turn():
    msgs = [*session()[:-3], *bedrock(50, "ok"), text("user", "Who owns vault KX-7741?")]
    out, _ = curate_messages(msgs, token_budget=2000)
    check(out)
    for m in out:
        kinds = ["toolResult" in b for b in m["content"]]
        assert kinds == sorted(kinds, reverse=True)


def test_system_goes_separately():
    out, _ = curate_messages([{"role": "system", "content": "Be brief."}, *session()], token_budget=2000)
    system, turns = split_system(out)
    assert system == "Be brief."
    check(turns)


def test_a_short_history_is_unchanged():
    msgs = [text("user", "hi"), *bedrock(1, "ok"), text("assistant", "done"), text("user", "more")]
    assert curate_messages(msgs, token_budget=8000)[0] == msgs

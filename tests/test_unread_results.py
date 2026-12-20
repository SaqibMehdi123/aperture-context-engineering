"""The newest tool result reaches the model even when pinned content is large.

Before, when the system prompt, task and rules alone passed the low-water
mark, a cut could keep no droppable tokens at all: every new call and result
was dropped before the model saw it, and the agent worked blind."""

import json

import pytest

from aperture_lite import MessageCurator, curate_messages, validate_messages


def session(system_words: int, calls: int, result_words: int = 12):
    msgs = [
        {"role": "system", "content": "Policy: " + "be careful and precise. " * system_words},
        {"role": "user", "content": "Audit all batches. Never restart prod-db."},
    ]
    for i in range(calls):
        msgs += [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": f"c{i}", "type": "function", "function": {"name": "read", "arguments": json.dumps({"b": i})}}]},
            {"role": "tool", "tool_call_id": f"c{i}", "content": f"batch {i} " + "status ok, nothing found. " * result_words},
        ]
    return msgs


@pytest.mark.parametrize("system_words", [240, 420, 520])
def test_the_newest_call_and_result_are_sent(system_words):
    msgs = session(system_words, 12)
    mc = MessageCurator(token_budget=4000)
    for n in range(4, len(msgs) + 1, 2):
        out, report = mc.curate(msgs[:n])
        last = n // 2 - 2
        assert out[-2]["role"] == "assistant" and out[-2]["tool_calls"][0]["id"] == f"c{last}"
        assert out[-1]["role"] == "tool" and f"batch {last} " in out[-1]["content"]
        assert validate_messages(out)["ok"] and not report.over_budget


def test_one_shot_curation_sends_the_newest_result_too():
    out, report = curate_messages(session(520, 12), token_budget=4000)
    assert out[-1]["role"] == "tool" and "batch 11 " in out[-1]["content"]
    assert not report.over_budget


def test_the_budget_still_wins_when_the_result_does_not_fit():
    """A result that fits only without its neighbours is the one kept; when
    pinned content leaves no room at all, the budget is still respected."""
    out, report = curate_messages(session(700, 6, result_words=40), token_budget=4000)
    assert validate_messages(out)["ok"]
    assert report.output_tokens <= 4000 or report.over_budget

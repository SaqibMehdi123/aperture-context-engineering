"""Tool results in every provider's shape stay whole while there is room."""

import json

import pytest

from aperture_lite import MessageCurator, curate_messages, validate_messages


def chat(i, text):
    return [{"role": "assistant", "content": None, "tool_calls": [
                {"id": f"c{i}", "type": "function", "function": {"name": "read", "arguments": f'{{"batch": {i}}}'}}]},
            {"role": "tool", "tool_call_id": f"c{i}", "content": text}]


def anthropic(i, text):
    return [{"role": "assistant", "content": [{"type": "tool_use", "id": f"c{i}", "name": "read", "input": {"batch": i}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"c{i}", "content": text}]}]


def responses(i, text):
    return [{"type": "function_call", "call_id": f"c{i}", "name": "read", "arguments": f'{{"batch": {i}}}'},
            {"type": "function_call_output", "call_id": f"c{i}", "output": text}]


def reasoning(i, text):
    return [{"type": "reasoning", "id": f"r{i}", "summary": []}, *responses(i, text)]


def gemini(i, text):
    return [{"role": "model", "parts": [{"functionCall": {"name": "read", "args": {"batch": i}}}]},
            {"role": "user", "parts": [{"functionResponse": {"name": "read", "response": {"result": text}}}]}]


def bedrock(i, text):
    return [{"role": "assistant", "content": [{"toolUse": {"toolUseId": f"c{i}", "name": "read", "input": {"batch": i}}}]},
            {"role": "user", "content": [{"toolResult": {"toolUseId": f"c{i}", "content": [{"text": text}]}}]}]


SHAPES = [chat, anthropic, responses, reasoning, gemini, bedrock]
shapes = pytest.mark.parametrize("shape", SHAPES, ids=lambda s: s.__name__)


def user(shape, text):
    if shape is gemini:
        return {"role": "user", "parts": [{"text": text}]}
    return {"role": "user", "content": [{"text": text}] if shape is bedrock else text}


def rows(i, n):
    return "\n".join(f"b{i}-row{j}: service nominal latency {j * 7 % 113}ms" for j in range(n))


def seen(out, i, n):
    text = json.dumps(out)
    return sum(f"b{i}-row{j}:" in text for j in range(n))


@shapes
def test_a_result_with_room_is_untouched(shape):
    """Regression: native results over 400 tokens were cut to 250 on arrival,
    whatever the budget, and the report did not say so."""
    msgs = [user(shape, "Read it."), *shape(1, rows(1, 400))]
    out, report = curate_messages(msgs, token_budget=24_000)
    assert out == msgs
    assert report.savings_frac == 0


@shapes
@pytest.mark.parametrize("budget,n", [(2000, 12), (2000, 40), (8000, 12), (8000, 300), (24_000, 400)])
def test_the_newest_result_is_whole_if_it_can_fit(shape, budget, n):
    msgs, mc = [user(shape, "Audit the batches.")], MessageCurator(token_budget=budget)
    for i in range(30):
        msgs += shape(i, rows(i, n))
        out, report = mc.curate(msgs)
        assert seen(out, i, n) == n, f"call {i}"
        assert not report.over_budget and not report.failed_open
    assert report.savings_frac > 0.2 or n == 12


@shapes
def test_a_result_larger_than_the_budget_is_shortened_not_lost(shape):
    msgs, mc = [user(shape, "Audit the batches.")], MessageCurator(token_budget=2000)
    for i in range(12):
        msgs += shape(i, rows(i, 200) + "\nERROR disk full on node-7\n" + rows(i + 100, 200))
        out, report = mc.curate(msgs)
        assert seen(out, i, 200) > 3 and "disk full on node-7" in json.dumps(out)
        assert not report.over_budget
        assert report.elided
    found = mc.curator.archive.search(mc.curator.session_id, "b11-row150")
    assert any("b11-row150:" in r.content for r in found)


@shapes
def test_earlier_calls_are_noted(shape):
    """Without the note an agent reads the same batches again (fixed in 0.12.1
    for the chat shape only)."""
    msgs = [user(shape, "Audit the batches.")]
    for i in range(40):
        msgs += shape(i, rows(i, 30))
    out, _ = curate_messages(msgs, token_budget=3000)
    assert "read(batch=30)" in json.dumps(out)


def test_long_inputs_of_old_calls_are_shortened():
    def write(i):
        return [{"role": "assistant", "content": [{"type": "tool_use", "id": f"w{i}", "name": "write_file",
                                                   "input": {"path": f"f{i}.py", "text": rows(i, 100)}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"w{i}", "content": "ok"}]}]

    msgs, mc = [user(anthropic, "Write the files.")], MessageCurator(token_budget=6000)
    for i in range(20):
        msgs += write(i)
        out, report = mc.curate(msgs)
        assert not report.over_budget and validate_messages(out)["ok"]
        assert out[-2]["content"][0]["input"]["path"] == f"f{i}.py"
    assert seen(out, 19, 100) == 100


def test_many_parallel_results_still_fit():
    msgs = [user(responses, "Audit.")]
    calls = [responses(i, rows(i, 80)) for i in range(12)]
    msgs += [c[0] for c in calls] + [c[1] for c in calls]
    out, report = curate_messages(msgs, token_budget=6000)
    assert not report.over_budget
    assert all(seen(out, i, 80) for i in range(12))

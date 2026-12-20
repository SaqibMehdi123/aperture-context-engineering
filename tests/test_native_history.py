"""Histories as the official SDK examples build them: SDK objects next to
dicts, and every Responses API item type."""

import json

import pytest

from aperture_lite import Curator, MessageCurator, curate_messages, validate_messages, wrap_openai

BIG = "routine status nominal " * 60


class Model:
    """Stands in for an SDK (pydantic) object: attributes and model_dump."""

    def __init__(self, **fields):
        self.__dict__.update(fields)

    def model_dump(self, **kwargs):
        def plain(x):
            if isinstance(x, Model):
                return x.model_dump(**kwargs)
            return [plain(i) for i in x] if isinstance(x, list) else x

        return {k: plain(v) for k, v in self.__dict__.items()}


def chat_step(i):
    call = Model(id=f"c{i}", type="function", function=Model(name="read", arguments=f'{{"batch": {i}}}'))
    return [Model(role="assistant", content=None, tool_calls=[call]),
            {"role": "tool", "tool_call_id": f"c{i}", "content": f"batch {i}: {BIG}"}]


def responses_step(i, parallel=1, obj=Model):
    calls = [f"c{i}-{k}" for k in range(parallel)]
    return [obj(type="reasoning", id=f"rs{i}", summary=[], encrypted_content="gAAA" * 20),
            *(obj(type="function_call", id=f"fc-{c}", call_id=c, name="read", arguments=f'{{"batch": {i}}}') for c in calls),
            *({"type": "function_call_output", "call_id": c, "output": f"batch {i}: {BIG}"} for c in calls)]


def anthropic_step(i):
    return [{"role": "assistant", "content": [Model(type="thinking", thinking="hm", signature="sig"),
                                              Model(type="text", text="Reading."),
                                              Model(type="tool_use", id=f"t{i}", name="read", input={"batch": i})]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": f"batch {i}: {BIG}"}]}]


def session(step, n=40, **kw):
    out = [{"role": "user", "content": "Audit the batches. Never restart prod-db."}]
    for i in range(n):
        out += step(i, **kw)
    return out


def check_items(out):
    """What the Responses API rejects: half a call pair, reasoning without
    what it led to, or a call without the reasoning it came with."""
    calls = [m["call_id"] for m in out if m.get("type") == "function_call"]
    outputs = [m["call_id"] for m in out if m.get("type") == "function_call_output"]
    assert sorted(calls) == sorted(outputs)
    reasoning = {m["id"][2:] for m in out if m.get("type") == "reasoning"}
    assert {c[1:].split("-")[0] for c in calls} == reasoning
    for k, m in enumerate(out):
        if m.get("type") == "reasoning":
            assert out[k + 1].get("type") == "function_call" or out[k + 1].get("role") == "assistant"


@pytest.mark.parametrize("step", [chat_step, responses_step, anthropic_step])
def test_sdk_objects_are_curated(step):
    out, report = curate_messages(session(step), token_budget=3000)
    assert not report.failed_open, report.error
    assert not report.over_budget and report.savings_frac > 0.5
    assert "Model object" not in json.dumps(out)  # plain JSON, nothing turned into its repr
    assert validate_messages(out)["ok"], validate_messages(out)["errors"]


def test_anthropic_blocks_arrive_intact():
    """Regression: they were sent as strings like "ToolUseBlock(id='t0', ...)"."""
    out, _ = curate_messages(session(anthropic_step, n=1), token_budget=8000)
    assert out[1]["content"] == [{"type": "thinking", "thinking": "hm", "signature": "sig"},
                                 {"type": "text", "text": "Reading."},
                                 {"type": "tool_use", "id": "t0", "name": "read", "input": {"batch": 0}}]


def test_objects_and_dicts_give_the_same_result():
    as_objects, as_dicts = session(responses_step, n=30), session(responses_step, n=30, obj=dict)
    assert curate_messages(as_objects, token_budget=3000)[0] == curate_messages(as_dicts, token_budget=3000)[0]


def test_objects_are_not_replayed_on_every_call():
    mc, msgs = MessageCurator(token_budget=3000), session(chat_step, n=30)
    for k in range(1, len(msgs) + 1, 2):
        out, _ = mc.curate(msgs[:k])
    assert mc.replays == 1
    assert out == curate_messages(msgs, token_budget=3000)[0]


def test_an_object_we_cannot_read_fails_open(caplog):
    class Unknown:
        pass

    mc, msgs = MessageCurator(token_budget=900), [{"role": "user", "content": "hi"}, Unknown()]
    for _ in range(3):
        out, report = mc.curate(msgs)
        assert out == msgs and report.failed_open
    assert len([r for r in caplog.records if "not curated" in r.getMessage()]) == 1  # said once, not silently


def test_langchain_objects_are_not_taken_for_user_turns():
    msgs = [{"role": "user", "content": "hi"}, Model(type="ai", content="I will never restart prod-db.")]
    out, report = curate_messages(msgs, token_budget=900)
    assert report.failed_open and out == msgs


# -- Responses items -----------------------------------------------------------
ITEMS = [
    {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "gAAAA"},
    {"type": "item_reference", "id": "rs_2"},
    {"type": "compaction", "id": "cmp_1", "encrypted_content": "gAAAA"},
    {"type": "web_search_call", "id": "ws_1", "status": "completed", "action": {"type": "search", "query": "q"}},
    {"type": "file_search_call", "id": "fs_1", "status": "completed", "queries": ["q"], "results": None},
    {"type": "code_interpreter_call", "id": "ci_1", "code": "1+1", "container_id": "c", "outputs": [], "status": "completed"},
    {"type": "image_generation_call", "id": "ig_1", "status": "completed", "result": "iVBOR"},
    {"type": "mcp_call", "id": "mcp_1", "name": "n", "server_label": "s", "arguments": "{}", "output": "text"},
    {"type": "mcp_list_tools", "id": "ml_1", "server_label": "s", "tools": []},
    {"type": "mcp_approval_request", "id": "ma_1", "name": "n", "server_label": "s", "arguments": "{}"},
    {"type": "mcp_approval_response", "approval_request_id": "ma_1", "approve": True},
    {"type": "computer_call", "id": "cu_1", "call_id": "q", "action": {"type": "wait"}, "status": "completed"},
    {"type": "computer_call_output", "call_id": "q", "output": {"type": "computer_screenshot", "image_url": "data:,"}},
    {"type": "shell_call", "call_id": "q", "action": {"commands": ["ls"]}},
    {"type": "shell_call_output", "call_id": "q", "output": [{"stdout": "a", "stderr": "", "outcome": {"type": "exit", "exit_code": 0}}]},
    {"type": "custom_tool_call", "call_id": "q", "name": "n", "input": "x"},
    {"type": "custom_tool_call_output", "call_id": "q", "output": "x"},
    {"type": "something_new", "payload": {"k": "v"}},
]


@pytest.mark.parametrize("item", ITEMS, ids=lambda i: i["type"])
def test_every_item_round_trips(item):
    """Regression: all but function calls became an empty user message."""
    msgs = [{"role": "user", "content": "hi"}, item, {"role": "user", "content": "go on"}]
    out, report = curate_messages(msgs, token_budget=4000)
    assert out == msgs and not report.failed_open


@pytest.mark.parametrize("parallel", [1, 2, 3])
@pytest.mark.parametrize("budget", [1500, 3000, 6000])
def test_reasoning_leaves_with_its_calls(parallel, budget):
    msgs = session(responses_step, parallel=parallel)
    mc = MessageCurator(token_budget=budget)
    for k in range(1, len(msgs) + 1):
        out, _ = mc.curate(msgs[:k])
        complete = k == 1 or (k - 1) % (1 + 2 * parallel) == 0
        if complete:
            check_items(out)
    assert len(out) < len(msgs) / 2


def test_reasoning_leaves_with_its_message():
    msgs = [{"role": "user", "content": "Help me plan."}]
    for i in range(60):
        msgs += [{"type": "reasoning", "id": f"rs{i}", "summary": []},
                 {"type": "message", "id": f"msg{i}", "role": "assistant", "status": "completed",
                  "content": [{"type": "output_text", "text": f"Step {i}: the code is KX-{i}. {BIG}", "annotations": []}]},
                 {"role": "user", "content": f"and what comes after step {i}?"}]
    ap = MessageCurator(token_budget=4000)
    out, report = ap.curate(msgs)
    assert not report.over_budget
    for k, m in enumerate(out):
        if m.get("type") == "reasoning":
            assert out[k + 1].get("id") == "msg" + m["id"][2:]
        if m.get("type") == "message":
            assert out[k - 1].get("id") == "rs" + m["id"][3:]
    assert any("KX-3." in r.content for r in ap.curator.archive.search(ap.curator.session_id, "KX-3"))


def test_items_the_api_needs_later_never_leave():
    keep = [{"type": "compaction", "id": "cmp_1", "encrypted_content": "gAAAA"},
            {"type": "mcp_list_tools", "id": "ml_1", "server_label": "s", "tools": []}]
    msgs = [{"role": "user", "content": "Audit."}, *keep, *session(responses_step)[1:]]
    out, _ = curate_messages(msgs, token_budget=3000)
    assert all(k in out for k in keep)


def test_restored_evidence_does_not_split_an_answer():
    """A question can arrive while a call is still running."""
    msgs = [*session(responses_step, obj=dict), *responses_step(99, obj=dict)[:2],
            {"role": "user", "content": "What was in batch 3?"}]
    out, report = curate_messages(msgs, token_budget=3000)
    assert report.re_admitted
    at = next(k for k, m in enumerate(out) if m.get("id") == "rs99")
    assert out[at + 1].get("call_id") == "c99-0"


def test_generated_images_are_not_counted_as_text():
    item = {"type": "image_generation_call", "id": "ig_1", "status": "completed", "result": "A" * 400_000}
    _, report = curate_messages([{"role": "user", "content": "draw"}, item], token_budget=8000)
    assert report.output_tokens < 2500


def test_groups_survive_a_checkpoint():
    from aperture_lite.adapters import from_messages

    ap = Curator(token_budget=3000)
    from_messages(session(responses_step, n=5), ap)
    ap = Curator.from_json(ap.to_json())
    for i in range(5, 40):
        from_messages(responses_step(i), ap)
        ap.prepare()
    check_items(ap.context_messages())


def test_the_validator_knows_responses_pairs():
    good = session(responses_step, n=2, obj=dict)
    assert validate_messages(good)["ok"]
    assert not validate_messages([m for m in good if m.get("call_id") != "c1-0" or m["type"] != "function_call"])["ok"]
    assert validate_messages([{"type": "web_search_call", "id": "w"}])["ok"]


def test_through_the_real_sdk_types():
    chat = pytest.importorskip("openai.types.chat")
    responses = pytest.importorskip("openai.types.responses")
    anthropic = pytest.importorskip("anthropic.types")
    msg = chat.ChatCompletionMessage.model_validate(
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c", "type": "function", "function": {"name": "read", "arguments": "{}"}}]})
    sent = []

    class Client:
        class chat:
            class completions:
                create = staticmethod(lambda **k: sent.append(k["messages"]))

        class responses:
            create = staticmethod(lambda **k: sent.append(k["input"]))

    client = wrap_openai(Client, token_budget=4000)
    client.chat.completions.create(model="x", messages=[
        {"role": "user", "content": "hi"}, msg, {"role": "tool", "tool_call_id": "c", "content": "ok"}])
    assert sent[-1][1]["tool_calls"][0]["id"] == "c" and not client.aperture.last_report.failed_open
    items = [responses.ResponseReasoningItem(id="rs", summary=[], type="reasoning"),
             responses.ResponseFunctionToolCall(call_id="c", id="fc", name="read", arguments="{}", type="function_call")]
    client.responses.create(model="x", input=[
        {"role": "user", "content": "hi"}, *items, {"type": "function_call_output", "call_id": "c", "output": "ok"}])
    assert sent[-1][1] == {"id": "rs", "summary": [], "type": "reasoning"}
    assert sent[-1][2]["call_id"] == "c" and not client.aperture.last_report.failed_open
    block = anthropic.ToolUseBlock(type="tool_use", id="t", name="read", input={"b": 1})
    out, _ = curate_messages([{"role": "user", "content": "hi"}, {"role": "assistant", "content": [block]},
                              {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "ok"}]}])
    assert out[1]["content"] == [{"type": "tool_use", "id": "t", "name": "read", "input": {"b": 1}}]

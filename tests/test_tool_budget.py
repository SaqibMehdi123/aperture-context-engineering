"""v0.14: tool definitions count against the token budget."""

import pytest

from aperture_lite import (Curator, MessageCurator, curate_messages, estimate_tokens, langgraph_pre_model_hook,
                           wrap_anthropic, wrap_openai)
from test_rules import session

TOOLS = [{"type": "function", "function": {"name": f"t{i}", "description": "a long description " * 20,
                                           "parameters": {"type": "object", "properties": {}}}} for i in range(12)]


class Echo:
    """Stands in for any SDK resource: returns the kwargs it was called with."""

    def __init__(self):
        self.chat = self.completions = self.responses = self.messages = self

    def create(self, **kwargs):
        return kwargs


def test_messages_and_tools_together_stay_within_the_budget():
    msgs = session()
    for n in range(20, len(msgs), 7):
        _, rep = curate_messages(msgs[:n], token_budget=4000, tools=TOOLS, fail_open=False)
        assert 1000 < rep.tool_tokens < 2000
        assert rep.output_tokens + rep.tool_tokens <= 4000 and not rep.over_budget


def test_tools_larger_than_the_budget_are_reported_and_the_conversation_is_kept():
    msgs = session()
    out, rep = curate_messages(msgs, token_budget=1000, tools=TOOLS, fail_open=False)
    assert rep.over_budget
    assert out[0] == msgs[0] and out[-1] == msgs[-1], "the task and the question are still sent"


def test_no_tools_changes_nothing():
    msgs = session()
    for empty in (None, [], object()):  # object(): an SDK's NOT_GIVEN
        out, rep = curate_messages(msgs, token_budget=4000, tools=empty)
        assert (out, rep.tool_tokens) == (curate_messages(msgs, token_budget=4000)[0], 0)


@pytest.mark.parametrize("wrap,call,key", [
    (wrap_openai, lambda c, **kw: c.chat.completions.create(**kw), "messages"),
    (wrap_openai, lambda c, **kw: c.responses.create(**kw), "input"),
    (wrap_anthropic, lambda c, **kw: c.messages.create(**kw), "messages"),
])
def test_client_wrappers_count_tools_and_send_them_unchanged(wrap, call, key):
    client = wrap(Echo(), token_budget=900)
    sent = call(client, **{key: [{"role": "user", "content": "hi"}]}, tools=TOOLS)
    assert sent["tools"] is TOOLS
    assert client.aperture.last_report.tool_tokens > 1000 and client.aperture.last_report.over_budget


def test_responses_instructions_count_too():
    client = wrap_openai(Echo(), token_budget=900)
    text = "Follow the style guide. " * 50
    client.responses.create(input=[{"role": "user", "content": "hi"}], instructions=text)
    assert client.aperture.last_report.tool_tokens >= estimate_tokens(text)


def test_langgraph_hook_counts_the_tools_it_is_given():
    def lookup(order_id: str) -> str:
        """Look up an order."""

    hook = langgraph_pre_model_hook(token_budget=4000, tools=[*TOOLS, lookup])
    hook({"messages": session()})
    assert hook.last_report.tool_tokens > 1000 and not hook.last_report.over_budget


def test_langchain_middleware_counts_the_request_tools():
    pytest.importorskip("langchain.agents.middleware")
    from types import SimpleNamespace

    from aperture_lite import aperture_middleware

    mw = aperture_middleware(token_budget=4000)
    request = SimpleNamespace(messages=session(), system_prompt="Be brief.", tools=TOOLS)
    request.override = lambda **kw: kw
    mw.wrap_model_call(request, lambda r: r)
    assert mw.last_report.tool_tokens > 1000 and not mw.last_report.over_budget


def test_incremental_replay_and_checkpoint_agree():
    msgs = session()
    mc = MessageCurator(token_budget=4000, fail_open=False)
    for n in range(1, len(msgs) + 1):
        out, rep = mc.curate(msgs[:n], tools=TOOLS)
    assert out == curate_messages(msgs, token_budget=4000, tools=TOOLS)[0]
    ap = Curator.from_json(mc.curator.to_json())
    assert ap.tool_tokens == rep.tool_tokens
    assert ap.window.token_budget == 4000 - rep.tool_tokens


def test_adding_tools_later_is_noticed_without_new_messages():
    msgs = [{"role": "user", "content": "hi"}]
    mc = MessageCurator(token_budget=900)
    assert not mc.curate(msgs)[1].over_budget
    assert mc.curate(msgs, tools=TOOLS)[1].over_budget


def test_larger_tools_compact_a_session_that_no_longer_fits():
    msgs = session()
    mc = MessageCurator(token_budget=4000, fail_open=False)
    n = next(n for n in range(1, len(msgs)) if mc.curate(msgs[:n])[1].output_tokens > 2700)
    out, rep = mc.curate(msgs[:n], tools=TOOLS)  # a retry: same messages, now with tools
    assert rep.output_tokens + rep.tool_tokens <= 4000 and not rep.over_budget
    assert out[0] == msgs[0]
    assert mc.curate(msgs[:n], tools=TOOLS)[0] == out, "and then stays stable"


def test_a_bedrock_tool_config_counts():
    _, rep = curate_messages([{"role": "user", "content": "hi"}], tools={"tools": TOOLS})
    assert rep.tool_tokens > 1000


def test_a_budget_changed_later_applies():
    ap = Curator(session_id="s", token_budget=100_000, user_turn_share=0)
    ap.ingest("the task")
    for i in range(40):
        ap.ingest(f"result {i}: " + f"row{i} value " * 60, role="tool")
    ap.prepare()
    ap.token_budget = 2000
    assert ap.prepare().window_tokens <= 2000

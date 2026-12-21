"""One retry at a lower budget after a context-overflow error (roadmap item).

The token estimate can be low (logs and compact JSON count up to 1.8x more),
so a budget set close to the model's limit can still be rejected. The
wrappers now curate again at a smaller budget, retry once, and keep that
budget for the rest of the conversation."""

import asyncio
import json

import pytest
from sdk_http import http_module

from aperture_lite import wrap_anthropic, wrap_openai

OPENAI_OVERFLOW = {"error": {
    "message": "This model's maximum context length is 2000 tokens. However, your messages resulted in "
               "2600 tokens. Please reduce the length of the messages.",
    "type": "invalid_request_error", "param": "messages", "code": "context_length_exceeded"}}
ANTHROPIC_OVERFLOW = {"type": "error", "error": {
    "type": "invalid_request_error", "message": "prompt is too long: 2600 tokens > 2000 maximum"}}


def history(calls: int = 30):
    msgs = [{"role": "user", "content": "Audit the nightly logs. Never restart prod-db."}]
    for i in range(calls):
        msgs += [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": f"c{i}", "type": "function", "function": {"name": "read_log", "arguments": json.dumps({"n": i})}}]},
            {"role": "tool", "tool_call_id": f"c{i}", "content": f"batch {i}: " + "worker heartbeat ok. " * 30},
        ]
    msgs.append({"role": "user", "content": "Summarize what you found."})
    return msgs


def anthropic_history(calls: int = 30):
    msgs = [{"role": "user", "content": "Audit the nightly logs. Never restart prod-db."}]
    for i in range(calls):
        msgs += [
            {"role": "assistant", "content": [{"type": "tool_use", "id": f"c{i}", "name": "read_log", "input": {"n": i}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"c{i}",
                                          "content": f"batch {i}: " + "worker heartbeat ok. " * 30}]},
        ]
    msgs.append({"role": "user", "content": "Summarize what you found."})
    return msgs


def size(body, key="messages"):
    return len(json.dumps(body[key]))


def mock(sdk, *replies, is_async=False):
    """An HTTP client for `sdk` that answers with (status, body) pairs and keeps the requests."""
    httpx = http_module(sdk)
    sent, left = [], list(replies)

    def handler(request):
        sent.append(json.loads(request.content))
        status, body = left.pop(0)
        return httpx.Response(status, json=body)
    transport = httpx.MockTransport(handler)
    return (httpx.AsyncClient(transport=transport) if is_async else httpx.Client(transport=transport)), sent


def chat_reply(text="done"):
    return {"id": "x", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}]}


def test_openai_overflow_is_retried_once_at_a_lower_budget():
    openai = pytest.importorskip("openai")
    http, sent = mock(openai, (400, OPENAI_OVERFLOW), (200, chat_reply()), (200, chat_reply()))
    client = wrap_openai(openai.OpenAI(api_key="test", http_client=http, max_retries=0), token_budget=8000)
    assert client.chat.completions.create(model="m", messages=history()).choices[0].message.content == "done"
    assert len(sent) == 2 and size(sent[1]) < size(sent[0])
    [overflow] = client.aperture.overflows
    assert overflow["budget_after"] < overflow["budget_before"] == 8000
    assert "Never restart prod-db" in json.dumps(sent[1]["messages"]), "the rule survives the retry"
    # the next call keeps the lower budget instead of failing again
    client.chat.completions.create(model="m", messages=history(31))
    assert size(sent[2]) < size(sent[0]) and len(client.aperture.overflows) == 1


def test_anthropic_overflow_is_retried_once_at_a_lower_budget():
    anthropic = pytest.importorskip("anthropic")
    reply = {"id": "x", "type": "message", "role": "assistant", "model": "m", "content": [{"type": "text", "text": "ok"}],
             "stop_reason": "end_turn", "stop_sequence": None, "usage": {"input_tokens": 5, "output_tokens": 5}}
    http, sent = mock(anthropic, (400, ANTHROPIC_OVERFLOW), (200, reply))
    client = wrap_anthropic(anthropic.Anthropic(api_key="test", http_client=http, max_retries=0), token_budget=8000)
    out = client.messages.create(model="m", max_tokens=99, system="Be brief.", messages=anthropic_history())
    assert out.content[0].text == "ok" and len(sent) == 2 and size(sent[1]) < size(sent[0])
    assert sent[1]["system"] == "Be brief."


def test_async_clients_retry_too():
    openai = pytest.importorskip("openai")
    http, sent = mock(openai, (400, OPENAI_OVERFLOW), (200, chat_reply()), is_async=True)
    client = wrap_openai(openai.AsyncOpenAI(api_key="test", http_client=http, max_retries=0), token_budget=8000)
    reply = asyncio.run(client.chat.completions.create(model="m", messages=history()))
    assert reply.choices[0].message.content == "done" and len(sent) == 2 and size(sent[1]) < size(sent[0])


@pytest.mark.parametrize("status,body", [
    (400, {"error": {"message": "Invalid value for 'temperature'.", "type": "invalid_request_error", "code": None}}),
    (429, {"error": {"message": "Rate limit reached for tokens per min (TPM): Limit 30000, Used 29000.",
                     "type": "tokens", "code": "rate_limit_exceeded"}}),
])
def test_other_errors_are_not_retried(status, body):
    openai = pytest.importorskip("openai")
    http, sent = mock(openai, (status, body))
    client = wrap_openai(openai.OpenAI(api_key="test", http_client=http, max_retries=0), token_budget=8000)
    with pytest.raises(openai.APIStatusError):
        client.chat.completions.create(model="m", messages=history())
    assert len(sent) == 1 and not client.aperture.overflows


def test_a_second_overflow_is_raised():
    openai = pytest.importorskip("openai")
    http, sent = mock(openai, (400, OPENAI_OVERFLOW), (400, OPENAI_OVERFLOW))
    client = wrap_openai(openai.OpenAI(api_key="test", http_client=http, max_retries=0), token_budget=8000)
    with pytest.raises(openai.BadRequestError):
        client.chat.completions.create(model="m", messages=history())
    assert len(sent) == 2


class TooLong(Exception):
    """Duck-typed like an SDK error: no SDK needed."""
    status_code = 400


class FakeCompletions:
    def __init__(self):
        self.sent = []

    def create(self, **kwargs):
        self.sent.append(kwargs["messages"])
        if len(self.sent) == 1:
            raise TooLong("Input is too long for requested model.")
        return "ok"


class FakeClient:
    def __init__(self):
        self.chat = type("Chat", (), {})()
        self.chat.completions = FakeCompletions()


def test_without_any_sdk():
    fake = FakeClient()
    client = wrap_openai(fake, token_budget=8000)
    assert client.chat.completions.create(model="m", messages=history()) == "ok"
    first, second = fake.chat.completions.sent
    assert len(json.dumps(second)) < len(json.dumps(first))
    assert client.aperture.overflows[0]["budget_after"] < 8000


@pytest.mark.parametrize("message,scale", [
    ("prompt is too long: 2600 tokens > 2000 maximum", 0.9 * 2000 / 2600),
    ("This model's maximum context length is 8192 tokens. However, you requested 9000 tokens "
     "(7000 in the messages, 2000 in the completion).", 0.9 * 6192 / 7000),
    ("The input token count (40000) exceeds the maximum number of tokens allowed (32768).", 0.9 * 32768 / 40000),
    ("Input is too long for requested model.", 0.7),
    ("litellm.ContextWindowExceededError: too long", 0.7),
])
def test_overflow_messages_and_their_scale(message, scale):
    from aperture_lite.integrations import _overflow_scale
    assert _overflow_scale(TooLong(message)) == pytest.approx(scale)


@pytest.mark.parametrize("message", ["Invalid API key", "Rate limit reached for tokens per min", "Internal error"])
def test_other_messages_are_not_overflows(message):
    from aperture_lite.integrations import _overflow_scale
    assert _overflow_scale(TooLong(message)) is None


def _overflowing_agent(mw, fail_at=20):
    """A LangChain agent whose model rejects call `fail_at` once as too long."""
    pytest.importorskip("langchain.agents.middleware")
    from langchain.agents import create_agent
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langchain_core.tools import tool

    seen: list = []

    class Scripted(GenericFakeChatModel):
        def bind_tools(self, tools, **kw):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kw):
            seen.append(messages)
            if len(seen) == fail_at:
                raise TooLong("prompt is too long: 2600 tokens > 2000 maximum")
            if len(seen) < fail_at:
                msg = AIMessage("", tool_calls=[{"name": "read_log", "args": {"n": len(seen)}, "id": f"c{len(seen)}"}])
            else:
                text = json.dumps([m.content for m in messages], default=str)
                msg = AIMessage("rule kept" if "Never restart prod-db" in text else "rule lost")
            return ChatResult(generations=[ChatGeneration(message=msg)])

    @tool
    def read_log(n: int) -> str:
        """Read a log batch."""
        return f"batch {n}: " + "worker heartbeat ok. " * 30

    return create_agent(Scripted(messages=iter([])), [read_log], middleware=[mw]), seen


def test_langchain_middleware_retries_once():
    pytest.importorskip("langchain.agents.middleware")
    from aperture_lite import aperture_middleware
    mw = aperture_middleware(token_budget=8000)
    agent, seen = _overflowing_agent(mw)
    out = agent.invoke({"messages": [{"role": "user", "content": "Audit the nightly logs. Never restart prod-db."}]})
    assert out["messages"][-1].content == "rule kept"
    failed, retried = seen[19], seen[20]
    assert len(json.dumps([m.content for m in retried], default=str)) < \
        len(json.dumps([m.content for m in failed], default=str))
    assert len(mw.overflows) == 1 and mw.overflows[0]["budget_after"] < 8000


def test_langchain_middleware_retries_once_async():
    pytest.importorskip("langchain.agents.middleware")
    from aperture_lite import aperture_middleware
    mw = aperture_middleware(token_budget=8000)
    agent, seen = _overflowing_agent(mw)
    out = asyncio.run(agent.ainvoke(
        {"messages": [{"role": "user", "content": "Audit the nightly logs. Never restart prod-db."}]}))
    assert out["messages"][-1].content == "rule kept"
    assert len(seen) == 21 and len(mw.overflows) == 1

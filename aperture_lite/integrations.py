"""aperture_lite.integrations -- one-line client wrappers (v0.10).

Wrap an existing SDK client and every chat call is curated before it is
sent. No dependency on any SDK: the wrappers are duck-typed proxies, so
they work with sync and async clients alike (curation happens before the
call; whatever the SDK returns - a response, a stream, a coroutine - is
passed straight back).

    from openai import OpenAI
    from aperture_lite import wrap_openai

    client = wrap_openai(OpenAI(), token_budget=24_000, taint_all_tool_output=True)
    client.chat.completions.create(model=..., messages=messages)   # curated
    client.aperture.last_report.savings_frac                        # what happened

    from anthropic import Anthropic
    from aperture_lite import wrap_anthropic

    client = wrap_anthropic(Anthropic(), token_budget=24_000)
    client.messages.create(model=..., system=SYSTEM, messages=messages, max_tokens=1024)

What is wrapped: OpenAI `chat.completions.create` and `responses.create`
(list inputs); Anthropic `messages.create` and `messages.stream`.
Everything else is forwarded untouched. Anthropic's `system=` parameter is
sent exactly as you passed it (cache_control blocks intact); its text is
only counted against the budget. So are tool definitions (`tools=`) and the
Responses API's `instructions=`.

Archive recall: `archive_tool=True` also lets the model search what was
removed. The wrapper offers it an `archive_search` tool and answers those
calls itself, with extra requests that your code never sees. See
`ApertureHandle.recalls`.

State: each wrapper owns one `MessageCurator`. Reusing one wrapped client
for many interleaved conversations stays correct (a history that is not an
extension of the last one triggers a full replay) but loses the
incremental speed-up - wrap one client per conversation, or pass your own
`curator=` per conversation via `client.aperture.use(curator)`.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import logging
import re
from typing import Any, Callable, Generator, Iterator

from aperture_lite.adapters import CurationReport, MessageCurator, _msg_digest, _not_thinking, _thinking_marks
from aperture_lite.emit import _sys_text, split_system
from aperture_lite import engine
from aperture_lite.engine import SPAN_TOOL_RESULT, Curator, Span
from aperture_lite.tools import ARCHIVE_SEARCH_TOOL, anthropic_tool_schema, bind_tools

__all__ = ["wrap_openai", "wrap_anthropic", "ApertureHandle", "langgraph_pre_model_hook",
           "aperture_middleware", "openai_agents_filter", "claude_agent_archive"]


class ApertureHandle:
    """`client.aperture`: the curator behind a wrapped client and its last report."""

    def __init__(self, curator: MessageCurator, archive_tool: bool = False) -> None:
        self.curator = curator
        self.last_report: CurationReport | None = None
        self.calls = 0
        self.archive_tool = archive_tool
        # archive_search calls answered during the last request, each with its
        # arguments, the result's tokens, and the `usage` of the response that
        # asked: those tokens are billed but not in the response you get
        self.recalls: list[dict[str, Any]] = []
        # requests the provider rejected as too long, each retried once at a
        # lower budget that the rest of the conversation keeps
        self.overflows: list[dict[str, Any]] = []

    def use(self, curator: MessageCurator) -> None:
        """Switch to another conversation's MessageCurator."""
        self.curator = curator

    def curate(self, messages: list[dict[str, Any]], tools: Any = None) -> list[dict[str, Any]]:
        curated, report = self.curator.curate(messages, tools=tools)
        self.last_report = report
        self.calls += 1
        self.recalls = []
        return curated

    def _search(self, arguments: Any, usage: Any) -> str:
        """Answer one archive_search call within what the budget has left."""
        ap = self.curator.curator
        used = ap.window.total_tokens() + ap.tool_tokens + sum(r["tokens"] for r in self.recalls)
        room = ap.token_budget - used
        if room < 200:
            text = "No room left in the context budget for archived content. Answer with what you have."
        else:
            try:  # half, so that a second search still has room
                text = bind_tools(ap)[1]("archive_search", arguments, max_tokens=max(200, room // 2))
            except Exception as exc:  # noqa: BLE001 - a failed search must not fail the request
                text = f"The archive search failed ({type(exc).__name__}). Answer with what you have."
        self.recalls.append({"arguments": arguments, "tokens": engine.estimate_tokens(text), "usage": usage})
        return text


def _sent_beside(kwargs: dict[str, Any]) -> list[Any]:
    """What a call sends next to its messages: tool definitions, legacy
    `functions`, and Responses `instructions`. SDK sentinels are skipped."""
    out: list[Any] = []
    for key in ("tools", "functions"):
        if isinstance(kwargs.get(key), (list, tuple)):
            out.extend(kwargs[key])
    if isinstance(kwargs.get("instructions"), str) and kwargs["instructions"]:
        out.append(kwargs["instructions"])
    return out


class _Forward:
    """Attribute-forwarding proxy base."""

    def __init__(self, target: Any, handle: ApertureHandle) -> None:
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_handle", handle)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target, name)

    def __repr__(self) -> str:
        return f"<aperture-wrapped {self._target!r}>"


# -- context-overflow errors: one retry at a lower budget ----------------------
# What providers say when the request is longer than the model takes (the
# estimate can be low: logs and compact JSON count up to 1.8x more tokens).
_OVERFLOW_RE = re.compile(
    r"context_length_exceeded|maximum context length|prompt is too long|input is too long"
    r"|exceeds? the (?:model's )?context window|input token count|contextwindowexceeded"
    r"|request contains \(?\d+\)? tokens",
    re.IGNORECASE,
)
# (tokens sent, the limit), and for OpenAI the part asked for the answer
_OVERFLOW_SIZES = (
    re.compile(r"prompt is too long: (?P<sent>\d+) tokens > (?P<limit>\d+)", re.IGNORECASE),
    re.compile(r"maximum context length is (?P<limit>\d+) tokens.*?(?:resulted in|requested) (?P<sent>\d+) tokens"
               r"(?: \((?P<input>\d+) in the messages, (?P<output>\d+) in the completion\))?",
               re.IGNORECASE | re.DOTALL),
    re.compile(r"input token count \((?P<sent>\d+)\) exceeds the maximum number of tokens allowed \((?P<limit>\d+)\)",
               re.IGNORECASE),
)
_OVERFLOW_UNKNOWN_SCALE = 0.7  # when the error gives no sizes


def _overflow_scale(exc: BaseException) -> float | None:
    """How much the input must shrink after `exc`, or None when it is not a
    context-overflow error (a rate limit also talks about tokens)."""
    if _get(exc, "status_code") == 429:
        return None
    text = f"{type(exc).__name__}: {exc}"
    if not _OVERFLOW_RE.search(text):
        return None
    for pattern in _OVERFLOW_SIZES:
        m = pattern.search(text)
        if m:
            size = m.groupdict()
            sent, limit = int(size.get("input") or size["sent"]), int(size["limit"]) - int(size.get("output") or 0)
            if sent > 0 and limit > 0:
                return max(0.3, min(0.9, 0.9 * limit / sent))
    return _OVERFLOW_UNKNOWN_SCALE


def _lower_budget(mc: MessageCurator, exc: BaseException, overflows: list[dict[str, Any]]) -> bool:
    """After a context-overflow error, lower the budget for this conversation
    and return True; for any other error return False."""
    scale = _overflow_scale(exc)
    ap = mc.curator
    if scale is None or ap.token_budget <= _MIN_BUDGET:
        return False
    sent = ap.window.total_tokens() + ap.tool_tokens
    budget = max(_MIN_BUDGET, min(ap.token_budget - 1, int(sent * scale)))
    overflows.append({"error": str(exc)[:300], "budget_before": ap.token_budget, "budget_after": budget})
    logging.getLogger("aperture_lite").warning(
        "the provider rejected the request as too long; retrying once with token_budget=%d", budget)
    ap.token_budget = budget
    mc._cfg["token_budget"] = budget  # noqa: SLF001 - kept after a replay too
    return True


_MIN_BUDGET = 256


def _retry_overflow(handle: ApertureHandle, send: Callable[[], Any]) -> Any:
    """`send()`, and once more at a lower budget if the provider says the
    request was too long. Works for sync and async clients."""
    try:
        result = send()
    except Exception as exc:  # noqa: BLE001 - re-raised unless it is an overflow
        if not _lower_budget(handle.curator, exc, handle.overflows):
            raise
        return send()
    if inspect.isawaitable(result):
        return _retry_overflow_async(handle, result, send)
    return result


async def _retry_overflow_async(handle: ApertureHandle, pending: Any, send: Callable[[], Any]) -> Any:
    try:
        return await pending
    except Exception as exc:  # noqa: BLE001 - re-raised unless it is an overflow
        if not _lower_budget(handle.curator, exc, handle.overflows):
            raise
        result = send()
        return await result if inspect.isawaitable(result) else result


# -- archive_tool=True: answering archive_search calls -------------------------
_MAX_RECALL_ROUNDS = 3
_NOT_RUN = ("Not run: archive_search had to be answered first. "
            "If you still need this call, make it again now.")


def _get(obj: Any, key: str, default: Any = None) -> Any:
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


class _ChatShape:
    """How one API spells tools, tool calls and tool results."""

    key = "messages"
    tool: dict[str, Any] = ARCHIVE_SEARCH_TOOL
    no_tools: Any = "none"

    @staticmethod
    def supports(kwargs: dict[str, Any]) -> bool:
        return kwargs.get("n") in (None, 1)

    @staticmethod
    def with_tools(kwargs: dict[str, Any], tools: list[Any]) -> dict[str, Any]:
        return {**kwargs, "tools": tools}

    @staticmethod
    def tool_name(tool: Any) -> Any:
        return _get(_get(tool, "function"), "name")

    @staticmethod
    def calls(response: Any) -> list[tuple[str, str, Any]]:
        """(id, name, arguments) of every tool call in a finished response."""
        choice = (_get(response, "choices") or [None])[0]
        if choice is None or _get(choice, "finish_reason") == "length":
            return []
        return [(_get(c, "id"), _get(_get(c, "function"), "name"), _get(_get(c, "function"), "arguments"))
                for c in _get(_get(choice, "message"), "tool_calls") or []]

    @staticmethod
    def exchange(response: Any, results: dict[str, str]) -> list[Any]:
        """The response and its tool results, as input for the next request."""
        return [_get(_get(response, "choices")[0], "message"),
                *({"role": "tool", "tool_call_id": i, "content": text} for i, text in results.items())]


class _ResponsesShape(_ChatShape):
    key = "input"
    tool = {"type": "function", **ARCHIVE_SEARCH_TOOL["function"]}

    @staticmethod
    def supports(kwargs: dict[str, Any]) -> bool:
        # a stored conversation already holds the items we would send again, and
        # unstored reasoning can only be sent back when it is included encrypted
        return not kwargs.get("conversation") and not kwargs.get("background") and (
            kwargs.get("store") is not False or "reasoning.encrypted_content" in (kwargs.get("include") or ()))

    @staticmethod
    def tool_name(tool: Any) -> Any:
        return _get(tool, "name")

    @staticmethod
    def calls(response: Any) -> list[tuple[str, str, Any]]:
        if _get(response, "status") == "incomplete":
            return []
        return [(_get(o, "call_id"), _get(o, "name"), _get(o, "arguments"))
                for o in _get(response, "output") or [] if _get(o, "type") == "function_call"]

    @staticmethod
    def exchange(response: Any, results: dict[str, str]) -> list[Any]:
        return [*_get(response, "output"),
                *({"type": "function_call_output", "call_id": i, "output": text} for i, text in results.items())]


class _AnthropicShape(_ChatShape):
    tool = anthropic_tool_schema()
    no_tools = {"type": "none"}

    @staticmethod
    def with_tools(kwargs: dict[str, Any], tools: list[Any]) -> dict[str, Any]:
        # other tools make every thinking block so far invalid
        return {**kwargs, "tools": tools, "messages": [
            {**m, "content": _not_thinking(m["content"])} if m["role"] == "assistant" and isinstance(m["content"], list)
            else m for m in kwargs["messages"]]}

    @staticmethod
    def supports(kwargs: dict[str, Any]) -> bool:
        return True

    @staticmethod
    def tool_name(tool: Any) -> Any:
        return _get(tool, "name")

    @staticmethod
    def calls(response: Any) -> list[tuple[str, str, Any]]:
        if _get(response, "stop_reason") != "tool_use":
            return []
        return [(_get(b, "id"), _get(b, "name"), _get(b, "input"))
                for b in _get(response, "content") or [] if _get(b, "type") == "tool_use"]

    @staticmethod
    def exchange(response: Any, results: dict[str, str]) -> list[Any]:
        return [{"role": "assistant", "content": _get(response, "content")},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": i, "content": text} for i, text in results.items()]}]


def _offers_search(handle: ApertureHandle, shape: type[_ChatShape], kwargs: dict[str, Any]) -> bool:
    """Not for streams (the answer is already on its way to the caller when a
    tool call shows up), nor when the caller handles archive_search."""
    tools = kwargs.get("tools")
    return (handle.archive_tool and not kwargs.get("stream") and shape.supports(kwargs)
            and not any(shape.tool_name(t) == "archive_search" for t in (tools if isinstance(tools, (list, tuple)) else ())))


def _with_search(shape: type[_ChatShape], kwargs: dict[str, Any]) -> dict[str, Any]:
    tools = kwargs.get("tools")
    return {**kwargs, "tools": [*(tools if isinstance(tools, (list, tuple)) else ()), shape.tool]}


def _answer_searches(
    handle: ApertureHandle, shape: type[_ChatShape], kwargs: dict[str, Any]
) -> Generator[dict[str, Any], Any, Any]:
    """Yields the arguments of each request, is sent its response, and returns
    the first response that does not ask for archive_search."""
    response = yield kwargs
    for round_ in range(1, _MAX_RECALL_ROUNDS + 1):
        calls = shape.calls(response)
        if not any(name == "archive_search" for _, name, _ in calls):
            break
        usage = _get(response, "usage")
        results = {}
        for call_id, name, arguments in calls:
            results[call_id] = handle._search(arguments, usage) if name == "archive_search" else _NOT_RUN
        kwargs = {**kwargs, shape.key: [*kwargs[shape.key], *shape.exchange(response, results)]}
        if round_ == _MAX_RECALL_ROUNDS:  # enough: the next response is the caller's
            others = [t for t in kwargs["tools"] if t is not shape.tool]
            kwargs = shape.with_tools(kwargs, others) if others else {**kwargs, "tool_choice": shape.no_tools}
        response = yield kwargs
        # written after calls that the caller's history does not have
        handle.curator._stale_thinking.update(_thinking_marks(_get(response, "content")))
    return response


def _send(create: Callable[..., Any], args: tuple, steps: Generator[dict[str, Any], Any, Any]) -> Any:
    """Run `_answer_searches` against a sync or an async client."""
    result = create(*args, **next(steps))
    if inspect.isawaitable(result):
        return _send_async(create, args, steps, result)
    while True:
        try:
            kwargs = steps.send(result)
        except StopIteration as done:
            return done.value
        result = create(*args, **kwargs)


async def _send_async(create: Callable[..., Any], args: tuple, steps: Generator, pending: Any) -> Any:
    while True:
        result = await pending
        try:
            kwargs = steps.send(result)
        except StopIteration as done:
            return done.value
        pending = create(*args, **kwargs)


# -- OpenAI ------------------------------------------------------------------
class _OpenAICompletions(_Forward):
    _shape: type[_ChatShape] = _ChatShape

    def create(self, *args: Any, **kwargs: Any) -> Any:
        handle, shape = self._handle, self._shape
        items = kwargs.get(shape.key)
        if not (isinstance(items, list) and items):
            return self._target.create(*args, **kwargs)

        def send() -> Any:
            search = _offers_search(handle, shape, kwargs)
            sent = _with_search(shape, kwargs) if search else dict(kwargs)
            sent[shape.key] = handle.curate(items, _sent_beside(sent))
            if search:
                return _send(self._target.create, args, _answer_searches(handle, shape, sent))
            return self._target.create(*args, **sent)

        return _retry_overflow(handle, send)


class _OpenAIChat(_Forward):
    @property
    def completions(self) -> _OpenAICompletions:
        return _OpenAICompletions(self._target.completions, self._handle)


class _OpenAIResponses(_OpenAICompletions):
    _shape = _ResponsesShape


class _OpenAIClient(_Forward):
    @property
    def aperture(self) -> ApertureHandle:
        return self._handle

    @property
    def chat(self) -> _OpenAIChat:
        return _OpenAIChat(self._target.chat, self._handle)

    @property
    def responses(self) -> _OpenAIResponses:
        return _OpenAIResponses(self._target.responses, self._handle)


def wrap_openai(client: Any, *, curator: MessageCurator | None = None, archive_tool: bool = False,
                **options: Any) -> Any:
    """Wrap an OpenAI (or any OpenAI-compatible) client: `chat.completions.create`
    and `responses.create` curate their message list first. `options` are
    `MessageCurator` arguments (token_budget, protect_substrings, any Curator
    knob). Works for `OpenAI`, `AsyncOpenAI`, `AzureOpenAI` and compatible
    SDKs that share the shape (Groq, Together, DeepSeek, vLLM, Ollama's
    OpenAI endpoint, ...).

    `archive_tool=True` lets the model search what was removed. The wrapper
    answers those calls itself with up to 3 extra (billed) requests per call,
    listed in `client.aperture.recalls`. Streams are sent without the tool."""
    return _OpenAIClient(client, ApertureHandle(curator or MessageCurator(**options), archive_tool))


# -- Anthropic ---------------------------------------------------------------
class _AnthropicMessages(_Forward):
    def _curated_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        msgs = kwargs.get("messages")
        if not (isinstance(msgs, list) and msgs):
            return kwargs
        system = kwargs.get("system")
        sys_text = _sys_text(system) if system is not None else ""
        # the system text is counted against the budget (it is always sent)
        # but never rewritten: the caller's `system=` goes out verbatim
        head = [{"role": "system", "content": sys_text}] if sys_text else []
        curator = self._handle.curator
        keep = curator.keep_thinking
        curator.keep_thinking = keep or _get(kwargs.get("thinking"), "type") == "enabled"
        try:
            _, turns = split_system(self._handle.curate(head + list(msgs), _sent_beside(kwargs)))
        finally:
            curator.keep_thinking = keep
        return {**kwargs, "messages": turns}

    def create(self, *args: Any, **kwargs: Any) -> Any:
        def send() -> Any:
            if kwargs.get("messages") and _offers_search(self._handle, _AnthropicShape, kwargs):
                sent = self._curated_kwargs(_with_search(_AnthropicShape, kwargs))
                return _send(self._target.create, args, _answer_searches(self._handle, _AnthropicShape, sent))
            return self._target.create(*args, **self._curated_kwargs(kwargs))

        return _retry_overflow(self._handle, send)

    def stream(self, *args: Any, **kwargs: Any) -> Any:
        return self._target.stream(*args, **self._curated_kwargs(kwargs))


class _AnthropicClient(_Forward):
    @property
    def aperture(self) -> ApertureHandle:
        return self._handle

    @property
    def messages(self) -> _AnthropicMessages:
        return _AnthropicMessages(self._target.messages, self._handle)


def wrap_anthropic(client: Any, *, curator: MessageCurator | None = None, archive_tool: bool = False,
                   **options: Any) -> Any:
    """Wrap an Anthropic client (`Anthropic`, `AsyncAnthropic`, Bedrock/Vertex
    variants): `messages.create` and `messages.stream` curate `messages`
    first; `system=` is passed through unchanged. `archive_tool=True` lets the
    model search what was removed, as in `wrap_openai`; `messages.stream` is
    sent without the tool."""
    return _AnthropicClient(client, ApertureHandle(curator or MessageCurator(**options), archive_tool))


# -- LangGraph -----------------------------------------------------------------
_LC_ROLE = {"human": "user", "ai": "assistant", "system": "system", "tool": "tool"}


def _lc_to_dict(message: Any) -> dict[str, Any]:
    """LangChain message object (or dict) -> OpenAI-style dict, pairing intact."""
    if isinstance(message, dict):
        if "role" in message:
            return message
        mtype, content = message.get("type"), message.get("content", "")
        extra = message
    else:
        mtype, content = getattr(message, "type", None), getattr(message, "content", "")
        extra = None
    role = _LC_ROLE.get(str(mtype), "user")
    get = (lambda k, d=None: extra.get(k, d)) if extra is not None else (lambda k, d=None: getattr(message, k, d))
    out: dict[str, Any] = {"role": role, "content": content if content is not None else ""}
    if role == "assistant":
        calls = get("tool_calls") or []
        if calls:
            out["tool_calls"] = [{
                "id": c.get("id"), "type": "function",
                "function": {"name": c.get("name"),
                             "arguments": json.dumps(c.get("args") or {}, ensure_ascii=False)},
            } for c in calls]
            if out["content"] == "":
                out["content"] = None
    elif role == "tool":
        out["tool_call_id"] = get("tool_call_id")
        if get("name"):
            out["name"] = get("name")
    return out


def _lc_tools(tools: Any) -> list[Any]:
    """LangChain tools (objects, functions or dicts) -> the schemas sent."""
    out: list[Any] = []
    for t in tools or []:
        if not isinstance(t, dict):
            try:
                from langchain_core.utils.function_calling import convert_to_openai_tool
                t = convert_to_openai_tool(t)
            except Exception:  # noqa: BLE001 - an estimate must not break the call
                t = {"name": getattr(t, "name", ""), "description": getattr(t, "description", "")}
        out.append(t)
    return out


def _msg_key(d: dict[str, Any]) -> str:
    return json.dumps(d, sort_keys=True, ensure_ascii=False, default=str)


def _restore_messages(curated: list[dict[str, Any]], originals: list[Any],
                      dicts: list[dict[str, Any]], convert: Callable[[dict[str, Any]], Any]) -> list[Any]:
    """Curated OpenAI-style dicts -> the caller's own message objects.

    A message curation left unchanged is returned as the original object, so
    everything the dict form does not carry survives: `additional_kwargs`
    (where langchain-google-genai keeps Gemini 3 thought signatures, which the
    API requires back on every tool call), `response_metadata`, message ids.
    A changed assistant message keeps the original's provider fields, found by
    its tool-call ids; anything else curation produced is converted."""
    by_key: dict[str, list[int]] = {}
    by_call: dict[Any, int] = {}
    for k, d in enumerate(dicts):
        by_key.setdefault(_msg_key(d), []).append(k)
        for c in d.get("tool_calls") or []:
            by_call.setdefault(c.get("id"), k)
    out: list[Any] = []
    for c in curated:
        hits = by_key.get(_msg_key(c))
        if hits and hasattr(originals[hits[0]], "model_copy"):   # a LangChain message object
            out.append(originals[hits.pop(0)])
            continue
        new = convert(c)
        src = next((by_call[t.get("id")] for t in c.get("tool_calls") or [] if t.get("id") in by_call), None)
        if src is not None and hasattr(originals[src], "model_copy"):
            content = new.get("content") if isinstance(new, dict) else getattr(new, "content", "")
            new = originals[src].model_copy(update={"content": content if content is not None else ""})
        out.append(new)
    return out


def _thread_id(config: Any) -> str:
    """LangGraph RunnableConfig -> thread_id, without importing langgraph."""
    if not config:
        return "default"
    conf = config.get("configurable") if hasattr(config, "get") else getattr(config, "configurable", None)
    if not conf:
        return "default"
    tid = conf.get("thread_id") if hasattr(conf, "get") else getattr(conf, "thread_id", None)
    return str(tid) if tid else "default"


def _thread_curator(thread_id: str, options: dict[str, Any]) -> MessageCurator:
    """One thread's curator. An `archive` in `options` is shared by all
    threads, so each gets a session of its own in it."""
    if options.get("archive") is not None:
        prefix = options.get("session_id", "")
        options = {**options, "session_id": f"{prefix}:{thread_id}" if prefix else thread_id}
    return MessageCurator(**options)


def langgraph_pre_model_hook(*, max_threads: int = 1024, tools: Any = None, **options: Any) -> Callable[..., dict[str, Any]]:
    """A `pre_model_hook` for LangGraph's `create_react_agent` (or any node
    that feeds a model): curates the thread's messages before each model call.

        from langgraph.prebuilt import create_react_agent
        from aperture_lite import langgraph_pre_model_hook

        hook = langgraph_pre_model_hook(token_budget=24_000, taint_all_tool_output=True)
        agent = create_react_agent(model, tools, pre_model_hook=hook)
        agent.invoke({"messages": [...]}, {"configurable": {"thread_id": "t1"}})
        hook.last_report.savings_frac

    Returns `{"llm_input_messages": curated}`, so the graph's stored history
    is never rewritten - only what the model sees this call is curated.
    One incremental `MessageCurator` per `thread_id` (`hook.curator_for(tid)`);
    `options` are MessageCurator/Curator arguments. The hook does not see the
    agent's tools: pass `tools=` to count them in the budget. Tool calls and tool
    results keep their ids, so pairs stay valid. No langgraph/langchain
    import for duck-typed input, returned as OpenAI-style dicts. LangChain
    message objects come back as LangChain objects, the ones curation left
    unchanged exactly as they came, so provider fields such as Gemini thought
    signatures survive."""
    curators: dict[str, MessageCurator] = {}
    schemas = _lc_tools(tools)

    def curator_for(thread_id: str = "default") -> MessageCurator:
        if thread_id not in curators:
            if len(curators) >= max_threads:            # bounded memory: evict oldest thread
                curators.pop(next(iter(curators)))
            curators[thread_id] = _thread_curator(thread_id, options)
        return curators[thread_id]

    def hook(state: Any, config: Any = None) -> dict[str, Any]:
        messages = state.get("messages") if hasattr(state, "get") else getattr(state, "messages", None)
        msgs = [_lc_to_dict(m) for m in (messages or [])]
        if not msgs:
            return {"llm_input_messages": msgs}
        curated, report = curator_for(_thread_id(config)).curate(msgs, tools=schemas)
        hook.last_report = report  # type: ignore[attr-defined]
        originals = list(messages)
        if not any(hasattr(m, "model_copy") for m in originals):
            return {"llm_input_messages": curated}
        # LangChain objects in: LangChain objects out (a mix fails LangGraph's
        # tool-pairing check, which only recognises ToolMessage objects)
        from langchain_core.messages import convert_to_messages
        return {"llm_input_messages": _restore_messages(curated, originals, msgs,
                                                        lambda d: convert_to_messages([d])[0])}

    hook.last_report = None  # type: ignore[attr-defined]
    hook.curator_for = curator_for  # type: ignore[attr-defined]
    hook.threads = curators  # type: ignore[attr-defined]
    # LangGraph passes the RunnableConfig (and so the thread_id) only to a
    # node whose `config` parameter is annotated RunnableConfig. Set it when
    # langchain is present; without it every thread would share one curator.
    try:
        from langchain_core.runnables import RunnableConfig
    except ImportError:  # pragma: no cover - not a LangGraph environment
        pass
    else:
        hook.__annotations__ = {**hook.__annotations__, "config": RunnableConfig}
    return hook


# -- OpenAI Agents SDK ---------------------------------------------------------
def _agent_tools(tools: Any) -> list[Any]:
    """Agents SDK tools -> about what is sent for them, for counting."""
    return [t if isinstance(t, dict) else
            {"name": getattr(t, "name", ""), "description": getattr(t, "description", ""),
             "parameters": getattr(t, "params_json_schema", None)}
            for t in tools or [] if getattr(t, "is_enabled", True) is not False]


def _is_whole_history(items: list[Any]) -> bool:
    """False when an output's call is missing: OpenAI keeps the history then
    (`conversation_id`, `previous_response_id`) and gets only what is new."""
    calls = {_get(i, "call_id") for i in items if not str(_get(i, "type")).endswith("_output")}
    return all(_get(i, "call_id") in calls for i in items
               if str(_get(i, "type")).endswith("_output") and _get(i, "call_id"))


class OpenAIAgentsFilter:
    """See `openai_agents_filter`."""

    def __init__(self, options: dict[str, Any], tools: Any = None, max_histories: int = 64) -> None:
        self._options, self._extra, self._max = options, _agent_tools(tools), max_histories
        # one per history, by its first item: agents used as tools run through
        # the same filter, between two calls of the agent that uses them
        self.curators: dict[str, MessageCurator] = {}
        self.last_report: CurationReport | None = None

    def __call__(self, data: Any) -> Any:
        sent, items = data.model_data, list(data.model_data.input or [])
        if not items or not _is_whole_history(items):
            return sent
        key = _msg_digest(items[0])
        curator = self.curators.pop(key, None) or _thread_curator(key, self._options)
        self.curators[key] = curator  # newest last
        if len(self.curators) > self._max:
            self.curators.pop(next(iter(self.curators)))
        beside = [*_agent_tools(getattr(data.agent, "tools", None)), *self._extra]
        if isinstance(sent.instructions, str) and sent.instructions:
            beside.append(sent.instructions)
        curated, self.last_report = curator.curate(items, tools=beside)
        # the SDK follows its items by identity: hand back its own objects
        own = dict(zip(curator._digests, items))  # noqa: SLF001 - empty after a failure
        return dataclasses.replace(sent, input=[own.get(_msg_digest(c), c) for c in curated])

    def archive_tool(self) -> Any:
        """An `archive_search` tool for the agent: `Agent(tools=[..., f.archive_tool()])`."""
        from agents import FunctionTool

        async def search(context: Any, arguments: str) -> str:
            first = (getattr(context, "turn_input", None) or [None])[0]
            curator = self.curators.get(_msg_digest(first))
            if curator is None:
                return "Nothing has been archived for this conversation."
            return ApertureHandle(curator)._search(arguments, None)

        fn = ARCHIVE_SEARCH_TOOL["function"]
        return FunctionTool(name=fn["name"], description=fn["description"], params_json_schema=fn["parameters"],
                            on_invoke_tool=search, strict_json_schema=False)


def openai_agents_filter(*, tools: Any = None, max_histories: int = 64, **options: Any) -> OpenAIAgentsFilter:
    """A `call_model_input_filter` for the OpenAI Agents SDK: curates what the
    model sees before every model call of a run.

        from agents import Agent, RunConfig, Runner
        from aperture_lite import openai_agents_filter

        curate = openai_agents_filter(token_budget=24_000, taint_all_tool_output=True)
        agent = Agent(name="Ops", tools=[..., curate.archive_tool()])   # the tool is optional
        await Runner.run(agent, "...", run_config=RunConfig(call_model_input_filter=curate))
        curate.last_report.savings_frac

    Use one filter per conversation or user. Sessions and run results keep the
    full history. Instructions and the agent's tools are counted against the
    budget and sent unchanged. Tools of MCP servers and handoffs are not
    visible here: pass their definitions as `tools=` to count them. When OpenAI
    keeps the history (`conversation_id`, `previous_response_id`), tool results
    are sent as they are: there is no history to curate."""
    return OpenAIAgentsFilter(options, tools, max_histories)


# -- Claude Agent SDK ----------------------------------------------------------
# images, and the file changes Claude Code reports beside a Bash result
_NOT_TEXT = {"data", "blob", "base64", "bashEditDiff"}


def _texts(value: Any) -> Iterator[str]:
    """Every text in a tool result."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            if k not in _NOT_TEXT:
                yield from _texts(v)
    elif isinstance(value, list):
        for v in value:
            yield from _texts(v)


def _map_texts(value: Any, change: Callable[[str], str]) -> Any:
    """The same result with every text changed; its shape stays."""
    if isinstance(value, str):
        return change(value)
    if isinstance(value, dict):
        return {k: v if k in _NOT_TEXT else _map_texts(v, change) for k, v in value.items()}
    return [_map_texts(v, change) for v in value] if isinstance(value, list) else value


class ClaudeAgentArchive:
    """See `claude_agent_archive`."""

    def __init__(self, max_result_tokens: int, matcher: str, options: dict[str, Any]) -> None:
        if getattr(options.get("archive"), "persistent", False) and "session_id" not in options:
            raise ValueError("pass session_id= with a persistent archive, one per conversation")
        self.max_result_tokens, self.matcher = max_result_tokens, matcher
        self.curator = Curator(**options)  # its archive and search; the CLI owns the history
        self.shortened = self.tokens_removed = 0
        known = (r.span_id for r in self.curator.archive.rows(self.curator.session_id))
        self._last_id = max((int(i[1:]) for i in known if i[1:].isdigit()), default=0)

    async def shorten(self, hook_input: Any, tool_use_id: Any = None, context: Any = None) -> dict[str, Any]:
        """The PostToolUse callback."""
        try:
            result = hook_input["tool_response"]
            if hook_input["tool_name"].endswith("archive_search") or _get(result, "isImage"):
                return {}
            shorter = self._shorten(result)
        except Exception as exc:  # noqa: BLE001 - Claude then gets the result as it is
            logging.getLogger("aperture_lite").warning("a tool result was not shortened (%s)", type(exc).__name__)
            return {}
        if shorter is None:
            return {}
        return {"hookSpecificOutput": {"hookEventName": "PostToolUse", "updatedToolOutput": shorter}}

    def _shorten(self, result: Any) -> Any:
        sizes = sorted(engine.estimate_tokens(t) for t in _texts(result))
        if sum(sizes) <= self.max_result_tokens:
            return None
        # short texts stay whole; the long ones share what is left
        room, cap = self.max_result_tokens, 0
        for k, size in enumerate(sizes):
            cap = room // (len(sizes) - k)
            if size > cap:
                break
            room -= size
        cap = max(cap, 200)
        removed = 0

        def change(text: str) -> str:
            nonlocal removed
            tokens = engine.estimate_tokens(text)
            if tokens <= cap:
                return text
            span_id = f"s{self._last_id + 1:05d}"
            short = engine._elided_text(
                text, cap // 2, cap // 4, keep_error_tokens=cap // 5,
                marker='[... {n} chars left out; archive_search with the query "' + span_id + '" returns them ...]')
            if short is None or engine.estimate_tokens(short) >= tokens:
                return text
            self._last_id += 1
            self.curator.archive.put(self.curator.session_id, Span(span_id, SPAN_TOOL_RESULT, text),
                                     "shortened on arrival", self._last_id)
            removed += tokens - engine.estimate_tokens(short)
            return short

        shorter = _map_texts(result, change)
        if not removed:
            return None
        self.shortened += 1
        self.tokens_removed += removed
        return shorter

    def hook(self) -> Any:
        """For `ClaudeAgentOptions(hooks={"PostToolUse": [a.hook()]})`."""
        from claude_agent_sdk import HookMatcher

        return HookMatcher(matcher=self.matcher, hooks=[self.shorten])

    def server(self) -> Any:
        """For `ClaudeAgentOptions(mcp_servers={"aperture": a.server()})`."""
        from claude_agent_sdk import create_sdk_mcp_server, tool

        search = bind_tools(self.curator)[1]
        fn = ARCHIVE_SEARCH_TOOL["function"]

        @tool(fn["name"], fn["description"], fn["parameters"])
        async def archive_search(args: dict[str, Any]) -> dict[str, Any]:
            return {"content": [{"type": "text", "text": search(fn["name"], args, max_tokens=self.max_result_tokens)}]}

        return create_sdk_mcp_server("aperture", tools=[archive_search])


def claude_agent_archive(*, max_result_tokens: int = 4_000,
                         matcher: str = "^(Bash|PowerShell|Grep|WebFetch|WebSearch|mcp__.*)$",
                         **options: Any) -> ClaudeAgentArchive:
    """For the Claude Agent SDK: shortens large tool results before Claude
    sees them, archives the originals, and lets Claude search them.

        from claude_agent_sdk import ClaudeAgentOptions
        from aperture_lite import claude_agent_archive

        archive = claude_agent_archive(max_result_tokens=4_000)
        options = ClaudeAgentOptions(
            hooks={"PostToolUse": [archive.hook()]},
            mcp_servers={"aperture": archive.server()},
            allowed_tools=["mcp__aperture__archive_search"],
        )
        archive.tokens_removed

    The SDK has no hook that changes the conversation, so this works on new
    results only, and the history is left to Claude Code's own compaction. A
    result over `max_result_tokens` keeps its start, error lines and end, in
    the same shape. Images stay as they are. File reads are not in `matcher`:
    Claude edits files from what it read. Use one object per conversation, with
    both the hook and the server; `options` are Curator arguments (`archive`,
    `session_id`, `retriever`, `taint_all_tool_output`)."""
    return ClaudeAgentArchive(max_result_tokens, matcher, options)


# -- LangChain v1 (create_agent) ---------------------------------------------
def _current_thread_id() -> str:
    """thread_id of the LangGraph run we are inside, or "default"."""
    try:
        from langgraph.config import get_config
        return _thread_id(get_config())
    except Exception:  # not inside a runnable context, or no langgraph
        return "default"


def aperture_middleware(*, max_threads: int = 1024, archive_tool: bool = False, **options: Any) -> Any:
    """Middleware for LangChain v1's `create_agent` (the replacement for the
    deprecated `create_react_agent`): curates what the model sees on every
    model call.

        from langchain.agents import create_agent
        from aperture_lite import aperture_middleware

        mw = aperture_middleware(token_budget=24_000, taint_all_tool_output=True)
        agent = create_agent(model, tools, middleware=[mw], checkpointer=...)
        agent.invoke({"messages": [...]}, {"configurable": {"thread_id": "t1"}})
        mw.last_report.savings_frac

    It wraps the model call (`wrap_model_call` / `awrap_model_call`), so the
    agent's stored history is never rewritten: only the request is curated.
    The system prompt and the tools are counted against the budget and sent
    unchanged.
    One incremental `MessageCurator` per `thread_id` (`mw.curator_for(tid)`,
    oldest evicted past `max_threads`); `options` are MessageCurator/Curator
    arguments. `archive_tool=True` gives the agent an `archive_search` tool; its
    calls are ordinary agent steps. Needs `langchain>=1.0` installed; aperture_lite itself still
    imports nothing at module load."""
    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.messages import convert_to_messages

    class ApertureMiddleware(AgentMiddleware):
        def __init__(self) -> None:
            super().__init__()
            self.threads: dict[str, MessageCurator] = {}
            self.last_report: CurationReport | None = None
            self.overflows: list[dict[str, Any]] = []  # see ApertureHandle.overflows
            if archive_tool:
                self.tools = [self._archive_tool()]

        def _archive_tool(self) -> Any:
            from langchain_core.tools import StructuredTool

            def archive_search(query: str, lines: str = "", top_k: int = 3) -> str:
                handle = ApertureHandle(self.curator_for(_current_thread_id()))
                return handle._search({"query": query, "lines": lines, "top_k": top_k}, None)

            fn = ARCHIVE_SEARCH_TOOL["function"]
            return StructuredTool.from_function(
                archive_search, name=fn["name"], description=fn["description"], args_schema=fn["parameters"])

        def curator_for(self, thread_id: str = "default") -> MessageCurator:
            if thread_id not in self.threads:
                if len(self.threads) >= max_threads:     # bounded memory
                    self.threads.pop(next(iter(self.threads)))
                self.threads[thread_id] = _thread_curator(thread_id, options)
            return self.threads[thread_id]

        def _curate(self, request: Any) -> Any:
            originals = list(request.messages or [])
            msgs = [_lc_to_dict(m) for m in originals]
            if not msgs:
                return request
            sys_text = request.system_prompt or ""
            head = [{"role": "system", "content": sys_text}] if sys_text else []
            curated, report = self.curator_for(_current_thread_id()).curate(
                head + msgs, tools=_lc_tools(getattr(request, "tools", None)))
            self.last_report = report
            if head and curated and curated[0].get("role") == "system" \
                    and _sys_text(curated[0].get("content")) == sys_text:
                curated = curated[1:]        # request.system_message is sent as-is
            restored = _restore_messages(curated, originals, msgs,
                                         lambda d: convert_to_messages([d])[0])
            return request.override(messages=restored)

        def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
            try:
                return handler(self._curate(request))
            except Exception as exc:  # noqa: BLE001 - re-raised unless it is an overflow
                if not _lower_budget(self.curator_for(_current_thread_id()), exc, self.overflows):
                    raise
                return handler(self._curate(request))

        async def awrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
            try:
                return await handler(self._curate(request))
            except Exception as exc:  # noqa: BLE001 - re-raised unless it is an overflow
                if not _lower_budget(self.curator_for(_current_thread_id()), exc, self.overflows):
                    raise
                return await handler(self._curate(request))

    return ApertureMiddleware()

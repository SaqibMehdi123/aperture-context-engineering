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
only counted against the budget.

State: each wrapper owns one `MessageCurator`. Reusing one wrapped client
for many interleaved conversations stays correct (a history that is not an
extension of the last one triggers a full replay) but loses the
incremental speed-up - wrap one client per conversation, or pass your own
`curator=` per conversation via `client.aperture.use(curator)`.
"""

from __future__ import annotations

from typing import Any

from aperture_lite.adapters import CurationReport, MessageCurator
from aperture_lite.emit import _sys_text, split_system

__all__ = ["wrap_openai", "wrap_anthropic", "ApertureHandle"]


class ApertureHandle:
    """`client.aperture`: the curator behind a wrapped client and its last report."""

    def __init__(self, curator: MessageCurator) -> None:
        self.curator = curator
        self.last_report: CurationReport | None = None
        self.calls = 0

    def use(self, curator: MessageCurator) -> None:
        """Switch to another conversation's MessageCurator."""
        self.curator = curator

    def curate(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        curated, report = self.curator.curate(messages)
        self.last_report = report
        self.calls += 1
        return curated


class _Forward:
    """Attribute-forwarding proxy base."""

    def __init__(self, target: Any, handle: ApertureHandle) -> None:
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_handle", handle)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target, name)

    def __repr__(self) -> str:
        return f"<aperture-wrapped {self._target!r}>"


# -- OpenAI ------------------------------------------------------------------
class _OpenAICompletions(_Forward):
    def create(self, *args: Any, **kwargs: Any) -> Any:
        msgs = kwargs.get("messages")
        if isinstance(msgs, list) and msgs:
            kwargs["messages"] = self._handle.curate(msgs)
        return self._target.create(*args, **kwargs)


class _OpenAIChat(_Forward):
    @property
    def completions(self) -> _OpenAICompletions:
        return _OpenAICompletions(self._target.completions, self._handle)


class _OpenAIResponses(_Forward):
    def create(self, *args: Any, **kwargs: Any) -> Any:
        items = kwargs.get("input")
        if isinstance(items, list) and items:
            kwargs["input"] = self._handle.curate(items)
        return self._target.create(*args, **kwargs)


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


def wrap_openai(client: Any, *, curator: MessageCurator | None = None, **options: Any) -> Any:
    """Wrap an OpenAI (or any OpenAI-compatible) client: `chat.completions.create`
    and `responses.create` curate their message list first. `options` are
    `MessageCurator` arguments (token_budget, protect_substrings, any Curator
    knob). Works for `OpenAI`, `AsyncOpenAI`, `AzureOpenAI` and compatible
    SDKs that share the shape (Groq, Together, DeepSeek, vLLM, Ollama's
    OpenAI endpoint, ...)."""
    return _OpenAIClient(client, ApertureHandle(curator or MessageCurator(**options)))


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
        _, turns = split_system(self._handle.curate(head + list(msgs)))
        return {**kwargs, "messages": turns}

    def create(self, *args: Any, **kwargs: Any) -> Any:
        return self._target.create(*args, **self._curated_kwargs(kwargs))

    def stream(self, *args: Any, **kwargs: Any) -> Any:
        return self._target.stream(*args, **self._curated_kwargs(kwargs))


class _AnthropicClient(_Forward):
    @property
    def aperture(self) -> ApertureHandle:
        return self._handle

    @property
    def messages(self) -> _AnthropicMessages:
        return _AnthropicMessages(self._target.messages, self._handle)


def wrap_anthropic(client: Any, *, curator: MessageCurator | None = None, **options: Any) -> Any:
    """Wrap an Anthropic client (`Anthropic`, `AsyncAnthropic`, Bedrock/Vertex
    variants): `messages.create` and `messages.stream` curate `messages`
    first; `system=` is passed through unchanged. Combine with
    `bind_tools(client.aperture.curator.curator)` +
    `tools.anthropic_tool_schema()` to give the model archive recall."""
    return _AnthropicClient(client, ApertureHandle(curator or MessageCurator(**options)))

"""Claude's thinking blocks stay valid only while nothing before them changes.

`FakeClaude` applies the documented check: a block must come after the same
system prompt, tools and messages as when it was produced, and after the same
previous thinking block.
https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks
"""

import hashlib
import json

import pytest

from aperture_lite import MessageCurator, curate_messages, wrap_anthropic

TOOLS = [{"name": "read", "description": "Read one batch.", "input_schema": {"type": "object"}}]
THINKING = ("thinking", "redacted_thinking")


def thoughts(messages):
    return [b for m in messages if isinstance(m["content"], list) for b in m["content"] if b["type"] in THINKING]


class FakeClaude:
    """Calls `read` until `steps` are done, then answers; `search` are the
    calls at which it searches the archive instead."""

    def __init__(self, steps=30, search=(), size=40, parallel=1):
        self.steps, self.search, self.size, self.parallel = steps, search, size, parallel
        self.messages, self.calls, self.done, self.kept = self, 0, 0, []

    def check(self, kw):
        """Raises as the API does; returns the last thinking signature."""
        previous, before = None, []
        for i, m in enumerate(kw["messages"]):
            blocks = m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]
            assert blocks, "empty message"
            for j, b in enumerate(blocks):
                if b["type"] not in THINKING:
                    before.append([m["role"], b])
                    continue
                mark = b["signature"] if b["type"] == "thinking" else b["data"]
                expected = self.mark(kw, before, previous)
                if mark.split(":")[0] != expected:
                    raise ValueError(f"messages.{i}.content.{j}: The block is bound to a different conversation.")
                previous = mark
        return previous, before

    @staticmethod
    def mark(kw, before, previous):
        tools = sorted(kw.get("tools") or [], key=lambda t: t["name"])
        return hashlib.sha1(json.dumps([kw.get("system"), tools, before, previous], sort_keys=True).encode()).hexdigest()

    def create(self, **kw):
        previous, before = self.check(json.loads(json.dumps(kw)))
        self.kept.append(len(thoughts(kw["messages"])))
        self.calls += 1
        mark = f"{self.mark(kw, before, previous)}:{self.calls}"
        think = ({"type": "thinking", "thinking": "", "signature": mark} if self.calls % 5 else
                 {"type": "redacted_thinking", "data": mark})
        if self.calls in self.search and any(t["name"] == "archive_search" for t in kw["tools"]):
            uses = [("archive_search", {"query": "batch 1"})]
        elif self.done < self.steps:
            uses = [("read", {"batch": self.done + k}) for k in range(self.parallel)]
            self.done += self.parallel
        else:
            return {"stop_reason": "end_turn", "content": [think, {"type": "text", "text": "Done."}]}
        return {"stop_reason": "tool_use", "content": [think, *(
            {"type": "tool_use", "id": f"t{self.calls}-{k}", "name": n, "input": a} for k, (n, a) in enumerate(uses))]}


def run(client, api, questions=("Audit the batches. Never restart prod-db.",), **kw):
    history = []
    for q in questions:
        api.done = 0
        history.append({"role": "user", "content": q})
        while True:
            r = client.messages.create(model="m", max_tokens=9, system="Be careful.", tools=TOOLS, messages=history, **kw)
            history.append({"role": "assistant", "content": r["content"]})
            if r["stop_reason"] == "end_turn":
                break
            history.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": b["id"],
                 "content": f"batch {b['input']['batch']}: " + "routine status nominal " * api.size}
                for b in r["content"] if b["type"] == "tool_use"]})
    return history


@pytest.mark.parametrize("budget", [2500, 6000, 20_000])
@pytest.mark.parametrize("size,parallel", [(40, 1), (400, 1), (40, 3)])
def test_no_request_has_an_invalid_block(budget, size, parallel):
    """Regression: every cut left thinking blocks behind that the API rejects."""
    api = FakeClaude(steps=30, size=size, parallel=parallel)
    client = wrap_anthropic(api, token_budget=budget)
    history = run(client, api, ["Audit the batches. Never restart prod-db.", "What was in batch 3?", "And batch 7, again?"])
    assert len(thoughts(history)) == api.calls  # the caller's history is not touched
    if budget < 20_000:
        assert client.aperture.last_report.savings_frac > 0.5
    if size == 40 and parallel == 1:  # else there is a cut at almost every call
        assert max(api.kept) > 3  # blocks since the last cut are kept


def test_blocks_stay_while_nothing_is_cut():
    api = FakeClaude(steps=10)
    run(wrap_anthropic(api, token_budget=50_000), api)
    assert api.kept == list(range(11))


@pytest.mark.parametrize("search", [(5,), (12, 25), (20, 21, 22, 23), (31,)])
def test_archive_searches_answered_by_the_wrapper(search):
    """The caller never sees those calls, so a block produced after one has
    another history than the caller's."""
    api = FakeClaude(steps=30, search=search)
    run(wrap_anthropic(api, token_budget=2500, archive_tool=True), api, ["Audit the batches.", "Again, please."])
    assert max(api.kept) > 3


def test_a_history_that_was_not_curated_before():
    """Its blocks were produced with all of it in view."""
    api = FakeClaude(steps=40)
    history = [*run(api, api), {"role": "user", "content": "What was in batch 3?"}]
    sent = {"system": "Be careful.", "tools": TOOLS}
    out, report = curate_messages(history, token_budget=3000)
    assert report.savings_frac > 0.5
    api.check({**sent, "messages": out})
    out, _ = curate_messages(history, token_budget=100_000)
    assert out == history
    api.check({**sent, "messages": out})


def test_manual_thinking_keeps_its_blocks():
    """Models with `thinking: {"type": "enabled"}` have no such check, and
    the last assistant turn must start with its block."""
    class Older(FakeClaude):
        def check(self, kw):
            assert all(m["content"][0]["type"] in THINKING for m in kw["messages"] if m["role"] == "assistant")
            return None, []

    api = Older(steps=40)
    client = wrap_anthropic(api, token_budget=2500)
    run(client, api, thinking={"type": "enabled", "budget_tokens": 2000})
    assert client.aperture.last_report.savings_frac > 0.5
    assert client.aperture.curator.keep_thinking is False  # decided per request


def test_changed_tools():
    """Every block is invalid then, also without a cut."""
    api, mc = FakeClaude(steps=10), MessageCurator(token_budget=50_000)
    history = run(api, api)
    for n in range(1, len(history), 2):
        out, _ = mc.curate(history[:n], tools=TOOLS)
    assert len(thoughts(out)) == 10
    more = [*TOOLS, {"name": "write", "input_schema": {"type": "object"}}]
    out, _ = mc.curate([*history, {"role": "user", "content": "Go on."}], tools=more)
    assert not thoughts(out)
    api.check({"system": "Be careful.", "tools": more, "messages": out})


def test_bedrock_converse_reasoning():
    def step(i):
        return [{"role": "assistant", "content": [
                    {"reasoningContent": {"reasoningText": {"text": "hm", "signature": f"s{i}"}}},
                    {"toolUse": {"toolUseId": f"c{i}", "name": "read", "input": {}}}]},
                {"role": "user", "content": [{"toolResult": {"toolUseId": f"c{i}", "content": [
                    {"text": f"batch {i}: " + "routine status nominal " * 40}]}}]}]

    msgs, mc, cut = [{"role": "user", "content": [{"text": "Audit."}]}], MessageCurator(token_budget=2500), False
    for i in range(40):
        msgs += step(i)
        out, report = mc.curate(msgs)
        kept = [b for m in out for b in m["content"] if "reasoningContent" in b]
        assert report.dropped == [] or len(kept) <= 1  # the first may come before the change
        cut = cut or bool(report.dropped)
        assert cut or len(kept) == i + 1
    assert cut


def test_a_turn_of_thinking_only():
    msgs = [{"role": "user", "content": "Go."}]
    for i in range(60):
        msgs += [{"role": "assistant", "content": [{"type": "thinking", "thinking": "", "signature": f"s{i}"}]},
                 {"role": "user", "content": f"Continue with part {i}. " + "detail " * 60}]
    out, report = curate_messages(msgs, token_budget=2500)
    assert report.savings_frac > 0.3 and not thoughts(out)
    assert all(m["content"] for m in out)

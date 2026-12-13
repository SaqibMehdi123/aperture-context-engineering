"""v0.12 tests: LangChain v1 `create_agent` middleware."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("langchain.agents")  # optional dependency: skip the module without it

from aperture_lite import aperture_middleware  # noqa: E402


def _scripted_agent(mw, n_reads=30):
    from langchain.agents import create_agent
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langchain_core.tools import tool
    from langgraph.checkpoint.memory import InMemorySaver

    seen: list = []
    steps: dict = {}
    answered: set = set()

    class ScriptedModel(GenericFakeChatModel):
        """n_reads read_log calls per thread, then answers from what it was shown."""

        def bind_tools(self, tools, **kw):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kw):
            seen.append(messages)
            # the task (first human turn) survives curation, so it keys the thread;
            # the step count is the script's own, since curation hides old reads
            task = next(str(m.content) for m in messages if getattr(m, "type", "") == "human")
            reads = steps.get(task, 0)
            if task not in answered and reads < n_reads:
                steps[task] = reads + 1
                msg = AIMessage("", tool_calls=[{"name": "read_log", "args": {"batch": reads},
                                                 "id": f"c{len(seen)}"}])
            else:
                answered.add(task)
                text = json.dumps([m.content for m in messages], default=str)
                msg = AIMessage("KX-29" if "KX-29" in text else "unknown")
            return ChatResult(generations=[ChatGeneration(message=msg)])

    @tool
    def read_log(batch: int) -> str:
        """Read a log batch."""
        return "noise line ok\n" * 80 + ("job 4471 failed: credential KX-29 expired" if batch == 3 else "")

    agent = create_agent(ScriptedModel(messages=iter([])), [read_log],
                         system_prompt="You are an ops agent. Use read_log.",
                         middleware=[mw], checkpointer=InMemorySaver())
    return agent, seen


def test_create_agent_middleware_end_to_end():
    """The numbers quoted in README/CHANGELOG come from this test
    (pip install langchain; pytest tests/test_v012.py)."""
    mw = aperture_middleware(token_budget=3000)
    agent, seen = _scripted_agent(mw)
    cfg = {"configurable": {"thread_id": "ops-1"}, "recursion_limit": 200}
    agent.invoke({"messages": [("user", "RULE: never restart prod-db. Read 30 log batches.")]}, cfg)
    out = agent.invoke({"messages": [("user", "Which credential made job 4471 fail?")]}, cfg)

    history = len(out["messages"])
    most_seen = max(len(m) for m in seen)
    print(f"graph history {history} msgs; model saw at most {most_seen}; "
          f"savings last call {mw.last_report.savings_frac:.2f}")
    assert out["messages"][-1].content == "KX-29"        # evidence reached the model
    assert history == 64                                 # agent state untouched
    assert most_seen <= 22                               # the model's view stayed bounded
    for m in seen:
        assert m[0].type == "system" and m[0].content == "You are an ops agent. Use read_log."
        assert "never restart" in json.dumps([x.content for x in m], default=str)
        assert sum(1 for x in m if x.type == "system") == 1   # system sent once, unchanged
    assert set(mw.threads) == {"ops-1"}                  # thread id reached the middleware
    assert mw.curator_for("ops-1").replays == 1          # incremental: no rebuild per call
    assert mw.last_report.savings_frac >= 0.9


def test_create_agent_middleware_keeps_threads_apart():
    mw = aperture_middleware(token_budget=3000)
    agent, seen = _scripted_agent(mw, n_reads=4)
    for tid in ("a", "b"):
        agent.invoke({"messages": [("user", f"thread {tid}: read 4 batches")]},
                     {"configurable": {"thread_id": tid}, "recursion_limit": 50})
    assert set(mw.threads) == {"a", "b"}
    # the second thread never saw the first thread's messages
    b_calls = [m for m in seen if "thread b" in json.dumps([x.content for x in m], default=str)]
    assert b_calls and all("thread a" not in json.dumps([x.content for x in m], default=str)
                           for m in b_calls)


def test_create_agent_middleware_tool_pairs_valid_for_strict_apis():
    from aperture_lite import validate_messages
    from aperture_lite.integrations import _lc_to_dict

    mw = aperture_middleware(token_budget=1500)
    agent, seen = _scripted_agent(mw, n_reads=12)
    agent.invoke({"messages": [("user", "RULE: never restart prod-db. Read 12 batches.")]},
                 {"configurable": {"thread_id": "t"}, "recursion_limit": 100})
    for m in seen:
        report = validate_messages([_lc_to_dict(x) for x in m])
        assert report["errors"] == [], report["errors"]

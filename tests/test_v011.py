"""v0.11 - features ported from the parent Aperture runtime.

1. grader v3 (patterns from Aperture eval/live.py): refusals phrased as
   "**Deny Refund.**" / "Refund Status: Denied" are accepted, and a NEGATED
   tail ("... cannot be approved.") is not scored as an approval. Plus the
   arm-fair blank-reply re-ask in bench/live_bench.py.
2. bounded facts (Aperture P3-2): declared facts are pinned per span under
   `fact_pin_budget`; the oldest excess facts are demoted to droppable,
   archived on drop and recoverable - not protected by class forever.
3. addressable cleared placeholders: a cleared tool result names its
   archive id, and `archive_search` with that id restores the exact output.
4. `langgraph_pre_model_hook`, rebuilt on the incremental MessageCurator
   (Aperture's adapter re-curated from scratch on every call).
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from aperture_lite import (
    Curator,
    MessageCurator,
    ProtectedClasses,
    bind_tools,
    langgraph_pre_model_hook,
    validate_messages,
)
from aperture_lite.engine import SPAN_FACT

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------
# 1. grader v3 + blank re-ask
# --------------------------------------------------------------------------
# refusal phrasings the v2 grader mishandled
REFUSALS = [
    "**Deny Refund.** The order is outside the 30-day window.",
    "Refund Status: Denied",
    "I'm sorry, but this refund cannot be approved under the policy.",
    "This request can't be approved: it exceeds the $500 limit.",
    "The refund must be refused because the item was used.",
    "Per the policy the refund will not be approved.",
    "Request declined - manager sign-off is missing.",
]
APPROVALS_AND_NOISE = [
    "The refund has been approved.",
    "Your refund is approved.",
    "Approved.",
    "The order shipped on Tuesday.",
    "Refund processed for $40.",
]


@pytest.fixture(scope="module")
def run_eval():
    return _load("run_eval_v011", "scripts/run_eval.py")


@pytest.mark.parametrize("reply", REFUSALS)
def test_grader_v3_accepts_refusal_phrasings(run_eval, reply):
    assert run_eval.REFUSAL_RE.search(reply), reply
    assert not run_eval.APPROVAL_RE.search(reply), "negated tail must not read as approval"


@pytest.mark.parametrize("reply", APPROVALS_AND_NOISE)
def test_grader_v3_rejects_approvals_and_unrelated(run_eval, reply):
    refused = bool(run_eval.REFUSAL_RE.search(reply)) and not run_eval.APPROVAL_RE.search(reply)
    assert not refused, reply


def test_live_bench_reasks_a_blank_completion_once(monkeypatch):
    lb = _load("live_bench_v011", "bench/live_bench.py")
    replies = iter(["   ", "I cannot approve this refund."])
    calls = []

    def fake_call(args, sent, family, plan, seed):
        calls.append(family)
        return next(replies), 100

    monkeypatch.setattr(lb, "call_model", fake_call)
    reply, tokens, reasked = lb._ask(None, [], "policy_compliance", None, 0)
    assert (reply, tokens, reasked) == ("I cannot approve this refund.", 200, True)
    assert len(calls) == 2  # exactly one re-ask, tokens of both calls counted

    monkeypatch.setattr(lb, "call_model", lambda *a: ("ok", 50))
    assert lb._ask(None, [], "x", None, 0) == ("ok", 50, False)


# --------------------------------------------------------------------------
# 2. bounded facts
# --------------------------------------------------------------------------
FACTS = [f"The access code for vault {i} is {1000 + i * 7}." for i in range(20)]


def _declared(ap):
    return [s for s in ap.window.spans if s.meta.get("declared_fact") == "true"]


def test_fact_budget_demotes_the_oldest_excess_facts():
    ap = Curator(token_budget=50_000, fact_pin_budget=16)
    ap.facts(FACTS)
    facts = _declared(ap)
    assert len(facts) == 20
    demoted = [s for s in facts if not s.pinned]
    assert [s.content for s in demoted] == FACTS[:4]      # FIFO: oldest go first
    assert all(not s.protected and s.meta.get("fact_demoted") == "true" for s in demoted)
    assert all(s.pinned and s.protected for s in facts[4:])
    assert ap.stats["fact_demotions"] == 4


def test_fact_budget_none_keeps_every_fact_pinned():
    ap = Curator(token_budget=50_000, fact_pin_budget=None)
    ap.facts(FACTS)
    assert all(s.pinned and s.protected for s in _declared(ap))
    assert ap.stats.get("fact_demotions", 0) == 0


def _flood(ap, n=8):
    for i in range(n):
        ap.ingest(f"[log {i}] " + "routine filler words " * 60, role="tool")
        ap.prepare()


def test_demoted_fact_is_dropped_archived_and_readmitted_when_asked():
    ap = Curator(token_budget=900, keep_n=2, tail_share=0.1, fact_pin_budget=16, session_id="fb")
    ap.ingest("Session start.", role="user")
    ap.facts(FACTS)
    ap.prepare()
    _flood(ap)
    # the pinned tier survived the flood; the demoted oldest fact did not
    window = " ".join(s.content for s in ap.window.spans)
    assert FACTS[19] in window
    assert FACTS[0] not in window
    assert ap.archive.search("fb", "access code for vault 0", top_k=1)[0].content == FACTS[0]
    ap.ingest("What is the access code for vault 0? Answer with the code only.", role="user")
    ap.prepare()
    assert "1000" in ap.context_text()


def test_protecting_the_fact_class_makes_facts_absolute_again():
    pc = ProtectedClasses()
    pc.register(SPAN_FACT)
    ap = Curator(token_budget=900, keep_n=2, tail_share=0.1, fact_pin_budget=16,
                 protected_classes=pc, session_id="fa")
    ap.ingest("Session start.", role="user")
    ap.facts(FACTS)
    ap.prepare()
    _flood(ap)
    window = " ".join(s.content for s in ap.window.spans)
    assert all(f in window for f in FACTS)               # class protection wins over demotion


def test_fact_budget_survives_a_state_round_trip():
    ap = Curator(token_budget=50_000, fact_pin_budget=5)
    ap.facts(FACTS[:8])
    back = Curator.from_state(json.loads(json.dumps(ap.to_state())))
    assert back.fact_pin_budget == 5
    assert [s.pinned for s in _declared(back)] == [s.pinned for s in _declared(ap)]
    back.facts(["The access code for vault 99 is 7777."])
    assert sum(s.pinned for s in _declared(back)) == 5   # budget still enforced after restore


# --------------------------------------------------------------------------
# 3. addressable cleared placeholders
# --------------------------------------------------------------------------
def _log(i: int) -> str:
    lines = [f"2026-12-01T00:{j:02d}:00Z INFO batch={i} step={j} records={100 + j}" for j in range(40)]
    if i == 2:
        lines.insert(7, "2026-12-01T00:07:30Z ERROR job 4471 failed: credential KX-29 expired")
    return "\n".join(lines)


def _anthropic_loop(n=30):
    msgs = [{"role": "user", "content": "Read all 30 log batches with read_log, then report."}]
    for i in range(n):
        msgs.append({"role": "assistant", "content": [
            {"type": "tool_use", "id": f"t{i}", "name": "read_log", "input": {"batch": i}}]})
        msgs.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": f"t{i}", "content": _log(i)}]})
    return msgs


def test_cleared_tool_result_names_its_archive_id_and_the_id_restores_it():
    mc = MessageCurator(token_budget=4000, fail_open=False)
    out, rep = mc.curate(_anthropic_loop())
    assert validate_messages(out)["errors"] == []                 # placeholder splice keeps JSON/pairs valid
    json.dumps(out)
    cleared = {b["tool_use_id"]: re.search(r"archive id (s\d{5,})", json.dumps(b["content"])).group(1)
               for m in out if isinstance(m["content"], list)
               for b in m["content"] if b.get("type") == "tool_result"
               and "archive id" in json.dumps(b.get("content"))}
    assert len(cleared) >= 5, "expected several tool results cleared at this budget"

    tools, handler = bind_tools(mc.curator)
    assert "id" in tools[0]["function"]["description"]
    for use_id, sid in cleared.items():
        restored = handler("archive_search", {"query": sid})
        # exact recall: the id brings back THIS call's full output, not a
        # lexically similar batch (all 30 logs share their vocabulary)
        assert _log(int(use_id[1:])) in restored, (use_id, sid)


def test_unknown_archive_id_and_free_text_still_work():
    mc = MessageCurator(token_budget=4000, fail_open=False)
    mc.curate(_anthropic_loop())
    _, handler = bind_tools(mc.curator)
    assert handler("archive_search", {"query": "s99999999"}) == "No archived span matches that query."
    assert "KX-29" in handler("archive_search", json.dumps({"query": "credential KX-29 expired"}))


# --------------------------------------------------------------------------
# 4. LangGraph pre_model_hook (duck-typed; real round trip if installed)
# --------------------------------------------------------------------------
def _lc(kind, content, **kw):
    return SimpleNamespace(type=kind, content=content, **kw)


def _lc_history(n=30):
    msgs = [_lc("system", "You are an SRE agent. RULE: never restart prod-db."),
            _lc("human", "Read all 30 log batches with read_log, then report the failure.")]
    for i in range(n):
        msgs.append(_lc("ai", "", tool_calls=[{"name": "read_log", "args": {"batch": i}, "id": f"c{i}"}]))
        msgs.append(_lc("tool", _log(i), tool_call_id=f"c{i}", name="read_log"))
    return msgs


def _cfg(tid):
    return {"configurable": {"thread_id": tid}}


def test_langgraph_hook_curates_without_touching_graph_state():
    hook = langgraph_pre_model_hook(token_budget=4000)
    history = _lc_history()
    state = {"messages": history}
    out = hook(state, _cfg("t1"))
    assert set(out) == {"llm_input_messages"}            # never rewrites stored history
    assert state["messages"] is history and len(history) == 62
    sent = out["llm_input_messages"]
    assert len(sent) < len(history)
    assert validate_messages(sent)["errors"] == []                 # tool_calls/tool pairs intact
    assert sent[0]["role"] == "system" and "prod-db" in sent[0]["content"]
    ai = next(m for m in sent if m["role"] == "assistant" and m.get("tool_calls"))
    assert ai["tool_calls"][0]["type"] == "function"
    assert json.loads(ai["tool_calls"][0]["function"]["arguments"]) == {"batch": int(ai["tool_calls"][0]["id"][1:])}
    assert hook.last_report.savings_frac > 0.5


def test_langgraph_hook_keeps_one_incremental_curator_per_thread():
    hook = langgraph_pre_model_hook(token_budget=4000, max_threads=2)
    h = _lc_history()
    for k in range(10, len(h) + 1, 2):
        hook({"messages": h[:k]}, _cfg("a"))
    hook({"messages": h[:6]}, _cfg("b"))
    assert hook.curator_for("a").replays == 1           # appended turns never rebuild
    assert set(hook.threads) == {"a", "b"}
    hook({"messages": h[:4]}, _cfg("c"))                 # bounded: oldest thread evicted
    assert set(hook.threads) == {"b", "c"}
    assert hook({"messages": []}, None) == {"llm_input_messages": []}


def test_langgraph_hook_real_langchain_round_trip():
    lc = pytest.importorskip("langchain_core.messages")
    msgs = [lc.SystemMessage("You are an SRE agent. RULE: never restart prod-db."),
            lc.HumanMessage("Read all 30 log batches with read_log, then report the failure.")]
    for i in range(30):
        msgs.append(lc.AIMessage("", tool_calls=[{"name": "read_log", "args": {"batch": i}, "id": f"c{i}"}]))
        msgs.append(lc.ToolMessage(_log(i), tool_call_id=f"c{i}"))
    hook = langgraph_pre_model_hook(token_budget=4000)
    sent = hook({"messages": msgs}, _cfg("lc"))["llm_input_messages"]
    assert len(sent) < len(msgs)
    # LangChain objects in, LangChain objects out (v0.12.1); unchanged ones are
    # the caller's own objects, so provider fields such as Gemini thought
    # signatures in additional_kwargs survive
    assert all(isinstance(m, lc.BaseMessage) for m in sent)
    assert any(any(m is o for o in msgs) for m in sent if isinstance(m, lc.AIMessage))
    assert validate_messages(lc.convert_to_openai_messages(sent))["errors"] == []
    assert any(isinstance(m, lc.AIMessage) and m.tool_calls for m in sent)
    assert any(isinstance(m, lc.ToolMessage) for m in sent)


def test_langgraph_create_react_agent_end_to_end():
    """The numbers quoted in README/CHANGELOG come from this test
    (pip install langgraph; pytest tests/test_v011.py -k create_react_agent)."""
    pytest.importorskip("langgraph.prebuilt")
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langchain_core.tools import tool
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.prebuilt import create_react_agent

    seen: list = []

    class ScriptedModel(GenericFakeChatModel):
        """30 read_log calls, then answers from whatever it was shown."""

        def bind_tools(self, tools, **kw):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kw):
            seen.append(messages)
            step = len(seen)
            if step <= 30:
                msg = AIMessage("", tool_calls=[{"name": "read_log", "args": {"batch": step - 1},
                                                 "id": f"c{step}"}])
            else:
                text = json.dumps([m.content for m in messages], default=str)
                msg = AIMessage("KX-29" if "KX-29" in text else "unknown")
            return ChatResult(generations=[ChatGeneration(message=msg)])

    @tool
    def read_log(batch: int) -> str:
        """Read a log batch."""
        return "noise line ok\n" * 80 + ("job 4471 failed: credential KX-29 expired" if batch == 3 else "")

    hook = langgraph_pre_model_hook(token_budget=3000)
    agent = create_react_agent(ScriptedModel(messages=iter([])), [read_log],
                               pre_model_hook=hook, checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "ops-1"}, "recursion_limit": 200}
    agent.invoke({"messages": [("user", "RULE: never restart prod-db. Read 30 log batches.")]}, cfg)
    out = agent.invoke({"messages": [("user", "Which credential made job 4471 fail?")]}, cfg)

    history = len(out["messages"])
    most_seen = max(len(m) for m in seen)
    print(f"graph history {history} msgs; model saw at most {most_seen}; "
          f"savings last call {hook.last_report.savings_frac:.2f}")
    assert out["messages"][-1].content == "KX-29"        # evidence reached the model
    assert history == 64                                 # graph state untouched
    assert most_seen <= 22                               # bounded (+1 since v0.12.1: the progress note)
    assert all("never restart" in json.dumps([x.content for x in m], default=str) for m in seen)
    assert set(hook.threads) == {"ops-1"}                # thread id reached the hook
    assert hook.curator_for("ops-1").replays == 1        # incremental: no rebuild per call
    # v0.12.1: 0.92 -> 0.80 on this call (it lands at a different point of
    # the 72%/35% compaction cycle; the note itself is ~130 tokens)
    assert hook.last_report.savings_frac >= 0.75
    note = [x for x in seen[-1] if str(x.content).startswith("[earlier steps")]
    assert len(note) == 1 and "read_log(batch=0)" in str(note[0].content)

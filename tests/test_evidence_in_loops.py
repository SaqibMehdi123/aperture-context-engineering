"""Evidence for a question stays until the tool loop that answers it ends."""

import json

import pytest

from aperture_lite import Curator, MessageCurator, curate_messages, validate_messages
from test_native_results import SHAPES, anthropic, bedrock, chat, shapes, user

FACT = "Vault KX-7741 belongs to Maria Lopez."
ASK = "Who owns vault KX-7741? Read the new batches first, then tell me."


def batch(i):
    return f"batch {i}: " + "routine status nominal " * 40


def loop(shape, mc, msgs, n, start=1000):
    """Run n tool calls; yields each curated request."""
    for i in range(start, start + n):
        msgs += shape(i, batch(i))
        yield mc.curate(msgs)


@shapes
@pytest.mark.parametrize("calls_before", [0, 40])
@pytest.mark.parametrize("budget", [3000, 8000])
def test_evidence_is_there_on_every_call(shape, calls_before, budget):
    """Regression: it was looked up once, when the question arrived, and left
    the window a few tool calls later."""
    msgs = [user(shape, "You help with the warehouse."), *shape(999, FACT)]
    for i in range(calls_before):
        msgs += shape(i, batch(i))
    msgs.append(user(shape, ASK))
    mc = MessageCurator(token_budget=budget)
    for out, report in loop(shape, mc, msgs, 50):
        assert "Maria Lopez" in json.dumps(out)
        assert not report.over_budget and not report.failed_open


def test_the_task_itself_counts_as_the_question():
    """An agent with one user message and a long loop."""
    msgs, mc = [user(chat, ASK), *chat(999, FACT)], MessageCurator(token_budget=3000)
    for out, _ in loop(chat, mc, msgs, 60):
        assert out[0]["content"] == ASK  # the task stays first
        assert "Maria Lopez" in json.dumps(out)
        assert validate_messages(out)["ok"]


def test_restored_evidence_sits_next_to_its_question():
    msgs = [user(anthropic, "You help with the warehouse."), *anthropic(999, FACT), user(anthropic, ASK)]
    mc = MessageCurator(token_budget=3000)
    for out, _ in loop(anthropic, mc, msgs, 40):
        pass
    at = next(k for k, m in enumerate(out) if m["content"] == ASK)
    assert "Maria Lopez" in out[at - 1]["content"] and "re-admitted" in out[at - 1]["content"]


def test_it_leaves_once_the_next_question_is_asked():
    msgs = [user(chat, "You help with the warehouse."), *chat(999, FACT), user(chat, ASK)]
    mc = MessageCurator(token_budget=3000)
    for _ in loop(chat, mc, msgs, 20):
        pass
    msgs += [{"role": "assistant", "content": "She does."}, user(chat, "Now read the remaining batches, please.")]
    for out, _ in loop(chat, mc, msgs, 30, start=2000):
        pass
    assert FACT not in json.dumps(out)


def test_large_evidence_comes_back_within_its_share():
    big = "\n".join([*(f"row {j}: shelf nominal" for j in range(400)), FACT, *(f"row {j}: shelf nominal" for j in range(400))])
    msgs = [user(chat, "You help with the warehouse."), *chat(999, big), user(chat, ASK)]
    mc = MessageCurator(token_budget=4000)
    for out, report in loop(chat, mc, msgs, 40):
        assert not report.over_budget
        assert "Maria Lopez" in json.dumps(out)
    held = [s for s in mc.curator.window.spans if s.meta.get("re_admitted")]
    assert 0 < sum(s.tokens for s in held) <= 0.2 * 4000


def test_evidence_is_restored_once_and_then_held():
    """Dropping and restoring it at every cut would copy it into the archive
    each time and move it around in the window."""
    msgs = [user(chat, "You help with the warehouse."), *chat(999, FACT), user(chat, ASK)]
    mc = MessageCurator(token_budget=3000)
    assert sum(len(report.re_admitted) for _, report in loop(chat, mc, msgs, 60)) == 1
    assert [r.content for r in mc.curator.archive.rows(mc.curator.session_id)].count(FACT) == 1


def test_no_question_holds_nothing():
    ap = Curator(token_budget=300)
    for i in range(12):
        ap.ingest(f"note {i} " + "status nominal " * 12, role="tool")
        ap.prepare()
    assert ap.window.total_tokens() <= 300 and ap.stats["spans_dropped"]


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: s.__name__)
def test_incremental_equals_one_shot(shape):
    msgs = [user(shape, "You help with the warehouse."), *shape(999, FACT), user(shape, ASK)]
    mc = MessageCurator(token_budget=3000)
    for out, _ in loop(shape, mc, msgs, 25):
        pass
    assert out == curate_messages(msgs, token_budget=3000)[0]


REQUEST = ("Now write the Q3 report for Hamburg. " + " ".join(
    f"Section {i} covers topic {i} with its own table and a short summary." for i in range(1, 9))
    + " Finish with the word DONE-42.")


@shapes
@pytest.mark.parametrize("request_text", ["Now write the Q3 report for Hamburg.", REQUEST], ids=["short", "long"])
def test_the_current_request_stays(shape, request_text):
    """Regression: from the first cut on, a request after the first was gone,
    or only listed under "earlier user messages, do not redo"."""
    msgs = [user(shape, "You help with reports."), *shape(999, "ok"), user(shape, request_text)]
    mc = MessageCurator(token_budget=3000)
    for out, report in loop(shape, mc, msgs, 40):
        if shape is bedrock:  # joined with a neighbouring user turn
            assert {"text": request_text} in [b for m in out for b in m["content"]]
        else:
            assert user(shape, request_text) in out
        assert not report.over_budget


@pytest.mark.parametrize("as_blocks", [False, True])
def test_a_pasted_file_in_the_request_is_shortened_after_it_was_read(as_blocks):
    paste = "Fix the bug in this file.\n" + "\n".join(f"line {i} = compute({i})" for i in range(300)) \
        + "\nNever touch the billing module.\n" + "\n".join(f"tail {i}" for i in range(150)) + "\nStart with line 7."
    content = [{"type": "text", "text": paste}] if as_blocks else paste
    msgs = [user(chat, "You help with code."), *chat(999, "ok"), {"role": "user", "content": content}]
    mc = MessageCurator(token_budget=4000)
    out, _ = mc.curate(msgs)
    assert msgs[-1] in out  # not read yet: whole
    for out, report in loop(chat, mc, msgs, 40):
        assert not report.over_budget
        text = json.dumps(out)
        assert all(t in text for t in ("Fix the bug", "Never touch the billing module", "Start with line 7"))
    assert "line 150 = " not in text
    assert any("line 150 = " in r.content for r in mc.curator.archive.search(mc.curator.session_id, "compute 150"))


def test_an_answered_request_can_leave():
    msgs = [user(chat, "You help with reports."), *chat(999, "ok"), user(chat, REQUEST)]
    mc = MessageCurator(token_budget=3000)
    for _ in loop(chat, mc, msgs, 10):
        pass
    msgs += [{"role": "assistant", "content": "DONE-42"}, user(chat, "Thanks. Read the next ones.")]
    for out, _ in loop(chat, mc, msgs, 30, start=2000):
        pass
    assert REQUEST not in json.dumps(out)

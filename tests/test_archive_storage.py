"""v0.14: deleting, expiring, redacting and storing the archive."""

import json
import threading
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from aperture_lite import (ArchivedSpan, Curator, EmbeddingRetriever, MessageCurator, SpanArchive, SQLiteArchive,
                           bind_tools, langgraph_pre_model_hook)
from test_rules import text_of

SECRET = "The deploy token is hunter2-451287."


@pytest.fixture(params=["memory", "sqlite"])
def make(request, tmp_path):
    """Creates archives of both kinds; they must behave the same."""
    opened = []

    def create(name="a", **options):
        if request.param == "memory":
            return SpanArchive(**options)
        opened.append(SQLiteArchive(tmp_path / f"{name}.db", **options))
        return opened[-1]

    yield create
    for a in opened:
        a.close()


def span(i, content, cls="tool_result"):
    return SimpleNamespace(span_id=f"s{i:05d}", span_class=cls, content=content)


def row(i, content, age=0.0, session="s"):
    at = datetime.now(timezone.utc) - timedelta(seconds=age)
    return ArchivedSpan(f"s{i:05d}", session, "tool_result", content, "keep_recent", i, at.isoformat(timespec="seconds"))


def session(fact=SECRET, question="What was the deploy token 451287 again?"):
    msgs = [{"role": "user", "content": "Read the files."}, {"role": "tool", "tool_call_id": "c", "content": fact}]
    for i in range(30):
        msgs += [{"role": "assistant", "content": f"Next is part {i}."},
                 {"role": "tool", "tool_call_id": f"c{i}", "content": f"log line {i} ok\n" * 30}]
    return [*msgs, {"role": "user", "content": question}]


def test_both_kinds_return_the_same(make):
    a, b = SpanArchive(), make()
    texts = ["order 451287 sent to Lisbon", "order 998811 sent to Porto", "código de la bóveda", "保险库的代码是七", "Lisbon Lisbon"]
    for ar in (a, b):
        for i, t in enumerate(texts):
            ar.put("s", span(i, t), "keep_recent", i)
            ar.put("s", span(i, t), "keep_recent", i + 9)  # the same row again
        ar.put("other", span(0, "order 451287 of someone else"), "keep_recent", 0)
    plain = [[(r.span_id, r.content, r.reason, r.dropped_at_step) for r in ar.rows("s")] for ar in (a, b)]
    assert plain[0] == plain[1] and len(plain[0]) == 5 and len(b) == 6 and b.sessions() == ["other", "s"]
    for q in ("order 451287", "sent Lisbon", "boveda", "保险库", "nothing here", ""):
        hits = [[(round(s, 6), r.content) for s, r in ar.search_scored("s", q, top_k=9)] for ar in (a, b)]
        assert hits[0] == hits[1], q
    assert not b.search("s", "someone else") and not b.search("missing", "order")


def test_curation_is_the_same_with_either(make):
    out, _ = MessageCurator(token_budget=1500, fail_open=False).curate(session())
    stored, _ = MessageCurator(token_budget=1500, fail_open=False, archive=make(), session_id="x").curate(session())
    assert stored == out and SECRET in text_of(out)


def test_delete_one_span_with_its_parts(make):
    ar = make()
    for sid, text in (("s00007", "masked view"), ("raw-7-0", "full part one"), ("raw-7-1", "full part two"), ("raw-70-0", "another span"), ("s00070", "other")):
        ar.put("s", SimpleNamespace(span_id=sid, span_class="tool_result", content=text), "masked", 1)
    assert [r.content for r in ar.recall("s", "s00007")] == ["full part one", "full part two"]
    assert ar.delete("s", "s00007") == 3
    assert not ar.recall("s", "s00007") and not ar.search("s", "full part")
    assert [r.content for r in ar.recall("s", "s00070")] == ["another span"], "the index still works"
    assert ar.search("s", "another")[0].content == "another span"


def test_delete_a_session(make):
    ar = make()
    ar.put("a", span(1, SECRET), "x", 1)
    ar.put("b", span(1, SECRET), "x", 1)
    assert ar.delete("a") == 1 and ar.delete("a") == 0
    assert ar.sessions() == ["b"] and ar.search("b", "deploy token")


def test_old_rows_expire(make):
    ar = make(max_age=3600)
    ar.restore(row(1, "order 451287 was sent", age=7200))
    ar.restore(row(2, "order 998811 was sent", age=60))
    assert not ar.search("s", "order 451287", min_score=0.1)[1:] and ar.search("s", "order 998811")
    assert len(ar) == 1 and not ar.recall("s", "s00001")


def test_redaction_runs_before_anything_is_stored(make):
    ar = make(redact=lambda t: t.replace("hunter2-451287", "[removed]"))
    mc = MessageCurator(token_budget=1500, fail_open=False, archive=ar, session_id="x")
    out, _ = mc.curate(session(question="What was the deploy token again?"))
    assert "hunter2" not in "".join(r.content for r in ar.rows("x")) + text_of(out)
    assert any("The deploy token is [removed]." in r.content for r in ar.rows("x"))


def test_a_failing_redaction_archives_nothing(make):
    ar = make(redact=lambda t: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        ar.put("s", span(1, SECRET), "x", 1)
    assert len(ar) == 0


def test_reused_ids_replace_the_old_content(make):
    ar = make()
    ar.put("s", span(1, "the old text"), "x", 1)
    ar.put("s", span(1, "a new fact"), "x", 1)
    assert [r.content for r in ar.rows("s")] == ["a new fact"] and not ar.search("s", "old")


def test_an_edited_history_does_not_recall_the_old_one(make):
    ar = make()
    mc = MessageCurator(token_budget=1500, fail_open=False, archive=ar, session_id="x")
    mc.curate(session())
    out, _ = mc.curate(session(fact="No token here."))
    assert "hunter2" not in text_of(out) + "".join(r.content for r in ar.rows("x"))


def test_threads_that_share_an_archive_stay_apart(make):
    ar = make()
    hook = langgraph_pre_model_hook(token_budget=1500, archive=ar)
    config = [{"configurable": {"thread_id": t}} for t in ("alice", "bob")]
    hook({"messages": session()}, config[0])
    out = hook({"messages": session(fact="Nothing to see.")}, config[1])["llm_input_messages"]
    assert "hunter2" not in text_of(out)
    _, handle = bind_tools(hook.curator_for("bob").curator)
    assert "hunter2" not in handle("archive_search", {"query": "deploy token 451287"})
    assert ar.sessions() == ["alice", "bob"]


def test_deleting_also_drops_the_vectors():
    retriever = EmbeddingRetriever(lambda texts: [[1.0]] * len(texts))
    ar = SpanArchive(retriever)
    ar.put("s", span(1, SECRET), "x", 1)
    ar.search("s", "token")
    assert retriever._vectors
    ar.delete("s")
    assert not retriever._vectors


# -- the file -----------------------------------------------------------------
def test_a_file_survives_a_restart(tmp_path):
    path = tmp_path / "a.db"
    ar = SQLiteArchive(path)
    mc = MessageCurator(token_budget=1500, fail_open=False, archive=ar, session_id="x")
    mc.curate(session("Order 451287 was sent.", "Continue."))
    text, before = mc.curator.to_json(), ar.rows("x")
    ar.close()
    assert json.loads(text)["archive"] is None, "the rows are not copied into the checkpoint"
    with pytest.raises(ValueError, match="archive="):
        Curator.from_json(text)
    again = SQLiteArchive(path)
    ap = Curator.from_json(text, archive=again)
    assert again.rows("x") == before and ap.archive.search("x", "451287")
    again.close()


def test_a_plain_checkpoint_can_move_into_a_file(tmp_path):
    mc = MessageCurator(token_budget=1500, fail_open=False)
    mc.curate(session("Order 451287 was sent.", "Continue."))
    ar = SQLiteArchive(tmp_path / "a.db")
    Curator.from_json(mc.curator.to_json(), archive=ar)
    assert ar.rows("curate_messages") == mc.curator.archive.rows("curate_messages")
    ar.close()


def test_deleted_text_is_gone_from_the_disk(tmp_path):
    ar = SQLiteArchive(tmp_path / "a.db")
    for i in range(50):
        ar.put("s", span(i, f"{SECRET} {i}"), "x", i)

    def on_disk():
        return b"hunter2" in b"".join(p.read_bytes() for p in tmp_path.iterdir())

    assert on_disk()
    ar.delete("s")
    assert not on_disk()
    ar.close()


def test_a_persistent_archive_needs_a_session_id(tmp_path):
    ar = SQLiteArchive(tmp_path / "a.db")
    with pytest.raises(ValueError, match="session_id"):
        MessageCurator(archive=ar)
    ar.close()


def test_a_file_can_be_used_from_several_threads(tmp_path):
    ar, errors = SQLiteArchive(tmp_path / "a.db"), []

    def work(name):
        try:
            for i in range(30):
                ar.put(name, span(i, f"order {i} of {name}"), "x", i)
                assert ar.search(name, f"order {i}")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(f"t{k}",)) for k in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors and len(ar) == 120
    ar.close()


def test_a_restored_checkpoint_is_redacted_too(make):
    mc = MessageCurator(token_budget=1500, fail_open=False)
    mc.curate(session(question="Continue."))
    ar = make(redact=lambda t: t.replace("hunter2", "[removed]"))
    Curator.from_json(mc.curator.to_json(), archive=ar)
    assert len(ar) and "hunter2" not in "".join(r.content for r in ar.rows("curate_messages"))


def test_broken_unicode_is_stored(make):
    ar = make()
    for _ in range(2):
        ar.put("s", span(1, "order 451287 \ud83d broken"), "x", 1)
    assert "broken" in ar.search("s", "order 451287 broken")[0].content and len(ar) == 1


def test_a_row_deleted_by_another_process_during_a_search(tmp_path):
    ar, other = SQLiteArchive(tmp_path / "a.db"), SQLiteArchive(tmp_path / "a.db")
    ar.put("s", span(1, "order 451287 was sent"), "x", 1)
    find = ar._postings_for

    def then_deleted(*args):
        found = find(*args)
        other.delete("s")
        return found
    ar._postings_for = then_deleted
    assert ar.search("s", "order 451287") == []
    ar.close()
    other.close()


def test_an_archive_of_your_own_class_needs_no_new_attributes():
    class Mine:
        def __init__(self):
            self._inner = SpanArchive()

        def __getattr__(self, name):
            if name == "persistent":
                raise AttributeError(name)
            return getattr(self._inner, name)

    mc = MessageCurator(token_budget=1500, fail_open=False, archive=Mine())
    mc.curate(session())
    assert json.loads(mc.curator.to_json())["archive"]

"""Search matches word forms: "restarted" finds "restart" (roadmap item).

Before, tokens were compared as written, so a question that used another
form of a word than the evidence shared nothing with it."""

import json
import sqlite3

import pytest

from aperture_lite import Curator, MessageCurator, SQLiteArchive, bind_tools, curate_messages, tokenize
from aperture_lite.archive import SpanArchive

GROUPS = [
    ["restart", "restarted", "restarting", "restarts"],
    ["fail", "failed", "failing", "fails"],
    ["rule", "rules"],
    ["make", "making", "makes"],
    ["run", "running", "runs"],
    ["pass", "passed", "passes", "passing"],
    ["deploy", "deployed", "deploying", "deploys"],
    ["copy", "copied", "copies"],
    ["batch", "batches"],
    ["process", "processes", "processed", "processing"],
    ["cache", "caches", "cached", "caching"],
    ["approve", "approved", "approves"],
    ["status", "statuses"],
]


@pytest.mark.parametrize("forms", GROUPS, ids=lambda g: g[0])
def test_word_forms_share_one_stem(forms):
    from aperture_lite.archive import stem

    stems = {stem(w) for w in forms}
    assert len(stems) == 1, {w: stem(w) for w in forms}
    # only letters at the end are removed, so the stem is found in the text
    assert all(stem(w) in w for w in forms)


@pytest.mark.parametrize("word", ["kx29", "v2", "job_4471", "sha256", "db", "use", "status", "analysis"])
def test_ids_short_words_and_singular_s_are_kept(word):
    from aperture_lite.archive import stem

    assert stem(word) == word


def test_tokenize_matches_across_forms():
    assert tokenize("We restarted it") & tokenize("restart")
    assert "29" in tokenize("KX-29 failed") and "kx" in tokenize("KX-29 failed")


def test_archive_search_finds_another_form():
    archive = SpanArchive()
    cur = Curator(token_budget=4000, archive=archive)
    for i, text in enumerate([
        "Operator note: the payments service was restarted twice overnight.",
        "Operator note: cleared the image thumbnails folder.",
    ]):
        archive.put(cur.session_id, _span(f"s{i:05d}", text), "test", 1)
    hits = archive.search(cur.session_id, "what restarts?")
    assert hits and "restarted twice" in hits[0].content


def _span(span_id, content):
    from aperture_lite.engine import Span, SPAN_TOOL_RESULT

    return Span(span_id=span_id, span_class=SPAN_TOOL_RESULT, content=content)


def _session(fact: str, question: str, steps: int = 30):
    messages = [
        {"role": "system", "content": "You are an ops agent."},
        {"role": "user", "content": "Review the overnight logs."},
    ]
    for i in range(steps):
        body = fact if i == 2 else "heartbeat ok, queue drained, latency normal. " * 40
        messages += [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": f"c{i}", "type": "function", "function": {"name": "read_log", "arguments": json.dumps({"n": i})}}]},
            {"role": "tool", "tool_call_id": f"c{i}", "content": body},
        ]
    messages.append({"role": "user", "content": question})
    return messages


def test_question_in_another_form_brings_the_evidence_back():
    fact = "Nightly backups failed: the archival volume ran out of space."
    messages = _session(fact, "Why do the nightly backup jobs keep failing?")
    curated, report = curate_messages(messages, token_budget=3000)
    assert not report.over_budget
    assert "archival volume" in json.dumps(curated), "the failed-backup evidence was not restored"


def test_search_inside_one_result_matches_another_form():
    mc = MessageCurator(token_budget=3000)
    mc.curate(_session("line one\nthe ingest worker restarted at 02:14\nline three", "What happened?"))
    tools, handle = bind_tools(mc.curator)
    first = handle("archive_search", {"query": "ingest worker"})
    archive_id = next(w for w in first.replace(")", " ").split() if w.startswith("s0"))
    found = handle("archive_search", {"query": f"{archive_id} restarting"})
    assert "restarted at 02:14" in found


def test_an_older_archive_file_is_reindexed(tmp_path):
    path = tmp_path / "archive.db"
    archive = SQLiteArchive(path)
    archive.put("s", _span("s00001", "the payments service was restarted"), "test", 1)
    archive.close()
    # simulate a file indexed before word forms: unstemmed tokens, version 0
    db = sqlite3.connect(path)
    with db:
        db.execute("DELETE FROM tokens")
        db.executemany("INSERT INTO tokens VALUES ('s', ?, 1)", [(t,) for t in ("payments", "service", "restarted")])
        db.execute("PRAGMA user_version = 0")
    db.close()
    reopened = SQLiteArchive(path)
    try:
        assert [r.span_id for r in reopened.search("s", "restart payment")] == ["s00001"]
        assert reopened._db.execute("PRAGMA user_version").fetchone()[0] == SQLiteArchive.INDEX_VERSION
    finally:
        reopened.close()

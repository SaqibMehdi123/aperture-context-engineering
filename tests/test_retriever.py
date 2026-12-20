"""v0.14: an optional second search finds evidence that shares no word with the question."""

import pytest

from aperture_lite import (Curator, EmbeddingRetriever, Match, MessageCurator, SpanArchive, bind_tools,
                           curate_messages)
from aperture_lite.engine import INJECTION_MARKER
from test_rules import text_of

FACT = "Maria approved the refund for the Henderson account."
QUESTION = "Who signed off on giving the money back?"
CONCEPTS = ({"refund", "money", "back"}, {"approved", "signed", "off"}, {"log", "line", "ok"}, {"weather", "rain"}, {"read", "files"})


def embed(texts):
    """A stand-in for a model: one dimension per concept."""
    words = [set(t.lower().strip("?.!").replace(".", " ").split()) for t in texts]
    return [[float(len(w & c)) for c in CONCEPTS] + [0.01] for w in words]


def session(question=QUESTION, fact=FACT, filler=30):
    msgs = [{"role": "user", "content": "Read the files."}, {"role": "tool", "tool_call_id": "c", "content": fact}]
    for i in range(filler):
        msgs += [{"role": "assistant", "content": f"Next is part {i}."},
                 {"role": "tool", "tool_call_id": f"c{i}", "content": f"log line {i} ok\n" * 30}]
    return [*msgs, {"role": "user", "content": question}]


def curate(msgs, retriever=None, **options):
    return curate_messages(msgs, token_budget=1500, fail_open=False, retriever=retriever, **options)


def test_a_paraphrase_needs_the_retriever():
    assert FACT not in text_of(curate(session())[0])
    out, rep = curate(session(), EmbeddingRetriever(embed))
    assert FACT in text_of(out) and not rep.over_budget
    assert "re-admitted" in next(m["content"] for m in out if FACT in str(m["content"])).lower(), "labelled as data"


def test_unrelated_questions_bring_nothing_back():
    out, rep = curate(session("Will it rain today?"), EmbeddingRetriever(embed))
    assert not rep.re_admitted and FACT not in text_of(out)


def test_keyword_matches_still_work_and_come_first():
    class Wrong:
        def search(self, query, rows, k):
            return [Match(1.0, r) for r in rows if "part" in r.content][:k]

    out, _ = curate(session("What happened with order 451287?", "Order 451287 was sent."), Wrong())
    assert "Order 451287 was sent." in text_of(out)


def test_evidence_keeps_its_untrusted_marker():
    out, _ = curate(session(), EmbeddingRetriever(embed), taint_all_tool_output=True)
    assert INJECTION_MARKER in next(m["content"] for m in out if FACT in str(m["content"]))


def test_a_large_result_comes_back_as_an_excerpt_around_the_passage():
    big = "\n".join([*(f"log line {i} ok" for i in range(400)), FACT, *(f"log line {i} ok" for i in range(400))])
    out, rep = curate(session(fact=big), EmbeddingRetriever(embed))
    assert FACT in text_of(out) and not rep.over_budget
    assert rep.re_admitted[-1]["excerpt"]


@pytest.mark.parametrize("broken", [
    EmbeddingRetriever(lambda texts: 1 / 0),
    EmbeddingRetriever(lambda texts: []),
])
def test_a_failing_retriever_only_loses_its_own_matches(broken):
    mc = MessageCurator(token_budget=1500, fail_open=False, retriever=broken)
    out, _ = mc.curate(session("What happened with order 451287?", "Order 451287 was sent."))
    assert "Order 451287 was sent." in text_of(out)
    assert mc.curator.archive.retriever_error
    assert any(e["event"] == "retriever_error" for e in mc.curator.ledger.events)


def test_each_passage_is_embedded_once():
    seen = []

    def counting(texts):
        seen.extend(texts)
        return embed(texts)

    mc = MessageCurator(token_budget=1500, fail_open=False, retriever=EmbeddingRetriever(counting))
    msgs = session()
    mc.curate(msgs)
    mc.curate([*msgs, {"role": "assistant", "content": "Maria."}, {"role": "user", "content": "And who paid the money?"}])
    passages = [t for t in seen if "?" not in t and t != "Read the files."]  # both were also queries
    assert passages and len(passages) == len(set(passages))


def test_incremental_equals_one_shot():
    msgs, mc = session(), MessageCurator(token_budget=1500, fail_open=False, retriever=EmbeddingRetriever(embed))
    for n in range(1, len(msgs) + 1):
        out, _ = mc.curate(msgs[:n])
    assert out == curate(msgs, EmbeddingRetriever(embed))[0]


def test_a_restored_checkpoint_searches_by_meaning_again():
    mc = MessageCurator(token_budget=1500, fail_open=False)
    mc.curate(session("Continue."))
    text = mc.curator.to_json()
    ap = Curator.from_json(text, retriever=EmbeddingRetriever(embed))
    assert ap.archive.search(ap.session_id, QUESTION)[0].content == FACT
    assert not Curator.from_json(text).archive.search("curate_messages", QUESTION)


def test_the_archive_search_tool_uses_it():
    mc = MessageCurator(token_budget=1500, fail_open=False, retriever=EmbeddingRetriever(embed))
    mc.curate(session("Continue."))
    _, handle = bind_tools(mc.curator)
    assert FACT in handle("archive_search", {"query": QUESTION})


def test_passages_cover_the_text_in_order():
    r = EmbeddingRetriever(embed)
    for text in ("Short. " * 50, "x" * 1300, "第一句。第二句。" * 20, "a line that is long enough\n\n{\n}\nb", "", " \n "):
        squeezed = "".join("".join(r._passages(text)).split())
        assert squeezed == "".join(text.split())
        assert all(len(p) <= r.passage_chars * 8 for p in r._passages(text))


def test_search_without_a_retriever_is_unchanged():
    mc = MessageCurator(token_budget=1500, fail_open=False)
    mc.curate(session("Continue."))
    ar, sid = mc.curator.archive, mc.curator.session_id
    assert isinstance(ar, SpanArchive) and ar.retriever is None
    assert ar.search(sid, "log line 7") == [r for _, r in ar.search_scored(sid, "log line 7")]


def test_a_long_question_is_shortened_for_the_model():
    seen = []

    def limited(texts):
        seen.extend(texts)
        return embed(texts)

    ar = SpanArchive(EmbeddingRetriever(limited))
    ar.put("s", type("S", (), {"span_id": "s00001", "span_class": "tool_result", "content": FACT}), "x", 1)
    assert ar.similar("s", "pasted text " * 5000 + QUESTION)
    assert max(map(len, seen)) <= 2000

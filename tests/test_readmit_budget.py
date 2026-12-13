"""Re-admitted evidence must fit the room left in the token budget (#16).

Before 0.13.1 an archived span came back whole: one 60-row tool result
re-admitted into a 350-token budget sent ~1,021 tokens.
"""

import json

from aperture_lite import Curator, curate_messages, validate_messages
from aperture_lite.engine import estimate_tokens, readmit_excerpt

ROWS = [{"sku": f"SKU-{n:03}", "qty": n * 7 % 50, "note": "restock pending review"} for n in range(60)]


def _inventory_session(result_content):
    return [
        {"role": "user", "content": "Which items are low on stock?"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
            "function": {"name": "inventory", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": result_content},
        {"role": "assistant", "content": "SKU-014 is lowest."},
        {"role": "user", "content": "When does SKU-014 arrive?"},
    ]


def _readmitted(out):
    return [m for m in out if isinstance(m.get("content"), str)
            and m["content"].startswith("[re-admitted")]


def test_large_readmission_becomes_an_excerpt_within_budget():
    out, report = curate_messages(_inventory_session(json.dumps(ROWS)), token_budget=350)
    assert not report.over_budget
    sent = sum(estimate_tokens(m.get("content") or "") for m in out)
    assert sent <= 350
    (ra,) = _readmitted(out)
    assert '"SKU-014"' in ra["content"]  # the answer-bearing record came back
    assert "archive_search restores the full text" in ra["content"]
    assert validate_messages(out)["ok"]


def test_cohere_document_result_is_excerpted_too():
    doc = [{"type": "document", "document": {"id": "inv-1", "data": json.dumps(ROWS)}}]
    out, report = curate_messages(_inventory_session(doc), token_budget=350)
    assert not report.over_budget
    (ra,) = _readmitted(out)
    assert "SKU-014" in ra["content"]
    assert report.savings_frac > 0.5


def test_small_evidence_still_comes_back_whole():
    log = "\n".join(f"02:{i:02} INFO job {4400 + i} ok" for i in range(30))
    log += "\n03:21 ERROR job 4471 failed: credential KX-29 rejected"
    ap = Curator(token_budget=2000, session_id="whole")
    ap.system("You are an ops agent.")
    ap.ingest("Read the logs.", role="user")
    ap.ingest(log, role="tool")
    for i in range(40):
        ap.ingest(f"[noise {i}] " + "status nominal " * 30, role="tool")
        ap.prepare()
    ap.ingest("Which credential made job 4471 fail?", role="user")
    rep = ap.prepare()
    ra = [s for s in ap.window.spans if s.meta.get("re_admitted") == "true"]
    assert ra and ra[0].content == log and "excerpt" not in ra[0].meta
    assert not rep.over_budget


def test_no_room_means_no_readmission_and_a_ledger_entry():
    ap = Curator(token_budget=300, session_id="full", pin_first_user=False)
    ap.system("rules " * 200)  # the pinned system prompt alone exceeds the budget
    ap.ingest("start", role="user")
    ap.ingest(json.dumps(ROWS), role="tool")
    for i in range(6):
        ap.ingest(f"[noise {i}] filler", role="tool")
        ap.prepare()
    ap.ingest("When does SKU-014 arrive?", role="user")
    ap.prepare()
    assert not any(s.meta.get("re_admitted") == "true" for s in ap.window.spans)
    assert any(e.get("event") == "readmit_skipped" for e in ap.ledger.events)


def test_excerpt_helper_respects_its_cap_across_scripts():
    urdu = "\n".join(f"سطر {i}: معمول کی کارروائی جاری ہے" for i in range(200)) + "\nآرڈر 7781 منسوخ"
    for text, term in ((json.dumps(ROWS), "SKU-014"), (urdu, "7781")):
        for cap in (40, 80, 200):
            e = readmit_excerpt(text, {term}, cap, note="[excerpt]")
            assert e is not None and estimate_tokens(e) <= cap
            assert term in e
    assert readmit_excerpt(json.dumps(ROWS), {"SKU-014"}, 10) is None

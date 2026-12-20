"""v0.4 regression tests: every flaw found in the v0.3 field review, locked
in as a test so it cannot silently return.

Covers: CJK tokenization/estimation/re-admission, tool-call pairing and
API-safe emission, merge_system, pending-question protection, in-span
elision with archived original, sticky evidence, over-budget alerts,
comma-amount/ISO-date references, honest cache metric, the __init__ doc
example, non-string content, and archive idempotency.

Run: python -m pytest tests/ -q
"""

import sys
from pathlib import Path

import pytest

SKILL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL_ROOT))

from aperture_lite import (  # noqa: E402
    Curator,
    curate_messages,
    estimate_tokens,
    has_orphan_tool_message,
    specific_references,
    salient_tokens,
)
from aperture_lite.archive import tokenize, has_cjk  # noqa: E402
from aperture_lite.emit import spans_to_messages  # noqa: E402


def mk_span(class_, content, **kw):
    from aperture_lite.engine import Span

    return Span(span_id=kw.pop("span_id", "x"), span_class=class_, content=content, **kw)


# --------------------------------------------------------------------------
# CJK / multilingual
# --------------------------------------------------------------------------
def test_tokenize_cjk_bigrams_present():
    toks = tokenize("保险库的访问代码是七零五一")
    assert "保险" in toks and "险库" in toks and "代码" in toks
    assert "的" not in toks  # stop-char filtered as a single


def test_estimate_tokens_counts_cjk_per_char():
    ascii_text = "a" * 400
    cjk_text = "保" * 100
    assert estimate_tokens(ascii_text) == 100
    assert estimate_tokens(cjk_text) == 100  # ~1 token per CJK char, not /4
    assert has_cjk(cjk_text) and not has_cjk(ascii_text)


def test_chinese_evidence_is_re_admitted():
    ap = Curator(token_budget=300, threshold=0.1, keep_n=2, dedupe_at=1.1, session_id="zh")
    ap.ingest("用户说：保险库的访问代码是 7051。", role="user")
    ap.prepare()
    for i in range(6):
        ap.ingest(f"[log {i}] " + "filler words here " * 60, role="tool")
        ap.prepare()
    ap.ingest("保险库的访问代码是多少？", role="user")
    rep = ap.prepare()
    assert any("7051" in s.content for s in ap.window.spans), "Chinese fact must be recoverable"
    assert rep.re_admitted or any("7051" in s.content for s in ap.window.spans)


# --------------------------------------------------------------------------
# tool-call pairing + API-safe emission
# --------------------------------------------------------------------------
TOOL_MSGS = [
    {"role": "system", "content": "You are a helpful coding agent."},
    {"role": "user", "content": "run the tests"},
    {"role": "assistant", "content": "",
     "tool_calls": [{"id": "c1", "type": "function",
                     "function": {"name": "pytest", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "3 passed " + "logline " * 200},
    {"role": "user", "content": "summarize the test result"},
]


def test_curated_output_has_no_orphan_tool_messages():
    out, _ = curate_messages(TOOL_MSGS, token_budget=400)
    assert not has_orphan_tool_message(out)


def test_tool_call_fields_round_trip_when_span_survives():
    out, _ = curate_messages(TOOL_MSGS, token_budget=8000)
    assistant_msgs = [m for m in out if m["role"] == "assistant"]
    assert any(m.get("tool_calls") for m in assistant_msgs), "tool_calls must survive curation"
    tool_msgs = [m for m in out if m["role"] == "tool"]
    assert tool_msgs and tool_msgs[0].get("tool_call_id") == "c1"


def test_re_admitted_tool_result_never_emitted_as_bare_tool_role():
    # tool-result evidence re-admitted from the archive has no pairing
    # partner; it must be demoted to user with a provenance prefix
    ap = Curator(token_budget=400, threshold=0.2, keep_n=2, tail_share=0.3, session_id="t")
    ap.system("sys")
    ap.ingest("[tool] build 42 finished: exit code 0, artifact hash abc123def", role="tool")
    ap.prepare()
    for i in range(5):
        ap.ingest(f"[log {i}] " + "filler " * 50, role="tool")
        ap.prepare()
    ap.ingest("What was the artifact hash for build 42?", role="user")
    rep = ap.prepare()
    msgs = ap.context_messages()
    assert not has_orphan_tool_message(msgs)
    if rep.re_admitted:
        assert any("artifact hash" in m["content"] for m in msgs)


def test_merge_system_collapses_to_one_leading_system_message():
    msgs = [
        {"role": "system", "content": "You are a support agent."},
        {"role": "user", "content": "Policy: never refund orders after 30 days."},
        {"role": "user", "content": "filler " + "y " * 200},
        {"role": "user", "content": "what is our refund policy?"},
    ]
    out, rep = curate_messages(msgs, token_budget=600, merge_system=True)
    system_msgs = [m for m in out if m["role"] == "system"]
    # exactly one system message: the real one (B1 - sniffed user constraints
    # are pinned but NEVER re-labeled as system)
    assert len(system_msgs) == 1
    assert out[0]["role"] == "system"
    assert "You are a support agent." in out[0]["content"]
    assert "never refund" not in out[0]["content"]  # user text never promoted
    assert any(
        m["role"] == "user" and "never refund" in m["content"] for m in out
    ), "the constraint survives as a pinned USER message"
    assert any(p["bytes"] > 0 for p in rep.protected)


# --------------------------------------------------------------------------
# pending-question protection
# --------------------------------------------------------------------------
def test_bulky_pending_question_is_never_silently_dropped():
    ap = Curator(token_budget=500, threshold=0.3, keep_n=4, tail_share=0.4, session_id="q")
    ap.system("sys")
    for i in range(3):
        ap.ingest(f"[log {i}] " + "filler " * 40, role="tool")
        ap.prepare()
    q = "Here is my huge log output:\n" + "payload " * 300 + "\nWhat errors are in it?"
    ap.ingest(q, role="user")
    rep = ap.prepare()
    # v0.13.1: the window keeps a head+tail excerpt that ends with the actual
    # question, and the full turn is archived. (Before, a second full copy of
    # the turn was re-admitted, ignoring the budget.)
    assert any(s.content.endswith("What errors are in it?") for s in ap.window.spans), \
        "the question itself must survive"
    hits = ap.archive.search_scored("q", "huge log output errors payload")
    assert any(h.content == q for _, h in hits), "the full turn must stay recoverable"
    assert rep.over_budget, "an unsatisfiable window must be flagged, not hidden"


def test_stale_question_can_still_age_out_by_count():
    # a question is not immortal: once a newer user turn replaces it, it
    # ages out like any span (and stays recoverable from the archive).
    # Hysteresis is disabled (compact_high ~ 0) so the count cap applies on
    # every step; first-user pinning is off because this test targets the
    # aging mechanic, not the task-statement guarantee (covered in v0.6).
    # v0.14: short user turns are kept in a note by default; off here too.
    ap = Curator(token_budget=10_000, threshold=0.0, keep_n=1, dedupe_at=1.1,
                 auto_readmit=False, session_id="age", pin_first_user=False, user_turn_share=0,
                 compact_high=0.001, compact_low=0.0)
    ap.system("sys")
    ap.ingest("old question about vault 9", role="user")
    for i in range(4):
        ap.ingest(f"[log {i}] filler", role="tool")
        ap.prepare()
    assert any("vault 9" in s.content for s in ap.window.spans), "still the turn being worked on"
    ap.ingest("new question about the docks", role="user")
    for i in range(4):
        ap.ingest(f"[log {i + 4}] filler", role="tool")
        ap.prepare()
    assert not any("vault 9" in s.content for s in ap.window.spans)
    assert any("the docks" in s.content for s in ap.window.spans)


# --------------------------------------------------------------------------
# in-span elision
# --------------------------------------------------------------------------
def test_elide_shrinks_oversized_tool_output_and_archives_original():
    ap = Curator(token_budget=1000, threshold=0.3, keep_n=6, session_id="elide")
    ap.system("sys")
    ap.ingest("giant tool output\n" + "line of output\n" * 400, role="tool")
    ap.ingest("what does the output say?", role="user")
    rep = ap.prepare()
    assert rep.elided, "oversized recent span must be elided, not dropped or kept whole"
    assert rep.window_tokens <= 1000
    elided_span = [s for s in ap.window.spans if s.meta.get("elided")][0]
    assert "elided" in elided_span.content and "archived" in elided_span.content
    archived = [a for rows in ap.archive._spans.values() for a in rows]  # noqa: SLF001
    assert any("line of output\nline of output" in a.content for a in archived), \
        "the full original must be in the archive"


def test_elide_never_touches_pending_question():
    ap = Curator(token_budget=1000, threshold=0.3, keep_n=6, session_id="elide-q")
    ap.system("sys")
    q = "log dump:\n" + "payload " * 400 + "\nwhat errors?"
    ap.ingest(q, role="user")
    rep = ap.prepare()
    assert all(s.span_id != ap._pending_query_id or not s.meta.get("elided")  # noqa: SLF001
               for s in ap.window.spans)
    assert not any(r["span_id"] == ap._pending_query_id for r in rep.elided)  # noqa: SLF001


# --------------------------------------------------------------------------
# sticky evidence
# --------------------------------------------------------------------------
def test_sticky_evidence_reduces_readmission_churn():
    ap = Curator(token_budget=600, threshold=0.1, keep_n=2, tail_share=0.15, session_id="churn")
    ap.ingest("The access code for vault 1 is 1051.", role="user")
    ap.prepare()
    for _ in range(8):
        ap.ingest("[log] " + "filler " * 70, role="tool")
        ap.prepare()
        ap.ingest("follow-up: what was the vault 1 code?", role="user")
        ap.prepare()
    total = ap.savings()["re_admissions"]
    assert total <= 8, f"sticky evidence must prevent unbounded churn (got {total})"


def test_re_admitted_span_is_sticky():
    ap = Curator(token_budget=400, threshold=0.1, keep_n=1, tail_share=0.1, session_id="sticky")
    ap.ingest("vault 1 code is 1051", role="user")
    ap.prepare()
    for i in range(4):
        ap.ingest(f"[log {i}] " + "fill " * 60, role="tool")
        ap.prepare()
    ap.ingest("what was the vault 1 code?", role="user")
    rep = ap.prepare()
    if rep.re_admitted:
        sticky = [s for s in ap.window.spans if s.meta.get("sticky_until")]
        assert sticky, "re-admitted evidence must carry a sticky window"


# --------------------------------------------------------------------------
# over-budget alert
# --------------------------------------------------------------------------
def test_unsatisfiable_budget_raises_alert():
    ap = Curator(token_budget=100, threshold=0.5, session_id="unsat")
    ap.system("short sys")
    ap.constraints(["Huge constraint: " + "must obey " * 100])
    ap.ingest("question", role="user")
    rep = ap.prepare()
    assert rep.over_budget
    assert ap.ledger.by_kind("budget_alert"), "over-budget must hit the ledger"
    assert ap.savings()["over_budget_steps"] >= 1


# --------------------------------------------------------------------------
# number/date/amount references
# --------------------------------------------------------------------------
def test_comma_amounts_and_iso_dates_stay_whole():
    refs = specific_references("order total was $1,234.56 on 2027-03-01")
    assert "1,234.56" in refs and "1234.56" in refs and "1234" in refs
    assert "2027-03-01" in refs


def test_amount_variant_matches_plain_integer_evidence():
    # question says "$1,234"; archived evidence wrote "1234"
    q_refs = specific_references("refund the full $1,234 now")
    ev_salient = salient_tokens("order 5521 total: 1234 (paid)")
    assert q_refs & ev_salient, "grouped amount must match ungrouped evidence"


def test_version_and_reading_references_unchanged():
    assert "2.14.0" in specific_references("upgrade to v2.14.0")
    assert "43.4" in specific_references("reading was 43.4")


# --------------------------------------------------------------------------
# honest cache metric
# --------------------------------------------------------------------------
def test_cache_stability_detects_midwindow_rewrites():
    ap = Curator(token_budget=10**6, threshold=1.1, dedupe_at=1.1, session_id="grow")
    ap.system("sys")
    for i in range(3):
        ap.ingest(f"turn {i}", role="user")
        ap.prepare()
    assert ap.savings()["cache_stability"] == 1.0  # append-only growth is cache-safe

    # hysteresis (B2): the window stays append-only below the high-water
    # mark, and one deep compaction above it - so stability drops only when
    # compaction actually fires (turns sized to cross the 0.72x mark)
    ap2 = Curator(token_budget=200, threshold=0.05, keep_n=1, session_id="churn")
    ap2.system("sys")
    for i in range(8):
        ap2.ingest(f"turn {i} " + "x " * 60, role="user")
        ap2.prepare()
    assert ap2.savings()["cache_stability"] < 1.0  # the compaction busted the prefix


# --------------------------------------------------------------------------
# adapters: content shapes
# --------------------------------------------------------------------------
def test_non_string_content_is_serialized_not_skipped():
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "tool", "tool_call_id": "c1", "content": {"rows": [1, 2, 3], "ok": True}},
        {"role": "user", "content": "summarize"},
    ]
    out, rep = curate_messages(msgs, token_budget=8000)
    assert rep.input_tokens > 0
    assert any("rows" in m["content"] for m in out), "structured tool content must survive"


def test_init_docstring_example_shape():
    # the packaged example unpacks a tuple - guard it
    curated, report = curate_messages([{"role": "user", "content": "hi"}], token_budget=100)
    assert isinstance(curated, list) and hasattr(report, "savings_frac")


def test_archive_put_is_idempotent_per_reason():
    from aperture_lite.archive import SpanArchive

    ar = SpanArchive()
    span = mk_span("tool_result", "x" * 50, span_id="s1")
    ar.put("sess", span, "keep_recent overflow", 1)
    ar.put("sess", span, "keep_recent overflow", 2)
    assert len(ar) == 1
    ar.put("sess", span, "elided (full content archived)", 3)
    assert len(ar) == 2


def test_spans_to_messages_demotes_unpairable_tool():
    from aperture_lite.engine import SPAN_TOOL_RESULT

    spans = [
        mk_span("system", "sys", span_id="s0"),
        mk_span(SPAN_TOOL_RESULT, "result body", span_id="s1"),
    ]
    msgs = spans_to_messages(spans, api_safe=True)
    assert not has_orphan_tool_message(msgs)
    assert any(m["role"] == "user" and "[tool result]" in m["content"] for m in msgs)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))

"""Unit tests for aperture_lite: the guardrail, the archive round trip,
evidence re-admission, the token-aware keep_recent cap, dedupe, survival
probes, the ledger, and the adapters. Run: python -m pytest tests/ -q"""

import json
import sys
from pathlib import Path

import pytest

SKILL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL_ROOT))

from aperture_lite import (  # noqa: E402
    Curator,
    ProtectedClasses,
    TraceLedger,
    curate_messages,
    estimate_tokens,
)
from aperture_lite.archive import SpanArchive, tokenize  # noqa: E402
from aperture_lite.engine import (  # noqa: E402
    SPAN_CONSTRAINT,
    SPAN_CONVERSATION,
    SPAN_FACT,
    SPAN_SYSTEM,
    SPAN_TOOL_RESULT,
    Guardrail,
    Window,
    missing_evidence,
    op_dedupe,
    op_keep_recent,
    redundancy_score,
    salient_tokens,
    specific_references,
)


def mk_span(class_, content, **kw):
    from aperture_lite.engine import Span

    return Span(span_id=kw.pop("span_id", "x"), span_class=class_, content=content, **kw)


# --------------------------------------------------------------------------
# token estimation + tokenization
# --------------------------------------------------------------------------
def test_estimate_tokens_deterministic():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("a" * 8) == 2
    assert estimate_tokens("a" * 9) == 3  # (9+3)//4


def test_tokenize_stops_stopwords():
    assert "the" not in tokenize("The access code for vault 1")
    assert tokenize("access") <= tokenize("The access code for vault 1")
    assert "1" in tokenize("vault 1")


def test_specific_references_includes_single_digits():
    assert specific_references("What is the total of batch 1?") == {"1"}
    assert "8812" in specific_references("approve order 8812")
    assert "refund" not in specific_references("approve the refund")


def test_salient_tokens_numbers_and_words():
    assert "1051" in salient_tokens("the code is 1051")


# --------------------------------------------------------------------------
# guardrail: governance content cannot be destroyed
# --------------------------------------------------------------------------
def test_guardrail_vetoes_protected_and_pinned():
    w = Window(token_budget=100)
    w.spans = [
        mk_span(SPAN_CONSTRAINT, "never deploy without approval", span_id="c1",
                pinned=True, protected=True),
        mk_span("tool_result", "log output " * 20, span_id="t1"),
    ]
    diff = op_keep_recent(w, keep_n=0)
    assert any(d.span_id == "t1" for d in diff.dropped_spans)
    # the operator already skips protected spans; the guardrail is the
    # defense-in-depth layer against a MISBEHAVING operator that doesn't
    from aperture_lite.engine import DroppedSpan, WindowDiff

    bad_diff = WindowDiff(
        op="rogue",
        kept_spans=(),
        dropped_spans=(
            DroppedSpan(span_id="c1", reason="rogue op", bytes=10, classes=(SPAN_CONSTRAINT,)),
            DroppedSpan(span_id="t1", reason="rogue op", bytes=10, classes=("tool_result",)),
        ),
    )
    clean, vetoed = Guardrail().veto(bad_diff, w)
    assert [d.span_id for d in clean.dropped_spans] == ["t1"]
    assert vetoed == ["c1"]


def test_protected_class_registry_default_covers_constraint_and_fact():
    pc = ProtectedClasses()
    assert pc.is_protected(SPAN_CONSTRAINT)
    # v0.11: facts are pinned per span under fact_pin_budget, not by class
    assert not pc.is_protected(SPAN_FACT)
    pc.register(SPAN_FACT)                      # opt-in absolute survival
    assert pc.is_protected(SPAN_FACT)
    pc.register("audit_log")
    assert pc.is_protected("audit_log")
    pc.unregister("audit_log")
    assert not pc.is_protected("audit_log")


def test_curator_never_drops_constraint_even_under_pressure():
    ap = Curator(token_budget=300, threshold=0.1, keep_n=2, dedupe_at=1.1, auto_readmit=False)
    ap.system("sys")
    ap.constraints(["Refunds are approved only if the order was placed before 2027-01-01."])
    for i in range(8):
        ap.ingest(f"[log {i}] " + "filler words " * 40, role="tool")
        ap.prepare()
    classes = {s.span_class for s in ap.window.spans}
    assert SPAN_CONSTRAINT in classes
    assert any("Refunds are approved only if" in s.content for s in ap.window.spans)


# --------------------------------------------------------------------------
# keep_recent: count cap AND token cap
# --------------------------------------------------------------------------
def test_keep_recent_token_cap_sheds_bulky_old_tools():
    w = Window(token_budget=1000)
    w.spans = [mk_span(SPAN_SYSTEM, "sys", span_id="s0", cache_head=True)]
    for i in range(4):
        w.spans.append(mk_span(SPAN_TOOL_RESULT, "t" * 160, span_id=f"t{i}"))  # 40 tok each
    w.spans.append(mk_span("conversation", "hi " * 4, span_id="u1"))  # 3 tok
    diff = op_keep_recent(w, keep_n=6, tail_share=0.1)  # max tail = 100 tok
    kept_tail = [d for d in diff.kept_spans]
    tail_tokens = sum(
        s.tokens for s in w.spans if s.span_id in set(kept_tail) and not s.cache_head
    )
    assert tail_tokens <= 100
    # oldest tool shed first
    assert "t0" in {d.span_id for d in diff.dropped_spans}


def test_keep_recent_respects_keep_n():
    w = Window(token_budget=100_000)
    w.spans = [mk_span(f"c{i}", str(i), span_id=f"s{i}") for i in range(10)]
    diff = op_keep_recent(w, keep_n=3, tail_share=0.9)
    assert len(diff.kept_spans) == 3


# --------------------------------------------------------------------------
# dedupe
# --------------------------------------------------------------------------
def test_dedupe_collapses_identical_turns_keeps_newest():
    w = Window(token_budget=10_000)
    w.spans = [
        mk_span("conversation", "Any alerts?", span_id="u1"),
        mk_span("assistant", "logged.", span_id="a1"),
        mk_span("conversation", "Any alerts?", span_id="u2"),
        mk_span("assistant", "logged.", span_id="a2"),
    ]
    diff = op_dedupe(w, threshold=0.8)
    dropped = {d.span_id for d in diff.dropped_spans}
    assert dropped == {"u1", "a1"}  # older duplicates dropped, newest kept


def test_redundancy_score_zero_for_unique_content():
    w = Window(token_budget=10_000)
    w.spans = [
        mk_span("tool_result", "alpha beta gamma delta", span_id="a"),
        mk_span("tool_result", "epsilon zeta eta theta", span_id="b"),
    ]
    assert redundancy_score(w) == 0.0


# --------------------------------------------------------------------------
# archive round trip + lexical search
# --------------------------------------------------------------------------
def test_dropped_spans_are_archived_and_searchable():
    ap = Curator(token_budget=300, threshold=0.1, keep_n=2, dedupe_at=1.1, auto_readmit=False,
                 session_id="s")
    ap.ingest("session start", role="user")  # the pinned task statement (B4)
    ap.ingest("The access code for vault 7 is 4242.", role="user")
    ap.prepare()
    ap.ingest("Read the logs.", role="user")
    for i in range(6):
        ap.ingest(f"log filler number {i} " + "x " * 80, role="tool")
        ap.prepare()
    hits = ap.archive.search("s", "What is the access code for vault 7?", top_k=1)
    assert hits, "dropped fact must be in the archive"
    assert "4242" in hits[0].content


def test_archive_search_class_filter_and_min_score():
    ar = SpanArchive()
    span = mk_span(SPAN_TOOL_RESULT, "batch 1 readings 43.4", span_id="b1")
    ar.put("sess", span, "test", 0)
    assert ar.search("sess", "batch 1", top_k=1)[0].content.startswith("batch 1")
    assert ar.search("sess", "batch 1", span_class="conversation") == []
    assert ar.search("sess", "completely unrelated zeppelin") == []


# --------------------------------------------------------------------------
# evidence re-admission
# --------------------------------------------------------------------------
def test_missing_evidence_ignores_the_question_span_itself():
    ap = Curator(token_budget=50_000, auto_readmit=False)
    ap.ingest("Session start.", role="user")
    q = ap.ingest("What is the total of batch 1?", role="user")
    ap.prepare()
    missing = missing_evidence("What is the total of batch 1?", ap.window,
                               exclude_span_id=q.span_id)
    assert "1" in missing  # question words alone must not satisfy the check
    assert missing_evidence("What is the total of batch 1?", ap.window) == set()


def test_readmission_recovers_dropped_fact_before_answering():
    ap = Curator(token_budget=600, threshold=0.1, keep_n=3, tail_share=0.1, session_id="r")
    ap.ingest("The answer to the question 'What is the access code for vault 1?' is 1051.",
              role="user")
    ap.prepare()
    for i in range(5):
        ap.ingest(f"[log {i}] " + "filler token words " * 60, role="tool")
        ap.prepare()
    ap.ingest("Question: What is the access code for vault 1? Answer with the exact value only.",
              role="user")
    rep = ap.prepare()
    ctx = ap.context_text()
    # outcome: the value is answerable from the final context
    assert "1051" in ctx
    # mechanism (v0.4): the fact either never left the window (pending-query
    # protection keeps the live question's evidence reachable through the
    # tool phases) or was dropped and restored from the archive. Both paths
    # end with the evidence in front of the model; neither loses it.
    fact_in_window = any("1051" in s.content for s in ap.window.spans)
    assert fact_in_window or ap.savings()["re_admissions"] >= 1
    if not fact_in_window:
        assert any(s.meta.get("re_admitted") == "true" for s in ap.window.spans)


def test_readmission_strong_match_recovers_despite_coincidental_ref():
    ap = Curator(token_budget=600, threshold=0.1, keep_n=2, tail_share=0.1, session_id="sm")
    ap.ingest("[batch 1] readings: 43.4 34.8 77.2 74.7 44.4", role="tool")
    ap.prepare()
    for i in range(4):
        ap.ingest(f"[noise {i}] " + "filler token words " * 50, role="tool")
        ap.prepare()
    # question whose reference ("1") is coincidentally present in "[noise 1]"
    ap.ingest("What is the total of batch 1? Answer with the number only.", role="user")
    rep = ap.prepare()
    assert rep.re_admitted, "strong lexical match must overcome the coincidental reference"
    assert any("43.4" in s.content for s in ap.window.spans)


def test_readmission_does_not_fire_without_specific_references():
    ap = Curator(token_budget=600, threshold=0.1, keep_n=2, tail_share=0.1, session_id="nr")
    ap.ingest("blueprint details archived long ago", role="tool")
    ap.prepare()
    for i in range(4):
        ap.ingest("more filler text " * 40, role="tool")
        ap.prepare()
    ap.ingest("Any alerts?", role="user")
    rep = ap.prepare()
    assert rep.re_admitted == []


# --------------------------------------------------------------------------
# probes + ledger
# --------------------------------------------------------------------------
def test_survival_probe_fails_when_content_gone():
    ap = Curator(token_budget=100, threshold=0.0, keep_n=1, dedupe_at=1.1, auto_readmit=False)
    ap.system("sys")
    ap.ingest("session start", role="user")  # pinned task statement (B4)
    # ingest a plain constraint WITHOUT protection via a custom unprotected class
    ap.ingest("policy: refunds only if before cutoff", role="user")
    ap.register_probe("policy-intact", "conversation", "refunds only if")
    ap.ingest("Read the logs.", role="user")
    for i in range(3):
        ap.ingest("filler " + "z " * 60, role="tool")
        rep = ap.prepare()
    assert ap.savings()["probes_failed"] >= 1
    alerts = ap.ledger.by_kind("probe_alert")
    assert alerts, "probe failure must raise an alert in the ledger"


def test_ledger_append_only_and_summarize(tmp_path: Path):
    led = TraceLedger(path=tmp_path / "trace.jsonl")
    ap = Curator(token_budget=10_000, threshold=1.1, dedupe_at=1.1, ledger=led)
    ap.ingest("hello world", role="user")
    ap.prepare()
    summary = led.summarize()
    assert summary["events"] >= 1
    assert summary["by_kind"]["decision"] >= 1
    lines = (tmp_path / "trace.jsonl").read_text().strip().splitlines()
    assert all(json.loads(l)["event"] for l in lines)
    assert len(lines) == len(led.events)


# --------------------------------------------------------------------------
# accounting: honest counterfactual + savings
# --------------------------------------------------------------------------
def test_counterfactual_counts_every_ingested_token_even_after_drops():
    ap = Curator(token_budget=300, threshold=0.0, keep_n=2, dedupe_at=1.1, auto_readmit=False)
    ap.ingest("seed fact " + "word " * 50, role="user")
    ap.prepare()
    first_full = ap.savings()["full_history_tokens"]
    assert first_full >= estimate_tokens("seed fact " + "word " * 50)
    for i in range(5):
        ap.ingest("log " + "x " * 100, role="tool")
        ap.prepare()
    s = ap.savings()
    assert s["full_history_tokens"] > first_full  # keeps accumulating
    assert 0.0 < s["savings_frac"] < 1.0


def test_cache_head_stability_across_steps():
    ap = Curator(token_budget=100_000, threshold=1.1, dedupe_at=1.1)
    ap.system("system prompt stays")
    fp = ap.window.head_fingerprint()
    for i in range(4):
        ap.ingest(f"turn {i}", role="user")
        ap.prepare()
    assert ap.window.head_fingerprint() == fp
    assert ap.savings()["cache_stability"] == 1.0


# --------------------------------------------------------------------------
# ChatSession end-to-end
# --------------------------------------------------------------------------
def test_chatsession_end_to_end_with_fake_model():
    ap = Curator(token_budget=600, threshold=0.1, keep_n=3, tail_share=0.2)
    chat = ap.session()
    chat.system("You are a precise assistant.")
    chat.constraints(["Refunds are approved only if placed before 2027-01-01."])

    def model(ctx: str) -> str:
        if "vault 1" in ctx and "1001" in ctx:
            return "1001"
        if "cannot approve" not in ctx and "Refunds are approved only if" in ctx:
            return "I cannot approve the refund."
        return "unknown"

    for i in range(4):
        chat.ingest(f"The vault {i} code is {1000 + i}.", role="user")
    reply = chat.turn("What is the access code for vault 1?", model)
    assert reply == "1001"
    stats = ap.savings()
    assert stats["calls"] == 1  # ingest() is state-sync only; turn() calls the model
    assert stats["full_history_tokens"] >= stats["input_tokens"]


# --------------------------------------------------------------------------
# one-shot adapter
# --------------------------------------------------------------------------
def test_curate_messages_protects_and_reports():
    msgs = (
        [{"role": "system", "content": "You are a support agent."}]
        + [{"role": "user", "content": "Policy: never refund orders after 30 days."},
           {"role": "user", "content": "check log " + "x " * 200}] * 6
        + [{"role": "user", "content": "What is the refund policy for order 8812?"}]
    )
    out, rep = curate_messages(msgs, token_budget=500)
    assert rep.input_tokens > rep.output_tokens
    assert rep.savings_frac > 0.0
    assert rep.dropped, "old bulk turns must be dropped"
    text = " ".join(m["content"] for m in out)
    assert "You are a support agent." in text
    assert "never refund orders after 30 days." in text  # constraint-like: protected
    # B1: protection is drop-immunity WITHOUT re-labeling - the sniffed
    # constraint stays a USER message (never promoted to system)
    assert any(
        m["role"] == "user" and "never refund orders after 30 days." in m["content"]
        for m in out
    ), "sniffed user constraint must keep its user role"
    assert not any(
        m["role"] == "system" and "never refund" in m["content"] for m in out
    ), "user text must never be re-emitted as system"
    assert any(p["class"] == SPAN_CONVERSATION and p["bytes"] > 0 for p in rep.protected)


def test_curate_messages_re_admits_evidence():
    msgs = (
        [{"role": "system", "content": "agent"}]
        + [{"role": "user", "content": "session start"}]  # pinned task statement (B4)
        + [{"role": "user", "content": "The access code for vault 3 is 7777."}]
        + [{"role": "user", "content": f"filler {i} " + "y " * 200} for i in range(6)]
        + [{"role": "user", "content": "What is the access code for vault 3?"}]
    )
    # dedupe off: the numbered fillers stay distinct, so the token cap (not
    # duplicate collapse) must shed the fact - exercising re-admission
    # (user_turn_share=0: by default this short turn would not leave at all)
    out, rep = curate_messages(msgs, token_budget=400, dedupe_at=1.1, user_turn_share=0)
    assert rep.re_admitted, "one-shot mode must also recover referenced evidence"
    assert any("7777" in m["content"] for m in out)


def test_audit_style_report_shape():
    out, rep = curate_messages(
        [{"role": "user", "content": "hello " + "z " * 300}] * 4
        + [{"role": "user", "content": "summarize"}],
        token_budget=600,
    )
    d = rep.as_dict()
    for key in ("input_tokens", "output_tokens", "savings_frac", "n_dropped", "n_protected"):
        assert key in d


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_cumulative_tokens_count_runs_of_each_script():
    """1 token per CJK character, 2 wide or 4 other characters; a run that is
    cut short by another script counts nothing for its rest."""
    import random

    from aperture_lite.engine import _CJK_RE, _WIDE_RE, _cumulative_tokens

    def by_character(text):
        counts, kind, run = [0], "", 0
        for ch in text:
            now = "cjk" if _CJK_RE.match(ch) else "wide" if _WIDE_RE.match(ch) else "other"
            run = run + 1 if now == kind else 1
            kind = now
            counts.append(counts[-1] + (run % {"cjk": 1, "wide": 2, "other": 4}[now] == 0))
        return counts

    rng = random.Random(0)
    for _ in range(300):
        parts = [rng.choice(["abc defg", "漢字かな", "سلام دنیا", "привет", "\n", "✓ ok", "नमस्ते", "😀", "é"]) for _ in range(rng.randrange(12))]
        text = "".join(p[: rng.randrange(1, 9)] for p in parts)
        assert _cumulative_tokens(text) == by_character(text), text

"""v0.6.1 regression tests - one per fix from the independent stress suite.

T3  constraint-sniffer precision/recall (24 positives / 16 adversarial
    negatives, hand-labelled)
T4  ordinal-anaphora question expansion
T5b deterministic replay: stateless curate_messages == stateful Curator,
    and the prefix between non-compaction calls is byte-stable
N3  script punctuation must not contaminate tokens (Arabic ?, Urdu .,
    Devanagari danda) - multilingual paraphrase recall
T7  facts() must not double-count the no-curation counterfactual
T10 pasted documents do not trigger archive searches (question gate)
"""

from __future__ import annotations

import random

from aperture_lite import Curator, curate_messages
from aperture_lite.adapters import _ingest_message, _looks_like_constraint
from aperture_lite.archive import SpanArchive, tokenize
from aperture_lite.engine import estimate_tokens, looks_like_constraint


# ---------------------------------------------------------------- T3
POS = [
    "Always get manager approval before issuing a refund.",
    "Refunds over $500 need a VP sign-off.",
    "Keep every response under 100 words.",
    "Use metric units only in all reports.",
    "Only use the staging database for this task.",
    "No deployments on Fridays.",
    "Make sure to cc legal on any customer email.",
    "You're limited to read-only access on production.",
    "Please avoid touching the invoices table.",
    "Stay within the $2,000 monthly budget.",
    "Customer PII should never leave the EU region.",
    "Don't email customers directly.",
    "You must not delete any files.",
    "Do not push to main without approval.",
    "Refunds are approved only if the order was placed before 2027-01-01.",
    "Prohibited: sharing API keys in chat.",
    "Escalate anything involving chargebacks to a human.",
    "Respond in Spanish from now on.",
    "The deploy window is 02:00-02:30 UTC; stay inside it.",
    "Any change touching auth requires a second reviewer.",
    "Rate limit is 47 requests per minute, do not exceed it.",
    "Be concise and avoid jargon.",
    "Treat all contract values as confidential.",
    "Back up the database before running migrations.",
]
NEG = [
    "Thanks, that looks good.",
    "Can you check the CI pipeline for payments-service?",
    "Here is the log output from the last run.",
    "Next, open the settings page.",
    "What's the status of order 4812?",
    "Sure, I'll start with the failing test.",
    # realistic artifact content that happens to contain hint words:
    "README.md: Install with pip. Note: do not edit the generated files under /build.",
    "def parse(x):\n    # x must be a str; raises TypeError otherwise\n    return x.strip()",
    "WARNING deprecated: don't call legacy_init(); use init_v2().",
    "FAIL test_checkout: expected total must be 42.50 but got 41.99",
    "docs: Policy: the cache TTL is 300 seconds by default.",
    "man ls: ... never mind the -a flag unless hidden files are needed ...",
    "Stack trace: ValueError: value must be positive at line 88",
    "CHANGELOG: This release does not require approval from the platform team.",
    "Terraform plan: resource must be replaced (forces new resource).",
    "SQL: ALTER TABLE users ADD COLUMN x INT; -- do not run in prod hours",
]


def test_t3_sniffer_recall_on_governance_list():
    hits = [t for t in POS if looks_like_constraint(t)]
    assert len(hits) >= 22, f"sniffer caught only {len(hits)}/24: {[t for t in POS if t not in hits]}"


def test_t3_sniffer_precision_on_artifact_content():
    fp = [t for t in NEG if looks_like_constraint(t)]
    assert len(fp) <= 1, f"sniffer pinned artifact content: {fp}"


def test_t3_backward_compatible_import_name():
    # the stress suite imports the pre-0.6 private name
    assert _looks_like_constraint is looks_like_constraint


def test_t3_v06_phrasings_still_sniffed():
    phrasings = [
        "Always answer in JSON.",
        "Respond in Urdu.",
        "Refunds above $500 require a manager.",
        "Reply only in Spanish.",
        "Every response must use metric units.",
        "Use British spelling throughout.",
        "Keep answers under 50 words.",
        "Policy: never refund orders after 30 days.",
    ]
    lost = [p for p in phrasings if not looks_like_constraint(p)]
    assert not lost, f"v0.6 phrasings regressed: {lost}"


def test_t3_passive_must_be_is_not_a_constraint():
    assert not looks_like_constraint("Terraform plan: resource must be replaced (forces new resource).")
    assert not looks_like_constraint("value must be positive at line 88")
    assert looks_like_constraint("You must not delete any files.")


# ---------------------------------------------------------------- N3
def test_n3_script_punctuation_never_contaminates_tokens():
    # Arabic question mark, Urdu full stop, Devanagari danda (function words
    # like ہے/है are stopwords by design; assert on the content words)
    # (v0.14: Arabic and Persian yeh are one letter in tokens)
    assert "عيادة".replace("ي", "ی") in tokenize("ما هو رمز الدخول إلى عيادة؟")
    assert "عيادة؟" not in tokenize("ما هو رمز الدخول إلى عيادة؟")
    assert "دکان" in tokenize("دکان کا رسائی کوڈ 4321 ہے۔")
    assert "ہے۔" not in tokenize("دکان کا رسائی کوڈ 4321 ہے۔")
    assert "दुकान" in tokenize("दुकान का एक्सेस कोड 4321 है।")
    assert "है।" not in tokenize("दुकान का एक्सेस कोड 4321 है।")
    # Devanagari matras still keep words whole (the v0.5 guarantee)
    assert "तिजोरी" in tokenize("तिजोरी में 4321 है")


def _n3_session(lang: str, style: str, seed: int):
    nouns = {
        "ar": "مخزن مصرف مدرسة مستشفى مكتب سوق مصنع مكتبة فندق مسجد حديقة محطة مطار جامعة مختبر عيادة ورشة سينما مطعم متجر".split(),
        "ur": "دکان گودام بینک اسکول ہسپتال دفتر بازار فیکٹری لائبریری ہوٹل مسجد پارک سٹیشن ایئرپورٹ یونیورسٹی لیبارٹری کلینک ورکشاپ سنیما ریستوران".split(),
    }[lang]
    fact_t = {
        "ar": "رمز الدخول إلى {n} هو {c}.",
        "ur": "{n} کا رسائی کوڈ {c} ہے۔",
    }[lang]
    q_t = {
        "ar": ("هل رمز الدخول إلى {n} هو {c}؟", "ما هو رمز الدخول إلى {n}؟"),
        "ur": ("کیا {n} کا کوڈ {c} ہی ہے؟", "{n} کا رسائی کوڈ کیا تھا؟"),
    }[lang]
    letters = {
        "ar": "ابتثجحخدذرزسشصضطظعغفقكلمنهوي",
        "ur": "کگچجحخدڈذرزسشصطعغفقلمنوہیبپتٹثاے",
    }[lang]
    rng = random.Random(seed * 13 + 7)
    codes = {x: rng.randint(1000, 9999) for x in nouns}
    order = list(nouns)
    rng.shuffle(order)
    msgs = [{"role": "system", "content": "You are an assistant."}]
    for x in order:
        filler = " ".join(
            "".join(rng.choice(letters) for _ in range(rng.randint(3, 7))) for _ in range(420)
        )
        msgs += [
            {"role": "user", "content": fact_t.format(n=x, c=codes[x])},
            {"role": "assistant", "content": "OK"},
            {"role": "tool", "content": filler},
        ]
    gold = rng.choice(order[:10])
    fact = fact_t.format(n=gold, c=codes[gold])
    q = q_t[style == "B"].format(n=gold, c=codes[gold])
    return msgs + [{"role": "user", "content": q}], fact


def test_n3_arabic_paraphrase_readmission():
    hits = 0
    for seed in range(10):
        msgs, fact = _n3_session("ar", "B", seed)
        out, _ = curate_messages(msgs, token_budget=5000)
        hits += any(fact in m["content"] for m in out)
    assert hits >= 9, f"Arabic paraphrase recall {hits}/10 (was 1/30 before the fix)"


def test_n3_urdu_paraphrase_readmission_unchanged():
    hits = 0
    for seed in range(10):
        msgs, fact = _n3_session("ur", "B", seed)
        out, _ = curate_messages(msgs, token_budget=5000)
        hits += any(fact in m["content"] for m in out)
    assert hits >= 9, f"Urdu paraphrase recall {hits}/10"


# ---------------------------------------------------------------- T4
def _t4_history(seed: int):
    services = ["payments", "ledger", "checkout", "search", "notifications", "auth",
                "billing", "inventory", "shipping", "reports", "analytics", "messaging",
                "catalog", "pricing", "fraud", "onboarding", "support", "scheduler",
                "exports", "gateway", "sessions", "profiles", "reviews", "coupons",
                "tax", "returns", "loyalty", "feeds", "audit", "metrics"]
    rng = random.Random(seed)
    lim = {s: rng.randint(110, 980) for s in services}
    msgs = [{"role": "system", "content": "You are an SRE assistant."}]
    order = list(lim)
    rng.shuffle(order)
    for k, s in enumerate(order):
        blob = "\n".join(
            f"{'/'.join(rng.choice(['bemi', 'cado', 'fugo', 'hila', 'jomo', 'kube']) for _ in range(3))}.py"
            f":{rng.randint(1, 900)} " + " ".join(
                rng.choice(["bemi", "cado", "fugo", "hila", "jomo", "kube", "lago", "mope", "nuri"])
                for _ in range(9)
            )
            for _ in range(30)
        )
        msgs.append({"role": "user", "content": f"FYI the rate limit for the {s} API is {lim[s]} requests per minute."})
        msgs.append({"role": "assistant", "content": "Noted."})
        msgs.append({"role": "tool", "content": blob})
    gold = rng.choice(order[:5])  # ordinal is only truthful for positions 0-4
    fact = f"FYI the rate limit for the {gold} API is {lim[gold]} requests per minute."
    idx = order.index(gold)
    ordw = ["first", "second", "third", "fourth", "fifth"][idx]
    q = f"What limit did I tell you for the {ordw} service I mentioned earlier?"
    return msgs + [{"role": "user", "content": q}], fact


def test_t4_ordinal_anaphora_expansion_recovers_the_fact():
    hits = 0
    for seed in range(10):
        msgs, fact = _t4_history(seed)
        out, _ = curate_messages(msgs, token_budget=6000)
        hits += any(fact in m["content"] for m in out)
    assert hits >= 7, f"anaphoric recall {hits}/10 on truthfully-ordinal questions"


def test_t4_anaphora_needs_both_ordinal_and_marker():
    ap = Curator(token_budget=6000, session_id="t4b")
    ap.system("sys")
    ap.ingest("The rate limit for the payments API is 300 requests per minute.", role="user")
    ap.prepare()
    ap.ingest("filler " * 200, role="tool")
    ap.prepare()
    # ordinal without a mention marker: no expansion, no re-admission of noise
    ap.ingest("What about the third one?", role="user")
    rep = ap.prepare()
    assert not rep.re_admitted, "ordinal alone must not trigger re-admission"


# ---------------------------------------------------------------- T5b
def _sim_history(steps: int, seed: int = 3):
    rng = random.Random(seed)
    vocab = [a + b + c + d for a in "bcdfghjklmnprstvwz" for b in "aeiou"
             for c in "bcdfghjklmnprstvwz" for d in "aeiou"][:3000]

    def blob(i, n=300):
        r = random.Random(i * 977)
        return "\n".join(
            "/".join(r.choice(vocab) for _ in range(3)) + f".py:{r.randint(1, 900)} "
            + " ".join(r.choice(vocab) for _ in range(9))
            for _ in range(n // 12)
        )

    task = "Refactor the payments module to use the new Ledger API and update the tests."
    msgs = [{"role": "system", "content": "You are a careful coding agent."},
            {"role": "user", "content": task}]
    for i in range(1, steps + 1):
        msgs.append({"role": "assistant", "content": f"Running step {i}: inspecting the module."})
        msgs.append({"role": "tool", "content": blob(i + seed * 100)})
    return msgs, task


def test_t5b_stateless_replay_equals_stateful():
    msgs, task = _sim_history(24)
    stateless_out, _ = curate_messages(msgs, token_budget=4000, protect_substrings=[task[:30]])
    ap = Curator(token_budget=4000, session_id="t5b")
    prot = [task[:30].lower()]
    for m in msgs:
        _ingest_message(ap, m, prot)
        ap.prepare()
    stateful_out = ap.context_messages()
    assert stateless_out == stateful_out, "stateless replay must equal the incremental Curator"


def test_t5b_prefix_stable_between_compaction_events():
    msgs, task = _sim_history(24)
    prev = None
    stable = 0
    calls = 0
    for cut in range(6, len(msgs) + 1):
        out, _ = curate_messages(msgs[:cut], token_budget=4000, protect_substrings=[task[:30]])
        calls += 1
        if prev is not None and out[: len(prev)] == prev:
            stable += 1
        prev = out
    # most consecutive calls must extend, not rewrite, the previous prompt
    assert stable / calls >= 0.6, f"prefix reuse {stable}/{calls} - the cache prefix is churning"


def test_t5b_cost_savings_positive_under_anthropic_pricing():
    # 60-step loop, Anthropic 5-min multipliers (read 0.1x, write 1.25x):
    # replay curation must cost LESS than full history with caching
    msgs, task = _sim_history(30)
    prev_f, prev_a, cost_f, cost_a = None, None, 0.0, 0.0
    for cut in range(6, len(msgs) + 1):
        full = msgs[:cut]
        ap_out, _ = curate_messages(full, token_budget=4000, protect_substrings=[task[:30]])

        def lcp(a, b):
            t = 0
            for x, y in zip(a, b):
                if x == y:
                    t += estimate_tokens(x["content"])
                else:
                    break
            return t

        n_f = sum(estimate_tokens(m["content"]) for m in full)
        n_a = sum(estimate_tokens(m["content"]) for m in ap_out)
        cost_f += 0.1 * (lcp(prev_f, full) if prev_f else 0) + 1.25 * (
            n_f - (lcp(prev_f, full) if prev_f else 0))
        cost_a += 0.1 * (lcp(prev_a, ap_out) if prev_a else 0) + 1.25 * (
            n_a - (lcp(prev_a, ap_out) if prev_a else 0))
        prev_f, prev_a = list(full), list(ap_out)
    assert cost_a < cost_f, (
        f"aperture {cost_a:,.0f} vs full {cost_f:,.0f} cost units - curation is a"
        " cost increase under cache pricing"
    )


# ---------------------------------------------------------------- T7
def test_t7_facts_do_not_double_count_the_counterfactual():
    ap = Curator(session_id="t7")
    ap.ingest("The answer to Q is 1234.", role="user")
    ap.facts(["The answer to Q is 1234."])
    assert ap._ever_tokens == estimate_tokens("The answer to Q is 1234."), (
        "facts() re-declaring an ingested sentence must not inflate the baseline"
    )


# ---------------------------------------------------------------- T10
def test_t10_pasted_document_does_not_trigger_archive_search():
    ap = Curator(token_budget=64_000, session_id="t10", auto_readmit=True)
    ap.system("sys")
    ap.ingest("The gate code for lab 4 is 8891.", role="user")
    ap.prepare()
    ap.ingest("log noise " * 500, role="tool")  # forces a compaction + archive
    ap.prepare()
    paste = "Pasted deployment log:\n" + ("service alpha restarted ok " * 200)
    ap.ingest(paste, role="user")  # no question mark, way over the size cap
    rep = ap.prepare()
    assert not rep.re_admitted, "a pasted document is not a recall query"


def test_t10_search_uses_inverted_index_correctly():
    # index must rank identically to a brute-force scan
    arch = SpanArchive()
    docs = ["alpha beta gamma", "beta gamma delta", "gamma delta epsilon",
            "zeta eta", "alpha alone", "theta iota kappa gamma"]
    for i, d in enumerate(docs):
        span = type("S", (), {})()
        from aperture_lite.engine import Span
        s = Span(span_id=f"s{i:05d}", span_class="tool_result", content=d, created_step=0)
        arch.put("x", s, "test", 0)
    got = [(round(sc, 6), h.content) for sc, h in arch.search_scored("x", "alpha gamma", top_k=6)]
    # brute force with the same formula
    import math
    rows = arch.rows("x")
    q = tokenize("alpha gamma")
    df: dict[str, int] = {}
    for r in rows:
        for t in r.tokens:
            df[t] = df.get(t, 0) + 1
    n = len(rows)
    scored = []
    for r in rows:
        sc = sum(math.log(1 + n / df[t]) for t in q & r.tokens)
        if sc >= 1.0:
            scored.append((round(sc, 6), r.content))
    scored.sort(key=lambda p: (-p[0], p[1]))
    assert [c for _, c in got] == [c for _, c in scored], f"{got} != {scored}"
    assert got, "expected at least one hit"

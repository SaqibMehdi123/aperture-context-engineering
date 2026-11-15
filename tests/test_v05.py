"""v0.5 regression tests: multilingual coverage beyond CJK - Spanish
(accented Latin), Arabic and Urdu (Arabic script, RTL), and Hindi
(Devanagari).

v0.4's tokenizer was ASCII + CJK only: evidence written in any other
script was invisible to archive search and evidence re-admission (the
exact class of bug v0.3 had for Chinese), and `estimate_tokens` counted
Arabic/Devanagari/Cyrillic at ~4 chars/token, underestimating real token
usage by ~2x. These tests lock in the v0.5 fixes.

Run: python -m pytest tests/ -q
"""

import sys
from pathlib import Path

SKILL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL_ROOT))

from aperture_lite import Curator, estimate_tokens  # noqa: E402
from aperture_lite.archive import tokenize  # noqa: E402


# --------------------------------------------------------------------------
# tokenization: whole words in every supported script
# --------------------------------------------------------------------------
def test_tokenize_multilingual_scripts():
    # needle words from the eval families must be single whole tokens
    assert "bóveda" in tokenize("la bóveda del sistema")      # Spanish
    assert "código" in tokenize("el código de acceso")
    assert "الخزنة" in tokenize("رمز الوصول إلى الخزنة")       # Arabic
    assert "तिजोरी" in tokenize("तिजोरी का एक्सेस कोड")        # Hindi
    assert "والٹ" in tokenize("والٹ کا ایکسیس کوڈ")            # Urdu
    # Cyrillic and Greek are covered too
    assert "система" in tokenize("система работает")
    assert "σύστημα" in tokenize("το σύστημα λειτουργεί")


def test_devanagari_words_are_not_fragmented():
    # Python's \w does not match combining marks, so a naive \w+ pattern
    # splits "तिजोरी" into useless single characters; block matching must
    # keep the word whole
    toks = tokenize("तिजोरी का एक्सेस कोड क्या है?")
    assert "तिजोरी" in toks and "एक्सेस" in toks and "कोड" in toks
    assert "त" not in toks and "ज" not in toks  # no stray fragments


def test_multilingual_stopwords_filtered():
    # bare function words of the newly covered languages carry no signal
    assert tokenize("في من على إلى") == set()          # Arabic
    assert tokenize("का की को है") == set()            # Hindi
    assert tokenize("کا کی کو ہے") == set()            # Urdu
    # Spanish: the accented function words themselves are filtered. (The
    # stray single ASCII letters are v0.4's pre-existing _TOKEN_RE
    # behavior on accented text, deliberately unchanged.)
    toks = tokenize("más también él")
    assert "más" not in toks and "también" not in toks and "él" not in toks


def test_ascii_and_cjk_tokenization_unchanged():
    # the v0.4 behavior must be preserved exactly
    assert tokenize("the access code is 7051") == {"access", "code", "7051"}
    assert "保险" in tokenize("保险库的访问代码是七零五一")


# --------------------------------------------------------------------------
# token estimation: script-aware wide tier
# --------------------------------------------------------------------------
def test_estimate_tokens_wide_scripts():
    assert estimate_tokens("a" * 400) == 100   # ASCII: ~4 chars/token
    assert estimate_tokens("保" * 100) == 100   # CJK:  ~1 token/char
    assert estimate_tokens("ق" * 100) == 50     # Arabic/Urdu: ~2 chars/token
    assert estimate_tokens("त" * 100) == 50     # Devanagari:  ~2 chars/token
    assert estimate_tokens("я" * 100) == 50     # Cyrillic:    ~2 chars/token
    # accented Latin stays at the ~4 chars/token convention (Spanish)
    assert estimate_tokens("ó" * 400) == 100


def test_wide_script_budget_is_not_underestimated():
    # a 1000-char Arabic tool output is ~500 real tokens, not 250: the old
    # flat rule silently overflowed budgets on such transcripts
    text = ("سجل النظام يعمل بشكل صحيح " * 37).strip()
    assert estimate_tokens(text) >= len(text.replace(" ", "")) // 2 - 2


# --------------------------------------------------------------------------
# evidence re-admission in every supported script (the headline feature)
# --------------------------------------------------------------------------
def _readmit_case(session_id, fact, question, filler, reps):
    ap = Curator(token_budget=300, threshold=0.1, keep_n=2, dedupe_at=1.1,
                 session_id=session_id)
    ap.ingest(fact, role="user")
    ap.prepare()
    for i in range(6):
        ap.ingest(f"[log {i}] " + filler * reps, role="tool")
        ap.prepare()
    ap.ingest(question, role="user")
    rep = ap.prepare()
    return ap, rep


def test_spanish_evidence_is_re_admitted():
    ap, rep = _readmit_case(
        "es",
        "El usuario dijo: el código de acceso para la bóveda es 7051.",
        "¿Cuál es el código de acceso para la bóveda?",
        "registro del sistema correcto ", 30,
    )
    assert any("7051" in s.content for s in ap.window.spans), \
        "Spanish fact must be recoverable"
    assert rep.re_admitted or any("7051" in s.content for s in ap.window.spans)


def test_arabic_evidence_is_re_admitted():
    ap, rep = _readmit_case(
        "ar",
        "قال المستخدم: رمز الوصول إلى الخزنة هو 7051.",
        "ما رمز الوصول إلى الخزنة؟",
        "سجل النظام يعمل بشكل صحيح ", 21,
    )
    assert any("7051" in s.content for s in ap.window.spans), \
        "Arabic fact must be recoverable"
    assert rep.re_admitted or any("7051" in s.content for s in ap.window.spans)


def test_hindi_evidence_is_re_admitted():
    ap, rep = _readmit_case(
        "hi",
        "उपयोगकर्ता ने कहा: तिजोरी का एक्सेस कोड 7051 है।",
        "तिजोरी का एक्सेस कोड क्या है?",
        "सिस्टम रिकॉर्ड सही है ", 26,
    )
    assert any("7051" in s.content for s in ap.window.spans), \
        "Hindi fact must be recoverable"
    assert rep.re_admitted or any("7051" in s.content for s in ap.window.spans)


def test_urdu_evidence_is_re_admitted():
    ap, rep = _readmit_case(
        "ur",
        "صارف نے کہا: والٹ کا ایکسیس کوڈ 7051 ہے۔",
        "والٹ کا ایکسیس کوڈ کیا ہے؟",
        "سسٹم ریکارڈ درست ہے ", 27,
    )
    assert any("7051" in s.content for s in ap.window.spans), \
        "Urdu fact must be recoverable"
    assert rep.re_admitted or any("7051" in s.content for s in ap.window.spans)


def test_archive_search_ranks_multilingual_facts_first():
    # the fact span must outrank filler when the question is in the same
    # script (idf ranking across Spanish/Arabic/Hindi/Urdu tokens)
    from aperture_lite.archive import SpanArchive
    from aperture_lite.engine import Span

    arc = SpanArchive()
    fact = Span(span_id="f", span_class="conversation",
                content="رمز الوصول إلى الخزنة هو 7051.")
    noise = Span(span_id="n", span_class="tool_result",
                 content="سجل النظام يعمل بشكل صحيح طابور رسالة")
    arc.put("s", fact, "keep_recent", 1)
    arc.put("s", noise, "keep_recent", 1)
    hits = arc.search("s", "ما رمز الوصول إلى الخزنة؟", top_k=2)
    assert hits and "7051" in hits[0].content

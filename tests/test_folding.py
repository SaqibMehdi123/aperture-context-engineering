"""v0.14: spelling variants match, and the text that is sent stays as written."""

import unicodedata

import pytest

from aperture_lite import curate_messages, tokenize
from aperture_lite.archive import fold
from aperture_lite.engine import readmit_excerpt, salient_tokens, specific_references
from test_rules import text_of

FILLER = "INFO worker heartbeat ok, queue depth nominal, nothing to report. " * 12


def recalled(fact, question):
    """Is `fact`, stated in an early tool output, sent again for `question`?"""
    msgs = [{"role": "user", "content": "Work through the batches."},
            {"role": "tool", "tool_call_id": "c0", "content": fact}]
    for i in range(30):
        msgs += [{"role": "assistant", "content": f"Reading part {i}."},
                 {"role": "tool", "tool_call_id": f"c{i + 1}", "content": FILLER}]
    out, rep = curate_messages([*msgs, {"role": "user", "content": question}], token_budget=1500, fail_open=False)
    assert rep.output_tokens < rep.input_tokens / 2, "the session was long enough to drop the fact"
    return fact in text_of(out)  # `in`: exactly as it was written


@pytest.mark.parametrize("fact,question", [
    ("کلید یدکی مرکزی داخل گاوصندوق است", "كليد يدكي مركزي كجاست؟"),  # Persian, asked with Arabic letters
    ("كلمة مرور المستودع هي زنبق", "ما هي کلمة مرور المستودع؟"),  # Arabic, asked with a Persian kaf
    ("دفتر کی چابی نیلے ڈبے میں رکھی ہے", "دفتر كي چابي نيلے ڈبے كہاں"),  # Urdu, asked with Arabic letters
    ("سفارش ۴۵۱۲۸۷ به تهران ارسال شد", "What happened with 451287?"),
    ("Order 451287 was sent to Tehran", "سفارش ۴۵۱۲۸۷ چه شد؟"),
    ("ऑर्डर ४५१२८७ दिल्ली भेजा गया", "What happened with 451287?"),
    ("La llave de la bóveda está detrás del órgano", "Donde esta la llave de la boveda del organo?"),
    ("La llave de la boveda queda junto al organo", "¿Dónde está la llave de la bóveda del órgano?"),
    (unicodedata.normalize("NFD", "Der Schlüssel zum Gewächshaus liegt beim Gärtner"),
     "Wo ist der Schlüssel zum Gewächshaus, beim Gärtner?"),
    ("注文番号４５１２８７は大阪に発送済み", "What happened with 451287?"),
])
def test_other_spellings_are_recalled_and_sent_as_written(fact, question):
    assert recalled(fact, question)


def test_unrelated_questions_do_not_recall_the_fact():
    assert not recalled("کلید یدکی مرکزی داخل گاوصندوق است", "هوا امروز چطور است؟")
    assert not recalled("سفارش ۴۵۱۲۸۷ به تهران ارسال شد", "What happened with 998811?")


@pytest.mark.parametrize("text", [
    "¿Qué código?", "كتابٌ عليّ", "한국어 がぎ", "１２３ ＡＢＣ", "क़लम ५६", "Straße ŉ İstanbul", "ὈΔΥΣΣΕΎΣ ᾳ", "ﷺ ½ m²",
])
def test_folding_twice_changes_nothing(text):
    assert fold(fold(text)) == fold(text)
    assert tokenize(fold(text)) >= tokenize(text)


def test_digits_and_separators_are_numbers():
    assert {"1,234", "1234", "45"} <= specific_references("۱٬۲۳۴ و ٤٥")
    assert "1234.5" in salient_tokens("مبلغ ۱٬۲۳۴٫۵")
    assert {"100", "200"} <= specific_references("100，200"), "a fullwidth comma separates items"


@pytest.mark.parametrize("text,number", [
    ("заказ №5512 отправлен", "5512"), ("5512㎏", "5512"), ("5512ª", "5512"), ("5512²", "5512"), ("5512½", "5512"),
])
def test_symbols_do_not_join_the_number_next_to_them(text, number):
    assert number in specific_references(text) and number in tokenize(text)


def test_hangul_and_kana_stay_whole():
    assert {"한국", "がぎ"} <= tokenize("한국 がぎ") and "か" not in tokenize("がぎ")


def test_function_words_stay_out_of_the_tokens():
    assert tokenize("¿Qué es también él?") == {"es"}
    assert "solo" in tokenize("a solo flight"), "only text with accents loses the Spanish ones"
    assert tokenize("علي") == tokenize("علی") != set(), "the name Ali stays searchable"
    assert tokenize("على") == set(), "the word for 'on' does not"


def test_an_excerpt_is_cut_around_the_variant_spelling():
    text = "ـ" * 150 + "x" * 150 + " سفارش ۴۵۱۲۸۷ " + "y" * 80
    out = readmit_excerpt(text, {"451287"}, 60)
    assert "۴۵۱۲۸۷" in out and len(out) < len(text)

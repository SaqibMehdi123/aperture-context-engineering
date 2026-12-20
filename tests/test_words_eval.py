"""The words_* eval families can only be passed by a search that reads the language."""

import re

import pytest

import aperture_lite.archive as archive
import aperture_lite.engine as engine
from scripts import run_eval as ev

WORDS = [f for f in ev.FAMILIES if f.startswith("words_")]
SEEDS = range(8)


def run(arm_type, family, seed):
    plan = ev.build_task(family, seed)
    return ev.run_task(arm_type(family, seed), family, plan, ev.RealisticModel(family, plan, seed))


def ascii_only(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def test_there_is_one_family_per_language():
    assert [f[-2:] for f in WORDS] == [f[-2:] for f in ev.FAMILIES if f.startswith("multilingual_")]


@pytest.mark.parametrize("family", WORDS)
def test_the_question_has_no_number_and_the_fact_is_only_in_a_tool_output(family):
    for seed in SEEDS:
        plan = ev.build_task(family, seed)
        assert plan == ev.build_task(family, seed)
        assert not re.search(r"\d", plan.question)
        assert [role for role, text in plan.turns if plan.evidence in text] == ["tool"]
        assert plan.expected in plan.evidence and plan.expected not in plan.question


@pytest.mark.parametrize("family", WORDS)
def test_curation_passes_and_truncation_fails(family):
    assert all(run(ev.ApertureArm, family, s)["success"] for s in SEEDS)
    assert not any(run(ev.NaiveTruncateArm, family, s)["success"] for s in SEEDS)


@pytest.mark.parametrize("family", WORDS)
def test_an_ascii_only_tokenizer_fails(family, monkeypatch):
    monkeypatch.setattr(archive, "tokenize", ascii_only)
    monkeypatch.setattr(engine, "tokenize", ascii_only)
    assert not any(run(ev.ApertureArm, family, s)["success"] for s in SEEDS)


@pytest.mark.parametrize("family", ["words_es", "words_fa"])
def test_the_spelling_variants_need_folding(family, monkeypatch):
    monkeypatch.setattr(archive, "fold", str.lower)
    monkeypatch.setattr(engine, "fold", str.lower)
    results = [run(ev.ApertureArm, family, s)["success"] for s in SEEDS]
    assert not all(results)

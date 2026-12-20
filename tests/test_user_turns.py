"""v0.14: short user turns stay in a note after they leave the window, so a
rule survives even when its wording is not recognised as one."""

import json

import pytest

import rule_phrases as P
from aperture_lite import Curator, MessageCurator, estimate_tokens, validate_messages
from aperture_lite.engine import USER_NOTE_HEAD
from aperture_lite.rules import find_rules
from test_rules import BULK, RULE, curate, session, text_of, user

LOOSE = "Skip the vendor directory entirely."
assert not find_rules(LOOSE), "these tests need a rule that detection misses"


def keep(msgs, budget=4000, **kw):
    return curate(msgs, budget, user_turn_share=kw.pop("share", 0.1), **kw)


def notes(out):
    return [m["content"] for m in out if USER_NOTE_HEAD in str(m["content"])]


@pytest.mark.parametrize("budget", [2000, 8000])
@pytest.mark.parametrize("lang", sorted(P.UNSEEN_POS))
def test_loosely_worded_rules_survive_in_every_language(lang, budget):
    rules = P.UNSEEN_POS[lang]
    out, rep = keep(session(*rules, batches=80), budget)
    assert [r for r in rules if r not in text_of(out)] == []
    assert not rep.over_budget


def test_it_is_on_by_default_and_can_be_turned_off():
    msgs = session(LOOSE)
    assert LOOSE in text_of(MessageCurator(token_budget=4000).curate(msgs)[0])
    assert LOOSE not in text_of(keep(msgs, share=0)[0])


def test_questions_acknowledgements_and_long_turns_are_not_kept():
    out, _ = keep(session("What is the status of order 4812?", "thanks", BULK, LOOSE))
    assert notes(out) == [f"{USER_NOTE_HEAD}\n- {LOOSE}"]


def test_a_turn_repeated_with_other_numbers_is_kept_once():
    # "read batch 30" also restores the old turn with 30 in it; that must not
    # count as a newer turn and push the one with 60 out of the note
    out, _ = keep(session("Set the timeout to 30 seconds.", "Set the timeout to 60 seconds.", LOOSE))
    assert notes(out) == [f"{USER_NOTE_HEAD}\n- Set the timeout to 60 seconds.\n- {LOOSE}"]


def test_the_share_is_a_cap_and_the_oldest_turns_leave_first():
    words = ["amber", "birch", "cedar", "delta", "ember", "fjord", "grove", "heron", "iris", "jade", "kelp", "lotus"]
    turns = [f"Put the {a} report beside {b}." for a in words for b in words if a != b]
    mc = MessageCurator(token_budget=4000, fail_open=False, user_turn_share=0.1)
    out, rep = mc.curate(session(*turns))
    assert sum(map(estimate_tokens, notes(out))) <= 400
    assert turns[-1] in text_of(out) and turns[0] not in text_of(out)
    assert not rep.over_budget
    archived = {r.content for r in mc.curator.archive.rows("curate_messages")}
    assert turns[0] in archived, "a turn that does not fit is still searchable"


def test_notes_keep_their_place_between_rules():
    out, _ = keep(session(LOOSE, RULE, "Include the vendor directory after all."))
    sent = text_of(out)
    assert sent.index(LOOSE) < sent.index(RULE) < sent.index("Include the vendor directory after all.")


@pytest.mark.parametrize("role", ["assistant", "tool"])
def test_only_user_turns_are_kept(role):
    msg = {"role": role, "content": LOOSE}
    call = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]}
    msgs = session()
    msgs[1:1] = [call, {**msg, "tool_call_id": "c1"}] if role == "tool" else [msg]
    assert LOOSE not in text_of(keep(msgs)[0])


def test_a_note_does_not_hide_evidence_that_left():
    # the note repeats the words of the question; the answer is in the output
    msgs = session("Inspect the zanzibar outage report.")
    msgs[2] = {"role": "assistant", "content": "zanzibar outage report: root cause was an expired certificate"}
    msgs[-1] = user("What caused the zanzibar outage?")
    out, rep = keep(msgs)
    assert "Inspect the zanzibar outage report." in notes(out)[0]
    assert rep.re_admitted and "expired certificate" in text_of(out)


def test_a_kept_turn_is_not_restored_a_second_time():
    fact = "The access code for vault 3 is 7777."
    msgs = session(fact)
    msgs[-1] = user("What is the access code for vault 3?")
    assert text_of(keep(msgs)[0]).count(fact) == 1


SHAPES = {
    "anthropic": {"role": "user", "content": [{"type": "text", "text": LOOSE}]},
    "responses": {"role": "user", "content": [{"type": "input_text", "text": LOOSE}]},
    "bedrock": {"role": "user", "content": [{"text": LOOSE}]},
    "image": {"role": "user", "content": [{"type": "text", "text": LOOSE},
                                          {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]},
    "gemini": {"role": "user", "parts": [{"text": LOOSE}]},
}


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_the_note_has_the_provider_shape_of_its_turn(shape):
    turn = SHAPES[shape]
    key = "parts" if "parts" in turn else "content"
    msgs = session(turn)
    if key == "parts":
        msgs = [m if "parts" in m else {"role": {"assistant": "model"}.get(m["role"], "user"),
                                        "parts": [{"text": m["content"]}]} for m in msgs]
    out, _ = keep(msgs)
    (kept,) = [m for m in out if LOOSE in text_of([m])]
    block = {**turn[key][0], "text": f"{USER_NOTE_HEAD}\n- {LOOSE}"}
    if shape == "bedrock":  # joined with the user turns next to it
        assert block in kept["content"] and all(list(b) == ["text"] for b in kept["content"])
    else:
        assert kept == {"role": "user", key: [block]}
    assert validate_messages(out)["ok"]


def test_incremental_replay_and_checkpoint_agree():
    msgs = session(LOOSE, RULE, "All dates go in ISO format.")
    mc = MessageCurator(token_budget=4000, fail_open=False)
    for n in range(1, len(msgs) + 1):
        out, _ = mc.curate(msgs[:n])
    assert out == keep(msgs)[0]
    restored = Curator.from_json(json.dumps(json.loads(mc.curator.to_json())))
    assert restored.context_messages() == mc.curator.context_messages()
    assert restored.user_turn_share == 0.1


def test_similar_rules_are_not_treated_as_repeats():
    rules = ["Skip the vendor directory when you scan code.", "Skip the build directory when you scan code."]
    out, _ = keep(session(*rules))
    assert all(r in text_of(out) for r in rules)

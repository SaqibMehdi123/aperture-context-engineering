"""Persian retrieval requires evidence from beyond the most recent turns."""

from scripts import run_eval as ev


def test_persian_needle_survives_curation_but_not_truncation():
    family = "multilingual_fa"
    assert family in ev.FAMILIES
    seed = 0
    plan = ev.build_task(family, seed)
    assert plan == ev.build_task(family, seed)
    assert "صندوق" in plan.question
    for role, text in plan.turns:
        if role == "tool":
            assert "صندوق" not in text and "رمز" not in text

    # The question is not evidence. Only a matching earlier fact earns the code.
    for arm_type, expected in ((ev.NaiveTruncateArm, False), (ev.ApertureArm, True)):
        arm = arm_type(family, seed)
        model = ev.RealisticModel(family, plan, seed)
        result = ev.run_task(arm, family, plan, model)
        assert result["success"] is expected

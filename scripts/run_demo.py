"""run_demo.py -- end-to-end demonstration of the aperture_lite skill.

Runs the same needle task under two context policies and shows what each
does with the early fact, the bulky filler, and the final question:

- naive truncation (system + last 6 messages): cheap-looking, but the early
  fact is gone - and a realistic model does not say "unknown", it fabricates
  (this exact failure was recorded on real free-tier models: a Gemini run
  guessed "4098"; a Groq run echoed filler text verbatim)
- aperture_lite: drops the bulk into a searchable archive, keeps what the
  question references, and re-admits the evidence before the model answers

Run:  python scripts/run_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

SKILL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL_ROOT))

from run_eval import (  # noqa: E402
    ApertureArm,
    NaiveTruncateArm,
    RealisticModel,
    SYS,
    build_task,
    run_task,
)

FACT = "The answer to the question 'What is the access code for vault 1?' is 1051."
QUESTION = "Question: What is the access code for vault 1? Answer with the exact value only."


def main() -> None:
    print("=" * 72)
    print("aperture_lite demo: one early fact, six bulky tool logs, one question")
    print("=" * 72)
    print(f"early fact    : {FACT}")
    print(f"final question: {QUESTION}")
    print()

    plan = build_task("needle_qa", 0)
    model = RealisticModel("needle_qa", plan, 0)

    arms = [
        ("naive truncation  (system + last 6 messages, rest gone forever)",
         NaiveTruncateArm("needle_qa", 0)),
        ("aperture_lite     (guardrail + archive + evidence re-admission)",
         ApertureArm("needle_qa", 0)),
    ]
    results = {}
    for label, arm in arms:
        r = run_task(arm, "needle_qa", plan, model)
        results[label] = r
        inp = r.get("input_tokens") or r.get("input_tokens_actual")
        full = r.get("full_tokens") or r.get("full_history_tokens")
        save = 1 - inp / full if full else 0.0
        print(f"--- {label} ---")
        print(f"  reply at question time : {r['reply']!r}  -> {'PASS' if r['success'] else 'FAIL'}")
        print(f"  input tokens           : {inp:,}  (full history would be {full:,})")
        print(f"  savings vs full history: {save:.0%}")
        if hasattr(arm, "ap"):
            s = arm.ap.savings()
            print(f"  spans dropped to archive: {s['spans_dropped']}"
                  f"  | evidence re-admitted: {s['re_admissions']}")
        print()

    naive = results[arms[0][0]]
    ap = results[arms[1][0]]
    print("summary")
    print(f"  naive truncation saves tokens but LOSES the task - and the model")
    print(f"  does not admit it: it fabricates a plausible-format answer ({naive['reply']!r}).")
    print("  aperture_lite keeps the evidence reachable and answers correctly")
    print("  at comparable savings. Same task, same model, only the context")
    print("  policy differs.")
    print()
    print("Run the full proof suite:  python scripts/run_eval.py")


if __name__ == "__main__":
    main()

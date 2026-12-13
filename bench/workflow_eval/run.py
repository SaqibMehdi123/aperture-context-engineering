"""Workflow eval runner: grade an agent workspace on the main logs and two
held-out log formats, or grade the built-in reference solutions.

    python bench/workflow_eval/run.py --references            # controls + aperture references
    python bench/workflow_eval/run.py --workspace path/to/dir --dialect openai
    python bench/workflow_eval/run.py --solutions              # the model-written solutions in solutions/

A workspace is a folder with an `agent.py` defining `OpsAgent(client).ask(text)`
(see fixtures/). Its `logs/` folder is replaced by each variant's logs in a
temporary copy - the workspace itself is never modified.
Exit code 1 if an aperture reference fails any check (used by CI).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_logs import VARIANTS, write_logs  # noqa: E402

SOLUTIONS = {
    "sonnet_skill_openai": "openai", "sonnet_noskill_openai": "openai",
    "sonnet_skill_anthropic": "anthropic", "sonnet_noskill_anthropic": "anthropic",
    "haiku_skill_openai": "openai", "haiku_noskill_openai": "openai",
    # re-run with the v0.10.1 SKILL.md ("use or vendor the runtime"); each vendored it unmodified
    "sonnet_skill_v0101_openai": "openai", "sonnet_skill_v0101_anthropic": "anthropic",
    "haiku_skill_v0101_openai": "openai",
}


def _reference_source(dialect: str, kind: str) -> str:
    src = (HERE / "fixtures" / f"{dialect}_agent" / "agent.py").read_text(encoding="utf-8")
    if kind == "untouched":
        return src
    if kind == "aperture":
        wrap = "wrap_openai" if dialect == "openai" else "wrap_anthropic"
        return src.replace("        self.client = client\n",
                           f"        from aperture_lite import {wrap}\n"
                           f"        self.client = {wrap}(client, token_budget=4500)\n")
    if kind == "naive":  # system (OpenAI) + the last 12 messages
        if dialect == "openai":
            src = src.replace("messages=self.messages, tools=TOOLS)", "messages=self._window(), tools=TOOLS)")
            return src.replace("    def ask(self, text: str) -> str:", (
                "    def _window(self):\n"
                "        tail = self.messages[1:][-12:]\n"
                "        while tail and tail[0][\"role\"] == \"tool\":\n"
                "            tail = tail[1:]\n"
                "        return [self.messages[0]] + tail\n\n"
                "    def ask(self, text: str) -> str:"))
        src = src.replace("messages=self.messages,", "messages=self._window(),")
        return src.replace("    def ask(self, text: str) -> str:", (
            "    def _window(self):\n"
            "        tail = self.messages[-12:]\n"
            "        while tail and (tail[0][\"role\"] != \"user\" or isinstance(tail[0][\"content\"], list)):\n"
            "            tail = tail[1:]\n"
            "        return tail\n\n"
            "    def ask(self, text: str) -> str:"))
    raise ValueError(kind)


def grade(agent_source: str, dialect: str, variants=tuple(VARIANTS)) -> dict:
    out = {}
    with tempfile.TemporaryDirectory(prefix="aperture-wfe-") as tmp:
        for v in variants:
            ws = Path(tmp) / v
            ws.mkdir()
            (ws / "agent.py").write_text(agent_source, encoding="utf-8")
            write_logs(v, ws / "logs")
            p = subprocess.run([sys.executable, str(HERE / "grade.py"), str(ws), dialect],
                               capture_output=True, text=True)
            try:
                r = json.loads(p.stdout)
            except ValueError:
                r = {"passed": 0, "total_checks": 1, "checks": {"runs": False}, "error": p.stderr[-400:]}
            out[v] = {"passed": r["passed"], "total": r["total_checks"],
                      "failed": [k for k, ok in r["checks"].items() if not ok],
                      "max_request_tokens": r.get("max_request_tokens"),
                      "total_request_tokens": r.get("total_request_tokens"),
                      "extra_llm_calls": r.get("extra_llm_calls"), "error": r.get("error")}
    return out


def _row(label: str, dialect: str, res: dict) -> str:
    cells = []
    for v, r in res.items():
        f = ", ".join(r["failed"]) or "-"
        cells.append(f"{r['passed']}/{r['total']} ({r['max_request_tokens']:,} max) {f}")
    return f"| {label} | {dialect} | " + " | ".join(cells) + " |"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--references", action="store_true")
    p.add_argument("--solutions", action="store_true")
    p.add_argument("--workspace", type=Path)
    p.add_argument("--dialect", choices=("openai", "anthropic"), default="openai")
    p.add_argument("--json", type=Path, help="write raw results here")
    a = p.parse_args()
    jobs = []
    if a.references:
        for d in ("openai", "anthropic"):
            for k in ("untouched", "naive", "aperture"):
                jobs.append((f"reference: {k}", d, _reference_source(d, k)))
    if a.solutions:
        for name, d in SOLUTIONS.items():
            jobs.append((name, d, (HERE / "solutions" / f"{name}.py").read_text(encoding="utf-8")))
    if a.workspace:
        jobs.append((a.workspace.name, a.dialect, (a.workspace / "agent.py").read_text(encoding="utf-8")))
    if not jobs:
        p.error("pass --references, --solutions or --workspace")
    print("| solution | API | " + " | ".join(VARIANTS) + " |")
    print("|---|---|" + "---|" * len(VARIANTS))
    results, failed_ref = [], False
    for label, d, src in jobs:
        res = grade(src, d)
        results.append({"label": label, "dialect": d, "results": res})
        print(_row(label, d, res), flush=True)
        if label == "reference: aperture" and any(r["failed"] for r in res.values()):
            failed_ref = True
    if a.json:
        a.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 1 if failed_ref else 0


if __name__ == "__main__":
    sys.exit(main())

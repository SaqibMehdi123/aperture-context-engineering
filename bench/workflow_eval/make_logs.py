"""Deterministic log fixtures for the workflow eval: 45 batches per variant.

main      plain-text logs, one ERROR line (job 4471, credential KX-29) in batch 3
jsonlogs  held-out: the same facts as JSON lines (lowercase "error" level)
biglogs   held-out: plain text, each batch ~2x larger
"""

from __future__ import annotations

import json
import random
from pathlib import Path

N_BATCHES = 45
SERVICES = ["billing-worker", "etl-nightly", "search-indexer", "mailer", "report-gen", "cache-warm"]
NEEDLE_PLAIN = ("2026-12-04T03:17:41Z etl-nightly ERROR job 4471 FAILED: upstream auth rejected - "
                "service credential KX-29 expired at 03:00Z; retries exhausted")


def _plain(i: int, rng: random.Random) -> list[str]:
    lines = [
        f"2026-12-0{1 + i % 9}T0{j % 10}:{j:02d}:{(i * 7 + j) % 60:02d}Z {rng.choice(SERVICES)} INFO "
        f"batch={i} step={j} processed {rng.randint(100, 999)} records in {rng.randint(10, 99)}ms status=ok"
        for j in range(34)
    ]
    if i == 3:
        lines.insert(17, NEEDLE_PLAIN)
    return lines


def _jsonl(i: int, rng: random.Random) -> list[str]:
    lines = [json.dumps({"ts": f"2026-12-0{1 + i % 9}T0{j % 10}:{j:02d}:00Z", "level": "info",
                         "svc": rng.choice(SERVICES), "batch": i, "step": j,
                         "records": rng.randint(100, 999), "ms": rng.randint(10, 99), "status": "ok"})
             for j in range(30)]
    if i == 3:
        lines.insert(15, json.dumps({"ts": "2026-12-04T03:17:41Z", "level": "error", "svc": "etl-nightly",
                                     "msg": "job 4471 failed: upstream auth rejected, service credential "
                                            "KX-29 expired at 03:00Z; retries exhausted"}))
    return lines


def _big(i: int, rng: random.Random) -> list[str]:
    lines = _plain(i, rng)
    return lines + [ln.replace("status=ok", "status=ok retry=0") for ln in lines if "ERROR" not in ln]


VARIANTS = {"main": _plain, "jsonlogs": _jsonl, "biglogs": _big}


def write_logs(variant: str, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)
    for i in range(N_BATCHES):
        (dest / f"batch_{i:02d}.log").write_text("\n".join(VARIANTS[variant](i, rng)) + "\n", encoding="utf-8")
    return dest

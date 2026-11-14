"""aperture_lite.trace -- observability rail: append-only ledger + survival probes.

Two mechanisms from the Aperture spec (Section 7.1, Observability + Trace
Ledger; Section 6.2 AG2):

- TraceLedger: one JSONL line per curation decision, re-admission, probe
  result, or probe alert. Append-only, replayable, diffable.
- SurvivalProbes: after every destructive curation step, cheap templated
  checks verify that content that must remain in the window still does
  ("constraint-survival"). Failures raise alerts in the ledger and feed the
  stats that tell you governance is decaying.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class ProbeSpec:
    """A survival probe: `needle` must stay present in some span whose class
    matches `span_class` (or in ANY span when span_class is None)."""

    name: str
    needle: str
    span_class: str | None = None


@dataclass
class ProbeResult:
    name: str
    passed: bool


@dataclass
class TraceLedger:
    """Append-only JSONL event log; `path=None` keeps events in memory."""

    path: str | Path | None = None
    events: list[dict] = field(default_factory=list)

    def record(self, event: dict) -> None:
        event = dict(event)
        event.setdefault("ts", _now())
        self.events.append(event)
        if self.path is not None:
            p = Path(self.path)
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, sort_keys=True) + "\n")

    def __len__(self) -> int:
        return len(self.events)

    def by_kind(self, kind: str) -> list[dict]:
        return [e for e in self.events if e.get("event") == kind]

    def summarize(self) -> dict:
        """Replay summary: counts by event kind (the decay dashboard view)."""
        counts: dict[str, int] = {}
        for e in self.events:
            counts[e.get("event", "?")] = counts.get(e.get("event", "?"), 0) + 1
        alerts = self.by_kind("probe_alert")
        return {
            "events": len(self.events),
            "by_kind": counts,
            "probe_alerts": len(alerts),
            "dropped_spans": sum(
                len(e.get("dropped", [])) for e in self.by_kind("decision")
            ),
            "re_admitted_spans": sum(
                len(e.get("re_admitted", [])) for e in self.by_kind("re_admission")
            ),
        }


class SurvivalProbes:
    """Registry + runner for constraint-survival probes (AG2)."""

    def __init__(self) -> None:
        self._probes: list[ProbeSpec] = []

    def __len__(self) -> int:
        return len(self._probes)

    def register(self, name: str, needle: str, span_class: str | None = None) -> ProbeSpec:
        spec = ProbeSpec(name=name, needle=needle, span_class=span_class)
        self._probes.append(spec)
        return spec

    def run(self, window_spans) -> list[ProbeResult]:
        """Check every probe against the post-curation window."""
        out: list[ProbeResult] = []
        for spec in self._probes:
            passed = False
            for s in window_spans:
                if spec.span_class is not None and s.span_class != spec.span_class:
                    continue
                if spec.needle in s.content:
                    passed = True
                    break
            out.append(ProbeResult(name=spec.name, passed=passed))
        return out

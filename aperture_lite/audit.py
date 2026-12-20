"""aperture_lite.audit -- advisory mode, packaged (v0.10).

Measure what context curation would save on an existing transcript and lint
it for context-health risks, without changing any code. Used by the
`aperture audit` CLI and by scripts/audit_transcript.py.

Input: JSONL (one message per line) or a JSON array, in any supported
provider shape (OpenAI, Anthropic, Responses, Gemini, Bedrock).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from aperture_lite.adapters import curate_messages
from aperture_lite.archive import has_cjk
from aperture_lite.emit import has_orphan_tool_message
from aperture_lite.engine import estimate_tokens

def load_messages(path: Path) -> list[dict[str, str]]:
    text = path.read_text(encoding="utf-8").strip()
    if text.startswith("["):
        return json.loads(text)
    msgs = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            msgs.append(json.loads(line))
    return msgs


def _content_str(m: dict) -> str:
    c = m.get("content", "")
    return c if isinstance(c, str) else json.dumps(c, ensure_ascii=False, default=str)


def health_checks(msgs: list[dict], budget: int) -> list[tuple[str, str, str]]:
    """(status, label, detail) triples; status in ok/warn/risk."""
    out: list[tuple[str, str, str]] = []

    total = sum(estimate_tokens(_content_str(m)) for m in msgs)
    if total > budget:
        out.append((
            "risk",
            "budget overflow today",
            f"transcript is ~{total:,} est-tokens against a {budget:,} budget; "
            "uncurated calls are already failing or degrading",
        ))
    else:
        out.append(("ok", "within budget", f"~{total:,} est-tokens vs {budget:,} budget"))

    tool_msgs = [m for m in msgs if m.get("role") in ("tool", "function")]
    tool_tokens = sum(estimate_tokens(_content_str(m)) for m in tool_msgs)
    if tool_msgs and total:
        share = tool_tokens / max(1, total)
        if share >= 0.5:
            out.append((
                "ok" if share < 0.8 else "warn",
                f"tool-output share {share:.0%}",
                "tool output is the bulk of the context - the primary curation "
                "target (drop->archive, elide head+tail)",
            ))

    all_text = "\n".join(_content_str(m) for m in msgs)
    if has_cjk(all_text):
        cjk_chars = sum(1 for ch in all_text if ord(ch) > 0x2E7F)
        out.append((
            "warn",
            "CJK content detected",
            f"~{cjk_chars:,} CJK characters: real tokenizers count ~1 token per "
            "character; make sure any token budget you set uses script-aware "
            "counting (aperture_lite does)",
        ))

    if has_orphan_tool_message(msgs):
        out.append((
            "risk",
            "orphaned tool messages",
            "the transcript already contains tool results without their "
            "assistant tool_calls turn (hand-rolled truncation damage); strict "
            "OpenAI-compatible endpoints reject this shape - curate_messages "
            "repairs it on output",
        ))

    return out



def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("path", type=Path, help="JSONL (or JSON array) transcript file")
    p.add_argument("--budget", type=int, default=3000, help="token budget (default 3000)")
    p.add_argument("--compact-high", type=float, default=None,
                   help="compaction high-water mark as a fraction of budget (default 0.72)")
    p.add_argument("--compact-low", type=float, default=None,
                   help="compaction low-water mark as a fraction of budget (default 0.35)")
    p.add_argument("--threshold", type=float, default=None,
                   help="legacy; values below --compact-high have no effect")
    p.add_argument("--keep-n", type=int, default=6, help="max recent droppable spans")
    p.add_argument("--tail-share", type=float, default=0.4,
                   help="max fraction of budget as droppable tail tokens")
    p.add_argument("--protect-substring", action="append", default=[],
                   help="user turns containing this text are protected (repeatable)")
    p.add_argument("--json", action="store_true", help="machine-readable output")


def _curator_kwargs(args: argparse.Namespace) -> dict:
    kw = {"tail_share": args.tail_share}
    for name in ("threshold", "compact_high", "compact_low"):
        value = getattr(args, name, None)
        if value is not None:
            kw[name] = value
    return kw


def run(args: argparse.Namespace) -> None:

    msgs = load_messages(args.path)
    if not msgs:
        raise SystemExit("no messages found in the transcript")

    checks = health_checks(msgs, args.budget)

    out, rep = curate_messages(
        msgs,
        token_budget=args.budget,
        **_curator_kwargs(args),
        keep_n=args.keep_n,
        protect_substrings=args.protect_substring,
    )

    # v0.6 hysteresis: below the compact-high water mark the window is
    # append-only by design (cache-friendly), so a transcript that fits its
    # budget honestly shows 0% savings. To answer "what WOULD the policy
    # save under pressure?", project with a budget that actually binds
    # (60% of the transcript's own size).
    projection = None
    if rep.savings_frac == 0.0:
        total = sum(
            estimate_tokens(m.get("content") if isinstance(m.get("content"), str)
                            else json.dumps(m.get("content"), ensure_ascii=False, default=str))
            for m in msgs
        )
        pressure_budget = max(256, int(total * 0.6))
        _, proj_rep = curate_messages(
            msgs,
            token_budget=pressure_budget,
            **_curator_kwargs(args),
            keep_n=args.keep_n,
            protect_substrings=args.protect_substring,
        )
        projection = {
            "budget": pressure_budget,
            "input_tokens": proj_rep.input_tokens,
            "output_tokens": proj_rep.output_tokens,
            "savings_frac": proj_rep.savings_frac,
            "n_dropped": len(proj_rep.dropped),
            "n_re_admitted": len(proj_rep.re_admitted),
        }

    if args.json:
        print(json.dumps({"health": [
            {"status": s, "label": l, "detail": d} for s, l, d in checks
        ], **rep.as_dict(), "pressure_projection": projection}, indent=2, ensure_ascii=False))
        return

    print("=" * 66)
    print(f"transcript audit: {args.path.name}")
    print("=" * 66)
    print(f"messages              : {len(msgs)}")
    print()
    print("context-health checks")
    for status, label, detail in checks:
        print(f"  [{status:4s}] {label}")
        print(f"         {detail}")
    print()
    print(f"tokens as-is          : {rep.input_tokens:,}")
    print(f"tokens under policy   : {rep.output_tokens:,}")
    print(f"savings               : {rep.savings_frac:.0%}")
    if projection:
        print(f"(at this budget the window never crosses the compaction")
        print(f" high-water mark - append-only by design, cache-friendly)")
        print(f"projected under a binding budget of {projection['budget']:,} tokens:")
        print(f"  {projection['input_tokens']:,} -> {projection['output_tokens']:,} tokens"
              f" ({projection['savings_frac']:.0%} saved, {projection['n_dropped']} spans archived,"
              f" {projection['n_re_admitted']} re-admitted)")
    if rep.over_budget:
        print("over budget after curation: YES - protected/pending content alone "
              "exceeds the budget; raise it")
    print()
    print(f"dropped to archive    : {len(rep.dropped)} spans "
          f"(recoverable - drop->archive->retrieve)")
    by_op: dict[str, int] = {}
    for d in rep.dropped:
        by_op[d["reason"].split(" (")[0]] = by_op.get(d["reason"].split(" (")[0], 0) + 1
    for reason, n in sorted(by_op.items(), key=lambda kv: -kv[1]):
        print(f"  - {n:3d} x {reason}")
    if rep.elided:
        print(f"elided (head+tail)    : {len(rep.elided)} spans "
              f"(full originals archived)")
    print()
    print(f"re-admitted evidence  : {len(rep.re_admitted)} spans for the final question")
    for r in rep.re_admitted:
        print(f"  - {r['class']}: {r.get('missing_reference', '(strong match)')} "
              f"-> restored")
    print()
    print(f"protected content     : {len(rep.protected)} spans (never dropped)")
    for pr in rep.protected:
        print(f"  - class={pr['class']} bytes={pr['bytes']}")
    print()
    print(f"rules kept            : {len(rep.rules)} (found in user turns; check that yours are here)")
    for rule in rep.rules:
        print(f"  - {rule if len(rule) <= 100 else rule[:97] + '...'}")
    if rep.rules_omitted:
        print(f"rules that did not fit: {len(rep.rules_omitted)} (archived; state them in the system prompt)")
    print()
    print("curated message order preserved; wire `out` into your next model call")
    print("to realize the savings. Full JSON: rerun with --json.")

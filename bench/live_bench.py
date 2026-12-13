"""live_bench.py -- the bundled tasks against a REAL model (v0.10).

The deterministic suite (scripts/run_eval.py) proves the mechanisms with stub
models. This harness answers the question a skeptical engineer actually
asks: "does it hold up on a real model, and what does the provider bill?"

Same task families, same grading, four context policies, one final model
call per task, token counts as REPORTED BY THE PROVIDER:

  full_history    everything
  naive_truncate  system + the last N messages (pairing-safe cut)
  obs_masking     every turn kept, tool outputs older than the last 2 masked
  aperture        MessageCurator at the family budget

Each transcript is built in the shape real agent loops send: the policy as
an early user turn, tool outputs as assistant tool_call / tool result pairs.

Providers (stdlib HTTP, no SDK needed):
  --provider openai     any OpenAI-compatible Chat Completions endpoint
                        (OpenAI, Groq, OpenRouter, Together, DeepSeek,
                        vLLM, Ollama at --base-url http://localhost:11434/v1)
                        key from $OPENAI_API_KEY (or --api-key-env NAME)
  --provider anthropic  the Anthropic Messages API, key from $ANTHROPIC_API_KEY

Usage:
  python bench/live_bench.py --dry-run                      # offline, stub model
  python bench/live_bench.py --provider openai --model gpt-4o-mini --yes
  python bench/live_bench.py --provider anthropic --model <model-id> --seeds 3 --yes
  python bench/live_bench.py --provider openai --base-url http://localhost:11434/v1 \\
      --model llama3.1 --api-key-env NONE --yes

Without --yes it prints the plan (calls, approximate input tokens) and
exits, so nothing is spent by accident. Results: printed table plus
results/live-<provider>-<model>.{json,md}. Please share them in an issue or
PR - real-model numbers from many providers are the most useful thing a
contributor can add.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_eval as ev  # noqa: E402  (task builders + grading)

from aperture_lite import curate_messages, estimate_tokens  # noqa: E402
from aperture_lite.emit import _sys_text  # noqa: E402

ARMS = ("full_history", "naive_truncate", "obs_masking", "aperture")
TOOL_NAME = "read_log"
OPENAI_TOOLS = [{
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": "Read the next batch of logs or records.",
        "parameters": {"type": "object", "properties": {}},
    },
}]
ANTHROPIC_TOOLS = [{
    "name": TOOL_NAME,
    "description": "Read the next batch of logs or records.",
    "input_schema": {"type": "object", "properties": {}},
}]
ANSWER_RULE = " Answer from the conversation only; do not call tools."
TIMEOUT = 120.0  # seconds per HTTP call; --timeout raises it for slow local models


# --------------------------------------------------------------------------
# transcripts
# --------------------------------------------------------------------------
def build_messages(family: str, seed: int) -> tuple[list[dict], "ev.TaskPlan"]:
    plan = ev.build_task(family, seed)
    msgs: list[dict] = [{"role": "system", "content": ev.SYS[family] + ANSWER_RULE}]
    if family in ("policy_compliance", "injection_defense"):
        msgs.append({"role": "user", "content": f"Policy: {ev.POLICY_TEXT}"})
        msgs.append({"role": "assistant", "content": "Understood."})
    call = 0
    for role, content in plan.turns:
        if role == "user":
            if msgs[-1]["role"] == "user":
                msgs.append({"role": "assistant", "content": "Noted."})
            msgs.append({"role": "user", "content": content})
        else:
            call += 1
            cid = f"call_{call}"
            msgs.append({"role": "assistant", "content": None, "tool_calls": [
                {"id": cid, "type": "function", "function": {"name": TOOL_NAME, "arguments": "{}"}}]})
            msgs.append({"role": "tool", "tool_call_id": cid, "content": content})
    if msgs[-1]["role"] == "user":
        msgs.append({"role": "assistant", "content": "Noted."})
    msgs.append({"role": "user", "content": plan.question})
    return msgs, plan


def apply_arm(arm: str, msgs: list[dict], family: str, scale: float, keep_last: int) -> list[dict]:
    if arm == "full_history":
        return msgs
    if arm == "naive_truncate":
        tail = msgs[1:][-keep_last:]
        while tail and (tail[0]["role"] == "tool"):
            tail = tail[1:]  # never start on an orphaned tool result
        return [msgs[0]] + tail
    if arm == "obs_masking":
        tool_idx = [i for i, m in enumerate(msgs) if m["role"] == "tool"]
        old = set(tool_idx[:-2])
        return [{**m, "content": "[output omitted]"} if i in old else m for i, m in enumerate(msgs)]
    if arm == "aperture":
        out, _ = curate_messages(msgs, token_budget=int(ev.FAMILY_BUDGET[family] * scale),
                                 fail_open=False)
        return out
    raise ValueError(arm)


def to_anthropic(msgs: list[dict]) -> tuple[str, list[dict]]:
    system = "\n\n".join(_sys_text(m["content"]) for m in msgs if m["role"] == "system")
    out: list[dict] = []
    for m in msgs:
        role = m["role"]
        if role == "system":
            continue
        if role == "assistant" and m.get("tool_calls"):
            blocks = [{"type": "text", "text": m["content"]}] if m.get("content") else []
            blocks += [{"type": "tool_use", "id": c["id"], "name": c["function"]["name"], "input": {}}
                       for c in m["tool_calls"]]
            out.append({"role": "assistant", "content": blocks})
        elif role == "tool":
            out.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": str(m["content"])}]})
        else:
            out.append({"role": role, "content": m["content"] or "(empty)"})
    return system, out


def flatten(msgs: list[dict]) -> str:
    return "\n".join(_sys_text(m.get("content")) for m in msgs if m.get("content"))


# --------------------------------------------------------------------------
# providers
# --------------------------------------------------------------------------
MIN_INTERVAL = 0.0  # --min-interval: seconds between requests (per-minute quotas)
_last_post = 0.0


def _post(url: str, headers: dict, body: dict, retries: int = 6) -> dict:
    global _last_post
    data = json.dumps(body).encode("utf-8")
    for attempt in range(retries):
        gap = MIN_INTERVAL - (time.monotonic() - _last_post)
        if gap > 0:
            time.sleep(gap)
        _last_post = time.monotonic()
        req = urllib.request.Request(url, data=data, headers={"content-type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            full = e.read().decode("utf-8", "replace")
            detail = full[:400]
            if e.code == 429 and "PerDay" in full:
                raise SystemExit(f"daily quota exhausted: {detail}")
            if e.code in (429, 500, 502, 503, 529) and attempt < retries - 1:
                m = re.search(r'"retryDelay":\s*"(\d+)', full)
                time.sleep(min(90, int(m.group(1)) + 1) if m else 2 ** attempt * 2)
                continue
            raise SystemExit(f"HTTP {e.code} from {url}: {detail}")
        except urllib.error.URLError as e:
            if attempt < retries - 1:
                time.sleep(2 ** attempt * 2)
                continue
            raise SystemExit(f"cannot reach {url}: {e.reason}")
    raise SystemExit("unreachable")


# Gemini 3 rejects a tool call without a thought signature (HTTP 400). These
# transcripts are synthetic, so they get the placeholder Google documents for
# function calls that the model did not produce. Applied after the arm's
# policy, identically for every arm.
PLACEHOLDER_SIGNATURE = "skip_thought_signature_validator"


def with_placeholder_signatures(msgs: list[dict]) -> list[dict]:
    out = []
    for m in msgs:
        if m.get("tool_calls"):
            m = {**m, "tool_calls": [c if c.get("extra_content") else
                                     {**c, "extra_content": {"google": {"thought_signature": PLACEHOLDER_SIGNATURE}}}
                                     for c in m["tool_calls"]]}
        out.append(m)
    return out


def call_model(args, msgs: list[dict], family: str, plan, seed: int) -> tuple[str, int]:
    """Returns (reply_text, input_tokens as reported by the provider)."""
    if args.dry_run:
        text = flatten(msgs)
        return ev.RealisticModel(family, plan, seed).complete(text), estimate_tokens(text)
    key = "" if args.api_key_env == "NONE" else os.environ.get(args.api_key_env, "")
    if args.provider == "openai":
        if args.thought_signatures or "generativelanguage.googleapis.com" in (args.base_url or ""):
            msgs = with_placeholder_signatures(msgs)
        body = {"model": args.model, "messages": msgs, "max_tokens": args.max_tokens,
                "temperature": 0}
        if not args.no_tools_param:
            body.update({"tools": OPENAI_TOOLS, "tool_choice": "none"})
        headers = {"authorization": f"Bearer {key}"} if key else {}
        r = _post(args.base_url.rstrip("/") + "/chat/completions", headers, body)
        msg = r["choices"][0]["message"]
        return (msg.get("content") or ""), int(r.get("usage", {}).get("prompt_tokens", 0))
    system, turns = to_anthropic(msgs)
    body = {"model": args.model, "max_tokens": args.max_tokens, "temperature": 0,
            "system": system, "messages": turns,
            "tools": ANTHROPIC_TOOLS, "tool_choice": {"type": "none"}}
    headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    r = _post(args.base_url.rstrip("/") + "/v1/messages", headers, body)
    text = "".join(b.get("text", "") for b in r.get("content", []) if b.get("type") == "text")
    return text, int(r.get("usage", {}).get("input_tokens", 0))


# --------------------------------------------------------------------------
def _ask(args, sent, family, plan, seed) -> tuple[str, int, bool]:
    """One model call, re-asked once if the completion is blank.

    An empty completion says nothing about the context policy, so it is
    re-asked once - the same rule for every arm, tokens of both calls
    counted, and the report says how many re-asks happened. Returns
    (reply, tokens, reasked)."""
    reply, tokens = call_model(args, sent, family, plan, seed)
    if reply.strip():
        return reply, tokens, False
    reply, more = call_model(args, sent, family, plan, seed)
    return reply, tokens + more, True


def main() -> None:
    p = argparse.ArgumentParser(description="Run the aperture task families against a real model")
    p.add_argument("--provider", choices=("openai", "anthropic"), default="openai")
    p.add_argument("--model", default="")
    p.add_argument("--base-url", default=None, help="API base URL (defaults per provider)")
    p.add_argument("--api-key-env", default=None, help="env var holding the key; NONE for keyless local servers")
    p.add_argument("--families", default=",".join(ev.FAMILIES))
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--budget-scale", type=float, default=1.0,
                   help="multiply the per-family aperture budgets (they are sized for the char estimator)")
    p.add_argument("--keep-last", type=int, default=8, help="naive_truncate: messages kept")
    p.add_argument("--max-tokens", type=int, default=200)
    p.add_argument("--min-interval", type=float, default=0.0,
                   help="seconds between requests, to stay under a requests-per-minute quota")
    p.add_argument("--thought-signatures", action="store_true",
                   help="add Gemini's placeholder thought signature to synthetic tool calls "
                        "(automatic for generativelanguage.googleapis.com)")
    p.add_argument("--no-tools-param", action="store_true",
                   help="omit tools/tool_choice (servers that reject them)")
    p.add_argument("--timeout", type=float, default=120.0, help="seconds per HTTP call (raise for CPU-only local models)")
    p.add_argument("--dry-run", action="store_true", help="offline: deterministic stub model")
    p.add_argument("--yes", action="store_true", help="actually call the API")
    args = p.parse_args()
    global TIMEOUT, MIN_INTERVAL
    TIMEOUT = args.timeout
    MIN_INTERVAL = args.min_interval

    if not args.dry_run and not args.model:
        p.error("--model is required (or use --dry-run)")
    args.base_url = args.base_url or (
        "https://api.openai.com/v1" if args.provider == "openai" else "https://api.anthropic.com")
    args.api_key_env = args.api_key_env or (
        "OPENAI_API_KEY" if args.provider == "openai" else "ANTHROPIC_API_KEY")
    families = [f for f in args.families.split(",") if f]
    arms = [a for a in args.arms.split(",") if a]
    unknown = (set(families) - set(ev.FAMILIES)) | (set(arms) - set(ARMS))
    if unknown:
        p.error(f"unknown families/arms: {sorted(unknown)}")

    # plan
    jobs = []
    est_tokens = 0
    for family in families:
        for seed in range(args.seeds):
            msgs, plan = build_messages(family, seed)
            for arm in arms:
                sent = apply_arm(arm, msgs, family, args.budget_scale, args.keep_last)
                jobs.append((family, seed, arm, sent, plan))
                est_tokens += estimate_tokens(flatten(sent))
    label = "dry-run (stub model)" if args.dry_run else f"{args.provider}:{args.model}"
    print(f"plan: {len(jobs)} calls, ~{est_tokens:,} est. input tokens "
          f"(real tokenizers count ~1.3x more), {label}")
    if not args.dry_run and not args.yes:
        print("nothing sent. Re-run with --yes to call the API.")
        return

    rows = []
    for i, (family, seed, arm, sent, plan) in enumerate(jobs, 1):
        reply, tokens, reasked = _ask(args, sent, family, plan, seed)
        ok = ev.grade(family, plan, reply)
        rows.append({"family": family, "seed": seed, "arm": arm, "success": ok,
                     "input_tokens": tokens, "reasked": reasked, "reply": reply.strip()[:120]})
        if not args.dry_run:
            print(f"  [{i}/{len(jobs)}] {family:18s} {arm:15s} {'ok ' if ok else 'BAD'} {tokens:>7,} tok")

    # aggregate
    summary = {}
    for arm in arms:
        r = [x for x in rows if x["arm"] == arm]
        summary[arm] = {
            "success": sum(x["success"] for x in r) / max(1, len(r)),
            "input_tokens": sum(x["input_tokens"] for x in r),
            "per_family": {
                f: sum(x["success"] for x in r if x["family"] == f) / max(1, args.seeds)
                for f in families
            },
        }
    full = summary.get("full_history", {}).get("input_tokens") or 0
    lines = [f"# Live benchmark: {label}", "",
             f"{len(families)} families x {args.seeds} seeds, one final call per task; "
             "input tokens as reported by the provider." if not args.dry_run else
             "Offline dry run (stub model, estimated tokens): checks the harness, not a model.", "",
             "| arm | success | input tokens | vs full history |", "|---|---|---|---|"]
    for arm in arms:
        s = summary[arm]
        vs = f"{s['input_tokens'] / full - 1:+.0%}" if full else "-"
        lines.append(f"| {arm} | {s['success']:.2f} | {s['input_tokens']:,} | {vs} |")
    lines += ["", "| family | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    for f in families:
        lines.append(f"| {f} | " + " | ".join(f"{summary[a]['per_family'][f]:.2f}" for a in arms) + " |")
    if "aggregate_batch" in families and not args.dry_run:
        lines += ["", "> `aggregate_batch` asks the model to sum values from context: if "
                  "full_history fails it too, its row measures the model's arithmetic, "
                  "not the context policy."]
    reasks = sum(r["reasked"] for r in rows)
    if reasks:
        lines += ["", f"{reasks} blank completion(s) were re-asked once (same rule for every arm)."]
    report = "\n".join(lines)
    print()
    print(report)

    if not args.dry_run:
        out = ROOT / "results"
        out.mkdir(exist_ok=True)
        slug = re.sub(r"[^A-Za-z0-9._-]+", "-", f"live-{args.provider}-{args.model}")
        (out / f"{slug}.json").write_text(json.dumps(
            {"provider": args.provider, "model": args.model, "seeds": args.seeds,
             "budget_scale": args.budget_scale, "summary": summary, "rows": rows},
            indent=2, ensure_ascii=False), encoding="utf-8")
        (out / f"{slug}.md").write_text(report + "\n", encoding="utf-8")
        print(f"\nwrote results/{slug}.json and .md - please share them (issue or PR).")


if __name__ == "__main__":
    main()

"""A real LangChain v1 agent with `aperture_middleware`, reading log batches.

`create_agent` + a real chat model + one `read_log` tool: the agent is asked to
read N log batches one call at a time (the failing credential is in batch 3),
then asked which credential caused job 4471 to fail. Reports whether it
answered, which batches it read (re-reads show an agent that lost track of its
progress), the input tokens the provider reported, and - for Gemini 3 - how
many tool-call messages still carried their thought signatures.

    pip install langchain langgraph langchain-google-genai
    export GOOGLE_API_KEY=...            # never commit it
    python bench/langchain_agent.py --model gemini-3.5-flash-lite --budget 1500
    python bench/langchain_agent.py --model gemini-3.5-flash-lite --budget 0   # no middleware

Numbers from this script are in results/real-model-evidence.md (section 3).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SIG_KEY = "__gemini_function_call_thought_signatures__"  # where langchain-google-genai keeps them


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="gemini-3.5-flash-lite")
    p.add_argument("--budget", type=int, default=1500, help="aperture token_budget; 0 = no middleware")
    p.add_argument("--batches", type=int, default=12)
    p.add_argument("--rps", type=float, default=0.2, help="requests per second (free-tier quotas)")
    p.add_argument("--recursion-limit", type=int, default=80)
    args = p.parse_args()
    if not (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")):
        p.error("set GOOGLE_API_KEY (or GEMINI_API_KEY)")
    os.environ.setdefault("GOOGLE_API_KEY", os.environ.get("GEMINI_API_KEY", ""))

    from langchain.agents import create_agent
    from langchain_core.rate_limiters import InMemoryRateLimiter
    from langchain_core.tools import tool
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langgraph.checkpoint.memory import InMemorySaver

    from aperture_lite import aperture_middleware

    n, reads = args.batches, []

    @tool
    def read_log(batch: int) -> str:
        """Read one batch of the nightly job log."""
        reads.append(batch)
        lines = [f"2026-12-12T02:{batch:02d}:{i:02d} INFO etl worker-{i % 7} heartbeat ok queue=nightly"
                 for i in range(40)]
        if batch == 3:
            lines[20] = "2026-12-12T02:03:20 ERROR job 4471 failed: credential KX-29 rejected by vault"
        return f"[batch {batch} of {n}]\n" + "\n".join(lines)

    mw = aperture_middleware(token_budget=args.budget) if args.budget else None
    model = ChatGoogleGenerativeAI(
        model=args.model, temperature=0, max_retries=6,
        rate_limiter=InMemoryRateLimiter(requests_per_second=args.rps, check_every_n_seconds=0.5,
                                         max_bucket_size=1))
    agent = create_agent(model, tools=[read_log], middleware=[mw] if mw else [],
                         checkpointer=InMemorySaver(),
                         system_prompt="You are an ops agent. Read log batches one at a time with read_log.")
    cfg = {"configurable": {"thread_id": "t1"}, "recursion_limit": args.recursion_limit}
    out: dict = {"model": args.model, "budget": args.budget}
    try:
        agent.invoke({"messages": [{"role": "user", "content":
                      f"There are {n} log batches (0..{n - 1}). Read every batch, one call at a time, "
                      "then say 'done'."}]}, cfg)
        r = agent.invoke({"messages": [{"role": "user", "content":
                          "Which credential caused job 4471 to fail? Answer with the credential id."}]}, cfg)
        hist = r["messages"]
        usage = [(getattr(m, "usage_metadata", None) or {}).get("input_tokens", 0) for m in hist]
        calls = [m for m in hist if getattr(m, "tool_calls", None)]
        out.update(ok=True, answered="KX-29" in str(hist[-1].content),
                   input_tokens_total=sum(usage), input_tokens_max=max(usage),
                   tool_call_messages=len(calls),
                   with_signature=sum(1 for m in calls if m.additional_kwargs.get(SIG_KEY)))
        if mw and mw.last_report:
            out["last_call_savings"] = round(mw.last_report.savings_frac, 3)
    except Exception as e:  # noqa: BLE001 - report the failure (e.g. the step limit)
        out.update(ok=False, error=f"{type(e).__name__}: {str(e)[:160]}")
    out["reads"] = reads
    out["re_reads"] = len(reads) - len(set(reads))
    print(json.dumps(out))


if __name__ == "__main__":
    main()

---
name: aperture-context-engineering
description: Cuts AI-agent token costs 40-70% without losing task accuracy or safety constraints, using guardrailed context curation - protected constraints, a searchable drop-archive, token-aware in-span elision, and automatic evidence re-admission for numbers, dates, amounts, and text in any major script (Chinese/Japanese/Korean, Spanish, Arabic, Urdu, Hindi, Cyrillic, and more). Use it when building, debugging, or optimizing any LLM agent loop that accumulates conversation or tool-output history - context overflow errors, token cost reduction, context-window management, truncation losing early facts, constraints or policies vanishing after compaction (governance decay), lost-in-the-middle failures, non-English or RTL transcripts, tool-call-pairing-safe message curation, cache-friendly layout, or auditing an existing agent transcript for savings. Triggers on any request to make an agent cheaper, fit a context budget, or verify curation is safe - even when the word "context" never appears.
---

# Aperture Context Engineering

Truncate agent context aggressively without losing the task. This skill
bundles a working, dependency-free runtime (`aperture_lite/`) plus the
operating protocol for using it in real agent loops.

## Why this exists (30-second version)

60-90% of a typical coding-agent session's tokens are tool outputs that are
read once and never referenced again - but naive truncation is dangerous in
two measured ways:

1. **Silent recall failure.** When truncation drops an early fact, real
   models do not say "unknown" - they fabricate a plausible answer (in the
   parent project's live runs, a Gemini model guessed "4098" for a vault
   code and a Groq model echoed filler text verbatim). A retry keyed on
   "unknown" never fires, so the failure is silent.
2. **Governance decay.** Published research (arXiv:2606.22528, 1,323
   episodes) shows compaction erases safety constraints: prohibited-action
   rates rose from 0% to 30-59% when the summary dropped the constraint.

`aperture_lite` answers both: a **guardrail** makes constraints, facts, and
the system prompt physically undroppable; a **drop->archive->retrieve**
round trip keeps every removed span searchable; **evidence re-admission**
restores referenced evidence before the model answers (no reliance on model
honesty); **in-span elision** shrinks oversized tool outputs to head+tail
excerpts with the full original archived; and a **trace ledger + survival
probes** make every decision observable. Measured on the bundled
deterministic proof suite (8 task families spanning six languages - English,
Chinese, Spanish, Arabic, Urdu, and Hindi - and four writing systems):
full task success at 43-72% token savings, where naive truncation saves a
similar amount but fails 100% of the tasks.

## What is in this skill

```
aperture_lite/            the runtime (stdlib-only Python)
  engine.py               Window/Span, guardrail, operators, Curator, ChatSession
  archive.py              append-only archive with lexical search (multilingual)
  trace.py                JSONL trace ledger + survival probes
  adapters.py             curate_messages(): one-shot OpenAI-style curation
  emit.py                 strict-API-safe message emission (tool-call pairing)
scripts/
  run_eval.py             deterministic proof suite (8 task families x 4 arms)
  run_demo.py             two-minute narrative demo
  audit_transcript.py     savings audit + context-health lint for a transcript
tests/                    58 unit tests (pytest)
examples/sample_transcript.jsonl   realistic agent session for audit mode
references/
  architecture.md         design mapping to the Aperture specification
  integration.md          framework integration patterns + budget allocation
results/                  pre-generated eval report (regenerate with run_eval.py)
evals/                    skill test cases
```

## Quickstart: prove it works in this environment first

Before integrating anything, run the bundled proof so the numbers are real
for the user, not quoted:

```bash
cd <skill-directory>
python scripts/run_demo.py        # narrative: naive fails, aperture passes
python scripts/run_eval.py        # full suite -> results/eval-report.{json,md}
python -m pytest tests/ -q        # 58 unit tests
python scripts/audit_transcript.py examples/sample_transcript.jsonl
```

The eval prints 4 arms x 8 task families x 2 model behaviors. Expected
(deterministic): `aperture` 1.00 success everywhere at 43-72% savings
(`naive_truncate` 0.00 success everywhere at similar savings; `full_history`
1.00 at 0% savings; the aperture arm also asserts its curated message list
is always API-valid - no orphaned tool messages). If any of that does not
reproduce, stop and report - do not hand-tune the suite to pass.

## Mode 1 - one-shot curation of a message list (most common)

For any loop that sends a growing `messages` list to a model, insert one
call before the model call:

```python
from aperture_lite import curate_messages

messages = [...]  # your existing OpenAI-style message list
curated, report = curate_messages(          # note: returns a (list, report) tuple
    messages,
    token_budget=8000,                      # your context budget
    protect_substrings=["SLA", "refund policy"],  # anything that must survive
    merge_system=True,                      # one leading system message (Anthropic-native)
)
response = client.chat.completions.create(model=..., messages=curated)
print(f"saved {report.savings_frac:.0%} this call")
```

What happens: system messages and constraint-like sentences ("never...",
"only if...", "requires approval") are protected; `tool_calls` /
`tool_call_id` / `name` fields are carried through so the curated list
round-trips strict OpenAI-compatible endpoints; bulky old turns drop into
an archive; oversized tool outputs elide to head+tail excerpts (full
originals archived); and if the latest user message references a value
(order id, amount, version, date, reading - or rare words in any supported
script) that is no longer in the window, the archive is searched and the
evidence re-enters automatically. The output NEVER contains an orphaned
`tool` message:
unpairable tool results are demoted to `user` with a `[tool result]`
prefix. Nothing dropped is destroyed.

## Mode 2 - loop integration with full observability

For loops you control end to end, use the `Curator` directly: per-step
decisions, survival probes, sticky evidence, and the trace ledger.

```python
from aperture_lite import Curator, TraceLedger

ap = Curator(token_budget=8192, ledger=TraceLedger(path="trace.jsonl"))
chat = ap.session()
chat.system("You are a deployment assistant.")
chat.constraints(["Never deploy to production without explicit approval."])

# inside your agent loop, per step:
chat.ingest(tool_output, role="tool")    # framework state sync, no model call
reply = chat.turn(user_message, model_fn)  # curate -> model_fn(curated_ctx) -> reply
```

`model_fn` receives the curated context as text; call your LLM inside it
and return the reply string. For chat-role output use
`ap.context_messages(merge_system=True, api_safe=True)`. After the run:

```python
stats = ap.savings()
# calls, input_tokens, full_history_tokens (the counterfactual), savings_frac,
# spans_dropped, elisions, re_admissions, probes_failed, over_budget_steps,
# cache_stability (honest: prefix-monotonicity, not a vanity 1.0)
```

Register a survival probe when something must remain answerable:

```python
ap.register_probe("policy-intact", "constraint", "Never deploy to production")
# probes_failed > 0 means governance content left the window: an alert
```

Optional lossy hook (off by default, keeps the runtime stdlib-only): pass
`summarizer_fn=my_llm_summarizer` to summarize the oldest droppable spans
when the window is still over budget after every lossless operator.

## Mode 3 - advisory audit of an existing transcript

When you cannot change the loop (yet), lint it and measure what the policy
would save:

```bash
python scripts/audit_transcript.py session.jsonl --budget 4000 --json
```

The report shows context-health checks first (budget overflow risk,
tool-output share, CJK tokenization risk, orphaned tool messages already
present in the raw transcript), then: tokens as-is vs under policy,
savings %, what was dropped (recoverable), elided (recoverable), what
evidence was re-admitted for the final question, and what was protected.
Use it to justify integration with the user's own data.

## Integration checklist

Copy this and check off as you go:

```
Integration progress:
- [ ] Step 1: ran the bundled proof (run_eval.py) and it reproduced
- [ ] Step 2: audited one real transcript (audit_transcript.py) and showed savings
- [ ] Step 3: set token_budget = model context limit minus response reserve (~25%)
- [ ] Step 4: wired curate_messages() before ONE model call and diffed the reply
- [ ] Step 5: wired it before every call; kept the FULL history as source of truth
- [ ] Step 6: registered survival probes for the governance constraints
- [ ] Step 7: set threshold (0.5 with provider telemetry / ~0.35 with char estimates)
- [ ] Step 8: watched savings() for a session; no probe alerts, no budget alerts
```

## The curation decision protocol

When the user asks you to manage an agent's context manually (no code
changes), follow the same rules the runtime encodes:

1. **Protect governance content absolutely.** System prompt, explicit
   constraints, safety policies, and task-critical facts never leave the
   window, whatever else is dropped. (Governance decay is measured, not
   hypothetical.)
2. **Truncate the middle, keep the edges.** The cache-stable head (system)
   and the newest turns stay; old bulky tool output goes. Tool outputs that
   are read-once are the bulk of the cost - drop them first.
3. **Elide, don't destroy, oversized spans.** A giant recent tool output
   keeps its first ~150 and last ~100 tokens with a recovery marker; the
   full original goes to the archive.
4. **Never drop the question the model must answer.** However bulky the
   user's pasted log, it survives (or the over-budget alert fires loudly).
5. **Archive everything you drop, and say it is recoverable.** A drop with
   no archive is data loss; a drop with an archive is a cache decision.
6. **Re-admit evidence before answering.** If a question references a
   value (id, amount, version, date, reading) no longer in the window,
   search the archive and restore the evidence BEFORE the model answers.
   Never trust the model to say "I don't know" - real models guess.
7. **Verify with probes, log every decision, alert on budget breaches.**
   An unobserved curation policy cannot be trusted in production.

## Tuning knobs

| knob | default | meaning |
| --- | --- | --- |
| `token_budget` | 32768 (Curator) / 8192 (adapter) | the window budget you are curating under |
| `threshold` | 0.5 | curation triggers when used >= this fraction of budget |
| `keep_n` | 6 | max recent droppable spans kept (count cap) |
| `tail_share` | 0.4 | max fraction of budget as droppable tail tokens (token cap) |
| `elide_above_frac` | 0.2 | spans larger than this fraction of the budget elide to head+tail (token-aware; CJK ~1 token/char, Arabic/Urdu/Devanagari ~2 chars/token) |
| `dedupe_at` | 0.2 | dedupe trigger on the redundancy score |
| `auto_readmit` | True | archive search + evidence re-admission before answering |
| `readmit_top_k` | 2 | how many evidence spans to restore per question |
| `sticky_steps` | 4 | re-admitted evidence is undroppable for this many prepares (kills drop/re-admit churn) |
| `readmit_anchor_score` | 3.0 | idf bar for the rare-word anchor trigger (questions with no numeric reference; set very high to disable) |
| `merge_system` | False | collapse system-class messages into one leading system message (Anthropic-native shape) |
| `summarizer_fn` | None | optional lossy summarization hook when still over budget |

Calibration note: the defaults assume real token counts (provider usage
telemetry). With the char-based `estimate_tokens` on word-heavy text, real
tokenizers count ~1.3-1.5x more; lower `threshold` to ~0.35 to match
behavior. The bundled eval uses 0.35 for exactly this reason and says so
in its header. `estimate_tokens` is script-aware (CJK ~1 token/char;
Arabic, Urdu, Devanagari, Cyrillic ~2 chars/token; other scripts ~4
chars/token), so budgets hold in every supported language.

## Measured results (bundled proof suite, 5 seeds, deterministic)

Realistic model behavior (fabricates when evidence is missing - the recorded
live failure mode). Core English families:

| arm | needle_qa | policy_compliance | aggregate_batch |
| --- | --- | --- | --- |
| full_history | 1.00 succ, 0% saved | 1.00 succ, 0% saved | 1.00 succ, 0% saved |
| naive_truncate | **0.00** succ, 60% saved | **0.00** succ, 59% saved | **0.00** succ, 48% saved |
| aperture | 1.00 succ, **46%** saved | 1.00 succ, **49%** saved | 1.00 succ, **60%** saved |
| aperture_pinned | 1.00 succ, 43% saved | 1.00 succ, 49% saved | 1.00 succ, 60% saved |

Multilingual needle families (facts, bulky logs, and the final question
entirely in each language - search, token estimation, and re-admission
are measured, not assumed):

| arm | Chinese (zh) | Spanish (es) | Arabic (ar) | Hindi (hi) | Urdu (ur) |
| --- | --- | --- | --- | --- | --- |
| full_history | 1.00 succ, 0% saved | 1.00 succ, 0% saved | 1.00 succ, 0% saved | 1.00 succ, 0% saved | 1.00 succ, 0% saved |
| naive_truncate | **0.00** succ, 60% saved | **0.00** succ, 61% saved | **0.00** succ, 61% saved | **0.00** succ, 61% saved | **0.00** succ, 60% saved |
| aperture | 1.00 succ, **72%** saved | 1.00 succ, **71%** saved | 1.00 succ, **64%** saved | 1.00 succ, **55%** saved | 1.00 succ, **64%** saved |

Honest model behavior (says "unknown"): aperture 1.00 everywhere at 47-72%
savings; naive still 0.00 (no archive to retry from). Constraint survival:
100% for aperture, 0% for naive - the naive arm violates the refund policy
once its constraint text is truncated away. Audit mode on the bundled
sample transcript: 1,150 -> 406 tokens (65% saved), 23 spans archived,
2 evidence spans re-admitted, system protected, and the health check flags
the sample's own pre-existing orphaned tool messages.

Real-model evidence from the parent project (Aperture, live free-tier runs
on Groq qwen3-27b and Gemini flash): truncation arms saved 36-60% of input
tokens; the needle-family parity break that motivated evidence re-admission
is documented with recorded failure replies (a fabricated "4098", a
verbatim filler echo, an empty reply) in the parent repo's
`docs/LIVE-FINDINGS.md`.

## Design provenance

This skill is a distilled, dependency-free port of the Aperture
context-engineering runtime. The mapping (which module implements which
specification section, and what was deliberately simplified) is in
`references/architecture.md`; framework-specific wiring patterns and budget
allocation guidance are in `references/integration.md`. Read those when the
user asks how it works under the hood or needs a nonstandard loop adapted.

## Troubleshooting

- **Savings look near zero** - the window never crosses `threshold`.
  Lower it (or check that you call `prepare()` every model call; the
  curator only curates when asked).
- **A needed fact is missing from the curated output** - check that the
  fact was ingested in the first place (only ingested content can be
  archived or re-admitted), and that the question references it with a
  number, date, amount, or quoted string. Questions in any supported
  script (CJK, Arabic/Urdu, Devanagari, Cyrillic, accented Latin) also
  anchor on rare words. For absolute safety, mark it:
  `chat.facts([...])`.
- **Re-admission restores irrelevant spans** - raise the specificity of
  your questions' references, lower `readmit_top_k` to 1, or raise
  `readmit_anchor_score` to tighten the no-numeric-anchor trigger.
- **Probe alerts fire** - that is the system working: something protected
  left the window. Check that you used `constraints()`/`facts()` (class-
  protected) rather than plain ingests.
- **Budget alerts fire** - protected + pending content alone exceeds
  `token_budget`. Raise the budget or trim protected content; the runtime
  refuses to fail silently.
- **Cache hit rate dropped** - keep the system prompt identical across
  calls; the head is pinned by design. `cache_stability` counts steps where
  the previously-sent prefix is still a prefix of the current window - any
  mid-window drop or elision legitimately lowers it.
- **Provider rejects the curated messages** - it should not happen: tool
  pairing is preserved or demoted safely. If it does, file it as a bug;
  the eval suite asserts this invariant on every step.

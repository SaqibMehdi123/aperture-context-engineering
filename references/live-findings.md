# Live findings: the recorded failures behind the design

These are the real-model failure modes recorded in the earlier prototype's
live runs (free-tier models, needle-in-haystack tasks with bulky tool logs).
They are the reason `aperture_lite` exists in this shape. The runs, grids
and raw summaries are public in the parent repo:
[docs/LIVE-FINDINGS.md](https://github.com/SaqibMehdi123/Aperture/blob/5334eb4de2adfdccd30b93be303a48019646a424/docs/LIVE-FINDINGS.md) (Groq + Gemini free
tiers, one seed per cell). They were measured on the parent runtime, not on
this package. Reproducible numbers on today's code come from
`bench/live_bench.py`; please share your runs.

**Outcome (2026-11-13, Groq):** with proactive re-admission, needle recall
went from 0.0 back to 1.0 on both truncation arms (57.2% and 60.9% input
savings), and the refusal policy held (52-56% savings). Summary:
[live-summary-20261113T175338.070964Z.json](https://github.com/SaqibMehdi123/Aperture/blob/5334eb4de2adfdccd30b93be303a48019646a424/results/compare/live-summary-20261113T175338.070964Z.json).
The Gemini cells there predate the fix. `aggregate_batch` failed even with
full history, so it shows nothing either way.

## Finding 1: truncation makes models fabricate, not confess

When the evidence for a question was truncated out of context, free-tier
models **fabricated a plausible answer instead of saying "unknown"**:

- A Gemini model asked for a vault access code (true value hidden in an
  early span) replied **"4098"** - correct format, invented number.
- A Groq model **echoed filler text verbatim** from the logs instead of
  answering.
- Aggregate sums came back as **invented numbers** ("17", "34") when the
  batch readings had left the window.

Consequence: a retry keyed on the model saying "I don't know" **never
fires**. The failure is silent. This is why aperture re-admits evidence
*before* the model answers (the archive is searched when the pending
question references values missing from the window) rather than relying on
model honesty - and why the bundled eval suite includes a "realistic" stub
model that fabricates when evidence is missing.

## Finding 2: token savings were real (36-60%) but correctness was policy-dependent

Across the live truncation arms, input-token savings of **36-60%** were
recorded - but every arm that dropped the wrong span also lost the task.
Savings without a recovery path is not a win. This is why every drop goes
to a searchable archive first, and why the suite measures task success
next to savings, per arm and per language.

## Finding 3: prompt-cache invalidation can invert the savings

Prompt-cache pricing (Anthropic: cache reads ~0.1x, cache writes ~1.25x)
rewards append-only contexts. A sliding window that shifts every turn
invalidates the cache prefix on most calls; under strong caching the
1.25x rewrite of the compacted window can cost **more** than sending the
full history uncached would have. v0.6 therefore compacts hysteretically
(append-only below a high-water mark, one deep cut to a low-water mark),
reports `cache_hit_frac`, and ships `cost_estimate()` so the tradeoff is
measured, not assumed. The bundled eval's cost check shows both regimes:
short sessions favor full history; long sessions favor the bounded window.

## Scope

These findings motivated design decisions; they are not a guarantee about
your workload. Run `scripts/audit_transcript.py` on your own transcript and
`Curator.cost_estimate()` on your own session before trusting any number.

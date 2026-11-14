# Architecture: how aperture_lite maps to the Aperture specification

This skill is a distilled port of the Aperture context-engineering runtime
(dossier: "Aperture: A Context-Engineering Runtime for AI Agents",
November 2026). This document maps every module to its specification
origin and lists every deliberate simplification, so reviewers can see
exactly what is inside and what is not.

## Module mapping

| Aperture spec module (Table 5) | aperture_lite implementation | Notes |
| --- | --- | --- |
| Agent Interface (`on_pre_call(state)`) | `adapters.curate_messages()` / `from_messages()`; `ChatSession.ingest()` | Reduces every framework shape to the same pre-call hook, per spec 7.2 step 1; preserves `tool_calls`/`tool_call_id`/`name` via span metadata |
| Curation Engine (`compose(session, plan)`) | `Curator.prepare()` | The per-step loop: observe -> select -> execute+log -> summarize (optional) -> re-admit -> probe -> budget check (spec 7.2 steps 1-5, hardened) |
| Operator Library (`Operator.apply -> WindowDiff`) | `engine.op_keep_recent`, `op_dedupe`, `op_elide`, `op_pin` | Same diff-plus-audit protocol: every op returns kept/dropped/replacements/cache flags; ops are pure functions. `op_elide` is the client-side analog of Anthropic's tool-result clearing: head+tail excerpt + recovery marker, full original archived first |
| Policy-Selector (`select(features) -> plan`) | `HeuristicSelector` (threshold/keep_n/dedupe_at/tail_share/elide_above_frac) | The spec's "safe fallback" arm; the bandit is future work (below) |
| Model Interface (`complete(window) -> telemetry`) | host-supplied `model_fn`; token accounting in `Curator` | Deliberately model-agnostic: the runtime never calls a provider |
| Summarize operator (spec 7.3) | optional `summarizer_fn` hook on `Curator` | Off by default (stdlib-only); fires only when the window is still over budget after every lossless operator; originals archived as "summarized"; failures logged and swallowed |
| Context Plane (versioned shared state) | `SpanArchive` | Drop -> archive -> retrieve round trip; lexical idf search with CJK bigrams plus whole-word tokens for Arabic/Urdu, Devanagari, Cyrillic, Greek, and accented Latin; idempotent per (span_id, reason) |
| Observability + Trace Ledger | `TraceLedger` (JSONL) + `SurvivalProbes` | Append-only, replayable; `probe_alert` and `budget_alert` events |
| Protected classes + pinning (AG2) | `ProtectedClasses`, `Guardrail.veto()`, `constraints()` / `facts()` | Defense in depth: operators skip protected spans AND the guardrail re-vetoes every diff |
| Cache-faithful curation (AG1) | cache_head spans, `head_fingerprint()`, prefix-monotonic `cache_stability` | Stable-head layout preserved by construction; the stability metric honestly counts whether the previously-sent prefix is still a prefix of the current window (mid-window drops/elisions lower it) |
| Evidence re-admission (P3 finding) | `Curator._re_admit()` + `missing_evidence()` / `specific_references()` | Not in the original spec - added from the parent project's live-model findings (see below) |

## The per-step decision loop (spec 7.2, as implemented)

1. **Observe**: `Curator.features()` - budget_used_frac, redundancy_score,
   recent tool volume, prefix hash.
2. **Guardrail**: protected classes resolved; destructive ops exclude
   pinned/protected/sticky spans and the pending question; `Guardrail.veto()`
   re-checks every diff.
3. **Select**: `HeuristicSelector.select()` - dedupe when redundancy is
   visible; keep_recent (count cap + token cap, oversized spans spared)
   then elide when the budget crosses `threshold`.
4. **Execute + log**: ops run in order; drops are archived with reasons;
   elisions archive the full original then swap in the excerpt; one JSONL
   `decision` event records features, plan, drops, elisions, veto, cache
   state, probes, and budget status.
5. **Summarize (optional)**: if a `summarizer_fn` is supplied and the
   window is still over budget, the oldest droppable spans are batched
   into it; originals archived as "summarized"; errors are logged and
   swallowed (curation must never crash the loop).
6. **Re-admit evidence**: if the newest user turn references a specific
   value missing from the window (numbers, ISO dates, comma-grouped
   amounts, versions, quoted ids - each with surface variants like
   "1,234" ~ "1234.56" ~ "1234" and "v2.14.0" ~ "2.14.0"), or carries
   rare content words (CJK bigrams included) that the archive strongly
   matches, the evidence is re-ingested (a `re_admission` event is
   logged) and marked sticky for `sticky_steps` prepares.
7. **Probe + budget check**: survival probes verify protected content is
   still present; if the window still exceeds `token_budget`, a
   `budget_alert` fires - an unsatisfiable budget is reported, never
   silently ignored.

## Why evidence re-admission exists (the live finding)

The parent project's P2 real-model runs (Groq qwen3-27b, Gemini flash;
free tiers) measured 36-60% input-token savings but a parity break on
needle-recall tasks. Root cause, mechanically verified in the parent repo
(`references/live-findings.md`; raw transcripts and the needle probe live in the parent Aperture repo):

- truncation arms dropped the early fact spans (0/4 facts in window);
- the archive ranked the asked fact FIRST (retrieval was healthy);
- but the uniform retry fires only on "unknown"-style replies, and real
  models do not reply "unknown" - recorded failure signatures were a
  plausible-format fabrication ("4098"), a verbatim echo of the most recent
  tool output, and an empty reply.

Conclusion: a retrieval safety net keyed on model honesty never fires.
Re-admission inverts the dependency: the runtime detects the missing
reference itself and restores the evidence before the model answers. The
bundled proof suite encodes this as the "realistic" model behavior; with
it, naive truncation scores 0.00 and aperture 1.00 on all four families.

## v0.4 hardening (what changed and why)

A field review of v0.3 against real agent workflows found eleven issues;
all are fixed, tested (tests/test_v04.py), and covered by the eval:

| Flaw in v0.3 | v0.4 fix |
| --- | --- |
| Curated output could contain `role:"tool"` messages with no preceding `tool_calls` (strict endpoints 400) | `emit.py`: pairing fields carried in span meta; unpairable tool results demoted to `user` with a `[tool result]` prefix; the eval asserts the invariant every step |
| CJK text was invisible: `tokenize()` returned nothing for Chinese; `estimate_tokens` off ~4x | CJK bigram tokenization (stop-chars filtered, no cross-word bigrams); script-aware token estimate (~1 token/CJK char) |
| A bulky pending question could be silently dropped by the token cap | `protect_ids`: the pending question is never shed; over-budget alert instead |
| A single giant tool output was all-or-nothing | `op_elide`: token-aware head+tail excerpt (150/100 tokens) + recovery marker; full original archived first |
| Re-admission churn (one fact recycled 28x/session) | sticky evidence (`sticky_steps=4`) + archive idempotency |
| Protected content larger than the budget was silently over budget | `budget_alert` ledger event, report flag, stats counter |
| "$1,234.56" / "2027-03-01" fragmented into noise refs | amount/ISO-date/version patterns with surface variants on both query and evidence sides |
| `cache_stability` was 1.0 by construction (vanity) | honest prefix-monotonicity metric |
| `__init__.py` docstring example crashed (`out.messages`) | corrected tuple unpack, guarded by a test |
| Mid-list `system` roles (Anthropic-native incompatible) | `merge_system=True` collapses system-class spans into one leading message |
| Questions with no numeric anchor never triggered re-admission | rare-word anchor trigger (idf >= 3.0 with >= 2 shared missing words, or one at 1.5x); calibrated so generic follow-ups do not drag noise back in |

## v0.5 hardening: multilingual beyond CJK

| Flaw in v0.4 | v0.5 fix |
| --- | --- |
| Non-CJK/non-ASCII scripts were invisible to search and re-admission: the tokenizer was ASCII words + CJK bigrams only, so Arabic, Urdu, Hindi, Cyrillic, and accented-Latin evidence could be dropped and never re-admitted | `_SCRIPT_WORD_RE` whole-word tokenization in explicit script blocks (Latin incl. accents, Greek, Cyrillic, Armenian, Hebrew, Arabic incl. Urdu, Devanagari..Myanmar, Ethiopic, Khmer, Vietnamese). Block ranges instead of `\w` because `\w` does not match combining marks - a Devanagari word like "तिजोरी" fragmented into useless single characters |
| `estimate_tokens` counted Arabic/Urdu/Devanagari/Cyrillic at ~4 chars/token - ~2x underestimate, silently overflowing budgets on such transcripts | wide-script tier: ~2 chars/token for those scripts (CJK stays ~1 token/char, Latin ~4 chars/token); the elision cutter uses the same tiers |
| Function words of the new languages polluted idf ranking | multilingual stopword set (Arabic, Hindi, Urdu, accented Spanish; non-ASCII entries only so English/ASCII behavior is untouched) |
| Only Chinese was measured | four new eval families (`multilingual_es/ar/hi/ur`): needle task entirely in each language. aperture 1.00 success at 55-71% savings; naive truncation 0.00 at 60-61% |

v0.4's English and Chinese eval cells reproduce exactly under v0.5
(verified cell-by-cell); all 47 v0.4 tests still pass (58 total now).

## Deliberate simplifications (and what the full runtime adds)

| Simplified here | Full Aperture runtime | Why it is safe to simplify in the skill |
| --- | --- | --- |
| Fixed heuristic selector | Online contextual bandit (LinUCB / Thompson) with drift fallback (AG4) | The heuristic is the bandit's mandated safe fallback; the skill ships that fallback tuned |
| Lexical idf archive search (CJK + Arabic/Urdu/Devanagari/Cyrillic/accented-Latin aware) | BGE/E5 embeddings + Qdrant/FAISS | Deterministic, dependency-free, adequate at agent scale; the interface (`search(query, top_k, span_class)`) accepts a vector backend behind it |
| Summarization only via optional hook | LLM summarization operator (quantized 7-8B) | Summarization is lossy by definition; the archive + re-admission path keeps content lossless. The `summarizer_fn` hook accepts any LLM when a deployment wants it |
| Synchronous curation | Async scheduler overlapping tool execution (AG6) | The operators are O(window) set/dict work; latency is negligible at skill scale |
| No typed context contracts | ContextContract for sub-agent handoffs (AG5) | Single-session scope; contracts layer on top of the same Window model |
| Char/token-estimate accounting + host telemetry | LiteLLM telemetry everywhere | `estimate_tokens` is deterministic and script-aware (tests/replay stability); the SKILL.md calibration note covers the ~1.3-1.5x gap vs real tokenizers on word-heavy ASCII |

## Trace event schema (JSONL)

```json
{"event": "decision", "session": "...", "step": 7,
 "features": {"budget_used_frac": 0.51, "redundancy_score": 0.31, ...},
 "plan": ["dedupe", "keep_recent", "elide"],
 "dropped": [{"span_id": "s00012", "class": "tool_result", "bytes": 1317,
              "reason": "keep_recent overflow (keep_n=6, tail_share=0.4)",
              "op": "keep_recent"}],
 "elided": [{"span_id": "s00015", "class": "tool_result",
             "bytes_before": 12031, "bytes_after": 1194}],
 "summarized": [],
 "vetoed": [],
 "cache": {"head_unchanged": true, "prefix_stable": false, "prefix_hash": "9f2be1c7a1b2c3d4"},
 "probes": {"policy-intact": true},
 "window_tokens": 1024, "full_history_tokens": 2871,
 "over_budget": false,
 "ts": "2026-11-11T18:22:33.123"}
```

Other event kinds: `re_admission` (restored evidence), `probe_alert`
(protected content missing), `budget_alert` (window exceeds budget after
all curation), `summarize_error` (hook failed; curation continued). The
ledger is append-only; `summarize()` replays it into counts.

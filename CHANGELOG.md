# Changelog

## 0.5.0 - multilingual beyond CJK

Extended script coverage from "ASCII + CJK" to the world's major writing
systems, so agents serving non-English users get the same measured
protections. All v0.4 numbers reproduce exactly (verified cell-by-cell
against the v0.4 report).

### Coverage added

- **Whole-script tokenization (`archive.py`).** `tokenize()` now extracts
  whole word tokens for accented Latin (Spanish, French, German,
  Portuguese), Cyrillic, Greek, Hebrew, Arabic and Urdu, Devanagari and
  the other Indic scripts, and more. Words are matched in explicit script
  blocks rather than with `\w`, because Python's `\w` does not match
  combining marks - a Devanagari word like "तिजोरी" fragmented into
  useless single characters, and Arabic/Urdu/Devanagari evidence was
  invisible to archive search and re-admission (the exact class of bug
  v0.3 had for Chinese). ASCII letters are included in the class so
  accented Latin words ("bóveda", "café") stay whole; pure-ASCII runs are
  still handled by the original tokenizer, unchanged.
- **Multilingual stopwords.** Ultra-common function words of Arabic,
  Hindi, Urdu, and accented Spanish are filtered before scoring (non-ASCII
  entries only, so English/ASCII tokenization is untouched).
- **Wide-script token estimation (`engine.py`).** `estimate_tokens` and
  the elision cutter now count Arabic/Urdu, Devanagari and other Indic,
  Cyrillic, Greek, Hebrew, and similar scripts at ~2 chars/token (CJK
  stays ~1 token/char, Latin ~4 chars/token). The old flat rule
  underestimated wide scripts by ~2x and silently overflowed budgets.
- **Four new eval families.** `multilingual_es`, `multilingual_ar`,
  `multilingual_hi`, `multilingual_ur` run the needle task entirely in
  each language (facts, bulky native-script logs, native question; no
  ASCII anchor except the asked code). Results (realistic model, aperture
  arm): Spanish 1.00 success at 71% savings, Arabic 1.00 at 64%, Hindi
  1.00 at 55%, Urdu 1.00 at 64%; naive truncation 0.00 at 60-61% savings
  on all four. The suite is now 4 arms x 8 task families x 2 model
  behaviors, spanning six languages and four writing systems (Latin, Han,
  Arabic, Devanagari).
- **11 new regression tests** (`tests/test_v05.py`, 58 total): whole-word
  tokenization per script, Devanagari non-fragmentation, multilingual
  stopword filtering, ASCII/CJK behavior unchanged, wide-script token
  estimation, budget non-underestimation, evidence re-admission in
  Spanish/Arabic/Hindi/Urdu, and archive ranking of multilingual facts.

### Compatibility

- v0.4 eval cells reproduce exactly (English and Chinese families are
  byte-identical to the v0.4 report); all 47 v0.4 tests still pass.
- SKILL.md description, README, architecture notes, and the eval report
  updated to the new scope; version 0.5.0.

## 0.4.0 - field-review hardening

A systematic review of v0.3 against real agent workflows (tool-calling
loops, CJK transcripts, strict API endpoints, giant pasted logs, long
multi-turn sessions) found eleven issues. All are fixed, each locked in by
a regression test (`tests/test_v04.py`, 47 tests total) and covered by the
expanded deterministic eval (4 task families x 4 arms x 2 model behaviors).

### Critical fixes

- **Endpoint-safe emission (`emit.py`).** `curate_messages` /
  `context_messages` now preserve `tool_calls`, `tool_call_id`, and `name`
  fields and guarantee the curated list contains no orphaned `tool`
  message (unpairable tool results are demoted to `user` with a
  `[tool result]` prefix). v0.3 could emit shapes strict OpenAI-compatible
  endpoints reject with HTTP 400. The eval asserts the invariant on every
  step of every task.
- **CJK/multilingual support.** `tokenize()` now extracts CJK character
  bigrams (stop-chars filtered, no cross-word bigrams), so Chinese,
  Japanese, and Korean evidence is searchable and re-admittable; v0.3 was
  blind to it. `estimate_tokens` is script-aware (~1 token per CJK
  character, ~4 chars/token otherwise); v0.3 underestimated CJK by ~4x and
  silently overflowed budgets. New `multilingual_zh` eval family: 1.00
  success at 72% savings (naive truncation: 0.00).
- **Pending-question protection.** The newest user turn is never shed by
  keep_recent's token cap, however bulky - a giant pasted log survives and
  trips the over-budget alert instead of silently removing the question
  the model must answer (v0.3 could drop it entirely). A stale question
  still ages out via the count cap and stays recoverable from the archive.
- **In-span elision (`op_elide`).** A droppable span larger than
  `elide_above_frac` of the budget shrinks to a token-aware head+tail
  excerpt (default 150 + 100 tokens; CJK cuts as aggressively as ASCII)
  with a recovery marker; the full original is archived BEFORE the swap.
  This is the client-side analog of provider tool-result clearing. v0.3
  was all-or-nothing on single giant tool outputs.

### High-priority fixes

- **Sticky evidence.** Re-admitted spans are undroppable for
  `sticky_steps` (default 4) prepares. Measured churn on the follow-up
  workload: 28 re-admissions of one fact per session (v0.3) -> ~5.
- **Over-budget signaling.** When the window still exceeds `token_budget`
  after every lossless operator (e.g. protected content alone is too
  large), a `budget_alert` ledger event fires and the report flags it.
  Unsatisfiable budgets are reported, never silently ignored.
- **Reference normalization.** Comma-grouped amounts ("$1,234.56"),
  ISO dates ("2027-03-01"), and version prefixes ("v2.14.0" ~ "2.14.0")
  are captured whole with surface variants on both the query and evidence
  sides; v0.3 fragmented them into noise ("1", "234.56", "03", "01") and
  missed re-admissions. Long quoted question text no longer counts as a
  "reference" (kills cross-fact re-admission storms).
- **Rare-word anchor trigger.** Questions with no numeric anchor ("what
  did the tests say?", Chinese questions without digits) now trigger
  re-admission when the archive strongly matches (idf >= 3.0 with >= 2
  shared missing words, or one at 1.5x). Acceptance now requires the hit
  to carry a query reference, cover a missing one, or anchor on missing
  words - bare lexical score is no longer enough.
- **Honest cache metric.** `cache_stability` now measures whether the
  previously-sent window is still a prefix of the current one (mid-window
  drops and elisions legitimately lower it); v0.3 reported a vanity 1.0 by
  construction.

### Other fixes

- `merge_system=True` collapses system-class spans into one leading system
  message (the shape the Anthropic-native Messages API requires).
- `curate_messages` serializes structured (non-string) content instead of
  skipping it.
- `__init__.py` docstring example corrected (tuple unpack; v0.3's example
  crashed with AttributeError).
- Archive `put()` is truly idempotent per (session, span_id, reason).
- Optional `summarizer_fn` hook (off by default): lossy summarization of
  the oldest droppable spans only when the window is still over budget
  after every lossless operator; originals archived; failures logged and
  swallowed.
- Savings display capped below 100% (rounding could print "100% saved").

### Skill-level changes

- SKILL.md rewritten to the official skill-authoring guidance: third-person
  description (905/1024 chars), integration checklist workflow, updated
  knobs table, expanded troubleshooting; body 291 lines (<500).
- audit_transcript.py now lints context health first: budget overflow
  risk, tool-output share, CJK tokenization risk, and pre-existing
  orphaned tool messages in the raw transcript.
- references/architecture.md documents the v0.4 hardening table;
  references/integration.md adds a table of contents, the Anthropic-native
  pattern, and budget-allocation guidance (response reserve ~25%).
- evals/ expanded from 3 to 8 cases covering every fix.
- pyproject declares the `dev` extra (pytest); version 0.4.0.

## 0.3.0 - initial distilled port

Guardrail + protected classes, keep_recent (count + token caps), dedupe,
drop->archive->retrieve, evidence re-admission (numeric/quoted refs),
survival probes, JSONL trace ledger, one-shot `curate_messages`,
deterministic proof suite (3 families x 4 arms x 2 model behaviors),
25 unit tests.

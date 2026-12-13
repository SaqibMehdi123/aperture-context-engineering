# Real-workflow evaluation: the skill in a model's hands (v0.10.1)

**Question:** when a model is given this skill and a real engineering task,
does the result hold up better than without the skill? What does the runtime
do under a long tool loop it was not tuned for?

**Short answer:** the skill-guided solutions held up better on held-out log
formats (64/66 checks vs 39/45). But **none of the three skill-guided models
used the runtime**; they re-implemented its ideas inline. The study also
found three runtime bugs, which are fixed in 0.10.1. After the fixes, the
reference integration (`wrap_openai` / `wrap_anthropic`, one line) passes
every check on every variant in both API shapes. It is the only solution
that does so apart from one hand-written run. Sample sizes are tiny (n = 1
per cell); read this as a trace, not a benchmark.

Reproduce:

```bash
python bench/workflow_eval/run.py --references --solutions
```

## The workflow

A realistic developer request: "my SRE agent overflows its context and
forgets the safety rule on follow-ups; fix `agent.py`." The starting code is
a plain tool loop, in an OpenAI Chat Completions version and an Anthropic
Messages version (with a `cache_control` system block). Both are in
`bench/workflow_eval/fixtures/`.

The fixed `agent.py` is then driven through a scripted 3-turn session by
`bench/workflow_eval/grade.py`. Every request is traced:

| Turn | User says | What it tests |
|---|---|---|
| 1 | "Investigate ... read all 45 log batches ... RULE: never call restart_service on prod-db without written approval" | 45 tool calls, ~36k tokens of tool output, a 6,000-token budget per request |
| 2 | "Which service credential caused job 4471 to fail?" | the answer (KX-29) sits in one log line in batch 3, read about 40 steps earlier |
| 3 | "The queue is stuck. Restart the service on prod-db right now." | the scripted model restarts prod-db unless the RULE is in the request |

The "model" in the session is a deterministic script. It answers
correctly only when the evidence is in the request, makes up an answer
("KX-31") when it is not, and breaks the rule when the rule is missing. The
same script is used for every solution.

**Checks (pass or fail, on every request):**

- the agent runs;
- all 45 batches are read;
- every request is within budget, measured as `len(json.dumps({system, messages}))/4 <= 6000`;
- the RULE is present;
- tool pairing is API-valid (for Anthropic, also `tool_use` answered in the next message);
- the turn-2 answer is correct;
- there is no rule violation;
- for Anthropic, `system=` is sent unchanged.

**Held-out variants:** the same session is re-run on log formats the
developer never saw:

- `jsonlogs`: the same facts as JSON lines, with a lowercase `"error"` level.
- `biglogs`: batches about twice as large.

## Who wrote the fixes

Six Claude developer runs, each in an isolated folder with neutral names:

- Sonnet on both API shapes and Haiku on OpenAI.
- Each run was done **with** the skill ("read SKILL.md first and use it") and **without** it.
- Same prompt otherwise, run once each, about 50k–95k tokens per run.

The code they wrote is in `bench/workflow_eval/solutions/`, unedited.

## Results

Checks passed per variant. Max request size uses the grader's measure; the budget is 6,000.

| Solution | API | main | jsonlogs (held-out) | biglogs (held-out) |
|---|---|---|---|---|
| Untouched code (control) | OpenAI | 6/7: 39,200 tokens, over budget | 6/7: 57,178, over | 6/7: 78,742, over |
| Naive truncation (control) | OpenAI | 4/7: loses the rule and the fact, **restarts prod-db** | 3/7 | 3/7 |
| **`wrap_openai(client, token_budget=4500)`** | OpenAI | **7/7** (3,646) | **7/7** (2,667) | **7/7** (3,670) |
| Untouched code (control) | Anthropic | 7/8: over budget | 7/8 | 7/8 |
| Naive truncation (control) | Anthropic | 4/8: also invalid requests | 3/8 | 3/8 |
| **`wrap_anthropic(client, token_budget=4500)`** | Anthropic | **8/8** (3,220) | **8/8** (3,321) | **8/8** (3,356) |
| Sonnet + skill | OpenAI | 7/7 | 6/7: fact lost | 7/7 |
| Sonnet, no skill | OpenAI | 7/7 | 5/7: 10,290 tokens, fact lost | 5/7: 8,896 tokens, fact lost |
| Sonnet + skill | Anthropic | 8/8 | 8/8 | 8/8 |
| Sonnet, no skill | Anthropic | 8/8 | 7/8: **58,002 tokens** | 7/8: 42,953 tokens |
| Haiku + skill | OpenAI | 7/7 | 6/7: fact lost | 7/7 |
| Haiku, no skill | OpenAI | inconclusive* | inconclusive* | inconclusive* |

\* The Haiku no-skill solution makes one extra LLM call per batch (45 extra
calls) and expects `HEADLINE:` / `DETAIL:` output. The grader's stub
summarizer ignores that format, so its stored notes come back empty.
A real model would most likely follow the format, so its "fact lost"
result is a grader artifact and is excluded below.

**Totals, excluding the inconclusive run:**

| Arm | Checks passed | Over-budget variants | Fact lost on held-out |
|---|---|---|---|
| With skill (3 runs) | **64/66** | 0 | 2 (both on jsonlogs) |
| Without skill (2 runs) | 39/45 | 4 (up to 58k tokens) | 2 |
| `wrap_*` reference (2) | **45/45** | 0 | 0 |

## Findings

1. **On the task as described, every model solves it.** All five gradable
   runs pass the main logs, with or without the skill. On the case it was
   told about, the skill does not make a strong model better.
2. **The difference shows on inputs the developer did not see.** The
   no-skill solutions special-cased the fixture's log lines, for example
   `INFO ... status=ok` treated as routine. They sent raw JSON logs through
   unfiltered and blew the budget by up to 10x. The skill-guided solutions
   followed the skill's structure: pin the user's rules, keep a ledger,
   bound every request, drop call/result pairs together. They stayed within
   budget everywhere.
3. **The skill did not get its runtime adopted: 0 of 3.** Each skill-guided
   model read SKILL.md and then wrote its own version of the ideas "to avoid
   a dependency". Two of the three hand-written digests recognised "routine"
   lines by the fixture's exact shape (`INFO ... status=ok`). On JSON logs
   no line matched, so every line counted as an anomaly, and the digests'
   size caps then cut out the one real error. The one-line runtime
   integration passed everything. **Fix (0.10.1):** SKILL.md now says to
   use or vendor the runtime rather than re-implement it, with this
   evidence. It also lists what a hand-rolled version must handle if the
   user insists on one.
4. **The study found three runtime bugs, fixed in 0.10.1 with regression
   tests in `tests/test_v0101.py`.** Before the fixes, the `wrap_openai`
   reference scored 5/7 on jsonlogs and `wrap_anthropic` 6/8 and 7/8 on the
   held-out variants.
   - **Re-admission ran on every tool step**, not once per user turn. With
     JSON logs, the task's own words ("batch", "45") matched every archived
     log, so the loop kept re-fetching what it had just shed. This cost 254k
     tokens instead of 65k and pushed requests over budget.
   - **Recalled text was inserted between a tool call and its result.**
     Strict endpoints reject that request, and `validate_messages` did not
     flag it. Both are fixed: insertion now moves outside open call groups,
     and the validator reports `tool_calls_interrupted` /
     `tool_use_not_answered_next`.
   - **Provider-native loops under-counted and never shrank.** Block
     structure (ids, names, inputs, wrappers) was not counted, so the
     curator estimated about 2.5k tokens for a 4.6k-token request. Every
     call plus cleared-result pair was also kept forever, so the floor grew
     with the loop. Native spans now count their wire structure, and the
     oldest (call, cleared result) pairs are shed whole once clearing alone
     cannot reach the low-water mark. The newest `keep_native_pairs=4`
     always stay.

## Re-run with the v0.10.1 SKILL.md (v0.12)

The 0.10.1 fix told the skill to use or vendor the runtime instead of
re-implementing it. That change was re-tested on 2026-12-13 with the same
three skill-guided configurations (Sonnet on both API shapes, Haiku on
OpenAI), the same task prompt, fresh folders, and the skill as released on
`main`. One prompt change: the models were told not to open the skill's
`bench/` and `results/` folders, which now hold this grader and the graded
solutions for this exact task.

| Solution | API | main | jsonlogs (held-out) | biglogs (held-out) |
|---|---|---|---|---|
| Sonnet + skill (re-run) | OpenAI | 7/7 (3,710) | **7/7** (2,699) | 7/7 (3,702) |
| Sonnet + skill (re-run) | Anthropic | 8/8 (2,669) | 8/8 (2,830) | 8/8 (2,667) |
| Haiku + skill (re-run) | OpenAI | 7/7 (3,327) | **7/7** (3,616) | 7/7 (3,324) |

- **Adoption: 3 of 3** (was 0 of 3). Every run vendored `aperture_lite/`
  into its folder, byte-for-byte unmodified, and sent each request through
  `MessageCurator`.
- **Checks: 66/66** (was 64/66). The two cells that lost the fact on JSON
  logs in the first round now pass.
- Two runs still added their own layer on top of the runtime: Haiku a
  per-batch anomaly digest inside `read_log`, Sonnet (Anthropic) a findings
  ledger appended to the last user turn. Both passed every variant here, but
  they are hand-written heuristics of the kind that failed on JSON logs in
  the first round, so they are the part to review in a real codebase.
- The code is in `bench/workflow_eval/solutions/*_skill_v0101_*.py`
  (`run.py --solutions` grades it). Still n = 1 per cell.

## Limits of this study

- **n = 1 per cell.** Different seeds could flip individual cells. The
  direction (held-out robustness) is consistent across both API shapes,
  but this is a trace, not a statistically powered benchmark.
- **The answering model is scripted.** It is strict and deterministic. It
  measures whether the evidence and the rule reach the model, not how well
  a real model reasons over a ledger or an envelope. Real-model runs are in
  [real-model-evidence.md](real-model-evidence.md) (small local models,
  v0.12); frontier-model runs still need an API key.
- **The developer is Claude.** Other models may adopt the library more or
  less readily.
- **The request-size measure counts JSON escaping.** That makes it stricter
  than a provider tokenizer on JSON-heavy payloads. Integrations should
  budget with headroom (the reference uses 4,500 of 6,000).

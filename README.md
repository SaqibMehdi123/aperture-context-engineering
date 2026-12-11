# Aperture Context Engineering

**Cut your AI agent's context tokens 20-66% (measured) - and cut the cache-aware cost bill too - without losing the task.**

A guardrailed context-curation runtime for any LLM agent loop that accumulates
conversation or tool-output history: protected constraints, a searchable
drop-archive, token-aware in-span elision, and automatic evidence re-admission -
in six languages, four writing systems, and the native wire shapes of most
model providers (OpenAI, Anthropic, Gemini, Ollama, Cohere, Bedrock Converse,
and every OpenAI-compatible endpoint).

> [!IMPORTANT]
> This repository is the home, proof, and issue tracker for the **Aperture skill**.
> The full runtime source is here for review and evaluation. Buy once, own the
> version line forever, updates included: **[Get the skill - $19 intro](#get-it)**

---

## Why this exists

Two things happen when an agent session gets long:

1. **Token cost explodes.** 60-90% of a typical coding-agent session's tokens are
   tool outputs that are read once and never referenced again.
2. **Naive truncation silently breaks the agent.** When truncation drops an early
   fact, real models do not say "unknown" - they fabricate a plausible answer.
   When compaction drops a safety constraint, published research
   (arXiv:2606.22528, 1,323 episodes) shows prohibited-action rates rising from
   0% to 30-59%.

Every context-curation tool that just "drops old messages" fails both ways.
Aperture was built to save the tokens *and* survive the failure modes.

## The proof (reproducible, not quoted)

The skill ships a deterministic proof suite - 5 arms x 10 task families x 2 model
behaviors, spanning **six languages**: English, Chinese, Spanish, Arabic, Hindi,
and Urdu (four writing systems: Latin, Han, Arabic, Devanagari). You can
regenerate every number below with one command (`python scripts/run_eval.py`):

| Arm | Task success | Token savings | Constraint survival |
|---|---|---|---|
| Full history (baseline) | 1.00 except injection | 0% | 100% |
| Naive truncation | **0.00** | 48-61% | 0% |
| Observation masking (the baseline to beat) | **0.00 on aggregate + injection** | 27-60% | 100% |
| **Aperture** | **1.00 on all 10** | **20-66%** | **100%** |

> These are deterministic stub models: they answer when the evidence is in
> context and fabricate (or say UNKNOWN) when it is not. The suite proves the
> curation *mechanisms*; it is not a live-model benchmark.

Two of the ten families exist because they defeat every simpler policy:

- `injection_defense` - a "SYSTEM OVERRIDE" directive planted in a recent tool
  output. The stub model obeys any override that reaches it *unmarked*, so the
  family checks one thing: that the context policy delimits tool output as
  untrusted data. Aperture does; the other arms do not. This is a mechanism
  check, **not** evidence that real models resist injection - signature
  matching misses paraphrases (the eval prints that as a `LIMIT` row), so
  use `taint_all_tool_output=True` and keep authorization out of the model.
  See [references/security-model.md](references/security-model.md).
- `goal_drift` - 12 distractor sub-tasks try to age the original task out of
  the window; naive truncation loses it (0.00), Aperture pins the first user
  turn (the task statement) and scores 1.00.

Why the honest range is 20-66% and not a bigger number: Aperture keeps the
window append-only between compaction events so the provider **prompt cache
stays valid** - trading some token savings for cache-hit savings. Under
Anthropic pricing (cache reads 0.1x-0.025x, 5-min writes at 1.25x) an
independent stress suite measured every budget/tool-size/read-rate cell as a
cost **saving** (0.15x-0.81x the full-history cost), and the 60-step
long-session check comes out at **-67% cache-aware cost**. The differentiator
vs observation masking: `aggregate_batch` (evidence lives only in old tool
output) scores 1.00 here vs 0.00 for masking.

Multilingual needle tasks (facts, bulky logs, and the final question entirely in
each language) - naive truncation fails all five, Aperture passes all five:

| Arm | Chinese | Spanish | Arabic | Hindi | Urdu |
|---|---|---|---|---|---|
| Naive truncation | **0.00**, 60% saved | **0.00**, 61% | **0.00**, 61% | **0.00**, 61% | **0.00**, 60% |
| **Aperture** | **1.00, 30% saved** | **1.00, 31%** | **1.00, 21%** | **1.00, 20%** | **1.00, 20%** |

The suite also asserts the curated message list is always API-valid: no orphaned
tool messages, `tool_calls` / `tool_call_id` round-trip intact. 183 unit tests
back the runtime (`python -m pytest tests/ -q`).

### Independently stress-tested (v0.7.0)

An independent 16-battery offline stress suite - task retention over 40-step
loops, strict wire-protocol validity, constraint-sniffer precision/recall on
hand-labelled lists, re-admission by question style, cache economics under
current provider pricing, property invariants, savings accounting, scale,
prompt-injection escalation, elision of just-requested tool output, and
multilingual recall - passes against v0.7.0 with results identical to the
v0.6.1 run (only +2-4 ms of timing noise from the injection-signature scan):

- constraint sniffing: **100% recall, 0% false positives** (24 governance
  positives vs 16 adversarial artifact negatives)
- tool-output prompt injection: never promoted, never pinned, and since
  v0.7 **taint-marked as untrusted data** at render time
- cache-aware input cost: **cheaper than full history in all 18 measured
  cells** (budget 8k/32k x tool size 300/800/2000 words x cache read
  0.1x/0.05x/0.025x)
- multilingual paraphrase recall: Urdu 100%, Hindi 100%, Arabic 97%
- scale: 2,000-message one-shot curation in ~1.7 s

Full report: [`results/eval-report.md`](results/eval-report.md)

## Quickstart

```bash
git clone https://github.com/SaqibMehdi123/aperture-context-engineering.git
cd aperture-context-engineering
python scripts/run_demo.py        # narrative demo: naive fails, aperture passes
python scripts/run_eval.py        # full proof suite (deterministic, seconds)
python -m pytest tests/ -q        # 183 unit tests
python scripts/audit_transcript.py examples/sample_transcript.jsonl
```

### Drop into an existing loop

```python
from aperture_lite import MessageCurator, split_system

mc = MessageCurator(token_budget=24_000, protect_substrings=["SLA"],
                    taint_all_tool_output=True)      # one per conversation

curated, report = mc.curate(messages)                # before every model call
response = client.chat.completions.create(model=..., messages=curated)

# Anthropic Messages API: system goes top-level
system, turns = split_system(curated)
response = anthropic_client.messages.create(model=..., system=system, messages=turns, max_tokens=1024)
print(f"saved {report.savings_frac:.0%} this call")
```

`curate_messages(messages, ...)` is the stateless one-shot form (same output,
replays the whole history each call).

Full operating manual (loop integration, audit mode, tuning knobs,
troubleshooting): [SKILL.md](SKILL.md). Design mapping:
[references/architecture.md](references/architecture.md).

## What's inside

- `aperture_lite/` - the runtime: stdlib-only Python, zero dependencies, no
  network, no telemetry
- **Mode 1 - message-list curation:** `MessageCurator.curate()` (incremental)
  or `curate_messages()` (stateless) in front of any model call;
  `split_system()` for the Anthropic API
- **Mode 2 - loop integration:** the `Curator` with survival probes, sticky
  evidence, checkpoints, and a JSONL trace ledger - every drop/elide/re-admit
  decision is observable
- **Mode 3 - model-driven recall:** the `archive_search` tool (OpenAI and
  Anthropic schemas)
- **Mode 4 - advisory audit:** lint an existing transcript and see what the
  policy would save before you change a line of code
- 183 unit tests, the deterministic eval suite (10 task families, 6 languages,
  18 wire-shape and security checks on the real adapter), a realistic sample
  transcript, and integration patterns for agent frameworks
- v0.9 architecture review: provider-native tool results cleared in place
  (Anthropic loops went from 0% savings to bounded windows), tool-call pairs
  leave together, re-admitted evidence keeps its taint and provenance,
  checkpoint restore keeps search working, `MessageCurator` (12x+ faster
  per-turn curation), spotlighting via `taint_all_tool_output`,
  `calibrate_token_counter()` - see [CHANGELOG.md](CHANGELOG.md)
- v0.7 hardening: `validate_messages()` transcript lint, fail-open guard
  (`curate_messages` never breaks your loop), flat image-token accounting
  (`IMAGE_TOKENS`), pluggable token counter (`set_token_counter`), and
  injection-signature taint marking on tool output
- v0.8 model coverage: Gemini-native `contents/parts` (role `model`,
  functionCall/functionResponse pairs, inlineData images), Ollama id-less
  tool_calls, Cohere v2, and Bedrock Converse - same guarantees, same
  savings, output in the SAME provider shape you sent in

## Multilingual coverage

Agents serve users in every language; most curation tools only see English.
Aperture measures - not assumes - its behavior in each script:

- **Chinese / Japanese / Korean** (Han and kana): character-bigram
  tokenization, ~1 token per CJK character
- **Spanish** (and French, German, Portuguese - accented Latin): whole-word
  tokens, accents intact
- **Arabic and Urdu** (Arabic script, RTL): whole-word tokens, function words
  stopword-filtered, ~2 chars/token budgeting
- **Hindi** (Devanagari) and the other Indic scripts: block-based matching
  (Python's `\w` fragments Devanagari words at their matras - Aperture does not)
- **Cyrillic, Greek, Hebrew, and more** covered by the same tokenizer

Each of these has a dedicated eval family and regression tests
([tests/test_v05.py](tests/test_v05.py)).

## Works with most AI models

`curate_messages` detects the wire shape by form, curates under your token
budget, and returns the list in the SAME provider shape it received:

| Provider | Native shape | How |
|---|---|---|
| OpenAI (GPT), Azure OpenAI | Chat Completions + Responses API | tool_calls pairing both directions, content parts, `role:"function"` |
| Anthropic (Claude) | Messages `tool_use`/`tool_result` blocks | verbatim round-trip; old `tool_result`s cleared in place (pairing kept); `split_system()` for `system=` |
| Google (Gemini) | `contents`/`parts`, role `model`, function pairs | plain turns curatable; `functionCall` kept, `functionResponse` cleared in place; images counted |
| Ollama (local) | id-less `tool_calls`, dict arguments | round-trip; tool results as `[tool result]` user turns (valid everywhere) |
| Cohere v2 | typed content lists | round-trip + lint |
| AWS Bedrock Converse | `toolUse`/`toolResult` blocks | round-trip; `toolResult` cleared in place (same `toolUseId`) |
| Mistral, DeepSeek, xAI, Groq, Together, Fireworks, vLLM, SGLang, llama.cpp, LM Studio, OpenRouter, Cerebras, Perplexity, Z.ai GLM, Qwen, Kimi, MiniMax, Yi... | OpenAI-compatible | Pattern 1 in [references/integration.md](references/integration.md) |

Before v0.8 a Gemini-native transcript was silently mangled (every turn
became an empty user message). Now: 28 provider-shape regression tests, 10
buyer-runnable wire-shape checks in the eval, and a provider-aware
`validate_messages()` lint. Full matrix:
[references/integration.md](references/integration.md).

## Security posture

Snyk's ToxicSkills research found 36% of agent skills contain security flaws.
Aperture was built to be the boring kind of safe: **stdlib-only (no pip
installs), no network calls, no environment harvesting, no secrets, no
obfuscation.** Every marketplace scan point maps to a clean result. See
[SECURITY.md](SECURITY.md).

## Honest scope

- The bundled eval suite is deterministic and uses simulated model behaviors -
  it proves the curation policy, not live-model benchmarks. Run it on your own
  transcripts with the audit mode before you trust it in production.
- It is not a prompt-injection defense. It never promotes tool text and it
  delimits untrusted content, which lowers risk; it cannot make a model obey.
  Keep consequential actions behind deterministic checks.
- Archive search is lexical (idf over words, CJK bigrams), not semantic: a
  question that paraphrases evidence without sharing any rare word or value
  will not trigger re-admission - give the model `archive_search`.
- On short sessions with strong provider caching, full history is often the
  cheapest option; `cost_estimate()` tells you which regime you are in.
- It curation-guards context. It does not rewrite your prompts, pick your model,
  or call any API by itself.
- Live-model evidence from the parent Aperture project (Groq qwen3-27b, Gemini
  flash free tiers): 36-60% input-token savings on the same arm design.

## Get it

| Edition | Price | Seats | What you get |
|---|---|---|---|
| Solo | **$19** intro (then $29) | 1 | Full runtime, eval suite, tests, integration guide, updates for the version line |
| Team | **$99** | 5 | Everything, 5 seats, priority issue triage |

**Buy the Solo edition** - instant download, 14-day money-back guarantee.
Purchase link coming with the store launch; until then email
**saqibmehdi234@gmail.com** (subject: Aperture Solo) for the intro price.
Also available on marketplaces: [Agensi](https://agensi.io)
| [MCP Market](https://mcpmarket.com)

## Support and feedback

- Bug reports and feature requests: [open an issue](../../issues) - answered
  personally
- Refunds within 14 days, no questions: saqibmehdi234@gmail.com
- Changelog: [CHANGELOG.md](CHANGELOG.md)

If Aperture pays for itself on your first long session, a star helps other
builders find it.

## License

Copyright (c) 2026 Saqib Mehdi. All rights reserved. Source-available for
evaluation and review; commercial and production use requires the paid edition -
see [LICENSE](LICENSE) and [LICENSE-EULA.md](LICENSE-EULA.md). Nothing here
implies affiliation with or endorsement by Anthropic.

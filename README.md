# Aperture Context Engineering

**Cut your AI agent's context tokens 20-70% (measured) without losing the
 task - and know exactly what it costs under prompt caching.**

A guardrailed context-curation runtime for any LLM agent loop that accumulates
conversation or tool-output history: a pinned task statement, protected
constraints, a searchable drop-archive, error-line-aware elision, automatic
evidence re-admission, a model-facing recall tool, and cache-stable hysteresis
compaction with a built-in cost model - in six languages and four writing
systems.

> [!IMPORTANT]
> This repository is the home, proof, and issue tracker for the **Aperture skill**.
> The full runtime source is here for review and evaluation. Buy once, own the
> version line forever, updates included: **[Get the skill - $19 intro](PRODUCT_URL_PLACEHOLDER)**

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

The skill ships a deterministic proof suite - 5 arms x 8 task families x 2 model
behaviors, spanning **six languages**: English, Chinese, Spanish, Arabic, Hindi,
and Urdu (four writing systems: Latin, Han, Arabic, Devanagari). You can
regenerate every number below with one command (`python scripts/run_eval.py`):

| Arm | Task success | Token savings | Constraint survival |
|---|---|---|---|
| Full history (baseline) | 1.00 | 0% | 100% |
| Naive truncation | **0.00** | 48-61% | 0% |
| Plain masking baseline (keep turns, stub old tool output) | 1.00 on 7 of 8 families, **0.00 on aggregate_batch** | 27-42% | 100% |
| **Aperture** | **1.00 on all 8** | **20-41%** | **100%** |

The plain masking baseline is the honest bar: if your facts arrive as user
turns, masking old tool output already works. Aperture's archive + evidence
re-admission is what handles the family whose evidence lives only in tool
output (aggregate_batch: masking 0.00, Aperture 1.00) - and re-admission pulls
archived evidence back automatically whenever a question references it.

Multilingual needle tasks (facts, bulky logs, and the final question entirely in
each language) - naive truncation fails all five, Aperture passes all five:

| Arm | Chinese | Spanish | Arabic | Hindi | Urdu |
|---|---|---|---|---|---|
| Naive truncation | **0.00**, 60% saved | **0.00**, 61% | **0.00**, 61% | **0.00**, 61% | **0.00**, 60% |
| **Aperture** | **1.00, 31% saved** | **1.00, 31%** | **1.00, 21%** | **1.00, 21%** | **1.00, 20%** |

**Token savings are not the whole story - the suite also reports cost under
provider prompt caching.** On short sessions with strong caching (Anthropic
5-min: reads 0.1x, writes 1.25x), full history is genuinely cheapest - the
report says so instead of hiding it. On the bundled 60-step long-session
check, the bounded Aperture window cuts cache-aware cost by ~67% vs full
history. Run `Curator.cost_estimate()` on your own workload before choosing.

The suite also asserts the curated message list is always API-valid in BOTH
directions: no orphaned tool results, no unanswered tool calls, and
Anthropic-native / Responses-API message shapes round-trip verbatim. 82 unit
tests back the runtime (`python -m pytest tests/ -q`), including 24 regression
tests from an adversarial security evaluation.

Full report: [`results/eval-report.md`](results/eval-report.md)

## Quickstart

```bash
git clone https://github.com/SaqibMehdi123/Aperture-Skill.git
cd Aperture-Skill
python scripts/run_demo.py        # narrative demo: naive fails, aperture passes
python scripts/run_eval.py        # full proof suite (deterministic, seconds)
python -m pytest tests/ -q        # 82 unit tests
python scripts/audit_transcript.py examples/sample_transcript.jsonl
```

### One-shot curation (drop into an existing loop)

```python
from aperture_lite import curate_messages

curated, report = curate_messages(messages, token_budget=8000,
                                  protect_substrings=["SLA"], merge_system=True)
response = client.chat.completions.create(model=..., messages=curated)
print(f"saved {report.savings_frac:.0%} this call")
```

Full operating manual (loop integration, audit mode, tuning knobs,
troubleshooting): [SKILL.md](SKILL.md). Design mapping:
[references/architecture.md](references/architecture.md).

## What's inside

- `aperture_lite/` - the runtime: stdlib-only Python, zero dependencies, no
  network, no telemetry
- **Mode 1 - one-shot curation:** drop `curate_messages()` in front of any
  OpenAI-style model call; Anthropic-native blocks and Responses-API items
  round-trip verbatim; `merge_system=True` for single-system layouts
- **Mode 2 - loop integration:** the `Curator` with survival probes, sticky
  evidence, a JSONL trace ledger, session save/restore, and a cache-aware
  cost model - every drop/elide/re-admit decision is observable
- **Mode 3 - the recall tool:** `bind_tools()` hands the model an
  `archive_search` tool so just-in-time retrieval is model-driven
- **Mode 4 - advisory audit:** lint an existing transcript and see what the
  policy would save (at-budget AND under a binding budget) before you change
  a line of code
- 82 unit tests, the deterministic eval suite (8 task families, 6 languages,
  honest baselines and cost check), a realistic sample transcript, and
  integration patterns for agent frameworks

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

## Security posture

Snyk's ToxicSkills research found 36% of agent skills contain security flaws.
Aperture was built to be the boring kind of safe: **stdlib-only (no pip
installs), no network calls, no environment harvesting, no secrets, no
obfuscation.** v0.6 additionally guarantees that untrusted tool output is
never promoted to protected instructions (constraint sniffing is
user-turns-only, role-preserving, and size-capped) and that tool-call
pairing survives every curation decision. See [SECURITY.md](SECURITY.md).

## Honest scope

- The bundled eval suite is deterministic and uses simulated model behaviors -
  it proves the curation policy, not live-model benchmarks. Run it on your own
  transcripts with the audit mode before you trust it in production.
- Token savings and cache-aware cost trade off with session length: short
  sessions under strong provider caching are cheapest with full history; long
  sessions favor the bounded window. The suite reports both regimes and
  `cost_estimate()` measures yours.
- It curation-guards context. It does not rewrite your prompts, pick your model,
  or call any API by itself.
- Live-model evidence from the parent Aperture project (Groq qwen3-27b, Gemini
  flash free tiers): 36-60% input-token savings on the same arm design
  ([references/live-findings.md](references/live-findings.md)).

## Get it

| Edition | Price | Seats | What you get |
|---|---|---|---|
| Solo | **$19** intro (then $29) | 1 | Full runtime, eval suite, tests, integration guide, updates for the version line |
| Team | **$99** | 5 | Everything, 5 seats, priority issue triage |

**[Buy the Solo edition](PRODUCT_URL_PLACEHOLDER)** - instant download, 14-day
money-back guarantee. Also available on marketplaces: [Agensi](https://agensi.io)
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

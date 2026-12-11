# Aperture: context engineering for AI agents

[![CI](https://github.com/SaqibMehdi123/aperture-context-engineering/actions/workflows/ci.yml/badge.svg)](https://github.com/SaqibMehdi123/aperture-context-engineering/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Dependencies: none](https://img.shields.io/badge/dependencies-none-brightgreen.svg)](pyproject.toml)

**Keep long agent sessions cheap without losing the task.** When context
fills up, Aperture drops what is safe to drop and never drops the task or
your constraints. It archives everything it drops and puts the evidence
back before the model answers.

- **One line in front of your client.** `wrap_openai(client)` or
  `wrap_anthropic(client)`, and every call is curated. It works with OpenAI,
  Anthropic, Gemini, Bedrock, Ollama and any OpenAI-compatible endpoint.
- **Guardrails, not just truncation.** The task statement and constraint
  turns are pinned. Old tool output is cleared in place, so tool-call
  pairing stays valid. Dropped spans stay searchable and come back when a
  question needs them.
- **Cache-friendly.** The window is append-only between compactions, so the
  provider prompt cache keeps hitting.
- **Boring and safe.** Pure standard library, zero dependencies, no network
  calls, no telemetry.
- **Also a Claude skill.** `SKILL.md` teaches Claude to manage its own
  context and to integrate the runtime into your code.

```python
from openai import OpenAI
from aperture_lite import wrap_openai

client = wrap_openai(OpenAI(), token_budget=24_000, taint_all_tool_output=True)
resp = client.chat.completions.create(model="gpt-4o-mini", messages=messages)
print(f"saved {client.aperture.last_report.savings_frac:.0%} of input tokens")
```

---

## Why

Long agent sessions fail in two ways:

1. **Cost.** Tool outputs pile up. Most are read once and never used again,
   but they are re-sent on every call.
2. **Silent breakage.** Naive truncation drops early facts, and models do not
   say "I don't know"; they make up a plausible answer. Compaction that loses
   a safety constraint is worse. In a study of 1,323 episodes
   ([arXiv:2606.22528](https://arxiv.org/abs/2606.22528)), prohibited-action
   rates rose from 0% to 30-59% once constraints were compacted away.

"Drop the oldest messages" fails both ways. Aperture is built to save the
tokens and avoid both failures.

## Install

```bash
pip install git+https://github.com/SaqibMehdi123/aperture-context-engineering
# coming soon: pip install aperture-lite
```

Or, to run the proof suite, clone the repo:

```bash
git clone https://github.com/SaqibMehdi123/aperture-context-engineering.git
cd aperture-context-engineering
pip install -e ".[dev]"
python scripts/run_demo.py        # narrative demo: naive truncation fails, aperture passes
python scripts/run_eval.py        # deterministic proof suite, seconds
python -m pytest -q               # 238 tests
```

### As a Claude Code plugin

```text
/plugin marketplace add SaqibMehdi123/aperture-context-engineering
/plugin install aperture-context-engineering@aperture-context
```

To install it by hand instead, copy the repository folder into
`~/.claude/skills/aperture-context-engineering/`. Claude loads `SKILL.md` when
a task involves context limits, long sessions, compaction or token cost.

## Use it

### 1. Wrap your client (the easiest option)

```python
from anthropic import Anthropic
from aperture_lite import wrap_anthropic

client = wrap_anthropic(Anthropic(), token_budget=24_000)
client.messages.create(model=MODEL, system=SYSTEM, messages=messages, max_tokens=1024)
```

These calls are curated:

- OpenAI: `chat.completions.create` and `responses.create`
- Anthropic: `messages.create` and `messages.stream`

Sync and async clients both work, and everything else passes straight
through. Your `system=` is sent byte-for-byte, so `cache_control` blocks stay
intact; its text only counts against the budget. Use one wrapped client per
conversation, or switch with `client.aperture.use(curator)`.

### 2. Curate the message list yourself

```python
from aperture_lite import MessageCurator, split_system

mc = MessageCurator(token_budget=24_000, protect_substrings=["SLA"])   # one per conversation
curated, report = mc.curate(messages)       # before every model call
system, turns = split_system(curated)       # Anthropic: system goes top-level
```

`MessageCurator` is incremental: when the history only grew, it does not
replay it, which makes it 11-12x faster per turn on long sessions.
`curate_messages(...)` is the stateless one-shot form.

### 3. Let the model search what was dropped

`bind_tools(curator)` gives the model an `archive_search` tool, with an
OpenAI schema and `anthropic_tool_schema()`. Recalled spans come back inside
a provenance envelope and keep their taint. A cleared tool result names its
archive id (`archive id s00035`), and searching for that id returns that
exact output in full.

### 4. Audit a transcript before changing any code

```bash
aperture audit session.jsonl --budget 8000     # what the policy would save + context-health lint
aperture validate session.jsonl                # strict tool-call pairing / shape check
```

### 5. LangGraph

```python
from langgraph.prebuilt import create_react_agent
from aperture_lite import langgraph_pre_model_hook

hook = langgraph_pre_model_hook(token_budget=24_000, taint_all_tool_output=True)
agent = create_react_agent(model, tools, pre_model_hook=hook, checkpointer=saver)
```

The graph keeps its full history; only what the model sees on each call is
curated (one incremental curator per `thread_id`). In a traced 30-tool-step
run, the graph held 64 messages while the model saw at most 21. Tool-call
pairs stayed valid, the planted fact was answered, and the system rule was
present on every call.

The full operating manual (loop integration, tuning, troubleshooting) is in
[SKILL.md](SKILL.md). Integration patterns for each provider and framework are
in [references/integration.md](references/integration.md).

## How it compares

| | Drops old messages | Keeps task and constraints | Archives and recalls dropped content | Keeps tool pairs valid | Provider-agnostic | Runs client-side |
|---|---|---|---|---|---|---|
| Naive truncation / `trim_messages` | yes | no | no | if you are careful | yes | yes |
| Observation masking | tool output only | yes (keeps all turns) | no | yes | yes | yes |
| Anthropic context editing (`clear_tool_uses`) | tool results | yes | no (the memory tool is separate) | yes | Anthropic only | no, server-side |
| Provider compaction / summarization | summarizes | best effort | no | yes | per provider | varies |
| **Aperture** | yes, under a budget | **pinned** | **yes** (search plus automatic re-admission) | yes | yes | yes |

If you only call Claude and only need tool-result clearing, Anthropic's
server-side context editing is the simpler choice. Aperture is for
multi-provider stacks, for evidence that must come back when needed, and for
constraints that must never be compacted away.
[references/integration.md](references/integration.md) (Pattern 6) explains
how to combine them.

## The proof (reproducible, not quoted)

`python scripts/run_eval.py` runs 5 context policies on 10 task families,
with 2 model behaviors, in 6 languages:

| Arm | Task success | Token savings | Constraint survival |
|---|---|---|---|
| Full history (baseline) | 1.00 except injection | 0% | 100% |
| Naive truncation | **0.00** | 48-61% | 0% |
| Observation masking | **0.00 on aggregate + injection** | 27-60% | 100% |
| **Aperture** | **1.00 on all 10** | **20-68%** | **100%** |

> These are deterministic stub models. They answer when the evidence is in
> context and make something up (or say UNKNOWN) when it is not. The suite
> proves the curation **mechanisms**. It is not a live-model benchmark; for
> that, see below.

The suite also checks:

- Every curated list is API-valid: no orphaned tool messages, and pairs leave
  together.
- An Anthropic-native 40-call loop stays within budget (78% saved).
- Re-admitted evidence keeps its taint and provenance.
- A restored checkpoint is still searchable.

Known limits are printed as `LIMIT` rows instead of being hidden. Signature
taint, for example, misses a paraphrased injection.

Why 20-68% and not a bigger number: the window stays append-only between
compactions so the prompt cache stays valid. Aperture trades some raw token
savings for cache hits; `cost_estimate()` shows which regime you are in. Full
report: [results/eval-report.md](results/eval-report.md).

### Real-workflow evaluation

[results/real-workflow-eval.md](results/real-workflow-eval.md) records a
traced study. Claude, with and without this skill, fixed an agent that
overflows its context. Each fix then ran a 45-tool-call session with a
planted fact and a safety rule, on the original logs and on two held-out log
formats.

- With the skill: 64/66 checks passed. Without it: 39/45.
- The one-line `wrap_openai` / `wrap_anthropic` integration passed every
  check on every variant.
- The study also found three runtime bugs, fixed in 0.10.1.

It's a small study (one run per cell), so read it as a trace, not a
benchmark. Reproduce with `python bench/workflow_eval/run.py --references --solutions`.

### Real-model evidence (from the parent runtime)

This runtime is the lite, dependency-free form of
[Aperture](https://github.com/SaqibMehdi123/Aperture), which ran the same
task families against real models (Groq and Gemini free tiers, one seed per
cell). Its [live findings](https://github.com/SaqibMehdi123/Aperture/blob/5334eb4de2adfdccd30b93be303a48019646a424/docs/LIVE-FINDINGS.md) record two results:

- **Truncation alone breaks recall on real models.** Both truncation arms
  kept 57-61% fewer input tokens, but needle recall dropped to 0.0: models
  invented a plausible code ("4098") or echoed log filler instead of
  answering. A retry that waits for "I don't know" never fires.
- **Proactive re-admission fixes it.** With evidence re-admitted before the
  answer, needle recall went back to 1.0 on Groq (exact value `1051`) at
  57-61% savings, and the refusal policy held at 52-56% savings
  ([raw summary](https://github.com/SaqibMehdi123/Aperture/blob/5334eb4de2adfdccd30b93be303a48019646a424/results/compare/live-summary-20261113T175338.070964Z.json)).

That is the mechanism `aperture_lite` is built on. These numbers were
measured on the parent runtime, not on this package. The Gemini cells there
predate the fix, and `aggregate_batch` failed even with the full history, so
it says nothing either way.

### Live benchmark: help wanted

`bench/live_bench.py` runs the same tasks and policies against a **real
model** and reports the token counts the **provider bills**:

```bash
python bench/live_bench.py --dry-run                                    # offline harness check
python bench/live_bench.py --provider openai --model gpt-4o-mini --yes  # a few cents
python bench/live_bench.py --provider anthropic --model <model-id> --yes
python bench/live_bench.py --provider openai --base-url http://localhost:11434/v1 \
    --model llama3.1 --api-key-env NONE --yes                           # local, free
```

Without `--yes` it only prints the plan and sends nothing. Please
[share your results](https://github.com/SaqibMehdi123/aperture-context-engineering/issues/new?template=live_bench_result.md).
Real-model numbers from many providers are the most valuable contribution
right now.

## Provider coverage

`curate_messages` detects the wire shape by its form and returns the list
**in the same shape**:

| Provider | Native shape | Handling |
|---|---|---|
| OpenAI, Azure OpenAI | Chat Completions, Responses | `tool_calls` pairing in both directions, content parts |
| Anthropic | `tool_use` / `tool_result` blocks | old results cleared in place (pairing kept); `split_system()` |
| Google Gemini | `contents` / `parts`, role `model` | `functionResponse` cleared in place; images counted |
| AWS Bedrock Converse | `toolUse` / `toolResult` | `toolResult` cleared in place (same `toolUseId`) |
| Ollama | id-less `tool_calls` | round-trip |
| Cohere v2 | typed content lists | round-trip + lint |
| Groq, Together, DeepSeek, Mistral, vLLM, llama.cpp, OpenRouter, ... | OpenAI-compatible | same as OpenAI |

Multilingual: script-aware token estimates and retrieval for Chinese,
Japanese and Korean, Arabic and Urdu, Hindi and other Devanagari, Cyrillic,
Greek, Hebrew and accented Latin. Each has eval tasks and regression tests.

## Security model

- Tool output is never promoted to a protected instruction. Content that
  matches injection signatures is taint-marked.
  `taint_all_tool_output=True` spotlights all tool output.
- Re-admitted and summarized content is emitted inside a provenance
  envelope, so recalled data cannot pose as a new user instruction.
- **This is not a prompt-injection defense.** It lowers risk; it cannot make
  a model obey. Keep consequential actions behind deterministic checks.
  Details: [references/security-model.md](references/security-model.md).
  To report a vulnerability, see [SECURITY.md](SECURITY.md).

## Honest scope

- Archive search is lexical (idf over words, CJK bigrams), not semantic. A
  paraphrase that shares no rare word with the evidence will not trigger
  re-admission; give the model `archive_search` for those cases. A pluggable
  embedding retriever is on the [roadmap](ROADMAP.md).
- `estimate_tokens` is a character-based estimator. Calibrate it against
  your provider with `calibrate_token_counter()`, or pass your own counter.
- On short sessions with strong provider caching, full history is often the
  cheapest option.

## Contributing

Contributions are welcome: live benchmark results, new task families, new
provider shapes, framework middleware (LangGraph, OpenAI Agents SDK, Claude
Agent SDK). Start with [CONTRIBUTING.md](CONTRIBUTING.md) and
[ROADMAP.md](ROADMAP.md), and look for `good first issue`. Questions go to
[Discussions](https://github.com/SaqibMehdi123/aperture-context-engineering/discussions).

If Aperture saves you tokens, a star helps other builders find it.

## License

[MIT](LICENSE) © 2026 Saqib Mehdi. Not affiliated with or endorsed by
Anthropic, OpenAI or Google.

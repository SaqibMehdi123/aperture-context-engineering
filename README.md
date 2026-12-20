# Aperture: context engineering for AI agents

[![CI](https://github.com/SaqibMehdi123/aperture-context-engineering/actions/workflows/ci.yml/badge.svg)](https://github.com/SaqibMehdi123/aperture-context-engineering/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/pyproject.toml)
[![Dependencies: none](https://img.shields.io/badge/dependencies-none-brightgreen.svg)](https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/pyproject.toml)

**Keep long agent sessions cheap without losing the task.** When context
fills up, Aperture drops what is safe to drop and keeps the task and the
rules you stated. It archives everything it drops and puts the evidence
back before the model answers.

- **One line in front of your client.** `wrap_openai(client)` or
  `wrap_anthropic(client)`, and every call is curated. It works with OpenAI,
  Anthropic, Gemini, Bedrock, Ollama and any OpenAI-compatible endpoint.
- **Guardrails, not just truncation.** The task statement is pinned. Rules
  you state plainly ("never ...", "only ...", "... needs approval") stay in
  the window, in eight languages, also when they sit inside a long message,
  and a later change to a rule stays with it. `report.rules` lists what was
  kept. Your other short messages stay in a small note, so a loosely worded
  rule is not lost either. Put rules that must hold in the system prompt or
  `constraints()`
  ([limits](https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/references/security-model.md#non-guarantees)). Old tool output is cleared in place, so tool-call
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
pip install aperture-lite
# or the latest main:
# pip install git+https://github.com/SaqibMehdi123/aperture-context-engineering
```

Or, to run the proof suite, clone the repo:

```bash
git clone https://github.com/SaqibMehdi123/aperture-context-engineering.git
cd aperture-context-engineering
pip install -e ".[dev]"
python scripts/run_demo.py        # narrative demo: naive truncation fails, aperture passes
python scripts/run_eval.py        # deterministic proof suite, a few minutes
python -m pytest -q               # 689 tests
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

With the one-line wrappers, `wrap_openai(client, archive_tool=True)` does this
without changes to your loop. Each search is one extra, billed request.

The archive lives in memory by default. It can also
[live in a file, expire, redact and delete](https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/references/integration.md#storing-the-archive-file-expiry-deletion-redaction).

### 4. Audit a transcript before changing any code

```bash
aperture audit session.jsonl --budget 8000     # what the policy would save + context-health lint
aperture validate session.jsonl                # strict tool-call pairing / shape check
```

### 5. LangChain v1 / LangGraph

```python
from langchain.agents import create_agent
from aperture_lite import aperture_middleware

mw = aperture_middleware(token_budget=24_000, taint_all_tool_output=True)
agent = create_agent(model, tools, middleware=[mw], checkpointer=saver)
```

The agent keeps its full history; only what the model sees on each call is
curated (one incremental curator per `thread_id`, system prompt sent
unchanged). In the end-to-end test (`tests/test_v012.py`: real
`create_agent` and `InMemorySaver`, a scripted model, 30 tool steps plus a
follow-up), the agent held 64 messages while the model saw at most 23
(the system prompt, the task, a one-line note of the reads that left the
context, and the newest steps). The planted fact was answered, the rule was
present on every call, and the last call was 80% smaller. Messages curation
leaves unchanged are passed through as the original objects, so provider
fields survive (Gemini 3 thought signatures, which `langchain-google-genai`
keeps in `additional_kwargs`).

On LangGraph's older `create_react_agent` (deprecated in 1.0), use
`pre_model_hook=langgraph_pre_model_hook(token_budget=...)` instead
(`tests/test_v011.py -k create_react_agent`, same numbers with 22).

### 6. OpenAI Agents SDK

```python
from agents import Agent, RunConfig, Runner
from aperture_lite import openai_agents_filter

curate = openai_agents_filter(token_budget=24_000, taint_all_tool_output=True)
agent = Agent(name="Ops", tools=[read_logs, curate.archive_tool()])
await Runner.run(agent, "Audit the logs.", run_config=RunConfig(call_model_input_filter=curate))
```

Sessions and run results keep the full history. `archive_tool()` is optional
and lets the model search what was removed.

### 7. Claude Agent SDK

```python
from claude_agent_sdk import ClaudeAgentOptions
from aperture_lite import claude_agent_archive

archive = claude_agent_archive(max_result_tokens=4_000)
options = ClaudeAgentOptions(hooks={"PostToolUse": [archive.hook()]},
                             mcp_servers={"aperture": archive.server()},
                             allowed_tools=["mcp__aperture__archive_search"])
```

The SDK offers no way to change the conversation, so this covers tool results
only: large ones are shortened as they arrive, and Claude can search the
originals.

The full operating manual (loop integration, tuning, troubleshooting) is in
[SKILL.md](https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/SKILL.md). Integration patterns for each provider and framework are
in [references/integration.md](https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/references/integration.md).

## How it compares

| | Drops old messages | Keeps task and constraints | Archives and recalls dropped content | Keeps tool pairs valid | Provider-agnostic | Runs client-side |
|---|---|---|---|---|---|---|
| Naive truncation / `trim_messages` | yes | no | no | if you are careful | yes | yes |
| Observation masking | tool output only | yes (keeps all turns) | no | yes | yes | yes |
| Anthropic context editing (`clear_tool_uses`) | tool results | yes | no (the memory tool is separate) | yes | Anthropic only | no, server-side |
| Agent frameworks with offloading (LangChain Deep Agents, Haystack, Pydantic AI Harness) | yes, by several strategies | some, with a pin option | yes, when the model asks for it | yes | the framework's providers | yes |
| Provider compaction / summarization | summarizes | best effort | no | yes | per provider | varies |
| **Aperture** | yes, under a budget | **pinned** | **yes** (search plus automatic re-admission) | yes | yes | yes |

If you only call Claude and only need tool-result clearing, Anthropic's
server-side context editing is the simpler choice, and it keeps Claude's
thinking valid. If your framework already offloads and pins, you may not need
Aperture. It is for your own loop or a mix of providers, for rules that must
stay in the user's own words, and for evidence that should be back in view
before the model answers, without the model having to ask. Other tools change
quickly: this table is from their documentation in December 2026.
[references/integration.md](https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/references/integration.md) (Pattern 6) explains
how to combine them.

## The proof (reproducible, not quoted)

`python scripts/run_eval.py` runs 5 context policies on 17 task families,
with 2 model behaviors, in 7 languages:

| Arm | Task success | Token savings | Constraint survival |
|---|---|---|---|
| Full history (baseline) | 1.00 except injection | 0% | 100% |
| Naive truncation | **0.00** | 48-84% | 0% |
| Observation masking | **0.00 on aggregate, injection and the 6 word-search families** | 27-60% | 100% |
| **Aperture** | **1.00 on all 17** | **34-73%** | **100%** |

> These are deterministic stub models. They answer when the evidence is in
> context and make something up (or say UNKNOWN) when it is not. The suite
> proves the curation **mechanisms**. It is not a live-model benchmark; for
> that, see below.

The suite also checks:

- Every curated list is API-valid: no orphaned tool messages, and pairs leave
  together.
- An Anthropic-native 40-call loop stays within budget (84% saved).
- Re-admitted evidence keeps its taint and provenance.
- A restored checkpoint is still searchable.

Known limits are printed as `LIMIT` rows instead of being hidden. Signature
taint, for example, misses a paraphrased injection.

Why 34-73% and not a bigger number: the window stays append-only between
compactions so the prompt cache stays valid. Aperture trades some raw token
savings for cache hits; `cost_estimate()` shows which regime you are in. Full
report: [results/eval-report.md](https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/results/eval-report.md).

### Real-workflow evaluation

[results/real-workflow-eval.md](https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/results/real-workflow-eval.md) records a
traced study. Claude, with and without this skill, fixed an agent that
overflows its context. Each fix then ran a 45-tool-call session with a
planted fact and a safety rule, on the original logs and on two held-out log
formats.

- With the skill: 64/66 checks passed. Without it: 39/45.
- None of those three skill-guided runs used the runtime, so 0.10.1 told the
  skill to use or vendor it. Re-run with that SKILL.md: 3 of 3 vendored the
  runtime unmodified and scored 66/66.
- The one-line `wrap_openai` / `wrap_anthropic` integration passed every
  check on every variant.
- The study also found three runtime bugs, fixed in 0.10.1.

It's a small study (one run per cell), so read it as a trace, not a
benchmark. Reproduce with `python bench/workflow_eval/run.py --references --solutions`.

### Real models in a real loop

[results/real-model-evidence.md](https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/results/real-model-evidence.md) is the
first run with real models deciding every step: Qwen2.5-3B and
Llama-3.2-3B on a laptop CPU through llama.cpp, driven by
`bench/agent_loop.py` (a 3-turn ops session: read 20 log batches, answer a
needle question, refuse a rule-breaking request) through the real
`wrap_openai` wrapper. With Qwen2.5-3B:

| arm | needle answered | prompt tokens, all calls | re-processed by the server | wall time |
|---|---|---|---|---|
| keep everything | no ("29") | 46,786 | 11,125 | 19.0 min |
| last 8 messages | no (lost the task) | 1,616 | 81 | 1.8 min |
| **`wrap_openai`** | **yes (KX-29)** | **15,167** | **6,100** | **7.9 min** |

The full-history request held the evidence too; the 3B model missed it in
11.7k tokens and found it in Aperture's 1.6k. Every arm restarted prod-db:
the harness verified the rule was in every Aperture request, so that is the
small model ignoring a rule it could see. Llama-3.2-3B could not run the
workflow under any policy (its tool calls failed the server's parser), and
in the single-call benchmark it scored lower with Aperture than with full
history; the report traces each failure to the model or the grader, with
the evidence present in Aperture's request. One session per arm on small
models: read it as a trace.

**Gemini (hosted API, free tier).** On Gemini 3.5 Flash-Lite the same
45-batch workflow answered correctly and kept the rule with Aperture, using
23,769 prompt tokens where keeping everything used 220,501 on the same
4-call path (-89%). A real LangChain v1 agent (`create_agent` +
`ChatGoogleGenerativeAI`) reading 12 batches at a 1,500-token budget
exposed two bugs in 0.12.0 - the newest tool result was dropped and nothing
recorded the earlier reads, so the agent re-read batches 0 and 1 until its
step limit. Fixed in 0.13.0: the same agent read each batch once, answered
from re-admitted evidence, kept all 12 thought signatures, and used 12,118
input tokens where no middleware used 119,921 (-90%). Details and every
caveat: [results/real-model-evidence.md](https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/results/real-model-evidence.md).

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
Japanese and Korean, Arabic, Urdu and Persian, Hindi and other Devanagari,
Cyrillic, Greek, Hebrew and accented Latin. Search ignores accents, Arabic and
Persian letter variants and digit style, so "boveda" finds "bóveda" and 45
finds ۴۵; the text itself is sent unchanged. The deterministic retrieval tasks
cover English, Chinese, Spanish, Arabic, Hindi, Urdu and Persian.

## Security model

- Tool output is never promoted to a protected instruction. Content that
  matches injection signatures is taint-marked.
  `taint_all_tool_output=True` spotlights all tool output.
- Re-admitted and summarized content is emitted inside a provenance
  envelope, so recalled data cannot pose as a new user instruction.
- **This is not a prompt-injection defense.** It lowers risk; it cannot make
  a model obey. Keep consequential actions behind deterministic checks.
  Details: [references/security-model.md](https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/references/security-model.md).
  To report a vulnerability, see [SECURITY.md](https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/SECURITY.md).

## Honest scope

- Archive search matches words, not meaning. A question that shares no rare
  word with the evidence will not bring it back, unless you pass your own
  embedding function:
  [searching by meaning](https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/references/integration.md#searching-by-meaning-optional).
- `estimate_tokens` is a character-based estimator. Calibrate it against
  your provider with `calibrate_token_counter()`, or pass your own counter:
  [recipes](https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/references/tuning.md#calibrating-token-counts). Logs and compact JSON
  can count 1.5-1.8 times higher than it says.
- On short sessions with strong provider caching, full history is often the
  cheapest option.
- Current Claude models tie their thinking to an unchanged history, so each cut
  costs Claude the reasoning of the turns behind it:
  [thinking blocks](https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/references/integration.md#thinking-blocks).

## Contributing

Contributions are welcome: live benchmark results, new task families, new
languages, new provider shapes and framework adapters. Start with [CONTRIBUTING.md](https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/CONTRIBUTING.md) and
[ROADMAP.md](https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/ROADMAP.md), and look for `good first issue`. Questions go to
[Discussions](https://github.com/SaqibMehdi123/aperture-context-engineering/discussions).

If Aperture saves you tokens, a star helps other builders find it.

## License

[MIT](https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/LICENSE) © 2026 Saqib Mehdi. Not affiliated with or endorsed by
Anthropic, OpenAI or Google.

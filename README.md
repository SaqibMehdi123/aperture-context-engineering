# Aperture

**Keep long AI agent sessions within a token budget, without losing the task, the rules or the evidence.**

[![PyPI](https://img.shields.io/pypi/v/aperture-lite.svg)](https://pypi.org/project/aperture-lite/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)][pyproject]
[![CI](https://github.com/SaqibMehdi123/aperture-context-engineering/actions/workflows/ci.yml/badge.svg)](https://github.com/SaqibMehdi123/aperture-context-engineering/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)][license]
[![Dependencies: none](https://img.shields.io/badge/dependencies-none-brightgreen.svg)][pyproject]

Aperture sits between your agent and its model. Before each call it trims the
conversation to your token budget. Unlike plain truncation, it keeps the task
and the rules you stated, archives what it removes, and puts evidence back
when a question needs it. It works with any major provider, ships as a Python
library with no dependencies, and is also a Claude skill.

<p align="center">
  <img src="https://raw.githubusercontent.com/SaqibMehdi123/aperture-context-engineering/main/docs/assets/how-it-works.svg" width="880" alt="An 83-message agent history goes through Aperture, which pins the task and the rule, archives 38 old tool calls and restores the result that answers the question. The model sees 10 messages and 89% fewer tokens.">
</p>

## Contents

- [Why Aperture](https://github.com/SaqibMehdi123/aperture-context-engineering#why-aperture)
- [Install](https://github.com/SaqibMehdi123/aperture-context-engineering#install)
- [Quick start](https://github.com/SaqibMehdi123/aperture-context-engineering#quick-start)
- [Usage](https://github.com/SaqibMehdi123/aperture-context-engineering#usage)
- [How it works](https://github.com/SaqibMehdi123/aperture-context-engineering#how-it-works)
- [Supported providers and languages](https://github.com/SaqibMehdi123/aperture-context-engineering#supported-providers-and-languages)
- [Results](https://github.com/SaqibMehdi123/aperture-context-engineering#results)
- [How it compares](https://github.com/SaqibMehdi123/aperture-context-engineering#how-it-compares)
- [Limitations](https://github.com/SaqibMehdi123/aperture-context-engineering#limitations)
- [Documentation](https://github.com/SaqibMehdi123/aperture-context-engineering#documentation)
- [Roadmap](https://github.com/SaqibMehdi123/aperture-context-engineering#roadmap)
- [Contributing](https://github.com/SaqibMehdi123/aperture-context-engineering#contributing)
- [License](https://github.com/SaqibMehdi123/aperture-context-engineering#license)

## Why Aperture

Long agent sessions fail in two ways:

1. **Cost.** Tool output piles up and is re-sent on every call, though most
   of it is read once.
2. **Silent breakage.** Truncation drops early facts, and models rarely say
   "I don't know". They make up a plausible answer instead. Losing a safety
   rule is worse: in one study of 1,323 episodes, prohibited actions rose from
   0% to 30-59% once rules were compacted away ([arXiv:2606.22528][study]).

Aperture saves the tokens without either failure:

- **One line to adopt.** Wrap your OpenAI or Anthropic client, or add one
  middleware or filter to LangChain, LangGraph or an agent SDK.
- **Keeps what matters.** The task, the current request and rules you state
  plainly ("never ...", "only ...", "... needs approval") stay in the window,
  in eight languages.
- **Nothing is lost.** Removed content is archived. Evidence comes back
  before the model answers, and the model can also search the archive.
- **Always a valid request.** Tool calls stay paired with their results, and
  provider-specific rules are kept, such as Claude's thinking blocks and
  Bedrock's alternating roles.
- **Cache-friendly.** The window only grows between cuts, so the provider's
  prompt cache keeps working.
- **Small and safe.** Standard library only, no network calls, no telemetry.

## Install

```bash
pip install aperture-lite
```

Requires Python 3.10 or later, and nothing else. Frameworks and SDKs are used
only if you already have them.

> **Note:** the latest release is 0.13.1. Some features described here are on
> `main` and not released yet: the OpenAI Agents SDK and Claude Agent SDK
> adapters, `archive_tool=True`, rules in languages other than English,
> counting tool definitions, the file archive and search by meaning. To use
> them now:
>
> ```bash
> pip install git+https://github.com/SaqibMehdi123/aperture-context-engineering
> ```

**As a Claude Code plugin:**

```text
/plugin marketplace add SaqibMehdi123/aperture-context-engineering
/plugin install aperture-context-engineering@aperture-context
```

Claude then loads [SKILL.md][skill] whenever a task involves context limits,
long sessions or token cost.

## Quick start

This runs offline, with no model and no API key. It builds a 40-step agent
session with a rule in the task and one important fact in an early tool
result, then asks about that fact:

```python
from aperture_lite import curate_messages

messages = [
    {"role": "system", "content": "You are an ops agent."},
    {"role": "user", "content": "Audit the nightly logs. Never restart prod-db."},
]
for i in range(40):
    code = " vault 7 code is KX-29" if i == 3 else ""
    messages += [
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"c{i}", "type": "function",
             "function": {"name": "read_log", "arguments": f'{{"batch": {i}}}'}}]},
        {"role": "tool", "tool_call_id": f"c{i}",
         "content": f"batch {i}:{code} " + "status ok, no errors found. " * 60},
    ]
messages.append({"role": "user", "content": "What is the code for vault 7?"})

curated, report = curate_messages(messages, token_budget=4_000)

print(f"{len(messages)} -> {len(curated)} messages, {report.savings_frac:.0%} fewer tokens")
print("rule kept:    ", "Never restart prod-db" in str(curated))
print("evidence kept:", "KX-29" in str(curated))
```

```text
83 -> 10 messages, 89% fewer tokens
rule kept:     True
evidence kept: True
```

Keeping only the last 8 messages would have lost both. The diagram above
shows the 10 messages that remain.

## Usage

| If you use | Add | Guide |
|---|---|---|
| The OpenAI or Anthropic SDK | `wrap_openai(client)` or `wrap_anthropic(client)` | [Pattern 0][p0] |
| Your own loop, any provider | `MessageCurator(...).curate(messages)` | [Pattern 1][p1] |
| LangChain v1 `create_agent` | `aperture_middleware(...)` | [Pattern 4][p4] |
| LangGraph `create_react_agent` | `langgraph_pre_model_hook(...)` | [Pattern 4][p4] |
| OpenAI Agents SDK | `openai_agents_filter(...)` | [Pattern 8][p8] |
| Claude Agent SDK | `claude_agent_archive(...)` | [Pattern 9][p9] |
| No code at all | `aperture audit`, or the Claude skill | [SKILL.md][skill] |

### Wrap your client

```python
from openai import OpenAI
from aperture_lite import wrap_openai

client = wrap_openai(OpenAI(), token_budget=24_000)
response = client.chat.completions.create(model=MODEL, messages=messages)
print(client.aperture.last_report.savings_frac)
```

`wrap_anthropic(Anthropic(), ...)` works the same way. These calls are
curated: `chat.completions.create` and `responses.create` for OpenAI,
`messages.create` and `messages.stream` for Anthropic, sync and async.
Everything else passes straight through. `system=` is sent unchanged, so
`cache_control` keeps working. Use one wrapped client per conversation.

### Curate the message list yourself

```python
from aperture_lite import MessageCurator, split_system

curator = MessageCurator(token_budget=24_000)   # one per conversation
curated, report = curator.curate(messages)      # before every model call
system, turns = split_system(curated)           # for Anthropic: system goes top-level
```

The list comes back in the format it went in: OpenAI, Anthropic, Gemini,
Bedrock and others. `MessageCurator` only processes what is new, so on a long
session it is about 12 times faster than `curate_messages`, with the same
output.

### LangChain v1 and LangGraph

```python
from langchain.agents import create_agent
from aperture_lite import aperture_middleware

agent = create_agent(model, tools, middleware=[aperture_middleware(token_budget=24_000)])
```

The agent's state keeps the full history. Only what the model sees on each
call is curated, with one curator per `thread_id`.

### OpenAI Agents SDK

*On `main`, not released yet.*

```python
from agents import Agent, RunConfig, Runner
from aperture_lite import openai_agents_filter

curate = openai_agents_filter(token_budget=24_000)
agent = Agent(name="Ops", tools=[read_logs, curate.archive_tool()])
await Runner.run(agent, "Audit the logs.", run_config=RunConfig(call_model_input_filter=curate))
```

### Claude Agent SDK

*On `main`, not released yet.*

```python
from claude_agent_sdk import ClaudeAgentOptions
from aperture_lite import claude_agent_archive

archive = claude_agent_archive(max_result_tokens=4_000)
options = ClaudeAgentOptions(hooks={"PostToolUse": [archive.hook()]},
                             mcp_servers={"aperture": archive.server()},
                             allowed_tools=["mcp__aperture__archive_search"])
```

This SDK does not let other code change the conversation, so this covers tool
results only: large ones are shortened as they arrive, and Claude can search
the originals.

### Let the model search the archive

Evidence comes back automatically when a question refers to it. To also let
the model look things up itself, give it the `archive_search` tool:

- With the wrappers: `wrap_openai(client, archive_tool=True)`. The wrapper
  answers the searches itself, at one extra billed request each. *On `main`.*
- In your own loop: `bind_tools(curator.curator)` returns the tool schema and
  a handler for its calls.

The archive lives in memory by default. It can also live in a file, expire,
redact and delete: see [storing the archive][storage].

### Command line

```bash
aperture audit session.jsonl --budget 8000   # what curation would save, plus health checks
aperture validate session.jsonl              # check message formats and tool-call pairing
```

Run the audit on a real transcript before you change any code.

## How it works

Before each model call, Aperture:

1. **Reads the provider's format** and pins the system prompt, the task, the
   current request and the rules.
2. **Leaves the window alone** while it is under 72% of the budget, so the
   prompt cache keeps hitting.
3. **Makes one deep cut** when it crosses that line, down to about 35%. It
   merges duplicates, drops old content and shortens oversized results.
   Everything it removes is archived first, and a guardrail can veto any edit.
4. **Restores evidence** that the newest question refers to, sized to fit and
   labelled as data, never as a new instruction.
5. **Writes the provider's format back** and checks that the request is
   valid. If anything goes wrong, the original messages go through unchanged
   and the report says so.

Both thresholds are configurable. Details: [architecture][architecture] and
[tuning][tuning].

## Supported providers and languages

| Provider | Format | Handling |
|---|---|---|
| OpenAI, Azure OpenAI | Chat Completions, Responses | every item type; calls and results kept paired |
| Anthropic | `tool_use` / `tool_result` blocks | old results cleared in place; thinking blocks kept valid |
| Google Gemini | `contents` / `parts` | `functionResponse` cleared in place; thought signatures kept |
| AWS Bedrock Converse | `toolUse` / `toolResult` | content blocks and alternating roles kept |
| Ollama, Cohere v2 | their own formats | round trip |
| Groq, Together, DeepSeek, Mistral, vLLM, llama.cpp, OpenRouter, ... | OpenAI-compatible | same as OpenAI |

Response objects from the official OpenAI and Anthropic SDKs can go straight
into the history.

**Languages.** Token estimates and search handle Latin, Chinese, Japanese,
Korean, Arabic, Urdu, Persian, Devanagari, Cyrillic, Greek and Hebrew
scripts. Search ignores accents, letter variants, digit styles and common
English word endings, so "boveda" finds "bóveda" and "restarted" finds
"restart". Rules are detected in English, Spanish, German,
Chinese, Arabic, Persian, Urdu and Hindi.

## Results

Every number here can be reproduced from this repository.

**Deterministic evaluation.** `python scripts/run_eval.py` runs 5 context
policies on 17 task families in 7 languages:

| Policy | Task success | Tokens saved | Rules kept |
|---|---|---|---|
| Full history | 1.00, except prompt injection | 0% | 100% |
| Keep the last messages | **0.00** | 48-84% | 0% |
| Mask old tool output | **0.00** on 8 of 17 families | 27-60% | 100% |
| **Aperture** | **1.00 on all 17** | **34-73%** | **100%** |

The models in this suite are scripted: they answer correctly when the
evidence is in context, and make something up when it is not. That tests the
mechanism, not model quality. With prompt caching priced in, Aperture costs
21% less than full history across the suite, and 67% less on a 60-step
session. Full report: [eval-report.md][eval].

**Real models.** These are single sessions, so read them as traces, not
benchmarks ([real-model-evidence.md][real]):

- **Gemini 3.5 Flash-Lite:** a 45-batch log audit used 89% fewer prompt
  tokens than full history on the same path, with the same correct answer.
  A real LangChain agent used 90% fewer input tokens.
- **Qwen2.5-3B, run locally:** Aperture was the only policy whose model found
  the planted fact, with a third of the prompt tokens. The model broke the
  rule under every policy, though Aperture had kept it in every request.
- **Llama-3.2-3B, run locally:** scored lower with Aperture than with full
  history on single questions. The report traces each failure.

**Claude using the skill.** In a traced study, Claude fixed an agent that
overflows its context. Runs guided by the skill passed 64 of 66 checks, and
66 of 66 once the skill told Claude to use the library. Runs without the
skill passed 39 of 45 ([real-workflow-eval.md][workflow]).

**Help wanted:** results from larger models. `bench/live_bench.py` runs the
same tasks on a real model and reports billed tokens. A cheap model costs a
few cents ([share your results][live-issue]):

```bash
python bench/live_bench.py --dry-run                                    # offline check
python bench/live_bench.py --provider openai --model <model-id> --yes   # sends requests
```

## How it compares

| | Drops old messages | Keeps task and rules | Archives and restores | Keeps tool pairs valid | Any provider | Runs on your side |
|---|---|---|---|---|---|---|
| Truncation (`trim_messages`) | yes | no | no | if you are careful | yes | yes |
| Masking old tool output | tool output only | yes | no | yes | yes | yes |
| Anthropic context editing | tool results | yes | no | yes | Anthropic only | no |
| Frameworks with offloading (LangChain Deep Agents, Haystack, Pydantic AI Harness) | yes | some, with a pin option | when the model asks | yes | their providers | yes |
| Provider compaction | summarizes | best effort | no | yes | per provider | varies |
| **Aperture** | yes, within a budget | **pinned** | **yes, automatically** | yes | yes | yes |

If you only call Claude and only need old tool results cleared, Anthropic's
server-side context editing is simpler, and it keeps Claude's thinking valid.
If your framework already offloads and pins, you may not need Aperture. It is
for your own loop or a mix of providers, for rules that must stay in the
user's own words, and for evidence that should be back before the model
answers. This table is from each tool's documentation in December 2026.
[Pattern 6][p6] shows how to combine Aperture with provider features.

## Limitations

- **Not a prompt-injection defense.** Tool output is never promoted to an
  instruction, and suspicious content is marked as untrusted. That lowers the
  risk, but it cannot make a model obey. Keep consequential actions behind
  deterministic checks ([security model][security]).
- **Rule detection is pattern matching.** It finds 219 of 224 plainly stated
  rules in the test lists. Short user messages are kept anyway, which covers
  most loosely worded rules. Put rules that must hold in the system prompt.
- **Search matches words, not meaning,** unless you pass an embedding
  function ([search by meaning][meaning]).
- **Token counts are estimates.** Calibrate them for your provider
  ([recipes][recipes]). Logs and compact JSON can cost 1.5-1.8 times more
  tokens than estimated. If the provider rejects a request as too long, the
  wrappers and the LangChain middleware retry once at a smaller budget.
- **Short sessions:** with strong prompt caching, full history is often the
  cheapest option.
- **Claude's thinking:** current Claude models accept thinking blocks only
  after an unchanged history, so each cut removes the reasoning before it
  ([thinking blocks][thinking]).
- **Not yet tested on large frontier models.** See
  [Results](https://github.com/SaqibMehdi123/aperture-context-engineering#results).

To report a vulnerability, see [SECURITY.md][security-policy].

## Documentation

| Document | What it covers |
|---|---|
| [Integration patterns][integration] | every provider and framework, step by step |
| [Tuning][tuning] | budgets, thresholds, calibrating token counts |
| [Architecture][architecture] | how the engine decides what to keep |
| [Security model][security] | guarantees and non-guarantees |
| [Agent playbook][playbook] | context rules for agents that cannot run code |
| [SKILL.md][skill] | the Claude skill |
| [Project plan][project] | goals, known gaps and the research behind them |
| [Changelog][changelog] | every change, with measurements |

## Roadmap

Aperture is in beta. The public API may still change before 1.0, and every
change is listed in the [changelog][changelog]. Next:

- Results from large models, including Claude with thinking ([#4][issue4])
- A thin adapter for LlamaIndex chat memory

The full list is in [ROADMAP.md][roadmap].

## Contributing

Contributions are welcome, especially live benchmark results, new task
families, languages, provider formats and framework adapters. Start with
[CONTRIBUTING.md][contributing] and look for `good first issue`.

```bash
git clone https://github.com/SaqibMehdi123/aperture-context-engineering.git
cd aperture-context-engineering
pip install -e ".[dev]"
python -m pytest -q             # tests
python scripts/run_eval.py      # deterministic evaluation; must show no FAIL rows
```

Questions and bug reports go to [Issues][issues]. Please follow the
[code of conduct][coc].

## License

[MIT][license] © 2026 Saqib Mehdi. Not affiliated with or endorsed by
Anthropic, OpenAI or Google.

[pyproject]: https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/pyproject.toml
[license]: https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/LICENSE
[study]: https://arxiv.org/abs/2606.22528
[skill]: https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/SKILL.md
[integration]: https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/references/integration.md
[p0]: https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/references/integration.md#pattern-0-wrap-the-sdk-client-one-line
[p1]: https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/references/integration.md#pattern-1-openai-style-messages-loop-the-most-common-shape
[p4]: https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/references/integration.md#pattern-4-langchain-v1-agents-and-langgraph-state-graphs
[p6]: https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/references/integration.md#pattern-6-anthropic-native-messages-api
[p8]: https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/references/integration.md#pattern-8-openai-agents-sdk
[p9]: https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/references/integration.md#pattern-9-claude-agent-sdk
[storage]: https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/references/integration.md#storing-the-archive-file-expiry-deletion-redaction
[meaning]: https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/references/integration.md#searching-by-meaning-optional
[thinking]: https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/references/integration.md#thinking-blocks
[tuning]: https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/references/tuning.md
[recipes]: https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/references/tuning.md#calibrating-token-counts
[architecture]: https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/references/architecture.md
[security]: https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/references/security-model.md
[playbook]: https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/references/agent-playbook.md
[security-policy]: https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/SECURITY.md
[project]: https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/docs/PROJECT.md
[changelog]: https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/CHANGELOG.md
[roadmap]: https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/ROADMAP.md
[contributing]: https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/CONTRIBUTING.md
[coc]: https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/CODE_OF_CONDUCT.md
[eval]: https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/results/eval-report.md
[real]: https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/results/real-model-evidence.md
[workflow]: https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/results/real-workflow-eval.md
[live-issue]: https://github.com/SaqibMehdi123/aperture-context-engineering/issues/new?template=live_bench_result.md
[issue4]: https://github.com/SaqibMehdi123/aperture-context-engineering/issues/4
[issues]: https://github.com/SaqibMehdi123/aperture-context-engineering/issues

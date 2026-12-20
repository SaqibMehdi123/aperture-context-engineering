<p align="center">
  <img src="https://raw.githubusercontent.com/SaqibMehdi123/aperture-context-engineering/main/docs/assets/logo.svg" width="128" alt="Aperture logo: a camera iris closing in on one gold point">
</p>

<h1 align="center">Aperture</h1>

<p align="center">
  <strong>Keep long AI agent sessions within a token budget,<br>
  without losing the task, the rules or the evidence.</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/aperture-lite/"><img src="https://img.shields.io/pypi/v/aperture-lite.svg" alt="PyPI"></a>
  <a href="https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10+"></a>
  <a href="https://github.com/SaqibMehdi123/aperture-context-engineering/actions/workflows/ci.yml"><img src="https://github.com/SaqibMehdi123/aperture-context-engineering/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/dependencies-none-brightgreen.svg" alt="Dependencies: none"></a>
</p>

<p align="center">
  <a href="https://github.com/SaqibMehdi123/aperture-context-engineering#try-it-in-a-minute">Quick start</a> ·
  <a href="https://github.com/SaqibMehdi123/aperture-context-engineering#add-it-to-your-agent">Usage</a> ·
  <a href="https://github.com/SaqibMehdi123/aperture-context-engineering#how-it-works">How it works</a> ·
  <a href="https://github.com/SaqibMehdi123/aperture-context-engineering#does-it-work">Results</a> ·
  <a href="https://github.com/SaqibMehdi123/aperture-context-engineering#faq">FAQ</a> ·
  <a href="https://github.com/SaqibMehdi123/aperture-context-engineering#documentation">Docs</a>
</p>

---

Your agent has been working for an hour. It has read forty log files and
called a dozen tools, and most of its context is now old tool output. You
can keep paying to send all of it again on every call, or cut the oldest
messages and hope nothing important was in them. Usually something was: the
task, a rule like "never restart prod-db", or the one log line that answers
the question.

**Aperture does that cutting for you, carefully.** Before each model call it
trims the conversation to your token budget. It keeps the task and your
rules, archives what it removes, and brings evidence back when a question
needs it. It works with every major provider, it's a Python library with no
dependencies, and it's also a Claude skill.

<p align="center">
  <img src="https://raw.githubusercontent.com/SaqibMehdi123/aperture-context-engineering/main/docs/assets/how-it-works.svg" width="880" alt="An 83-message agent history goes through Aperture, which pins the task and the rule, archives 38 old tool calls and restores the result that answers the question. The model sees 10 messages and 89% fewer tokens.">
</p>

## Why people use it

Long agent sessions go wrong in two ways. They get **expensive**, because
tool output piles up and is sent again on every call, even though most of it
was read once. And they **break quietly**: when early messages are cut, models
rarely say "I don't know". They make up an answer that sounds right. Losing a
safety rule is worse. In one study of 1,323 episodes, forbidden actions went
from 0% to 30-59% once the rules were compacted away ([arXiv:2606.22528][study]).

Aperture saves the tokens without either problem:

- **One line to add.** Wrap your OpenAI or Anthropic client, or add one
  middleware or filter to LangChain, LangGraph or an agent SDK.
- **The important parts stay.** The task, the current request and rules you
  state plainly ("never ...", "only ...", "... needs approval") stay in view,
  in eight languages.
- **Nothing is thrown away.** What leaves the window goes to an archive.
  Evidence comes back before the model answers, and the model can search the
  archive too.
- **Requests stay valid.** Tool calls keep their results, and each provider's
  rules are respected, like Claude's thinking blocks and Bedrock's
  alternating roles.
- **Your prompt cache keeps working.** Between cuts the window only grows.
- **Small and private.** Standard library only. No network calls, no
  telemetry.

## Install

```bash
pip install aperture-lite
```

You need Python 3.10 or later, and that's it. Aperture uses a framework or
SDK only if you already have it installed.

> **Heads up:** the latest release is 0.13.1. A few things in this README are
> on `main` and not released yet: the OpenAI Agents SDK and Claude Agent SDK
> adapters, `archive_tool=True`, rules in languages other than English,
> counting tool definitions, the file archive and search by meaning. To get
> them now:
>
> ```bash
> pip install git+https://github.com/SaqibMehdi123/aperture-context-engineering
> ```

**Using Claude Code?** Install it as a plugin:

```text
/plugin marketplace add SaqibMehdi123/aperture-context-engineering
/plugin install aperture-context-engineering@aperture-context
```

Claude then loads the [skill][skill] by itself whenever a task involves
context limits, long sessions or token costs.

## Try it in a minute

No model and no API key needed. This builds a 40-step agent session with a
rule in the task and one important fact hidden in an early tool result, then
asks about that fact:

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

If you had kept only the last 8 messages, you'd have lost both the rule and
the answer. The diagram above shows the 10 messages that remain.

## Add it to your agent

Find your setup below. Each one is a small change to code you already have.

| If you use | Add this | Full guide |
|---|---|---|
| The OpenAI or Anthropic SDK | `wrap_openai(client)` or `wrap_anthropic(client)` | [Pattern 0][p0] |
| Your own loop, any provider | `MessageCurator(...).curate(messages)` | [Pattern 1][p1] |
| LangChain v1 `create_agent` | `aperture_middleware(...)` | [Pattern 4][p4] |
| LangGraph `create_react_agent` | `langgraph_pre_model_hook(...)` | [Pattern 4][p4] |
| OpenAI Agents SDK | `openai_agents_filter(...)` | [Pattern 8][p8] |
| Claude Agent SDK | `claude_agent_archive(...)` | [Pattern 9][p9] |
| No code at all | `aperture audit`, or the Claude skill | [SKILL.md][skill] |

### The simplest way: wrap your client

```python
from openai import OpenAI
from aperture_lite import wrap_openai

client = wrap_openai(OpenAI(), token_budget=24_000)
response = client.chat.completions.create(model=MODEL, messages=messages)
print(client.aperture.last_report.savings_frac)   # how much was saved
```

Keep the rest of your code as it is. `wrap_anthropic(Anthropic(), ...)` works
the same way. Aperture curates `chat.completions.create` and
`responses.create` for OpenAI, and `messages.create` and `messages.stream`
for Anthropic, sync and async. Everything else passes straight through, and
`system=` is sent unchanged, so `cache_control` keeps working. Use one
wrapped client per conversation.

The other setups are below. Click one to open it.

<details>
<summary><strong>Your own loop, with any provider</strong></summary>

```python
from aperture_lite import MessageCurator, split_system

curator = MessageCurator(token_budget=24_000)   # one per conversation
curated, report = curator.curate(messages)      # before every model call
system, turns = split_system(curated)           # for Anthropic: system goes top-level
```

You get the list back in the format you gave it: OpenAI, Anthropic, Gemini,
Bedrock and others. `MessageCurator` only processes what's new, so on a long
session it's more than 10 times faster than `curate_messages`, with the same
output.

</details>

<details>
<summary><strong>LangChain v1 and LangGraph</strong></summary>

```python
from langchain.agents import create_agent
from aperture_lite import aperture_middleware

agent = create_agent(model, tools, middleware=[aperture_middleware(token_budget=24_000)])
```

The agent's state keeps the full history. Aperture only trims what the model
sees on each call, with one curator per `thread_id`. For LangGraph, use
`langgraph_pre_model_hook(...)` ([Pattern 4][p4]).

</details>

<details>
<summary><strong>OpenAI Agents SDK</strong> (on <code>main</code>, not released yet)</summary>

```python
from agents import Agent, RunConfig, Runner
from aperture_lite import openai_agents_filter

curate = openai_agents_filter(token_budget=24_000)
agent = Agent(name="Ops", tools=[read_logs, curate.archive_tool()])
await Runner.run(agent, "Audit the logs.", run_config=RunConfig(call_model_input_filter=curate))
```

</details>

<details>
<summary><strong>Claude Agent SDK</strong> (on <code>main</code>, not released yet)</summary>

```python
from claude_agent_sdk import ClaudeAgentOptions
from aperture_lite import claude_agent_archive

archive = claude_agent_archive(max_result_tokens=4_000)
options = ClaudeAgentOptions(hooks={"PostToolUse": [archive.hook()]},
                             mcp_servers={"aperture": archive.server()},
                             allowed_tools=["mcp__aperture__archive_search"])
```

This SDK doesn't let other code change the conversation, so Aperture handles
tool results only: it shortens large ones as they arrive, and Claude can
search the originals.

</details>

<details>
<summary><strong>Let the model search the archive itself</strong></summary>

Evidence comes back on its own when a question refers to it. If you also want
the model to look things up, give it the `archive_search` tool:

- With the wrappers: `wrap_openai(client, archive_tool=True)`. The wrapper
  answers the searches itself, at one extra billed request each. *On `main`.*
- In your own loop: `bind_tools(curator.curator)` returns the tool schema and
  a handler for its calls.

The archive lives in memory by default. It can also live in a file, expire
old entries, redact and delete: see [storing the archive][storage].

</details>

<details>
<summary><strong>From the command line, without changing code</strong></summary>

```bash
aperture audit session.jsonl --budget 8000   # what Aperture would save, plus health checks
aperture validate session.jsonl              # check message formats and tool-call pairs
```

A good first step: run the audit on a real transcript before you change any
code.

</details>

## How it works

Before each model call, Aperture does five things:

1. **Reads your messages** in your provider's format, and pins the system
   prompt, the task, the current request and the rules.
2. **Leaves the window alone** while it's under 72% of your budget, so the
   prompt cache keeps hitting.
3. **Makes one deep cut** when it passes that line, down to about 35%. It
   merges duplicates, drops old content and shortens oversized results.
   Everything it removes is archived first, and a guardrail can veto any
   change.
4. **Brings back evidence** the newest question refers to. It's sized to fit
   and marked as data, never as a new instruction.
5. **Writes your format back** and checks that the request is valid. If
   anything goes wrong, your original messages go through unchanged and the
   report tells you.

Both thresholds can be changed. Want the details? See the
[architecture][architecture] and [tuning][tuning] guides.

## Works with

| Provider | Format | What Aperture takes care of |
|---|---|---|
| OpenAI, Azure OpenAI | Chat Completions, Responses | every item type; calls and results stay paired |
| Anthropic | `tool_use` / `tool_result` blocks | old results cleared in place; thinking blocks kept valid |
| Google Gemini | `contents` / `parts` | `functionResponse` cleared in place; thought signatures kept |
| AWS Bedrock Converse | `toolUse` / `toolResult` | content blocks and alternating roles kept |
| Ollama, Cohere v2 | their own formats | round trip |
| Groq, Together, DeepSeek, Mistral, vLLM, llama.cpp, OpenRouter, ... | OpenAI-compatible | same as OpenAI |

You can put response objects from the official OpenAI and Anthropic SDKs
straight into the history.

**Languages.** Token estimates and search work with Latin, Chinese, Japanese,
Korean, Arabic, Urdu, Persian, Devanagari, Cyrillic, Greek and Hebrew
scripts. Search ignores accents, letter variants, digit styles and common
English word endings, so "boveda" finds "bóveda" and "restarted" finds
"restart". Rules are recognized in English, Spanish, German, Chinese, Arabic,
Persian, Urdu and Hindi.

## Does it work?

Every number here can be reproduced from this repository.

**On our test suite.** `python scripts/run_eval.py` compares 5 ways of
handling context on 17 kinds of tasks in 7 languages:

| Approach | Tasks solved | Tokens saved | Rules kept |
|---|---|---|---|
| Send the full history | all, except prompt injection | 0% | 100% |
| Keep only the last messages | **none** | 48-84% | 0% |
| Hide old tool output | **none** on 8 of 17 kinds | 27-60% | 100% |
| **Aperture** | **all 17** | **34-73%** | **100%** |

The "models" in this suite are scripted: they answer correctly when the
evidence is in context, and make something up when it isn't. So this tests
the mechanism, not how smart a model is. Counting prompt-cache prices,
Aperture costs 21% less than the full history across the suite, and 67% less
on a 60-step session. Full report: [eval-report.md][eval].

<details>
<summary><strong>With real models</strong></summary>

These are single sessions, so read them as worked examples, not benchmarks
([real-model-evidence.md][real]):

- **Gemini 3.5 Flash-Lite:** a 45-batch log audit used 89% fewer prompt
  tokens than the full history on the same path, with the same correct
  answer. A real LangChain agent used 90% fewer input tokens.
- **Qwen2.5-3B, run locally:** Aperture was the only approach where the model
  found the planted fact, with a third of the prompt tokens. The model broke
  the rule every time, even though Aperture had kept the rule in every
  request.
- **Llama-3.2-3B, run locally:** scored lower with Aperture than with the
  full history on single questions. The report traces each failure.

</details>

<details>
<summary><strong>Claude using the skill</strong></summary>

In a traced study, Claude fixed an agent that kept running out of context.
Runs guided by the skill passed 64 of 66 checks, and 66 of 66 once the skill
told Claude to use the library. Runs without the skill passed 39 of 45
([real-workflow-eval.md][workflow]).

</details>

**We'd love your results** from larger models. `bench/live_bench.py` runs the
same tasks on a real model and reports the tokens you were billed for. With a
cheap model it costs a few cents ([share your results][live-issue]):

```bash
python bench/live_bench.py --dry-run                                    # offline check
python bench/live_bench.py --provider openai --model <model-id> --yes   # sends requests
```

## How it compares

| | Drops old messages | Keeps task and rules | Archives and restores | Keeps tool pairs valid | Any provider | Runs on your side |
|---|---|---|---|---|---|---|
| Truncation (`trim_messages`) | yes | no | no | if you're careful | yes | yes |
| Hiding old tool output | tool output only | yes | no | yes | yes | yes |
| Anthropic context editing | tool results | yes | no | yes | Anthropic only | no |
| Frameworks with offloading (LangChain Deep Agents, Haystack, Pydantic AI Harness) | yes | some, with a pin option | when the model asks | yes | their providers | yes |
| Provider compaction | summarizes | best effort | no | yes | per provider | varies |
| **Aperture** | yes, within a budget | **pinned** | **yes, on its own** | yes | yes | yes |

**When you don't need Aperture:** if you only call Claude and just want old
tool results cleared, Anthropic's server-side context editing is simpler, and
it keeps Claude's thinking valid. If your framework already offloads and
pins, you may not need it either. Aperture is for your own loop or a mix of
providers, for rules that must stay in the user's own words, and for evidence
that should be back before the model answers. This table comes from each
tool's documentation in December 2026, and [Pattern 6][p6] shows how to use
Aperture together with provider features.

## FAQ

<details>
<summary><strong>Does it call a model to summarize my conversation?</strong></summary>

No. Aperture makes no network calls and never asks a model for a summary. It
decides what to keep with rules you can read and test, so the same messages
always give the same result.

</details>

<details>
<summary><strong>Does my data leave my machine?</strong></summary>

No. There are no network calls and no telemetry. The archive lives in memory
unless you give it a file.

</details>

<details>
<summary><strong>Will it break my prompt cache?</strong></summary>

Rarely. Between cuts, Aperture only adds to the end of the window, so the
start stays the same and the cache keeps hitting. A cut happens only when the
window passes 72% of your budget, and it goes down to about 35%, so the next
one is a long way off.

</details>

<details>
<summary><strong>How do I choose a budget?</strong></summary>

Pick the amount of context you actually want the model to think about, not
the most it accepts. Quality drops as input grows, even well inside the
model's limit. For tool-heavy agents that's often 20,000-40,000 tokens. Never
go above the model's limit minus room for the reply (about 25%). More in the
[budget guide][budget].

</details>

<details>
<summary><strong>What if Aperture gets something wrong?</strong></summary>

If curation fails, your original messages go through unchanged and
`report.failed_open` is `True`, with the reason in `report.error`. The report
also lists what was dropped, shortened and restored, and which rules are still
in the request. If the provider still says the request is too long, the
wrappers and the LangChain middleware retry once with a smaller budget.

</details>

<details>
<summary><strong>Can I see what it removed?</strong></summary>

Yes. Every call returns a report: `report.dropped`, `report.elided` (shortened)
and `report.re_admitted` (brought back), plus `report.rules` for the rules the
request still carries. Before you change any code, `aperture audit` shows the
same for a saved transcript.

</details>

## Things to know

- **It doesn't stop prompt injection.** Tool output is never treated as an
  instruction, and suspicious content is marked as untrusted. That lowers the
  risk, but it can't make a model obey. Keep risky actions behind real checks
  in your code ([security model][security]).
- **Rule detection is pattern matching.** It finds 219 of the 224 plainly
  stated rules in our test lists. Short user messages are kept anyway, which
  covers most loosely worded rules. Rules that must always hold belong in the
  system prompt.
- **Search matches words, not meaning,** unless you pass an embedding
  function ([search by meaning][meaning]).
- **Token counts are estimates.** Logs and compact JSON can cost 1.5-1.8 times
  more tokens than estimated, so calibrate for your provider
  ([recipes][recipes]). If the provider rejects a request as too long, the
  wrappers and the LangChain middleware retry once at a smaller budget.
- **For short sessions,** with good prompt caching, the full history is often
  the cheapest option.
- **Claude's thinking:** current Claude models accept thinking blocks only
  after an unchanged history, so each cut removes the reasoning before it
  ([thinking blocks][thinking]).
- **Not tested on large frontier models yet.** See
  [Does it work?](https://github.com/SaqibMehdi123/aperture-context-engineering#does-it-work)

To report a security issue, see [SECURITY.md][security-policy].

## Documentation

| Read this | To learn |
|---|---|
| [Integration patterns][integration] | how to add Aperture to each provider and framework |
| [Tuning][tuning] | how to pick budgets and thresholds, and calibrate token counts |
| [Architecture][architecture] | how the engine decides what to keep |
| [Security model][security] | what Aperture guarantees and what it doesn't |
| [Agent playbook][playbook] | context rules for agents that can't run code |
| [SKILL.md][skill] | the Claude skill |
| [Project plan][project] | goals, known gaps and the research behind them |
| [Changelog][changelog] | every change, with measurements |

## Roadmap

Aperture is in beta, so the public API may still change before 1.0. Every
change goes in the [changelog][changelog]. Coming next:

- Results from large models, including Claude with thinking ([#4][issue4])
- A thin adapter for LlamaIndex chat memory

The full list is in [ROADMAP.md][roadmap].

## Contributing

Help is welcome, especially benchmark results from real models, new task
types, languages, provider formats and framework adapters. Start with
[CONTRIBUTING.md][contributing], and look for issues labelled
`good first issue`.

```bash
git clone https://github.com/SaqibMehdi123/aperture-context-engineering.git
cd aperture-context-engineering
pip install -e ".[dev]"
python -m pytest -q             # tests
python scripts/run_eval.py      # the test suite above; must show no FAIL rows
```

Questions and bug reports go to [Issues][issues]. Please follow the
[code of conduct][coc].

## License

[MIT][license] © 2026 Saqib Mehdi. Not affiliated with or endorsed by
Anthropic, OpenAI or Google.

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
[budget]: https://github.com/SaqibMehdi123/aperture-context-engineering/blob/main/references/integration.md#setting-the-budget-allocation-guidance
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

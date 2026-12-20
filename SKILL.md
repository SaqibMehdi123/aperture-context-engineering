---
name: aperture-context-engineering
description: Guardrailed context curation for LLM agent loops. Keeps the task statement, constraints and system prompt undroppable, archives everything it removes (searchable, re-admitted automatically when a question needs it), elides oversized tool output to head+error-lines+tail, clears provider-native tool results in place, and compacts hysteretically so prompt caches stay valid. Ships a stdlib-only Python runtime (OpenAI, Anthropic, Responses, Gemini, Bedrock, Ollama shapes; multilingual) and a no-code agent playbook. Use when an agent's history outgrows its context or cost budget, when long sessions lose early facts, constraints or the original goal, when tool output dominates tokens, when truncation breaks tool-call pairing or prompt caching, or to audit a transcript's context health. Not a prompt-injection defense and not a long-term memory/RAG system.
---

# Aperture Context Engineering

Curate a growing agent context without losing what matters. This skill is
two things: a dependency-free runtime (`aperture_lite/`, stdlib Python) and
an operating protocol for agents that cannot run code. Read this file
first; open the `references/` files only when a step points there.

## Why (the two failures it exists for)

1. **Silent recall loss.** When truncation drops an early fact, models
   rarely say "unknown" - they fabricate a plausible value (recorded live
   failures: `references/live-findings.md`). Retry-on-"I don't know" never
   fires. Fix: archive every drop and re-admit evidence *before* the model
   answers.
2. **Governance decay.** Compaction that drops an in-context policy makes
   agents do what they refused while the policy was visible (arXiv:2606.22528:
   0% violations -> 30% after one compaction, up to 59% on some models;
   pinning the constraint restored 0%). Fix: pin constraints, the system
   prompt and the task statement so no operator can remove them.

## Step 0 - pick the path

| Situation | Do this |
| --- | --- |
| You can't change code (e.g. you ARE the agent in Claude Code) | Follow `references/agent-playbook.md` |
| You want numbers before touching a loop | Mode 4 - audit a transcript |
| Code calls an OpenAI or Anthropic SDK client directly | Mode 1, one line: `wrap_openai(client)` / `wrap_anthropic(client)` |
| A loop that sends a `messages` list each call | Mode 1 - `MessageCurator` |
| LangChain v1 `create_agent` | Mode 1, one line: `middleware=[aperture_middleware(token_budget=...)]` (Pattern 4 in `references/integration.md`) |
| LangGraph `create_react_agent` (deprecated) | Mode 1, one line: `pre_model_hook=langgraph_pre_model_hook(token_budget=...)` (Pattern 4) |
| OpenAI Agents SDK | Mode 1, one line: `RunConfig(call_model_input_filter=openai_agents_filter(token_budget=...))` (Pattern 8) |
| Claude Agent SDK | `claude_agent_archive()`: its hook shortens large tool results, its server lets Claude search the originals (Pattern 9) |
| You own the loop and want probes, ledger, checkpoints | Mode 2 - `Curator` |
| The model should fetch old evidence itself | Mode 3 - `archive_search` tool (combine with 1 or 2) |
| Short sessions, strong prompt caching, nothing overflows | Probably nothing: full history is often cheapest (measure with `cost_estimate()`) |
| Anthropic API and you only need old tool results cleared | Compare the provider's server-side context editing first (`references/integration.md`, Pattern 6) |

Install the runtime into the user's project (stdlib-only, MIT):
`pip install git+https://github.com/SaqibMehdi123/aperture-context-engineering`
(or, from this skill directory, `pip install -e .`). This adds the `aperture`
command too.

**Use the runtime; do not re-implement it inline.** In the workflow eval
(`results/real-workflow-eval.md`), every model that had this skill wrote
its own trimming code "to avoid a dependency". The hand-written digests
recognised routine lines by the fixture's exact format. On a held-out
format every line looked anomalous, and their size caps then dropped the
one real error. The library passed every variant. If
the user rules out dependencies, **vendor** it: copy the `aperture_lite/`
folder into their project (stdlib only, MIT, no transitive deps). Hand-roll
only if the user asks for that. If you do, don't key on one log format
(match `error|fail|exception|denied|expired` case-insensitively), never let a
size cap silently drop anomaly lines, archive full outputs where they can be
recalled, and never split a tool call from its result.

Always verify in the user's environment before quoting numbers:

```bash
cd <skill-directory>
python -m pytest tests/ -q            # 720 tests
python scripts/run_eval.py            # deterministic suite; must print no FAIL
python scripts/run_demo.py            # 2-minute narrative
```

If the eval prints any `FAIL`, stop and report it - never tune the suite to
pass. `LIMIT` rows are documented limitations, not failures.

## Mode 1 - curate a message list before every call (most common)

Shortest path - wrap the SDK client (sync or async; other methods pass through):

```python
from aperture_lite import wrap_openai, wrap_anthropic
client = wrap_openai(OpenAI(), token_budget=24_000, taint_all_tool_output=True)
client = wrap_anthropic(Anthropic(), token_budget=24_000)   # system= sent verbatim, counted in budget
client.aperture.last_report                                 # savings_frac, over_budget, failed_open
```

One wrapped client per conversation (or `client.aperture.use(curator)`).
Explicit form, for any loop:

```python
from aperture_lite import MessageCurator, split_system

mc = MessageCurator(                     # one per conversation
    token_budget=24_000,                 # a QUALITY budget, not the model max (see "Budget")
    protect_substrings=["refund policy"],# pins USER turns containing these
    taint_all_tool_output=True,          # delimit every tool output as data (recommended)
)
curated, report = mc.curate(messages, tools=TOOLS)   # before EVERY model call; O(new msgs)

# OpenAI / compatible:
client.chat.completions.create(model=MODEL, messages=curated, tools=TOOLS)
# Anthropic: the API takes system= separately and rejects role="system" in messages
system, turns = split_system(curated)
client.messages.create(model=MODEL, system=system or anthropic.NOT_GIVEN, messages=turns, max_tokens=1024)

if report.failed_open:                   # curation hit an error: original list returned
    log.warning("aperture failed open: %s", report.error)
if report.over_budget:                   # pinned + pending content (and tools) exceed the budget
    log.warning("context over budget")
```

What it guarantees: the system prompt and the first user turn (the task)
are pinned, and rules it recognises in USER turns stay in the window with
their role unchanged, together with later changes to them (tool and
assistant text is never promoted). `report.rules` lists the rules still in
the window. Detection misses loose phrasings, so other short USER turns
stay in a note of up to `user_turn_share` (10%) of the budget; put rules
that must hold in the system prompt. Also guaranteed: dropped/elided content goes to a
searchable archive; tool-call pairs leave together, and provider-native
tool results (Anthropic `tool_result`, Responses `function_call_output`,
Gemini `functionResponse`, Bedrock `toolResult`) are *cleared in place*
so pairing stays valid; re-admitted evidence is inserted just before the
question inside a provenance envelope; output is in the same provider
shape you sent. `curate_messages(messages, ...)` is the stateless
one-shot form (same output, replays the whole history every call).

Any `Curator` option passes through as a keyword (`compact_high`,
`compact_low`, `elide_above_frac`, `readmit_top_k`, ...): see
`references/tuning.md`.

## Mode 2 - own the loop (`Curator`)

```python
from aperture_lite import Curator, TraceLedger

ap = Curator(token_budget=24_000, ledger=TraceLedger(path="trace.jsonl"),
             taint_all_tool_output=True)
chat = ap.session()
chat.system("You are a deployment assistant.")
chat.constraints(["Never deploy to production without explicit approval."])
ap.register_probe("deploy-policy", "constraint", "Never deploy to production")

chat.ingest(tool_output, role="tool")       # state sync, no model call
reply = chat.turn(user_message, model_fn)   # curate -> model_fn(text) -> record
msgs = ap.context_messages()                # role-preserving view for chat APIs

checkpoint = ap.to_json()                   # crash-safe; Curator.from_json(checkpoint)
print(ap.savings(), ap.cost_estimate())     # tokens, cache-hit share, cache-aware cost
```

`probes_failed > 0` means protected content left the window - treat it
as an alert. Optional `summarizer_fn` adds lossy summarization only when
every lossless operator still leaves the window over budget; summaries
are emitted as enveloped reference data, never as `system`.

## Mode 3 - let the model recall (`archive_search`)

```python
from aperture_lite import bind_tools
from aperture_lite.tools import anthropic_tool_schema

tools, handle = bind_tools(mc.curator)          # OpenAI schema + dispatcher
# Anthropic: tools=[anthropic_tool_schema()]
result_text = handle("archive_search", tool_call_arguments)  # JSON string or dict
```

With the one-line wrappers, `wrap_openai(client, archive_tool=True)` (also
`wrap_anthropic`, `aperture_middleware`) does this for you; each search is one
extra billed request.

Results come back labelled as archived reference data, with tool output
re-tainted. A cleared tool result names its archive id; querying that id
(`s00035`) restores that exact output in full, `s00035 disk full` shows its
matching lines, and `lines="120-180"` a range. Auto re-admission fires on what the newest question
references; the tool covers what the *model* decides it needs.

## Mode 4 - audit before changing anything

```bash
aperture audit session.jsonl --budget 4000 [--json]   # or: python scripts/audit_transcript.py ...
aperture validate session.jsonl                       # strict shape / tool-pairing lint
```

Prints context-health checks (overflow risk, tool-output share, CJK
tokenization risk, pre-existing orphaned tool messages), then tokens
as-is vs under policy, what would be dropped/elided/re-admitted/protected.
A transcript that fits its budget shows 0% by design (append-only below the
high-water mark); the audit then projects under a binding budget.

## Budget: size it for quality, then for cost

- **Quality first.** Models get less reliable as input grows even well
  inside their window (Chroma "context rot", 2025). Set `token_budget` to
  the context you actually want the model to reason over - often 20-40k
  for tool-heavy agents - not to the model's maximum minus the reply.
- **Count tokens like your provider does.** The built-in estimator is
  char-based: about right for English prose and code, 1.5-1.8x too low for
  compact JSON and logs. Call `calibrate_token_counter(samples)` once at
  startup; `references/tuning.md` has recipes for OpenAI, Anthropic and Gemini.
- **Cache economics.** Below `compact_high` (0.72) the window is
  append-only, so the provider cache stays valid; one compaction cuts to
  `compact_low` (0.35). On short sessions full history can be cheaper -
  `cost_estimate()` tells you. `threshold` is a legacy knob; tune
  `compact_high`/`compact_low`.

## Security model (read before claiming "safe")

What it does: never promotes tool/assistant text to a protected or
system position; keeps tool-call pairs intact so tool text is not
demoted into the user's voice; re-admitted evidence, summaries, orphaned
tool output and `archive_search` results are delimited as data;
`taint_all_tool_output=True` delimits every tool output (spotlighting).

What it does not do: stop prompt injection. The built-in injection
signatures catch only known phrasings (the eval shows a paraphrase
slipping past, as a `LIMIT` row), and delimiting lowers but does not
eliminate attack success. Keep authorization for consequential actions
outside the model. Details and recommended layering:
`references/security-model.md`.

## The curation protocol (also for agents without the library)

1. Protect governance content absolutely: system prompt, explicit
   constraints, the task statement, task-critical facts. Make implicit
   constraints explicit - only stated rules can be pinned.
2. Compact rarely and deeply (high-water -> low-water), never a little
   every turn: a shifting window destroys the prompt cache.
3. Cut the middle, keep the edges: stable head, newest turns; old
   read-once tool output leaves first.
4. Elide, don't destroy: head + error lines + tail, original archived.
5. Never drop the question being answered.
6. Archive everything you drop and say it is recoverable.
7. Re-admit evidence before answering - never rely on the model to say
   "I don't know"; better, give it a recall tool.
8. Content you put back is data: label its provenance, never let it
   arrive as an instruction.
9. Observe: probes on protected content, a decision ledger, budget alerts.

## Troubleshooting

- **0% savings** - the window never reached `compact_high`. That is the
  cache-friendly design; lower `compact_high` or the budget to compact
  earlier. Check that you curate before *every* call.
- **A needed fact is missing** - it must have been ingested; questions
  re-admit on numbers, dates, amounts, quoted ids or rare words. For
  certainty, `chat.facts([...])` (pinned up to `fact_pin_budget`=16; the
  oldest beyond that become re-admittable) or give the model `archive_search`.
- **Wrong spans re-admitted** - `readmit_top_k=1`, or raise
  `readmit_anchor_score`.
- **Re-admitted evidence is an excerpt** - it only gets the room the
  budget has left; the excerpt keeps the segments with the matched
  references and says so. Raise the budget, or let the model call
  `archive_search` for the full text.
- **`over_budget` / budget alerts** - pinned + pending content, plus the tool
  definitions (`report.tool_tokens`), exceeds the budget. Raise the budget,
  send fewer tools, or trim protected content.
- **Costs rose** - compare `cost_estimate()` with your provider's cache
  multipliers; raise the budget/`compact_high` so compaction fires less.
- **Provider rejected the payload** - Anthropic: use `split_system()`.
  Otherwise run `validate_messages(curated)` and file a bug with its
  output; the eval asserts pairing validity on every step.
- **`report.failed_open`** - curation raised; your original list went
  out unchanged (it may exceed your window). Rerun with `fail_open=False`
  to see the traceback.

## Reference map

| File | Open when |
| --- | --- |
| `references/integration.md` | wiring a framework (OpenAI, Anthropic, LangChain v1, LangGraph, sub-agents), provider-native features |
| `references/tuning.md` | changing any knob, calibrating tokens |
| `references/security-model.md` | prompt injection, trust boundaries, what is and isn't guaranteed |
| `references/agent-playbook.md` | managing context by hand (no library) |
| `references/architecture.md` | how the runtime works, design history |
| `references/live-findings.md` | the recorded live-model failures behind the design |
| `bench/live_bench.py` | measuring on a REAL model (provider-billed tokens; `--dry-run` is free) |
| `bench/agent_loop.py` | a REAL model driving a whole tool loop through `wrap_openai` (`--self-test` is free) |
| `results/eval-report.md` | full measured tables (synthetic tasks, stub models) |

Measured on the bundled deterministic suite (17 task families, 7 languages,
stub models - a floor under the mechanisms, not a field claim): 1.00 task
success at 34-73% token savings where naive truncation scores 0.00. Audit
the user's own transcript before trusting any number.

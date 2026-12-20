# Integration patterns

How to wire aperture_lite into real agent loops. The universal rule from the
Aperture spec: every framework reduces to the same pre-call hook - curate
the window immediately before each model call.

## Contents

- Pattern 0: wrap the SDK client (one line)
- Pattern 1: OpenAI-style messages loop (the most common shape)
- Pattern 2: stateful loop with the Curator (full observability)
- Pattern 3: tool-calling loops with function results
- Pattern 4: LangChain v1 agents and LangGraph state graphs
- Pattern 5: multi-agent / subagent handoffs
- Pattern 6: Anthropic-native Messages API (and when to use the provider's own context editing)
- Pattern 7: Gemini, Responses API, Bedrock Converse
- Pattern 8: OpenAI Agents SDK
- Pattern 9: Claude Agent SDK
- Setting the budget: allocation guidance
- Cache-friendliness checklist
- The retrieval-retry protocol (when the model DOES admit ignorance)
- Searching by meaning (optional)
- Storing the archive: file, expiry, deletion, redaction
- Choosing knobs

## Pattern 0: wrap the SDK client (one line)

```python
from openai import OpenAI, AsyncOpenAI
from anthropic import Anthropic
from aperture_lite import wrap_openai, wrap_anthropic

client = wrap_openai(OpenAI(), token_budget=24_000, taint_all_tool_output=True)
client.chat.completions.create(model=MODEL, messages=messages)   # curated
client.responses.create(model=MODEL, input=items)                # curated (list input)

aclient = wrap_openai(AsyncOpenAI(), token_budget=24_000)        # async works the same
await aclient.chat.completions.create(model=MODEL, messages=messages)

claude = wrap_anthropic(Anthropic(), token_budget=24_000)
claude.messages.create(model=MODEL, system=SYSTEM, messages=messages, max_tokens=1024)
with claude.messages.stream(model=MODEL, system=SYSTEM, messages=messages, max_tokens=1024) as s:
    ...

r = client.aperture.last_report     # savings_frac, over_budget, failed_open, error
```

- The wrappers are duck-typed proxies with no SDK import. They work with
  any client of the same shape (Azure, Groq, Together, DeepSeek, vLLM,
  Ollama's OpenAI endpoint, Anthropic on Bedrock or Vertex).
- Only the methods above are curated. Every other attribute
  (`client.models`, `client.beta`, ...) passes through untouched.
- Anthropic `system=` is sent exactly as you passed it, so `cache_control`
  blocks are preserved. Its text is counted against the budget, and
  `last_report.over_budget` tells you when the system prompt alone leaves
  no room.
- `tools=` is counted too (`last_report.tool_tokens`), as are the Responses
  API's `instructions=`. Both are sent exactly as you passed them.
- Each wrapper owns one `MessageCurator`, which is incremental when the
  history only grows. Use one wrapped client per conversation, or call
  `client.aperture.use(MessageCurator(...))` to switch.
- SDK objects can go straight into the history (`messages.append(choice.message)`,
  `input += response.output`, `"content": response.content`). Only Gemini SDK
  objects must be converted to dicts first.
- `archive_tool=True` lets the model search what was removed, without changes
  to your loop. The wrapper offers it `archive_search` and answers those calls
  itself:
  - Each search is one extra, billed request, at most 3 per call.
    `client.aperture.recalls` lists them with their `usage`, which is not part
    of the response you get.
  - If the model calls your tools in the same response, they are not run: the
    model is told to call them again after the search.
  - Results are cut to the room left in `token_budget`. The model can ask for
    more by line number, or search inside one result.
  - The search is not added to your history, so the model may repeat it later.
  - The tool is left out of streamed requests, chat requests with `n` above 1,
    Responses requests that use `conversation` or `background`, and those with
    `store=False` unless `reasoning.encrypted_content` is included.
  - If you already pass a tool named `archive_search`, the wrapper leaves it
    to you. `bind_tools(client.aperture.curator.curator)` gives you the
    handler.
- If the provider rejects a request as too long, the wrapper curates again at
  a smaller budget and sends once more. Token counts are estimates, so this
  can happen when `token_budget` is close to the model's limit.
  - The new budget comes from the sizes in the error message when it has them,
    with a 10% margin, or 70% of what was sent when it does not. It stays in
    place for the rest of the conversation.
  - `client.aperture.overflows` lists each retry with the error and the budget
    before and after. A warning is logged on the `aperture_lite` logger.
  - A second overflow error, a rate limit (429) or any other error is raised
    to you. Streamed Anthropic requests are not retried.
  - `aperture_middleware` does the same for LangChain agents (`mw.overflows`).

## Pattern 1: OpenAI-style messages loop (the most common shape)

If your loop looks like `messages.append(...); client.chat.completions.create(messages=...)`:

```python
from aperture_lite import MessageCurator

mc = MessageCurator(                       # one per conversation
    token_budget=24_000,
    protect_substrings=["SLA", "refund policy"],
    taint_all_tool_output=True,
)

def call_model(messages):
    curated, report = mc.curate(messages)  # before EVERY call
    return client.chat.completions.create(
        model=MODEL, messages=curated
    ).choices[0].message.content, report
```

Notes:
- `MessageCurator` keeps replay state between calls and ingests only the
  messages appended since the last call - O(new messages) per call. Its
  output is byte-identical to the stateless `curate_messages(messages,
  ...)`, which replays the whole history every call (O(history) per call,
  quadratic over a session). If the caller edits history, `MessageCurator`
  detects the divergence and replays from scratch.
- Role mapping: `system`/`developer` -> protected head; `user` ->
  conversation; `assistant` -> assistant; `tool`/`function` -> tool_result.
- `tool_calls`, `tool_call_id`, and `name` fields are preserved; the
  returned list is valid for strict endpoints in BOTH directions
  (unpairable tool results are demoted to `user` with a `[tool result]`
  prefix; unanswered assistant tool calls get a placeholder answer), so
  strict OpenAI-compatible endpoints accept it as-is.
- Constraint-like USER sentences ("never ...", "only if ...", "requires
  approval", "policy: ...", "Always answer in JSON", "Keep answers under
  50 words") are pinned so they cannot be dropped - and they KEEP their
  `user` role: protection never re-labels content, and tool/assistant
  text is never sniffed or promoted (v0.6 security rule). This works in
  English, Spanish, German, Chinese, Arabic, Persian, Urdu and Hindi.
- A turn over 400 tokens (`sniff_cap`) is not pinned whole. When it leaves
  the window, its rule sentences stay in its place, under the line
  `[kept from an earlier user message; the full text is archived]`. These
  excerpts share at most `rule_share` (20%) of the budget.
- A later USER turn that lifts or changes a rule ("restarting prod-db is
  fine now") is kept as well, after the rule it changes.
- `report.rules` lists the rules the curated messages still carry;
  `report.rules_omitted` lists those found but over `rule_share`.
- Detection is pattern matching and misses loose phrasings ("skip the vendor
  directory"). So every other short USER turn (up to 60 tokens) also stays
  when it leaves the window, in a note that starts with `[earlier user
  messages: instructions in them may still apply; do not redo requests that
  were already answered]`. The notes share at most `user_turn_share` (10%) of
  the budget, oldest turns leaving first. Questions, one-word replies and
  turns repeated with other numbers ("read batch 3", "read batch 4") are not
  kept. These turns are not in `report.rules`.
- For rules that must hold, use the system prompt, `protect_substrings` (USER turns only),
  or your own `constraint_detector`:

  ```python
  def detector(text: str) -> list[str]:
      """The rule sentences in this user turn, copied verbatim."""

  mc = MessageCurator(token_budget=8000, constraint_detector=detector)
  ```

  It replaces the built-in detection and is called for every user turn.
  Sentences that do not occur in the turn are ignored, and if it raises, the
  built-in detection is used. Use `MessageCurator` with a slow detector:
  `curate_messages` replays the whole history, so it calls it again each time.
  A restored checkpoint does not include it; set `constraint_detector` again.
- Tool-call pairs leave the window together (v0.9): an assistant
  `tool_calls` turn is never dropped while its result stays, so tool
  output is not demoted into the user's voice.
- Structured (non-string) content - Anthropic blocks, Responses-API
  items, Gemini parts, Bedrock blocks - round-trips VERBATIM (ids, roles,
  order). Since v0.9 it is also curatable: plain content-part turns drop
  like any other turn, and native tool results are CLEARED in place (a
  placeholder replaces the payload, the pair stays valid, the full output
  is archived) instead of being pinned forever.
- The first user turn (the task statement) is pinned automatically, so
  the goal cannot age out of a long session.

## Pattern 2: stateful loop with the Curator (full observability)

If you own the loop and want per-step stats, probes, and the ledger:

```python
from aperture_lite import Curator, TraceLedger

ap = Curator(
    token_budget=8192,
    ledger=TraceLedger(path="trace.jsonl"),   # append-only audit trail
)
chat = ap.session()
chat.system(SYSTEM_PROMPT)                     # pinned, protected, cache head
chat.constraints(GOVERNANCE_RULES)             # class-protected (AG2)
chat.facts(["The deploy window is 02:00-02:30 UTC."])  # optional belt-and-braces

while step := next_task_step():
    for tool_output in step.tool_results:
        chat.ingest(tool_output, role="tool")      # no model call
    reply = chat.turn(step.user_message, model_fn) # curate + call + record
```

with

```python
def model_fn(curated_context: str) -> str:
    # curated_context is the plain-text curated window; adapt to your API.
    # To preserve chat roles instead, use ap.context_messages():
    #   resp = client.chat.completions.create(messages=ap.context_messages())
    return llm_complete(curated_context)
```

After the run: `ap.savings()` gives the cumulative accounting
(`input_tokens` vs `full_history_tokens`, `savings_frac`, `elisions`,
`re_admissions`, `probes_failed`, `over_budget_steps`, `cache_stability`).

## Pattern 3: tool-calling loops with function results

Tool outputs are the bulk of agent context and the primary dedupe/elide/
truncate target:

```python
while not done:
    reply = chat.turn(user_or_tool_text, model_fn)
    if reply.want_tool:
        result = execute_tool(reply.tool_name, reply.args)
        chat.ingest(result, role="tool")   # lands as tool_result class
```

The tool result participates in dedupe (repeated identical outputs
collapse), elide (oversized outputs shrink to head+tail with the full
original archived), keep_recent (old bulky outputs shed first under the
token cap), and the archive (searchable for re-admission later). When you
mirror an assistant tool-call turn into the curator, keep the structured
fields via the message adapter (`from_messages`) so pairing survives
curation.

## Pattern 4: LangChain v1 agents and LangGraph state graphs

With LangChain v1's `create_agent`, add the middleware:

```python
from langchain.agents import create_agent
from aperture_lite import aperture_middleware

mw = aperture_middleware(token_budget=24_000, taint_all_tool_output=True)
agent = create_agent(model, tools, middleware=[mw], checkpointer=saver)
agent.invoke({"messages": [...]}, {"configurable": {"thread_id": "t1"}})
mw.last_report.savings_frac            # observability for the last call
mw.curator_for("t1")                   # the thread's MessageCurator
```

How the middleware behaves:

- It wraps the model call (`wrap_model_call` and `awrap_model_call`), so the
  agent's stored history is never rewritten. Only the request is curated.
- The system prompt is counted against the budget and sent unchanged.
- It keeps one incremental `MessageCurator` per `thread_id` (read from the
  running graph's config), capped by `max_threads` (default 1024).
- It needs `langchain>=1.0`; `aperture_lite` still imports nothing at
  module load.

With the older `create_react_agent`, use the ready-made `pre_model_hook`:

```python
from langgraph.prebuilt import create_react_agent
from aperture_lite import langgraph_pre_model_hook

hook = langgraph_pre_model_hook(token_budget=24_000, taint_all_tool_output=True)
agent = create_react_agent(model, tools, pre_model_hook=hook, checkpointer=saver)
agent.invoke({"messages": [...]}, {"configurable": {"thread_id": "t1"}})
hook.last_report.savings_frac          # observability for the last call
hook.curator_for("t1")                 # the thread's MessageCurator
```

How the hook behaves:

- It never sees the agent's tools. Pass `langgraph_pre_model_hook(...,
  tools=tools)` to count them in the budget.
- It returns `{"llm_input_messages": curated}`, so the graph's stored history
  is never rewritten. Only the model's view of each call is curated.
- It keeps one incremental `MessageCurator` per `thread_id`, capped by
  `max_threads` (default 1024). When the cap is reached, the oldest thread
  is evicted.
- It needs no langgraph import for duck-typed input, which comes back as
  OpenAI-style dicts. LangChain message objects come back as LangChain
  objects (since 0.13.0), the ones curation left unchanged exactly as they
  came, so provider fields such as Gemini thought signatures survive.
- AI `tool_calls` and `ToolMessage.tool_call_id` are preserved, so every
  call stays paired with its result.

`create_react_agent` is deprecated in LangGraph 1.0 and removed in 2.0
(replaced by `langchain.agents.create_agent` and its middleware); the hook
is tested against LangGraph 1.x.

LangGraph only passes the thread config to a hook whose `config` parameter
is annotated `RunnableConfig`. The hook sets that annotation when
langchain-core is installed, so threads stay separate.

For a hand-written graph, curate inside the model node:

```python
def call_model(state):
    curated, report = curate_messages(
        state["messages"], token_budget=state.get("budget", 8000)
    )
    response = llm.invoke(curated)
    return {"messages": state["messages"] + [response], "last_report": report.as_dict()}
```

Keep `state["messages"]` as the FULL history (the graph's source of truth)
and treat `curated` as a projection - nothing is lost between nodes.
Persist `report` for observability. For long threads, keep one
`MessageCurator` per thread id (e.g. a dict keyed by `thread_id`) and call
`mc.curate(state["messages"])` instead - same output, no full replay per
node; a checkpoint restore that rewrites history simply triggers one
replay.

## Pattern 5: multi-agent / subagent handoffs

Give each subagent its own Curator and pass context explicitly:

```python
child_ap = Curator(token_budget=4096, session_id=f"child-{task_id}")
child_chat = child_ap.session()
child_chat.system(SUBAGENT_PROMPT)
child_chat.facts(parent_facts)        # what the child must know
child_chat.constraints(shared_rules)  # governance travels with the task
result = run_child(child_chat, task)
```

Each session gets its own archive namespace (`session_id`), so retrieval
never crosses task boundaries unless you share the `SpanArchive` object
deliberately.

## Pattern 6: Anthropic-native Messages API

The Messages API takes the system prompt as a top-level `system`
parameter and rejects `role: "system"` inside `messages`; tool results are
`user` turns carrying `tool_result` blocks that must answer the
`tool_use` ids of the previous assistant turn.

```python
from aperture_lite import MessageCurator, split_system

mc = MessageCurator(token_budget=24_000, taint_all_tool_output=True)

curated, report = mc.curate(messages, tools=TOOLS)   # Anthropic block shape; tools count in the budget
system, turns = split_system(curated)
resp = client.messages.create(
    model=MODEL, max_tokens=2048,
    system=system or anthropic.NOT_GIVEN,
    messages=turns, tools=TOOLS,
)
messages.append({"role": "assistant", "content": resp.content})
```

What happens to the blocks: assistant turns with `tool_use` stay (long
string inputs are shortened once their result was cleared, originals archived); their `tool_result` turns
are curatable and, when they leave the window, are cleared in place - the
`tool_result` block keeps its `tool_use_id`, its content becomes
`[tool result cleared ...; archived and searchable via archive_search]`.
Text-only assistant turns and plain user turns drop normally. The pinned
task statement and pinned constraints keep their place.

**When the provider's own features are the better tool.** Anthropic
offers server-side context management: context editing
(`clear_tool_uses`, which clears old tool results the same way, and
`clear_thinking`), server-side compaction, and a memory tool the model
uses to save notes before content is cleared. If all you need is "clear
old tool results once the context is large", the server-side strategy is
less code. aperture_lite adds what those do not: pinned constraints and
task statement with survival probes, a searchable archive with automatic
evidence re-admission before the model answers, error-line-aware elision,
multilingual handling, a cache-aware cost model, and the same behavior on
every provider. They compose: curate client-side to your quality budget
and leave the provider's clearing as a backstop at a higher trigger.
Check the provider docs for current parameter names - these features are
versioned betas.

For the plain-text view (no tool blocks), `ap.context_messages(merge_system=True)`
from a `Curator` gives the same shape; still pass it through `split_system()`.

### Thinking blocks

Claude Fable 5.1 and later, and the 5.5 models, accept a thinking block only
if the system prompt, the tools and every message before it are the same as
when it was written
([prefix checks](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks)).
A cut changes those messages, and the API can then answer with a 400 error. So
`MessageCurator`, `wrap_anthropic` and the LangChain middleware drop the
thinking blocks behind the first change, and keep those written since. Text and
tool calls stay, and so does your own history.

- Cuts are rare by design, but each one costs Claude the reasoning of the turns
  it invalidates. A larger budget means fewer cuts. If you only call Claude,
  compare server-side compaction or context editing: neither invalidates
  thinking.
- `MessageCurator` can keep blocks because it sees every request. On a history
  it has not curated before, as in `curate_messages` or after a restart, a cut
  drops all blocks behind the first change.
- Keep `system` and `tools` the same through a conversation. Changed tools
  invalidate every block, which Aperture handles. A changed system prompt it
  cannot tell from another conversation.
- Models with `thinking={"type": "enabled"}` have no such check and need their
  blocks. `wrap_anthropic` sees that in the request; elsewhere pass
  `keep_thinking=True`. Also pass it if you send `block_binding` yourself.

The rules are tested against a fake API that applies the documented check
(`tests/test_thinking_blocks.py`), not against the real one.

## Pattern 7: Gemini, Responses API, Bedrock Converse

All three round-trip in their own shape:

- **Gemini `contents`/`parts`**: role `model` stays `model`;
  `functionCall` turns stay; `functionResponse` parts are cleared in place
  when they leave the window. Messages the curator synthesizes
  (re-admitted evidence, summaries, merged system) are emitted as
  role/parts too. Use `split_system()` to get text for
  `systemInstruction`.
- **OpenAI Responses API items**: every item type goes through unchanged.
  Outputs of function, custom, local shell and patch calls are cleared in
  place (same `call_id`). Reasoning, the calls or message it led to, and their
  outputs leave together. Compaction items, item references, approvals, loaded
  tools and unknown types always stay.
- **Bedrock Converse**: `toolUse` blocks stay; `toolResult` blocks are
  cleared in place (same `toolUseId`, `status` kept). Neighbouring turns of
  one role are joined, because Converse requires user and assistant turns to
  alternate. Use `split_system()` for its separate `system` field.

**Gemini 3 through the OpenAI-compatible endpoint**
(`https://generativelanguage.googleapis.com/v1beta/openai/`): each tool call
carries `extra_content.google.thought_signature`, and the API rejects the
next request with HTTP 400 if a call comes back without it (checked against
the live API, 2026-12-13). `wrap_openai` and `curate_messages` keep tool
calls byte-identical, signature included (`tests/test_gemini_signatures.py`);
keep it in your own loop too (`tool_call.model_dump()`, not a dict rebuilt
from id/name/arguments). The endpoint also rejects `seed`.

## Pattern 8: OpenAI Agents SDK

```python
from agents import Agent, RunConfig, Runner
from aperture_lite import openai_agents_filter

curate = openai_agents_filter(token_budget=24_000, taint_all_tool_output=True)
agent = Agent(name="Ops", tools=[read_logs, curate.archive_tool()])
result = await Runner.run(agent, "Audit the logs.", session=session,
                          run_config=RunConfig(call_model_input_filter=curate))
curate.last_report.savings_frac        # observability for the last call
```

How the filter behaves:

- It runs before every model call. Sessions and run results keep the full
  history.
- Instructions and the agent's tools count against the budget and are sent
  unchanged. Tools of MCP servers and handoffs are not visible to a filter:
  pass their definitions as `openai_agents_filter(tools=...)` to count them.
- `curate.archive_tool()` is optional. It lets the model search what was
  removed, within the room the budget has left.
- Use one filter per conversation or user. Agents used as tools
  (`agent.as_tool()`) inherit the run config; each gets a history of its own.
- With `conversation_id` or `previous_response_id`, OpenAI keeps the history
  and the SDK sends only new items. Tool results then go out as they are,
  and nothing is saved: let the SDK keep the history if you want curation.
- The SDK's own `ToolOutputTrimmer` shortens old tool outputs and keeps no
  copy. Use one or the other: a run takes a single filter.

Tested with `openai-agents` 0.28 and a scripted model
(`tests/test_openai_agents.py`), not with a live one.

## Pattern 9: Claude Agent SDK

```python
from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient
from aperture_lite import claude_agent_archive

archive = claude_agent_archive(max_result_tokens=4_000)
options = ClaudeAgentOptions(
    hooks={"PostToolUse": [archive.hook()]},
    mcp_servers={"aperture": archive.server()},
    allowed_tools=["mcp__aperture__archive_search"],
)
async with ClaudeSDKClient(options=options) as client:
    ...
archive.shortened, archive.tokens_removed     # what it did
```

This is less than the other patterns do. Claude Code owns the conversation and
has no hook that changes it, so nothing already in the history is curated;
Claude Code's own compaction does that. What Aperture adds:

- A tool result over `max_result_tokens` keeps its start, its error lines and
  its end, in the shape the tool returned. The original is archived, and the
  shortened text says which query brings it back.
- `archive_search` finds it again, by that id, by words, or by line range.

Use one object per conversation, with both the hook and the server: a
shortened result without the search tool cannot be recovered by Claude.
Subagents share it. `matcher` covers `Bash`, `PowerShell`, `Grep`, `WebFetch`,
`WebSearch` and all MCP tools. File reads are left out, because Claude edits
files from what it read. Images stay as they are. Telemetry still records the
original output.

Tested against `claude-agent-sdk` 0.2.200 (hook, MCP server and search), not in
a live session with Claude.

## Setting the budget: allocation guidance

A token budget is not one number; allocate it before curating:

1. **Quality ceiling first** - reliability drops as input grows even far
   inside the model's window (Chroma "context rot", 2025), so the budget is
   the context you WANT the model to reason over (often 20-40k for
   tool-heavy agents), and never more than the model limit minus the
   response reserve (~25%).
2. **Pinned head is not free** - system prompt + constraints + facts are
   physically undroppable; if they alone exceed the budget, the runtime
   raises `budget_alert` events every step. Size the budget to head + a
   working tail (>= 2x the head is a healthy ratio for tool-heavy loops).
3. **Tail share** - `tail_share=0.4` targets a droppable tail of 40% of
   the budget; raise it (0.6) when old tool output stays relevant longer,
   lower it (0.25) for maximum compression.
4. **Elide threshold** - `elide_above_frac=0.2` elides any droppable span
   larger than 20% of the budget; raise it if excerpts are losing too much
   of your tool outputs.

## Cache-friendliness checklist

Prompt caches discount stable prefixes; curation is cache-hostile when it
rewrites the head or the middle. aperture_lite's layout rules (AG1):

1. The system prompt is pinned `cache_head` and never reordered or
   rewritten - the head fingerprint never changes.
2. Constraints/facts enter right after the system prompt and are pinned;
   they never move.
3. Only the droppable tail changes shape. `cache_stability` honestly
   counts the steps where the previously-sent prefix is still a prefix of
   the current window - appending is free, mid-window drops and elisions
   legitimately lower it. When you also control the API call, keep the
   head prefix byte-identical across calls (no timestamps in the system
   prompt).
4. If you must compact aggressively anyway, do it deliberately and rarely -
   the hysteresis marks (`compact_high` -> `compact_low`) already space
   curation out. Since v0.9 the cache metric compares span content
   digests, so in-place elisions and clearings count as the cache breaks
   they are.

## The retrieval-retry protocol (when the model DOES admit ignorance)

If your agent's model reliably says "unknown"-style phrases when evidence
is missing, you can run with `auto_readmit=False` and trigger retrieval
yourself:

```python
ap = Curator(token_budget=8192, auto_readmit=False)
...
reply = chat.turn(user_text, model_fn)
if reply.strip().lower() in {"unknown", "i don't know", "not in context"}:
    hits = ap.archive.search(ap.session_id, user_text, top_k=3)
    for h in hits:
        chat.ingest(h.content, role="tool")
    reply = chat.turn(user_text, model_fn)
```

Keep `auto_readmit=True` (default) whenever the model might fabricate
instead - which, per the live evidence, is the common case. The two
compose: auto re-admission catches numeric/date/amount references and
rare-word anchors; the retry protocol is your manual backstop.

## Searching by meaning (optional)

Archive search matches words. "Who signed off on giving the money back?" does
not find "approved the refund". To cover that, bring an embedding function:

```python
from aperture_lite import EmbeddingRetriever, MessageCurator

def embed(texts: list[str]) -> list[list[float]]:
    data = openai_client.embeddings.create(model="text-embedding-3-small", input=texts).data
    return [d.embedding for d in data]

mc = MessageCurator(token_budget=24_000, retriever=EmbeddingRetriever(embed, min_similarity=0.3))
```

- It works in every entry point (`wrap_openai(..., retriever=...)` and so on),
  for automatic re-admission and for the `archive_search` tool.
- The keyword search still runs and its best match comes first, so exact ids
  and numbers are found as before.
- **Your archived text goes to whatever `embed` calls.** With a hosted model
  that includes every tool output that left the window.
- `embed` is called once per question, and once per new passage when a
  question is asked. It runs inside `curate`, so a slow one delays the call.
  If it raises, the keyword results are used and the ledger records
  `retriever_error`.
- Set `min_similarity` for your model. `python bench/paraphrase_recall.py
  --model <sentence-transformers name>` prints recall and false matches per
  level.
- The vectors are compared in plain Python: about a second per question for
  25,000 passages. For large archives raise `passage_chars`, at the cost of
  recall, or use a vector database.
- For a vector database, write a class with
  `search(query, rows, k) -> list[Match]` instead.
- A checkpoint holds no functions: `Curator.from_json(text, retriever=...)`.

Measured with all-MiniLM-L6-v2 on 20 questions written to avoid the facts'
words: 14 facts came back at 0.3, against 1 with keywords only. None of 10
unrelated questions brought anything back. The set is small, English, and the
defaults were chosen on it, so measure your own.

## Storing the archive: file, expiry, deletion, redaction

By default the archive lives in memory and keeps everything that left the
window for as long as the curator exists. To change that, pass your own:

```python
from aperture_lite import Curator, MessageCurator, SQLiteArchive

archive = SQLiteArchive("archive.db", max_age=7 * 86400, redact=my_redactor)
mc = MessageCurator(token_budget=24_000, archive=archive, session_id="conversation-42")

archive.delete("conversation-42", "s00042")     # one span, with all its copies
archive.delete("conversation-42")               # the whole conversation
```

- `SpanArchive(max_age=..., redact=...)` has the same options in memory.
- **`max_age`** (seconds) counts from when a row was archived. Expired rows are
  removed before every read.
- **`redact(text) -> text`** runs before anything is archived, so a removed
  secret cannot be recalled or written to disk. It does not change the window
  or the messages you send.
- **`delete`** covers the archive only. If your own history still has the text,
  the next call archives it again, so delete it there too. The window and
  older checkpoints can also still hold it.
- **`session_id`**: one per conversation, because a session finds everything
  stored under its id. `SQLiteArchive` requires it. With the LangGraph hook
  and the LangChain middleware, each thread gets its own automatically.
- Writing a large tool output (11 KB) takes about 40 ms, a search about 10 ms.
- The file is plain text. Deleted rows are overwritten in it, but encryption
  and file permissions are up to you.
- Send a `MessageCurator` the whole history each time. One that does not
  continue the last one starts the session again and clears its rows.
- Checkpoints leave a `SQLiteArchive`'s rows out:
  `Curator.from_json(text, archive=archive)`.

## Choosing knobs

- `token_budget`: the real context budget you are protecting (model limit
  minus room for the reply).
- `compact_high` / `compact_low`: 0.72 / 0.35. Lower both to compact
  earlier and deeper. (`threshold` is legacy: values below `compact_high`
  have no effect - see `tuning.md`.) For char-estimate drift, calibrate
  the counter (`calibrate_token_counter`) instead of shifting marks.
- `keep_n` / `tail_share`: 6 / 0.4 fits tool-heavy coding agents.
- `elide_above_frac`: 0.2 elides any droppable span over 20% of the
  budget; the elision itself is token-aware (CJK ~1 token/char).
- `sticky_steps`: 4 (default) holds re-admitted evidence for four further
  prepares; raise for multi-turn evidence-heavy dialogs, lower to 1-2 for
  maximum compression.
- `readmit_top_k`: 2 covers "question + evidence" pairs; 1 for tighter
  windows.
- `readmit_anchor_score`: 3.0 (default) enables the no-numeric-anchor
  trigger; set it very high (e.g. 1e9) to require numeric/quoted
  references only.

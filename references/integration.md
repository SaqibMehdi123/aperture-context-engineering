# Integration patterns

How to wire aperture_lite into real agent loops. The universal rule from the
Aperture spec: every framework reduces to the same pre-call hook - curate
the window immediately before each model call.

## Contents

- Pattern 1: OpenAI-style messages loop (the most common shape)
- Pattern 2: stateful loop with the Curator (full observability)
- Pattern 3: tool-calling loops with function results
- Pattern 4: LangGraph-style state graphs
- Pattern 5: multi-agent / subagent handoffs
- Pattern 6: Anthropic-native Messages API
- Setting the budget: allocation guidance
- Cache-friendliness checklist
- The retrieval-retry protocol (when the model DOES admit ignorance)
- Choosing knobs

## Pattern 1: OpenAI-style messages loop (the most common shape)

If your loop looks like `messages.append(...); client.chat.completions.create(messages=...)`:

```python
from aperture_lite import curate_messages

def call_model(messages):
    curated, report = curate_messages(
        messages,
        token_budget=8000,
        protect_substrings=["SLA", "policy", "never deploy"],
        merge_system=True,   # one leading system message (see Pattern 6)
    )
    return client.chat.completions.create(
        model=MODEL, messages=curated
    ).choices[0].message.content, report
```

Notes:
- `curate_messages` is stateless - call it before EVERY model call on the
  growing list. It re-archives and re-admits from scratch each time, which
  keeps it safe even when the surrounding framework mutates the list.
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
  text is never sniffed or promoted (v0.6 security rule). Pinned sniffed
  text is capped at 400 tokens. Pass `protect_substrings` for anything
  domain-specific the sniffing might miss.
- Structured (non-string) content - Anthropic `tool_use`/`tool_result`
  blocks, Responses-API items - round-trips VERBATIM (ids, roles, order);
  oversized native tool results are masked in place with the full
  original archived, never flattened or skipped.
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

## Pattern 4: LangGraph-style state graphs

LangGraph state holds a message list; curate inside the model node:

```python
def call_model(state):
    curated, report = curate_messages(
        state["messages"], token_budget=state.get("budget", 8000)
    )
    response = llm.invoke(curated)
    return {"messages": state["messages"] + [response], "last_report": report.as_dict()}
```

Keep `state["messages"]` as the FULL history (the graph's source of truth)
and treat `curated` as a projection - the archive is rebuilt per call, so
nothing is lost between nodes. Persist `report` for observability.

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

The Anthropic Messages API takes a single top-level `system` parameter and
does not accept `system`-role messages inside the conversation, nor
`role:"tool"` messages (tool results are `user` messages with tool_result
content blocks). Two options:

```python
# one-shot mode: merge every system-class span into ONE leading system
# message; unpairable tool results are already demoted to user messages
curated, report = curate_messages(messages, token_budget=8000, merge_system=True)
system_text = curated[0]["content"] if curated and curated[0]["role"] == "system" else ""
resp = anthropic.messages.create(
    system=system_text,
    messages=[m for m in curated if m["role"] != "system"],
)

# loop mode: same shape from the curator directly
msgs = ap.context_messages(merge_system=True, api_safe=True)
```

## Setting the budget: allocation guidance

A token budget is not one number; allocate it before curating:

1. **Response reserve (~25%)** - the model needs room to answer:
   `token_budget = model_context_limit * 0.75` is a safe starting point.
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
   the curator's threshold trigger already spaces curation out.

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

## Choosing knobs

- `token_budget`: the real context budget you are protecting (model limit
  minus room for the reply).
- `threshold`: with provider token telemetry keep 0.5; with char-based
  estimates on word-heavy text use ~0.35 (see SKILL.md calibration note).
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

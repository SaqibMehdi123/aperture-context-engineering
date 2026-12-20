# Tuning and calibration

Every knob below is a `Curator` argument. `MessageCurator` and
`curate_messages` accept all of them as keyword arguments.

## Contents

- The knobs
- How compaction actually triggers (and the `threshold` trap)
- Calibrating token counts to your provider
- Recipes

## The knobs

| knob | default | meaning |
| --- | --- | --- |
| `token_budget` | 32768 (Curator) / 8192 (adapters) | the window you curate under - size it for quality (see SKILL.md "Budget") |
| `compact_high` | 0.72 | high-water mark: below it the window is append-only (prompt-cache friendly) |
| `compact_low` | 0.35 | low-water mark: one compaction cuts the droppable tail down to here |
| `threshold` | None | **legacy**. If set, the trigger becomes `max(threshold, compact_high)` - values below `compact_high` do nothing |
| `keep_n` | 6 | max recent droppable spans kept (count cap) |
| `tail_share` | 0.4 | droppable-tail token cap when no compaction target applies |
| `elide_above_frac` | 0.2 | droppable spans larger than this fraction of the budget elide to head + error lines + tail |
| `keep_error_lines` | True | elision keeps error/failure/exception/timeout lines from the elided middle |
| `dedupe_at` | 0.2 | redundancy score that enables near-duplicate collapse (spans with differing values never collapse; tool-call stubs never collapse) |
| `pin_first_user` | True | pin the first user turn (the task statement) |
| `first_user_cap` | 512 | token cap for that pin; longer statements pin a head+tail excerpt (tail up to 120 tokens, where the question usually is), full text archived |
| `goal_anchor` | False | recite the task beside the system prompt (Manus-style recitation) |
| `sniff` | False (Curator) / on (adapters) | keep rules stated in USER turns (never tool/assistant text), and later changes to them |
| `sniff_cap` | 400 | a turn up to this many tokens is pinned whole; a longer one leaves only its rule sentences behind |
| `rule_share` | 0.2 | most of the budget those kept sentences may use, together; the rest go to `report.rules_omitted` |
| `user_turn_share` | 0.1 | most of the budget that other short USER turns (up to 60 tokens) may use after they leave the window, so loosely worded rules survive; 0 turns it off |
| `constraint_detector` | None | `fn(user_text) -> list[str]` that replaces the built-in rule detection ([integration.md](integration.md)) |
| `taint_all_tool_output` | False | delimit EVERY tool output as untrusted data (spotlighting); recommended for any agent that reads external content |
| `auto_readmit` | True | search the archive and re-admit evidence before answering |
| `readmit_top_k` | 2 | evidence spans restored per question |
| `readmit_anchor_score` | 3.0 | idf bar for re-admitting on rare words alone (no numeric anchor); very high disables |
| `sticky_steps` | 4 | re-admitted evidence stays undroppable this many prepares (prevents drop/re-admit churn). Evidence for the question being worked on stays until the next one, within 20% of the budget |
| `summarizer_fn` | None | optional lossy summarizer, used only when still over budget after every lossless operator |
| `fact_pin_budget` | 16 | `facts([...])` stay pinned up to this many. Beyond it, the OLDEST declared facts are demoted: they become droppable and are archived and re-admitted like any span. `None` = pin all (unbounded); to make facts absolute, `ProtectedClasses().register(SPAN_FACT)` |
| `keep_native_pairs` | 4 | provider-native (call, cleared-result) pairs kept once compaction is due, or fewer if the budget needs the room; older pairs are shed whole, with the call archived |

Adapter-only: `protect_substrings` (pin USER turns containing any of these,
case-insensitive), `merge_system` (one leading system message),
`fail_open` (return the original list on any error; default True),
`keep_thinking` (keep Claude's thinking blocks after a cut; default False, see
[integration.md](integration.md#thinking-blocks)).

## Tool definitions

Tool schemas are sent with every call, so they count against the budget. The
client wrappers and the LangChain middleware read them from the request.
Elsewhere, pass them: `mc.curate(messages, tools=tools)`,
`curate_messages(..., tools=tools)`, `langgraph_pre_model_hook(tools=tools)`,
or `ap.set_tools(tools)` on a `Curator`.

- Every threshold below then works on what the tools leave of `token_budget`.
  The messages always get at least a quarter of it, so a large tool set can
  put the request over budget; `over_budget` says so.
- `report.tool_tokens` shows the estimate. `input_tokens`, `output_tokens` and
  `savings_frac` still cover messages only.
- The number is a lower bound. Providers add their own tool instructions, and
  built-in server tools cost more than their short definition.
- Changing the tools between calls changes the room for messages and can
  trigger a compaction.

## How compaction actually triggers

Every `prepare()`:

1. If window tokens < `compact_high x budget` and within budget: **no
   changes** (append-only, so the provider's cached prefix stays valid).
2. Otherwise one compaction pass: dedupe (if redundancy >= `dedupe_at`) ->
   keep_recent (cut the droppable tail so the window lands near
   `compact_low x budget`; tool-call pairs leave together; provider-native
   tool results are cleared in place) -> elide oversized survivors.
3. Still over budget and `summarizer_fn` set -> summarize the oldest half
   of the droppable spans.
4. Re-admit evidence for the pending question; run probes; raise
   `budget_alert` if still over budget.

**The `threshold` trap (fixed in 0.9, documented here).** Before 0.9 the
docs said "lower `threshold` to ~0.35 for char-based estimates". It never
did anything: the trigger was `max(threshold, compact_high)` = 0.72.
Worse, the adapters defaulted `threshold=0.5`, which silently blocked
setting `compact_high` below 0.5. Since 0.9 `threshold` defaults to
`None` and only applies when you pass it. Tune `compact_high` /
`compact_low` instead.

## Calibrating token counts

The built-in estimator is deterministic and knows scripts, not tokenizers
(ASCII ~4 chars/token; Arabic, Urdu, Devanagari, Cyrillic, Greek, Hebrew ~2;
CJK ~1). How far off it is depends on the content. Against OpenAI's
`o200k_base`, real count divided by estimate:

| English prose | Python code | Indented JSON | Compact JSON | Log lines | Arabic script | Hindi | Chinese |
|---|---|---|---|---|---|---|---|
| 1.0 | 0.95 | 1.2 | 1.5 | 1.8 | 0.6 | 0.45 | 0.75 |

So an agent that reads logs or JSON can go well over a budget meant in real
tokens, and Claude and Gemini count differently again. (If that goes past the
model's limit, the wrappers and `aperture_middleware` retry once at a smaller
budget: see `overflows` in the [integration guide](integration.md).) Fit the estimator to
your own transcripts, once at process start and before creating curators: the
counter is process-wide, and spans cache their counts.

First, collect about 20 samples from a real transcript (JSON Lines, one message
per line), and check the fit on samples it has not seen:

```python
import json
import random
from aperture_lite import calibrate_token_counter, estimate_tokens

def samples(path, n=20):
    """Up to n random texts of a transcript. Short ones are skipped: the
    few tokens an API adds per message would distort them."""
    with open(path, encoding="utf-8") as f:
        contents = [json.loads(line).get("content") for line in f if line.strip()]
    texts = [c if isinstance(c, str) else json.dumps(c, ensure_ascii=False) for c in contents if c]
    texts = [t for t in texts if len(t) > 400]
    return random.Random(0).sample(texts, min(n, len(texts)))

def calibrate(path, count):
    """Fit on every second sample, then check on the others."""
    counted = [(text, count(text)) for text in samples(path)]
    ratio = calibrate_token_counter(counted[::2], apply=False)
    for text, true in counted[1::2]:
        print(f"real {true:6}  built-in {estimate_tokens(text):6}  fitted {estimate_tokens(text) * ratio:6.0f}")
    return calibrate_token_counter(counted)     # fit on all of them and switch it on
```

Then pass a `count` for your provider. If the fitted column is far off for some
samples, your content is mixed: set a budget with some room, or use an exact
counter.

**OpenAI**, with `tiktoken` (local):

```python
import tiktoken

encoding = tiktoken.get_encoding("o200k_base")      # check which one your model uses
calibrate("session.jsonl", lambda text: len(encoding.encode(text, disallowed_special=())))
```

**Anthropic** (one request per sample; do not use `tiktoken` for Claude):

```python
from anthropic import Anthropic

client = Anthropic()
calibrate("session.jsonl", lambda text: client.messages.count_tokens(
    model="claude-opus-5-5",                        # the model you call
    messages=[{"role": "user", "content": text}],
).input_tokens)
```

**Gemini** (one request per sample):

```python
from google import genai

client = genai.Client()
calibrate("session.jsonl", lambda text: client.models.count_tokens(
    model="YOUR_MODEL",                             # the model you call
    contents=text,
).total_tokens)
```

The last two send the sample texts to the provider.

An exact local tokenizer can also replace the estimator:
`set_token_counter(lambda text: len(encoding.encode(text, disallowed_special=())))`.
It is slower, and a window can end up to about 1% over budget, because token
counts of parts do not add up exactly; `over_budget` reports it.

Images count `IMAGE_TOKENS` (1,600) each; override it for your provider.

## Recipes

- **Coding agent, big tool outputs, Anthropic or OpenAI:** budget 24-40k,
  defaults otherwise, `taint_all_tool_output=True`, give the model
  `archive_search`.
- **Support/chat agent with policies:** declare policies with
  `constraints()` (Curator) or keep them in the system prompt; add
  `protect_substrings` for domain terms; register probes on each policy.
- **Tight cost control, long sessions:** `compact_high=0.6`,
  `compact_low=0.3`, `keep_n=4`; check `cost_estimate()` - deeper cuts
  mean more cache writes.
- **Short sessions with strong caching:** a large budget so compaction
  rarely fires; full history may simply be cheaper.
- **Re-admission too eager:** `readmit_top_k=1`, `readmit_anchor_score=6`.
- **Facts asked about repeatedly:** `sticky_steps=8`.

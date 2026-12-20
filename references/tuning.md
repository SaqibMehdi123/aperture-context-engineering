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
`fail_open` (return the original list on any error; default True).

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

The built-in estimator is deterministic and script-aware (ASCII ~4
chars/token; Arabic, Urdu, Devanagari, Cyrillic, Greek, Hebrew ~2
chars/token; CJK ~1 token/char) but modern tokenizers count word-heavy
English ~1.3-1.5x higher. Budgets set in "real" tokens therefore overflow.
Two fixes:

```python
from aperture_lite import calibrate_token_counter, set_token_counter

# 1. one ratio from provider telemetry (no dependency):
ratio = calibrate_token_counter([
    (prompt_text_1, resp_1.usage.input_tokens),
    (prompt_text_2, resp_2.usage.input_tokens),
])

# 2. or an exact tokenizer:
set_token_counter(lambda s: len(enc.encode(s)))
```

Do this once at process start, before creating curators (the counter is
process-wide and spans cache their counts). Images count `IMAGE_TOKENS`
(1,600) each; override it for your provider.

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

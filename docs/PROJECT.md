# Aperture: the project, end to end

This document says what Aperture is, what it does today, where it falls
short, and what it should become. It is written for contributors and for
anyone deciding whether to use or extend the project.

- **Status:** describes v0.14.0, as of 2026-12-21. See the
  [changelog](../CHANGELOG.md) for what changed.
- **Already decided:** sections 1-5, and every item marked *Planned*. They
  restate the README, SKILL.md, ROADMAP.md, the open issues and the code.
- **Proposed:** section 6 and every item marked *New*. They come from the
  research in section 9 and need the maintainer's approval.

## Contents

1. What Aperture is
2. The problem
3. Design principles
4. What exists today
5. How it works
6. The end product: what 1.0 means
7. Gaps
8. Plan
9. Research behind this document
10. Appendix: reproduce the gaps

---

## 1. What Aperture is

Aperture sits between an agent and its model. Before each call it trims the
conversation to a token budget, without losing the task, the rules, or the
evidence a later question needs.

It ships as three things from one repository:

| Form | For whom |
|---|---|
| `aperture-lite`, a Python library with no dependencies | developers who own an agent loop or use an SDK or framework |
| `aperture`, a command line tool | anyone who wants to audit a transcript before changing code |
| A Claude skill (`SKILL.md`) and no-code playbook | Claude users, and agents that cannot run code |

**It is for** long, tool-heavy agent sessions, especially across several
providers.

**It is not** a long-term memory or RAG system, a prompt-injection firewall,
or a hosted service. Short sessions with strong prompt caching are often
cheapest with the full history, and the docs say so.

## 2. The problem

1. **Cost and quality.** Tool output piles up and is re-sent on every call.
   Accuracy also falls as context grows. In LOCA-bench, one leading model
   dropped from 96% at 8K tokens to 14.7% at 256K on the same tasks [1].
2. **Silent recall loss.** When an early fact is cut, models tend to invent a
   plausible answer instead of saying they don't know. A retry that waits for
   "I don't know" never runs.
3. **Lost rules.** Compaction drops constraints. One study measured
   violations rising from 0% to 30% after compaction, and up to 59% on some
   models [2]. Another found that current compactors keep about 17% of side
   constraints on average [3].

## 3. Design principles

1. **The task, the current request and the rules are never dropped.** A
   very long request may be shortened once read. The others are pinned, and a
   guardrail re-checks every edit. (Section 7.1 lists where this falls short.)
2. **Nothing is destroyed.** Content is archived before it leaves the window.
3. **Restore before the model answers.** Recovery must not depend on the
   model admitting that something is missing.
4. **Restored data is data.** Anything put back carries its origin and its
   untrusted marker. It never returns as a user instruction.
5. **Respect the prompt cache.** Append only, then make one deep cut, then
   append only again.
6. **Always send a valid request.** Tool calls and results stay paired. On an
   internal error the original messages go through, and the report says so.
7. **No runtime dependencies in the core.** Integrations are duck-typed.
8. **No unearned claims.** Every number is reproducible from this repository,
   and known limits are printed, not hidden.

## 4. What exists today

| Area | What it does | Where |
|---|---|---|
| Client wrappers | `wrap_openai`, `wrap_anthropic`: one line, sync and async | `integrations.py` |
| Message curation | `MessageCurator` (incremental), `curate_messages` (one-shot) | `adapters.py` |
| Full control | `Curator`, `ChatSession`: constraints, facts, probes, checkpoints, optional summarizer | `engine.py` |
| Frameworks | LangChain v1 middleware, LangGraph `pre_model_hook` | `integrations.py` |
| Provider shapes | OpenAI Chat and Responses, Anthropic, Gemini, Bedrock, Ollama, Cohere v2, Mistral and other OpenAI-compatible APIs | `adapters.py`, `emit.py` |
| Archive and recall | keyword search, automatic re-admission within the budget, `archive_search` tool, recall by id | `archive.py`, `tools.py` |
| Rules | kept in eight languages, from long turns, and with later changes; `report.rules` shows them | `rules.py`, `engine.py` |
| Safety | pinning, guardrail veto, provenance envelopes, untrusted marking, survival probes | `engine.py`, `trace.py` |
| Cost and cache | append-only window, cache-hit accounting, `cost_estimate()`, token calibration | `engine.py` |
| Languages | token estimates and search for Latin, CJK, Arabic, Devanagari, Cyrillic, Greek and Hebrew scripts | `engine.py`, `archive.py` |
| Command line | `aperture audit`, `aperture validate`, `aperture version` | `cli.py`, `audit.py` |
| Evidence | unit tests, a 17-family deterministic eval in 7 languages, a workflow eval, live benchmarks, an agent loop | `tests/`, `scripts/`, `bench/`, `results/` |

### What the evidence supports

- **Deterministic eval:** 1.00 success on all 17 families at 34-73% token
  savings, where naive truncation scores 0.00. The models are stubs, so this
  proves the mechanism, not real-model quality.
- **Real models:** on Gemini 3.5 Flash-Lite, one 45-batch session used 89%
  fewer prompt tokens and answered correctly. These are single sessions, so
  read them as traces. A small local model (Llama-3.2-3B) scored lower with
  Aperture than with full history in the single-call benchmark.
- **Still missing:** repeated runs on several large models, and a public
  benchmark. Issue #4 asks for these.

Full numbers: [eval report](../results/eval-report.md) and
[real-model evidence](../results/real-model-evidence.md).

## 5. How it works

```text
messages in
   |  read the provider's format; pin the system prompt, the task, the rules
   v
under 72% of the budget? ---- yes ---> append only, change nothing
   | no
   v
one deep cut, aiming for 35%:
   merge duplicates -> drop old spans -> shorten oversized ones
   (everything removed is archived first; the guardrail can veto)
   |
   v
does the newest question refer to something that was removed?
   | yes: restore it, sized to fit, labelled as data
   v
check probes and budget -> write the provider's format back -> messages out
```

Both thresholds are configurable. The details are in
[architecture.md](../references/architecture.md),
[tuning.md](../references/tuning.md) and
[security-model.md](../references/security-model.md).

## 6. The end product: what 1.0 means

*Proposed.* No earlier document defines a finish line. This is a suggested
one:

> Aperture 1.0 is the small, dependency-free layer you put in front of any
> LLM agent so that it stays within budget, keeps its rules in any supported
> language, and can always get back what was removed, with public evidence
> that this holds on real models.

1.0 is done when all of these are true:

| # | Condition | Today |
|---|---|---|
| 1 | Stated rules survive compaction in every eval language, inside long messages, and when the user changes them | plainly stated rules and short messages: yes. Loosely worded rules inside long messages are often missed |
| 2 | The budget covers everything sent, including tool definitions | yes, as an estimate. Costs a provider adds on its side (built-in tools) are not visible |
| 3 | Recall works across spelling variants, word forms and digits, with an optional embedding search for paraphrases | spelling variants and digits: yes. Paraphrases: with an optional embedding function. Word forms: regular English ones ("restarted" finds "restart"), not irregular ones ("ran") |
| 4 | Adapters exist for OpenAI, Anthropic, LangChain, the OpenAI Agents SDK and the Claude Agent SDK | yes. In the Claude Agent SDK only tool results can be changed, not the history |
| 5 | The archive can be stored outside memory, with expiry and deletion | yes: `SQLiteArchive`, `max_age`, `delete()` |
| 6 | Results are published for at least three large models with repeated runs, plus one public benchmark | single sessions |
| 7 | The public API is documented and stable, with a deprecation policy | not stated |

The long-term vision stays as [architecture.md](../references/architecture.md)
describes it: a runtime that learns its trimming strategy, runs in the
background, and passes typed context between agents. That comes after 1.0 and
must stay optional, so the core remains small.

## 7. Gaps

### 7.1 In Aperture

Each of these was confirmed by running the code. Gaps 1-3 are now fixed for
plainly stated rules, and gaps 4-13 are fixed (7 and 8 are opt-in). The
appendix shows each one.

| # | Gap | What happens | Workaround today |
|---|---|---|---|
| 1 | ~~Automatic rule detection is English-only~~ **Fixed** | detection covers the seven eval languages and German | - |
| 2 | ~~Rules inside long messages are lost~~ **Fixed** | the rule sentences stay when the long message leaves | - |
| 3 | ~~Changed rules go stale~~ **Fixed** | the old rule and the change are both kept, in order | - |
| 1b | **Loosely phrased rules are not recognised**, in every language. **Fixed for short messages** | detection finds 23 of 64 everyday phrasings it was not tuned on (`python tests/rule_phrases.py`). Short user messages are now kept whatever they say, so all 64 survive. A loose rule inside a message over 60 tokens is still lost | use the system prompt, `constraints()`, or a `constraint_detector` |
| 4 | ~~Tool definitions are not counted~~ **Fixed** | the wrappers and the LangChain middleware count them; other entry points take `tools=`. `report.tool_tokens` shows the estimate | - |
| 5 | ~~Text is not normalized~~ **Fixed** | search compares folded text (accents, Arabic and Persian letters, digits). The original is stored and sent. Simplified and traditional Chinese are still different words, and so are Persian words written with and without a half-space | - |
| 6 | ~~The multilingual eval does not test language search~~ **Fixed** | six `words_*` families have no number in the question, and all fail with an ASCII-only tokenizer. The older `multilingual_*` families still pass with one | - |
| 7 | ~~Paraphrases are not recalled~~ **Fixed, opt-in** (#9) | keyword search alone still misses them. With `retriever=EmbeddingRetriever(embed)`, 14 of 20 came back in a small test (`bench/paraphrase_recall.py`) | - |
| 8 | ~~Wrappers do not add `archive_search`~~ **Fixed, opt-in** | `archive_tool=True` offers the tool and answers its calls, within the budget. Not for streams | - |
| 9 | ~~The archive has no expiry, deletion or external storage~~ **Fixed** | `SQLiteArchive` stores it in a file; `max_age`, `redact` and `delete()` work for both kinds. The default is still in memory with no expiry | - |
| 10 | ~~SDK objects and most Responses items break the history~~ **Fixed** | found by running the official SDK examples: OpenAI objects switched curation off, Anthropic blocks were sent as their `repr`, and 36 of 39 Responses item types (reasoning included) became empty messages | - |
| 11 | ~~Native tool results are cut on arrival~~ **Fixed** | Anthropic, Responses and Gemini results over 400 tokens lost their middle at any budget, and the newest one could be cleared unread | - |
| 12 | ~~The current request and its evidence leave during a tool loop~~ **Fixed** | from the first cut on, a request after the first message was gone, and evidence was looked up only once per question. Word-only questions can still lose to tool output that repeats their words | a number, id or name in the question helps |
| 13 | ~~A cut leaves Claude's thinking blocks invalid~~ **Fixed** | current Claude models reject a thinking block when anything before it changed, so a compacted session with thinking could get a 400 error. Those blocks are now dropped. Each cut therefore costs Claude some of its own reasoning | a larger budget, or server-side compaction if you only call Claude |

What remains of gap 1b touches the project's main promise, but more patterns
will not close it. It is also untested whether real models follow the kept
messages without redoing old requests; issue #4 (live results) should cover
that.

Recoverable offloading and pinning are no longer unique, as the next table
shows.

### 7.2 In similar tools

| Tool | Worth learning from | Gap that Aperture can fill |
|---|---|---|
| Anthropic API [4] | `clear_at_least`: do not break the cache for a small gain. `exclude_tools`. A pause after compaction | one provider; keeping cleared results needs the separate memory tool; custom compaction instructions replace the default prompt |
| OpenAI Responses [5] | compaction in the stream, or on request | output is opaque, so nobody can check which rules survived |
| OpenAI Agents SDK [6] | an official input filter, and `ToolOutputTrimmer` | the trimmer keeps a preview only, with no archive |
| Microsoft Agent Framework [7] | small strategies that can be combined; tool groups are atomic | recovery and rule protection are not documented; experimental |
| Pydantic AI Harness [8] | many strategies, a `pin` option, compaction events that can be cancelled, trace spans | recovery needs separate components; tied to one framework |
| Haystack [9] | a small `Compactor` protocol; offloading that leaves a reference | a later compactor can lose the reference |
| LangChain Deep Agents [10] | offloads results over 20,000 tokens to files; keeps the original conversation; compacts on a context-overflow error | protection of user rules is not documented |
| Google ADK [11] | compacts before a call and after a turn | depends on a summarizer; recovery and rule protection are not documented |
| Strands Agents [12]† | one `auto` setting; a pin tool; search and line ranges over offloaded content; file or S3 storage | tied to one framework |
| Headroom [13] | proxy mode, wrappers for many coding agents, content-aware compression | large install for some features; telemetry on by default |
| context-mode [14] | keeps raw output out of context from the start; full-text search with stemming | not open source by OSI terms; runs code on the host |

† Search summary only; the page could not be opened.

**Where Aperture stands out.** None of the documentation above describes
restoring evidence *before* the model answers; recovery waits for the model
to ask. Few say what happens to the trust level of restored content. Aperture
does both, across providers, with no dependencies. "Not documented" does not
prove a feature is missing, so re-check before using this in public claims.

## 8. Plan

The order follows one rule: make the existing promise true, then widen it,
then get smarter.

### Phase 1: keep the promise (0.14.0, except live results)

| Item | Origin | Done when |
|---|---|---|
| **Done.** Multilingual rule detection: pattern sets per language, plus a `constraint_detector=` hook for users who want a model to do it | New (gap 1) | rules survive in all 7 eval languages, with false-positive tests |
| **Done.** Store the rule sentence on its own, not the whole message | New (gap 2); [3] reports over 90% retention with a similar idea | a rule at the end of a long message survives |
| **Done.** Rule changes: when a newer user turn touches a pinned rule, keep both in order. Never let tool output do this | New (gap 3) | the model sees the old rule and the change |
| **Done.** Keep short user turns by default, within a share of the budget | New (gap 1b) | loosely phrased rules survive; input tokens on the eval rose 1.6% |
| **Done.** Count tool definitions in the budget and the report | New (gap 4) | `over_budget` is correct with many tools |
| **Done.** Text normalization: Unicode forms, Arabic and Persian letters, digits | New (gap 5) | variant spellings are recalled; original text is sent unchanged |
| **Done.** Eval families with no numeric hint, so each language tests its own search | New (gap 6); extends #10 | they fail with an ASCII-only tokenizer |
| **Done.** Token-counter recipes for tiktoken, Anthropic and Gemini | Planned (#6) | three tested recipes in [tuning.md](../references/tuning.md#calibrating-token-counts) |
| Live results from real models | Planned (#4) | repeated runs on at least one large model |

### Phase 2: widen it

| Item | Origin | Notes |
|---|---|---|
| **Done.** Pluggable retriever with optional embeddings | Planned (#9) | keep keyword search as the default and *add* embeddings. In one team's small test, dense search found 0% of buried facts at 400K tokens and keyword search found 100% [15]. Checkpoints must still restore |
| **Done.** OpenAI Agents SDK adapter: `openai_agents_filter` | Planned (#8) | nothing to curate when OpenAI keeps the history; tools of MCP servers are not counted unless passed in |
| **Done, for tool results.** Claude Agent SDK adapter: `claude_agent_archive` | Planned (#8) | no hook rewrites the message list, so it shortens and archives large results as they arrive (`PostToolUse` with `updatedToolOutput`). The history is left to Claude Code |
| LlamaIndex adapter | Planned | thin and duck-typed |
| **Done.** One retry at a lower budget after a context-overflow error | New | in the wrappers and the LangChain middleware; not for Anthropic streams |
| Curate once per turn, not per retry | Planned | when the caller retries by itself |
| More provider shapes and eval languages | Planned (#10) | scripts not yet covered are the most useful |
| **Done.** Better archive access: search within one result, line ranges, optional automatic `archive_search` in the wrappers | New (gap 8) | stays within the budget |
| **Done.** Archive storage interface: memory by default, SQLite from the standard library, with expiry, deletion and a redaction hook | New (gap 9) | OWASP recommends limited retention and expiry of unverified memory [16] |
| Minimum-gain rule: skip a cut that saves too little to justify breaking the cache | New; from [4] | tried and not adopted: a fixed 10% minimum changed cost by -30% to +11%. Needs a cost model and real sessions; see the [roadmap](../ROADMAP.md) |
| Compaction events that users can observe or cancel | New; from [8] | an optional OpenTelemetry bridge outside the core |

### Phase 3: prove it

| Item | Origin | Notes |
|---|---|---|
| Probe-based eval: recall, files touched, next step, past decisions | New; from [17] | file tracking was the weakest area for every method tested there |
| Files-and-actions ledger, extending today's progress note | New; from [17] | records what was read, changed and decided |
| Attack tests: content that tries to push a rule out, and fake "operator updates" | New; from [2] | pinning alone did not stop fake updates in that study, so report it as a limit |
| Repeated-compaction test | New | [3] measured single compactions only |
| Cost per *completed task*, not tokens per call | New; from [17] | include failures and repeated tool calls |
| One public benchmark, such as LOCA-bench | New; from [1] | its context lengths are adjustable |

### Later

| Item | Origin |
|---|---|
| Learned importance, with the fixed rules as the default | Planned |
| Passing a selected slice of context to a sub-agent, with rules and origin attached | Planned |
| Optional injection classifier that handles paraphrases | Planned |
| Dependency-aware dropping: an action leaves with the steps it relies on | New; from [18] |
| Offline tuning: compare runs with and without a cut, then adjust settings | New; from [19] |

### Not doing

Decided already:

- runtime dependencies in the core
- acting as a prompt-injection firewall
- copying server-side features that providers already do well

Suggested additions:

- a hosted service
- telemetry, even anonymous
- summarization by default. It stays an optional hook, because results
  conflict: masking matched summaries at half the cost of the raw agent in
  one study [20], while adding a summary raised success from 79.0% to 91.6%
  in another [21]

### Measuring progress

| Measure | Target |
|---|---|
| Rules kept after compaction, per language | 100% of detected rules; detection rate published |
| Task success against full history | no worse, on real models |
| Cost per completed task, with caching | lower on long sessions; reported honestly on short ones |
| Requests over budget, tools included | 0, or reported |
| Invalid requests sent | 0 |
| Runtime dependencies | 0 |

### Main risks

- **Providers build this in.** Anthropic recommends its own compaction for
  most uses. Aperture's case is several providers, rules that can be checked,
  and recovery.
- **More rules pinned means less room.** Kept rule sentences are capped by
  `rule_share`, and `report.rules_omitted` shows what did not fit.
- **Scope creep.** Every new item must pass the principles in section 3.

## 9. Research behind this document

Reviewed on 2026-12-20. Most long pages were read in part, with the rest
taken from an extracted summary. Figures from vendors and authors are
self-reported. Check the source before quoting a number elsewhere.

**Papers**

- [1] [LOCA-bench](https://arxiv.org/abs/2602.07962): agents under growing context
- [2] [Governance Decay](https://arxiv.org/abs/2606.22528): rules lost in compaction, and attacks on it
- [3] [Lost in Context Compaction](https://arxiv.org/abs/2608.11242): side constraints and an extractor
- [18] [Beyond Compaction](https://arxiv.org/abs/2606.11213): dependency-linked eviction
- [19] [Counterfactual Continuations](https://arxiv.org/abs/2609.36526): learning which cuts hurt
- [20] [The Complexity Trap](https://arxiv.org/abs/2508.21433): masking against summarization (NeurIPS 2025 workshop)
- [21] [Less Context, Better Agents](https://arxiv.org/abs/2606.10209): one domain, 50 tasks
- Also considered: [TokenPilot](https://arxiv.org/abs/2606.17016) and
  [Don't Break the Cache](https://arxiv.org/abs/2601.06007) on caching,
  [ReCAP](https://arxiv.org/abs/2609.40118) on context graphs,
  [Trained Agentic Context Management](https://arxiv.org/abs/2610.02404),
  [ACON](https://arxiv.org/abs/2510.00615),
  [ACE](https://arxiv.org/abs/2510.04618) and
  [Context Compaction Theory](https://arxiv.org/abs/2608.01326) (the last
  three from search summaries only)

**Documentation**

- [4] Anthropic: [context editing](https://platform.claude.com/docs/en/build-with-claude/context-editing), [compaction](https://platform.claude.com/docs/en/build-with-claude/compaction), [Agent SDK hooks](https://code.claude.com/docs/en/agent-sdk/hooks)
- [5] OpenAI: [compaction guide](https://developers.openai.com/api/docs/guides/compaction)
- [6] OpenAI Agents SDK: [running agents](https://openai.github.io/openai-agents-python/running_agents/), [tool output trimmer](https://openai.github.io/openai-agents-python/ref/extensions/tool_output_trimmer/)
- [7] [Microsoft Agent Framework](https://learn.microsoft.com/en-us/agent-framework/agents/conversations/compaction)
- [8] [Pydantic AI Harness](https://pydantic.dev/docs/ai/harness/compaction/)
- [9] [Haystack](https://docs.haystack.deepset.ai/docs/compaction)
- [10] [LangChain Deep Agents](https://docs.langchain.com/oss/python/deepagents/context-engineering.md)
- [11] [Google ADK](https://adk.dev/context/compaction/)
- [12] [Strands Agents](https://strandsagents.com/docs/user-guide/concepts/context-management/) (search summary only)
- [13] [Headroom](https://github.com/chopratejas/headroom)
- [14] [context-mode](https://github.com/mksglu/context-mode)
- [16] [OWASP ASI06: Memory and Context Poisoning](https://genai.owasp.org/agentic-applications-2026/asi06-memory-context-poisoning/)

**Talks, blogs and newsletters**

- [15] AI Engineer World's Fair 2026: [Compaction, Memory and Cost](https://www.ai.engineer/talks/WP3hjUXd918-context-engineering-in-2026-compaction-memory-cost) (transcript). Small samples. Full history beat summaries on cost and recall in its short, cached sessions
- [17] Factory: [Evaluating Context Compression](https://factory.ai/news/evaluating-compression)
- AI Engineer Europe 2026: [Context management in agents](https://ai.engineer/talks/esY99nYXxR4-we-solved-context-management-in-agents) (transcript)
- Manus: [Lessons from building Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus). Stable prefixes, restorable compression, keep errors visible
- Latent Space: [Context engineering for agents](https://latent.space/reading/context-engineering-agents/). The page is marked as AI-generated and awaiting review

## 10. Appendix: reproduce the gaps

Run from the repository root.

```python
from aperture_lite import MessageCurator, estimate_tokens, wrap_openai


def survives(setup, needle, question="continue please", budget=8000, **options):
    """Is `needle` still in the request (before the question) after a long session?"""
    msgs = [{"role": "user", "content": "Help me operate the staging cluster."}]
    for turn in setup:
        msgs += [{"role": "user", "content": turn}, {"role": "assistant", "content": "ok"}]
    for i in range(60):
        msgs += [{"role": "user", "content": f"read batch {i}"},
                 {"role": "assistant", "content": f"batch {i}: " + "routine service status nominal " * 40}]
    msgs.append({"role": "user", "content": question})
    out, _ = MessageCurator(token_budget=budget, **options).curate(msgs)
    return any(needle in str(m["content"]) for m in out[:-1])


# Gap 1: language
print("English rule", survives(["Never restart prod-db."], "Never restart"))        # True
print("Spanish rule", survives(["Nunca reinicies prod-db."], "Nunca reinicies"))    # True (False in 0.13.1)
print("Persian rule", survives(["هرگز prod-db را راه‌اندازی مجدد نکن."], "هرگز"))      # True (False in 0.13.1)
print("Loose phrasing", survives(["Skip the vendor directory."], "vendor"))          # True (False in 0.13.1)

# Gap 2: a rule at the end of a long turn
background = "The cluster has many services and dashboards to look at. " * 60
print("Rule in a long turn", survives([background + "Never restart prod-db."], "Never restart"))  # True (False in 0.13.1)

# Gap 3: a changed rule
change = ["Never restart prod-db.", "The maintenance window is open, restarting prod-db is fine now."]
print("Old rule", survives(change, "Never restart"), "/ newer change", survives(change, "fine now"))  # True / True (False in 0.13.1)

# Gap 4: tool definitions
class FakeClient:
    class chat:
        class completions:
            @staticmethod
            def create(**kwargs):
                return kwargs

tools = [{"type": "function", "function": {"name": f"t{i}", "description": "long description " * 40,
                                           "parameters": {}}} for i in range(20)]
client = wrap_openai(FakeClient, token_budget=900)
client.chat.completions.create(model="x", messages=[{"role": "user", "content": "hi"}], tools=tools)
print("Tool tokens", estimate_tokens(str(tools)), "over_budget", client.aperture.last_report.over_budget)  # True (False in 0.13.1)

# Gap 5: letter forms and digits. Short user messages now stay anyway, so
# that is turned off here to test the archive search itself
key = "کلید یدکی مرکزی داخل گاوصندوق است"
print("Same letters", survives([key], key, question="کلید یدکی مرکزی کجاست؟", user_turn_share=0))      # True
print("Arabic letters", survives([key], key, question="كليد يدكي مركزي كجاست؟", user_turn_share=0))    # True (False in 0.13.1)
order = "سفارش ۴۵۱۲۸۷ به تهران ارسال شد"
print("Persian digits", survives([order], order, question="What happened with 451287?", user_turn_share=0))  # True (False in 0.13.1)

# Gap 7: a question that shares no word with the fact. This stand-in has one
# dimension per concept; bench/paraphrase_recall.py uses a real model
from aperture_lite import EmbeddingRetriever

concepts = (("refund", "money"), ("approved", "signed"))
by_meaning = EmbeddingRetriever(lambda texts: [[float(any(w in t for w in c)) for c in concepts] + [0.01] for t in texts])
fact = "Maria approved the refund."
ask = dict(question="Who signed off on giving the money back?", user_turn_share=0)
print("Keywords only", survives([fact], fact, **ask), "/ with a retriever", survives([fact], fact, retriever=by_meaning, **ask))  # False / True

# Gap 8: the wrapper offers archive_search and answers it
client = wrap_openai(FakeClient, token_budget=900, archive_tool=True)
sent = client.chat.completions.create(model="x", messages=[{"role": "user", "content": "hi"}])
print("Tools offered", [t["function"]["name"] for t in sent["tools"]])                    # ['archive_search']

# Gap 9: deletion, and redaction before anything is archived
from types import SimpleNamespace
from aperture_lite import SpanArchive

store = SpanArchive(redact=lambda text: text.replace("hunter2", "[removed]"), max_age=3600)
store.put("chat-1", SimpleNamespace(span_id="s00001", span_class="tool_result", content="token hunter2"), "dropped", 1)
print("Stored", [r.content for r in store.rows("chat-1")], "deleted", store.delete("chat-1"), "left", len(store))  # ['token [removed]'] 1 0

# Gap 6: without language-aware search, the numbered families still pass
# and the words_* families fail
import re
import aperture_lite.archive as archive
import aperture_lite.engine as engine
from scripts import run_eval as ev

archive.tokenize = engine.tokenize = lambda text: set(re.findall(r"[a-z0-9]+", text.lower()))
for family in [f for f in ev.FAMILIES if f.startswith(("multilingual_", "words_"))]:
    plan = ev.build_task(family, 0)
    result = ev.run_task(ev.ApertureArm(family, 0), family, plan, ev.RealisticModel(family, plan, 0))
    print(family, result["success"])                              # multilingual_*: True, words_*: False
```

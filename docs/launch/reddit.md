# Reddit drafts

Post to one subreddit per day and adapt the first paragraph to each.
Check each subreddit's self-promotion rules first. Lead with the problem
and the findings, not the library.

---

## r/LocalLLaMA

**Title:** Long agent sessions on small-context local models: what I measured about truncation vs masking vs curation (MIT tool + benchmark script)

Running agents on local models means you hit the context limit fast, and
the default fix of dropping old messages fails in a sneaky way: the model
doesn't say "I don't know", it invents the fact you truncated.

I built an open-source curator (pure-Python stdlib, no deps) and a
benchmark that runs the same tasks under four policies against any
OpenAI-compatible endpoint, **including Ollama**:

```
python bench/live_bench.py --provider openai --base-url http://localhost:11434/v1 \
    --model llama3.1 --api-key-env NONE --yes
```

[TODO: your local-model results table]

What separates the policies:

- Naive truncation loses the task statement and early facts.
- Observation masking keeps every turn but fails when the answer lives in
  an old tool output (it scores 0 on that task family in my eval).
- Curation pins constraints, archives what it drops and re-admits evidence
  before the answer.

Repo: https://github.com/SaqibMehdi123/aperture-context-engineering. I'd
love numbers from models and quantizations I haven't tried; there's an
issue template for sharing them.

---

## r/LangChain / r/AI_Agents

**Title:** trim_messages silently deletes your agent's constraints. Here's a drop-in that pins them and recalls dropped evidence (MIT)

[Same structure. Show `wrap_openai(client)` and `MessageCurator`, and link
the comparison table in the README. Ask: "Would a LangGraph
`pre_model_hook` adapter be useful? It's on the roadmap, and PRs are
welcome."]

---

## r/ClaudeAI

**Title:** Free Claude Code plugin + library for managing long-session context (keeps constraints, archives what it drops)

```
/plugin marketplace add SaqibMehdi123/aperture-context-engineering
/plugin install aperture-context-engineering@aperture-context
```

The skill teaches Claude a context-management playbook for long sessions,
and helps it integrate the runtime into your own agent code
(`wrap_anthropic(client)`: `system=` and `cache_control` are passed through
untouched). [TODO: one-paragraph honest comparison with Anthropic's
server-side context editing, from the README.]

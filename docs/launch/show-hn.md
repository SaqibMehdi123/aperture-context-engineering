# Show HN draft

**Title** (80 chars max):

Show HN: Aperture – keep agent context small without losing the task (MIT, no deps)

**URL:** https://github.com/SaqibMehdi123/aperture-context-engineering

**First comment** (post right after submitting):

---

Hi HN. Aperture is a context curator for LLM agent loops. You put it in
front of your model call with `wrap_openai(client)` or
`wrap_anthropic(client)`, or call `MessageCurator.curate(messages)`, and it
keeps the request under a token budget.

The problem: "drop the oldest messages" breaks agents in two ways. It
deletes the task statement or a constraint ("never touch prod"), and it
deletes an early fact the model later needs. Models don't say "I don't
know" in that situation; they make up a plausible answer. In my tests, the
usual alternatives, truncation and observation masking, each fail a
different class of task.

What it does differently:

- It pins the task and constraint-like user turns.
- It clears old tool results in place, so tool_use/tool_result pairing
  stays valid on strict APIs.
- It archives everything it drops in a small lexical index and re-admits
  evidence when a later question references it. The model also gets an
  `archive_search` tool.
- It stays append-only between compactions, so the prompt cache keeps
  hitting.

It's pure-stdlib Python and accepts and returns OpenAI, Anthropic, Gemini,
Bedrock and Ollama message shapes.

Honest bits:

- The bundled eval uses deterministic stub models: it proves the
  mechanisms, not real-model quality. There's a live benchmark script
  (`bench/live_bench.py`) that reports provider-billed tokens.
  [TODO: one live result here.] I'd love results from models I don't have
  access to.
- Archive search is lexical, so paraphrases without a shared rare word
  won't trigger recall.
- If you only use Claude and only need old tool results cleared,
  Anthropic's server-side context editing is simpler. The README has a
  comparison.

The most interesting thing I found while building it was a security bug in
my own recall feature: recalled tool output came back as the user's newest
message, with its injection taint stripped. Write-up: [TODO link].

Happy to answer anything about the design.

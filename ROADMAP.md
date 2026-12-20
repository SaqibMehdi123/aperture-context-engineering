# Roadmap

Direction, not promises. Each item notes what kind of help it needs.
Items marked **good first issue** are scoped for a first PR.

The reasons, and what is already done, are in
[docs/PROJECT.md](docs/PROJECT.md).

## Now

- **Live results from real models** ([#4](https://github.com/SaqibMehdi123/aperture-context-engineering/issues/4),
  good first issue). Run `bench/live_bench.py` against any model you have
  access to and share the table. The open questions: do models follow rules
  that were kept from old messages without redoing old requests, and do long
  Claude sessions with thinking run without errors?
- **Try the agent SDK adapters in a live session**
  ([#8](https://github.com/SaqibMehdi123/aperture-context-engineering/issues/8)).
  `openai_agents_filter` and `claude_agent_archive` are tested with the real
  SDKs, but with scripted models.

## Next

- **One retry after a context-overflow error,** at a lower budget.
- **LlamaIndex chat memory,** as a thin adapter with a fake-framework test.
- **More languages in the eval**
  ([#10](https://github.com/SaqibMehdi123/aperture-context-engineering/issues/10),
  good first issue): add a filler pool and a task variant for your language.

## Later

- **A minimum gain per cut,** to skip cuts that save too little to justify
  breaking the prompt cache or Claude's thinking. A fixed minimum of 10% of
  the budget was tried in December 2026 on synthetic sessions: it changed
  cache-priced cost by -30% to +11% depending on where the pinned content
  sits, so it needs a cost model and real sessions first. That work found and
  fixed a worse problem: new tool results dropped before the model read them.
- **Harder evidence:** a public benchmark, repeated compactions, attacks that
  try to push a rule out, and cost per completed task.
- **Learned salience.** Use model-reported citations or attention proxies
  to re-rank spans, keeping the deterministic default.
- **Multi-agent handoff.** Hand a sub-agent a curated slice of the parent
  context, with provenance.
- **A paraphrase-robust injection classifier,** optional and pluggable.
  The README will keep saying taint marking is not a prompt-injection
  defense.

## Non-goals

- Runtime dependencies in the core package.
- Being a prompt-injection firewall.
- Server-side features that providers already do well. Use Anthropic's
  `clear_tool_uses` and compaction where they fit; see the comparison in
  the README.

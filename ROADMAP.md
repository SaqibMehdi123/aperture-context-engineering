# Roadmap

Direction, not promises. Each item notes what kind of help it needs.
Items marked **good first issue** are scoped for a first PR.

## Now (0.10.x)

- **Live results from real models** (good first issue). Run
  `bench/live_bench.py` against any model you have access to and share the
  table. We want small, large, local (Ollama/vLLM) and non-English-tuned
  models.
- **PyPI release** of `aperture-lite`, with trusted publishing from CI.
- **Calibrated token counting recipes** (good first issue). Short docs
  showing `calibrate_token_counter` with `tiktoken`, Anthropic
  `count_tokens` and Gemini `count_tokens`.

## Next (0.11)

- **Pluggable retriever for the drop archive.** The default stays lexical
  BM25-style with no dependencies. Add an optional embedding backend behind
  a small protocol, so `search_archive` can find paraphrases.
- **Framework middleware**, each a thin, duck-typed adapter with a test that
  uses a fake framework object:
  - LangGraph (`pre_model_hook` / message reducer)
  - OpenAI Agents SDK (input filter)
  - Claude Agent SDK
  - LlamaIndex chat memory
- **Streaming-aware `MessageCurator`.** Curate once per turn, not per
  retry.
- **More provider shapes:** Mistral tool calls are covered
  (`tests/test_mistral.py`, #13); Cohere v2 is next (good first issue #17).
- **Budget-aware re-admission (#16).** Re-admit an excerpt that fits the
  room left instead of the whole archived span.

## Later

- **Learned salience.** Use model-reported citations or attention proxies
  to re-rank spans, keeping the deterministic default.
- **Multi-agent handoff.** Hand a sub-agent a curated slice of the parent
  context, with provenance.
- **A paraphrase-robust injection classifier,** optional and pluggable.
  The README will keep saying taint marking is not a prompt-injection
  defense.
- **More languages in the eval** (good first issue: add a filler pool and
  a task variant for your language).

## Non-goals

- Runtime dependencies in the core package.
- Being a prompt-injection firewall.
- Server-side features that providers already do well. Use Anthropic's
  `clear_tool_uses` and compaction where they fit; see the comparison in
  the README.

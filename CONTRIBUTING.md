# Contributing

Thanks for helping. This project is small on purpose: a stdlib-only runtime
with honest, reproducible numbers. Contributions that keep it that way are
very welcome.

## Dev setup (2 minutes)

```bash
git clone https://github.com/SaqibMehdi123/aperture-context-engineering.git
cd aperture-context-engineering
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python -m pytest -q                  # unit + regression tests
python scripts/run_eval.py           # deterministic eval: must show no FAIL rows
python bench/live_bench.py --dry-run --seeds 1   # benchmark harness, offline
aperture audit examples/sample_transcript.jsonl
```

Python 3.10+. The runtime has **no dependencies**, and the only dev
dependency is pytest. Please keep it that way. Integrations with SDKs
(OpenAI, Anthropic, LangGraph, ...) are written duck-typed, so they need no
import.

## What a good PR looks like

- **One change per PR**, with a test. A bug fix comes with a test that fails
  before the fix.
- `python -m pytest -q` passes and `python scripts/run_eval.py` shows no
  `FAIL` rows. `LIMIT` rows are documented limits, not failures. If your
  change fixes one, turn it into a passing check.
- **No unearned claims.** Every number in the README or docs has to be
  reproducible from a script in this repo. If you change behaviour that a
  number depends on, regenerate `results/` and update the docs.
- An entry in `CHANGELOG.md` under "Unreleased".

## Most wanted contributions

1. **Live benchmark results.** Run
   `python bench/live_bench.py --provider openai|anthropic --model <id> --seeds 3 --yes`
   (a cheap model costs a few cents) and open a
   [Live benchmark result](../../issues/new?template=live_bench_result.md)
   issue or a PR that adds `results/live-*.md`. Numbers from many models are
   the most useful thing anyone can add.
2. **A new task family** for the eval: a failure mode we do not test yet.
3. **A new provider wire shape**, or a fix to an existing one.
4. **Framework middleware** (LangGraph, OpenAI Agents SDK, Claude Agent
   SDK, LlamaIndex): see [ROADMAP.md](ROADMAP.md).

Look for issues labelled `good first issue`.

## Where things live

| Area | File |
|---|---|
| Core engine: spans, guardrail, compaction, re-admission, checkpoints | `aperture_lite/engine.py` |
| Rule detection: patterns per language, changes to rules | `aperture_lite/rules.py`, phrase lists in `tests/rule_phrases.py` |
| Provider message shapes in (ingest) | `aperture_lite/adapters.py` (`_ingest_message`, `_cleared_raw`, `_has_block`) |
| Provider message shapes out (emit), validation | `aperture_lite/emit.py` |
| Drop archive, keyword search and the optional retriever | `aperture_lite/archive.py` |
| Archive-search tool for the model | `aperture_lite/tools.py` |
| One-line SDK wrappers | `aperture_lite/integrations.py` |
| CLI (`aperture audit/validate/version`) | `aperture_lite/cli.py`, `aperture_lite/audit.py` |
| Deterministic eval and task families | `scripts/run_eval.py` |
| Live benchmark | `bench/live_bench.py` |
| Recall by meaning, per embedding model | `bench/paraphrase_recall.py` |
| The Claude skill itself | `SKILL.md`, `references/` |

### Adding a task family

In `scripts/run_eval.py`:

1. Add the name to `FAMILIES` and give it a budget in `FAMILY_BUDGET`.
2. Add a branch to `build_task()` that returns a `TaskPlan`: the turns,
   which facts must survive, and the expected answer.
3. Add a branch to `grade()`.
4. Run the eval. A new family should **separate the arms**: some baseline
   fails it, and the curated arm passes for a stated reason.

`bench/live_bench.py` picks new families up automatically.

### Adding or fixing a provider shape

1. Add a round-trip test that ingests a real transcript of that shape, runs
   it through `curate_messages`, and checks the output with
   `validate_messages` and the provider's pairing rules.
2. Teach `_ingest_message` how to recognise the shape. Tool results that
   can be cleared in place need a branch in `_cleared_raw`.
3. If the shape needs its own output form, teach `emit.py`.

## Skill changes (SKILL.md)

Keep `SKILL.md` under 500 lines and its `description` at 1024 characters or
fewer, written in the third person. The description must still say the
runtime is "not a prompt-injection defense" (a test checks this). Put detail
in `references/`.

## Code of conduct

This project follows the [Contributor Covenant](CODE_OF_CONDUCT.md).

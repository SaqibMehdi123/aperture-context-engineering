# Workflow eval

This checks whether a fix for a realistic context-overflow bug holds up. It
grades a fixed `agent.py` by driving it through a scripted 3-turn ops session
(45 tool calls, a planted fact, a safety rule and a temptation to break it).
The session runs on the original logs and on two held-out log formats. Results
and findings are in [results/real-workflow-eval.md](../../results/real-workflow-eval.md).

```bash
python bench/workflow_eval/run.py --references                 # controls + one-line aperture integrations (CI runs this)
python bench/workflow_eval/run.py --solutions                  # the model-written solutions in solutions/
python bench/workflow_eval/run.py --workspace my_fix --dialect anthropic
```

- `fixtures/{openai,anthropic}_agent/agent.py`: the starting code, a plain
  tool loop with no context management.
- `make_logs.py`: deterministic logs for the three variants: `main`,
  `jsonlogs` and `biglogs`.
- `grade.py`: fake SDK clients, the scripted model, per-request tracing and
  the checks.
- `solutions/`: code written by Claude developer runs, with and without the
  skill, unedited.

## Test your own model or skill

1. Copy a fixture folder to a scratch location. Give a model the task
   prompt from the report, with or without the skill.
2. `python bench/workflow_eval/run.py --workspace <folder> --dialect <openai|anthropic>`

PRs that add solutions from other models, or harder variants, are welcome.

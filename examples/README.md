# Examples

`sample_transcript.jsonl` is a realistic agent session: a task, a constraint,
bulky tool logs and a late question.

```bash
aperture audit examples/sample_transcript.jsonl --budget 1500
aperture validate examples/sample_transcript.jsonl
```

`validate` reports this file as **INVALID** (`tool_missing_call_id`), and
that is intentional. Its tool messages have no `tool_call_id`, which is a
common problem in transcripts exported from hand-rolled loops, so the audit's
"orphaned tool messages" health check has something real to flag. Curation
handles such transcripts by demoting the orphans to labelled user turns.
A strict endpoint would reject the raw file.

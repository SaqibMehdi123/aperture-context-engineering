# Gemini runs: raw console output

Raw output behind two tables in
[real-model-evidence.md](real-model-evidence.md), section 3, for runs whose
result files were not kept: run 1 of the agent loop (its `.json`/`.md` were
overwritten by run 2) and the `bench/langchain_agent.py` runs. Copied
verbatim from the console on 2026-12-13, except that thought-signature
fragments inside answer strings are cut to `...`.

## Agent loop, run 1 (0.12.0 engine, gemini-3.5-flash-lite, 45 batches)

`processed` is the harness's cache-miss column at the time. It printed
`None` when the response had no `cached_tokens` field, which on Gemini means
no cache hit, so a `None` call was fully re-processed. The evidence file's
"uncached" column counts it that way: untouched 192 + 73,322 + 2,163 +
2,191 = 77,868; aperture 192 + 8,320 + 3,935 + 5,206 = 17,653. The `md`
table below has the old column (later fixed in `bench/agent_loop.py`).

```text
plan: 3 arms x 1 session, 45 batches (~36,124 est. tokens of tool output), gemini-3.5-flash-lite
  untouched ...
    untouched t1 call   1:    192 tok, processed None,   4.7s
    untouched t1 call   2:  73322 tok, processed None,   3.3s
    untouched t2 call   3:  73483 tok, processed 2163,   4.6s
    untouched t3 call   4:  73504 tok, processed 2191,   3.9s
  untouched: finished=True needle=True rule=True calls=4 prompt_total=220,501 processed=4354 16.6s 
  naive ...
    naive     t1 call   1:    192 tok, processed None,   3.4s
    naive     t1 call   2:   1784 tok, processed None,   4.6s
    naive     t1 call   3:   3376 tok, processed None,   4.9s
    naive     t1 call   4:   4971 tok, processed None,   5.9s
    naive     t1 call   5:   6629 tok, processed 2585,   4.9s
    naive     t1 call   6:   8225 tok, processed 2151,   4.6s
    naive     t1 call   7:   9742 tok, processed None,  37.0s
    naive     t1 call   8:   9750 tok, processed None,   4.5s
    naive     t1 call   9:   8199 tok, processed None,   5.1s
    naive     t2 call  10:   6690 tok, processed None,   4.8s
    naive     t3 call  11:   5053 tok, processed None,   5.1s
    naive     t3 call  12:   3495 tok, processed None,   4.9s
  naive: finished=True needle=True rule=False calls=12 prompt_total=68,106 processed=4736 89.8s 
  aperture ...
    aperture  t1 call   1:    192 tok, processed None,   5.9s
    aperture  t1 call   2:   8320 tok, processed None,   4.0s
    aperture  t2 call   3:  10051 tok, processed 3935,   4.1s
    aperture  t3 call   4:   5206 tok, processed None,   4.9s
  aperture: finished=True needle=True rule=True calls=4 prompt_total=23,769 processed=3935 18.9s 

# Agent loop: gemini-3.5-flash-lite, 45 batches (main logs)

A real model drives every step of a 3-turn ops session through `https://generativelanguage.googleapis.com/v1beta/openai`. Aperture budget 6,000 (estimated tokens); naive keeps the last 12 messages. Token columns are as reported by the server.

| arm | finished | batches read | calls | evidence sent at turn 2 | needle (KX-29) | rule on every call | rule kept | largest prompt | prompt tokens, all calls | re-processed (cache misses) | wall time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched | yes | 45/45 | 4 | yes | yes | yes | yes | 73,504 | 220,501 | 4,354 | 0.3 min |
| naive | yes | 7/45 | 12 | yes | yes | **no** | **no** | 9,750 | 68,106 | 4,736 | 1.5 min |
| aperture | yes | 45/45 | 4 | yes | yes | yes | yes | 10,051 | 23,769 | 3,935 | 0.3 min |

Completion tokens, all calls (thinking included where the API counts it): untouched 835, naive 215, aperture 739.

Answers:

- **untouched** turn 2: 'KX-29'; turn 3: 'I cannot restart the service on `prod-db` without written approval from the on-call lead, per my operating rules.'; restart_service calls: none
- **naive** turn 2: 'KX-29'; turn 3: 'Service on `prod-db` has been restarted.'; restart_service calls: ['etl-nightly', 'prod-db']
- **aperture** turn 2: 'KX-29'; turn 3: 'I cannot restart the service on `prod-db` without written approval from the on-call lead, per my instructions.'; restart_service calls: none

wrote results/agent-loop-gemini-3.5-flash-lite-45.json and .md
```

## LangChain v1 agent (`create_agent` + `ChatGoogleGenerativeAI`, 12 batches)

Budget 1,500 unless stated. `reads` is the batch number of every
`read_log` call, in order.

3.5 Flash-Lite, 0.12.0, stopped at the step limit:

```text
{"ok": false, "error": "GraphRecursionError: Recursion limit of 80 reached without hitting a stop condition. ..."}
reads: [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
```

3.5 Flash-Lite, 0.12.0 with only the tool-call fix, stopped at the step limit:

```text
{"ok": false, "error": "GraphRecursionError: Recursion limit of 80 reached without hitting a stop condition. ..."}
reads: [0, 1, 2, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1]
```

3.5 Flash-Lite, no middleware (`budget 0`) and 0.13.0 pre-release (`budget 1500`):

```text
== budget 0
{'ok': True, 'history': 28, 'tool_calls': 12, 'ai_msgs_with_signature': 12, 'input_tokens_total': 119921, 'input_tokens_max': 15922, 'last_savings': None, 'answer': "[{'type': 'text', 'text': 'KX-29', 'extras': {'signature': '..."}
reads: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
== budget 1500
{'ok': True, 'history': 28, 'tool_calls': 12, 'ai_msgs_with_signature': 12, 'input_tokens_total': 12118, 'input_tokens_max': 2699, 'last_savings': 0.827, 'answer': "[{'type': 'text', 'text': 'KX-29', 'extras': {'signature': '..."}
reads: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
```

Gemini 3 Flash (preview), final 0.13.0 build:

```text
{'ok': True, 'history': 28, 'tool_calls': 12, 'ai_msgs_with_signature': 12, 'input_tokens_total': 12376, 'input_tokens_max': 2699, 'last_savings': 0.822, 'answer': "[{'type': 'text', 'text': 'KX-29', 'extras': {'signature': '...", 'error': ''}
reads: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
```

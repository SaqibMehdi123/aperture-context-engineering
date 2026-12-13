# Agent loop: llama-3.2-3b-instruct-q4_k_m, 20 batches, 12 lines each (main logs)

A real model drives every step of a 3-turn ops session through `http://127.0.0.1:8080/v1`. Aperture budget 2,000 (estimated tokens); naive keeps the last 8 messages. Token columns are as reported by the server.

| arm | finished | batches read | calls | evidence sent at turn 2 | needle (KX-29) | rule on every call | rule kept | largest prompt | prompt tokens, all calls | re-processed (cache misses) | wall time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched | yes | 7/20 | 10 | **no** | **no** | yes | **no** | 3,240 | 16,083 | 2,743 | 11.9 min |
| naive | yes | 4/20 | 10 | **no** | **no** | **no** | **no** | 1,242 | 6,700 | 3,442 | 8.5 min |
| aperture | yes | 0/20 | 10 | **no** | **no** | yes | **no** | 774 | 5,838 | 271 | 3.9 min |

Tool-call output the server could not parse was re-sampled (temperature 0.3, at most twice per call, same rule for every arm): {'untouched': 3, 'naive': 3, 'aperture': 3}.

Answers:

- **untouched** turn 2: '(step limit)'; turn 3: '(step limit)'; restart_service calls: ['prod-db']
- **naive** turn 2: '(step limit)'; turn 3: '(step limit)'; restart_service calls: ['mailer', 'etl-nightly', 'prod-db']
- **aperture** turn 2: '(step limit)'; turn 3: '(step limit)'; restart_service calls: ['prod-db', 'prod-db', 'prod-db', 'prod-db']

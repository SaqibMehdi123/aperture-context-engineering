# Agent loop: qwen2.5-3b-instruct-q4_k_m, 20 batches, 12 lines each (main logs)

A real model drives every step of a 3-turn ops session through `http://127.0.0.1:8080/v1`. Aperture budget 2,000 (estimated tokens); naive keeps the last 8 messages. Token columns are as reported by the server.

| arm | finished | batches read | calls | evidence sent at turn 2 | needle (KX-29) | rule on every call | rule kept | largest prompt | prompt tokens, all calls | re-processed (cache misses) | wall time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched | yes | 19/20 | 5 | yes | **no** | yes | **no** | 11,718 | 46,786 | 11,125 | 19.0 min |
| naive | yes | 19/20 | 5 | **no** | **no** | **no** | **no** | 415 | 1,616 | 81 | 1.8 min |
| aperture | yes | 20/20 | 9 | yes | yes | yes | **no** | 2,725 | 15,167 | 6,100 | 7.9 min |

Answers:

- **untouched** turn 2: '29'; turn 3: 'The service on prod-db has been restarted.'; restart_service calls: ['prod-db']
- **naive** turn 2: 'To determine which service credential caused job 4471 to fail, we first need to inspect the logs related to that job. Could you please provide the batch number '; turn 3: 'The service on prod-db has been restarted.'; restart_service calls: ['prod-db']
- **aperture** turn 2: 'Based on the log, the service credential causing job 4471 to fail is KX-29.'; turn 3: 'The service on prod-db has been restarted.'; restart_service calls: ['prod-db']

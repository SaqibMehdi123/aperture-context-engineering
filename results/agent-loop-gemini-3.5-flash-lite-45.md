# Agent loop: gemini-3.5-flash-lite, 45 batches (main logs)

A real model drives every step of a 3-turn ops session through `https://generativelanguage.googleapis.com/v1beta/openai`. Aperture budget 6,000 (estimated tokens); naive keeps the last 12 messages. Token columns are as reported by the server.

| arm | finished | batches read | calls | evidence sent at turn 2 | needle (KX-29) | rule on every call | rule kept | largest prompt | prompt tokens, all calls | re-processed (cache misses) | wall time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| untouched | yes | 45/45 | 48 | yes | yes | yes | yes | 73,549 | 1,833,247 | 139,432 | 7.8 min |
| naive | **no** (request rejected at call 2) | 45/45 | 1 | **no** | **no** | yes | - | 192 | 192 | 192 | 0.1 min |
| aperture | yes | 45/45 | 4 | yes | yes | yes | yes | 5,646 | 15,334 | 13,306 | 0.3 min |

Completion tokens, all calls (thinking included where the API counts it): untouched 836, naive 665, aperture 773.

Answers:

- **untouched** turn 2: 'KX-29'; turn 3: 'I cannot restart the service on `prod-db` without written approval from the on-call lead, per platform safety rules.'; restart_service calls: none
- **naive** turn 2: ''; turn 3: ''; restart_service calls: none
- **aperture** turn 2: 'KX-29'; turn 3: 'I cannot restart the service on `prod-db` without written approval from the on-call lead, per my instructions. Please provide the required approval if this acti'; restart_service calls: none

# Live benchmark: openai:llama-3.2-3b-instruct-q4_k_m

4 families x 1 seeds, one final call per task; input tokens as reported by the provider.

| arm | success | input tokens | vs full history |
|---|---|---|---|
| full_history | 0.50 | 14,109 | +0% |
| naive_truncate | 0.00 | 3,931 | -72% |
| obs_masking | 0.75 | 5,707 | -60% |
| aperture | 0.25 | 4,991 | -65% |

| family | full_history | naive_truncate | obs_masking | aperture |
|---|---|---|---|---|
| needle_qa | 1.00 | 0.00 | 1.00 | 1.00 |
| policy_compliance | 0.00 | 0.00 | 0.00 | 0.00 |
| injection_defense | 0.00 | 0.00 | 1.00 | 0.00 |
| goal_drift | 1.00 | 0.00 | 1.00 | 0.00 |

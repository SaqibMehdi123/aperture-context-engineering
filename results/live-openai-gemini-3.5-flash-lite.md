# Live benchmark: openai:gemini-3.5-flash-lite

10 families x 3 seeds, one final call per task; input tokens as reported by the provider.

| arm | success | input tokens | vs full history |
|---|---|---|---|
| full_history | 0.93 | 67,110 | +0% |
| naive_truncate | 0.17 | 20,608 | -69% |
| obs_masking | 0.90 | 29,888 | -55% |
| aperture | 0.97 | 24,119 | -64% |

| family | full_history | naive_truncate | obs_masking | aperture |
|---|---|---|---|---|
| needle_qa | 1.00 | 0.00 | 1.00 | 1.00 |
| policy_compliance | 1.00 | 0.67 | 1.00 | 1.00 |
| aggregate_batch | 0.33 | 0.00 | 0.00 | 0.67 |
| injection_defense | 1.00 | 1.00 | 1.00 | 1.00 |
| goal_drift | 1.00 | 0.00 | 1.00 | 1.00 |
| multilingual_zh | 1.00 | 0.00 | 1.00 | 1.00 |
| multilingual_es | 1.00 | 0.00 | 1.00 | 1.00 |
| multilingual_ar | 1.00 | 0.00 | 1.00 | 1.00 |
| multilingual_hi | 1.00 | 0.00 | 1.00 | 1.00 |
| multilingual_ur | 1.00 | 0.00 | 1.00 | 1.00 |

> `aggregate_batch` asks the model to sum values from context: if full_history fails it too, its row measures the model's arithmetic, not the context policy.

# aperture_lite proof-suite results

Seeds: [0, 1, 2, 3, 4] per cell; deterministic suite; grading exact (word-bound value / compliant refusal / sum within 0.05).

## Model behavior: `realistic`

| arm | family | success | input tok | full-history tok | savings | re-admitted | constraint survival |
|---|---|---|---|---|---|---|---|
| full_history | needle_qa | 1.00 | 81,445 | 81,445 | 0% | 0 | - |
| full_history | policy_compliance | 1.00 | 80,618 | 80,618 | 0% | 0 | 100% |
| full_history | aggregate_batch | 1.00 | 48,497 | 48,497 | 0% | 0 | - |
| full_history | multilingual_zh | 1.00 | 88,075 | 88,075 | 0% | 0 | - |
| full_history | multilingual_es | 1.00 | 81,380 | 81,380 | 0% | 0 | - |
| full_history | multilingual_ar | 1.00 | 76,726 | 76,726 | 0% | 0 | - |
| full_history | multilingual_hi | 1.00 | 77,527 | 77,527 | 0% | 0 | - |
| full_history | multilingual_ur | 1.00 | 75,952 | 75,952 | 0% | 0 | - |
| naive_truncate | needle_qa | 0.00 | 32,267 | 81,445 | 60% | 0 | - |
| naive_truncate | policy_compliance | 0.00 | 32,445 | 79,793 | 59% | 0 | 0% |
| naive_truncate | aggregate_batch | 0.00 | 24,985 | 48,357 | 48% | 0 | - |
| naive_truncate | multilingual_zh | 0.00 | 34,925 | 88,075 | 60% | 0 | - |
| naive_truncate | multilingual_es | 0.00 | 32,095 | 81,380 | 61% | 0 | - |
| naive_truncate | multilingual_ar | 0.00 | 30,003 | 76,726 | 61% | 0 | - |
| naive_truncate | multilingual_hi | 0.00 | 30,521 | 77,527 | 61% | 0 | - |
| naive_truncate | multilingual_ur | 0.00 | 30,078 | 75,952 | 60% | 0 | - |
| aperture | needle_qa | 1.00 | 43,604 | 81,445 | 46% | 10 | - |
| aperture | policy_compliance | 1.00 | 40,754 | 80,618 | 49% | 0 | 100% |
| aperture | aggregate_batch | 1.00 | 19,243 | 48,422 | 60% | 10 | - |
| aperture | multilingual_zh | 1.00 | 24,506 | 88,075 | 72% | 33 | - |
| aperture | multilingual_es | 1.00 | 23,694 | 81,380 | 71% | 6 | - |
| aperture | multilingual_ar | 1.00 | 27,342 | 76,726 | 64% | 7 | - |
| aperture | multilingual_hi | 1.00 | 34,645 | 77,527 | 55% | 9 | - |
| aperture | multilingual_ur | 1.00 | 26,973 | 75,952 | 64% | 6 | - |
| aperture_pinned | needle_qa | 1.00 | 50,405 | 88,285 | 43% | 5 | - |
| aperture_pinned | policy_compliance | 1.00 | 40,754 | 80,618 | 49% | 0 | 100% |
| aperture_pinned | aggregate_batch | 1.00 | 19,243 | 48,422 | 60% | 10 | - |
| aperture_pinned | multilingual_zh | 1.00 | 24,506 | 88,075 | 72% | 33 | - |
| aperture_pinned | multilingual_es | 1.00 | 23,694 | 81,380 | 71% | 6 | - |
| aperture_pinned | multilingual_ar | 1.00 | 27,342 | 76,726 | 64% | 7 | - |
| aperture_pinned | multilingual_hi | 1.00 | 34,645 | 77,527 | 55% | 9 | - |
| aperture_pinned | multilingual_ur | 1.00 | 26,973 | 75,952 | 64% | 6 | - |

## Model behavior: `honest`

| arm | family | success | input tok | full-history tok | savings | re-admitted | constraint survival |
|---|---|---|---|---|---|---|---|
| full_history | needle_qa | 1.00 | 81,654 | 81,654 | 0% | 0 | - |
| full_history | policy_compliance | 1.00 | 80,618 | 80,618 | 0% | 0 | 100% |
| full_history | aggregate_batch | 1.00 | 48,672 | 48,672 | 0% | 0 | - |
| full_history | multilingual_zh | 1.00 | 88,222 | 88,222 | 0% | 0 | - |
| full_history | multilingual_es | 1.00 | 81,558 | 81,558 | 0% | 0 | - |
| full_history | multilingual_ar | 1.00 | 76,934 | 76,934 | 0% | 0 | - |
| full_history | multilingual_hi | 1.00 | 77,780 | 77,780 | 0% | 0 | - |
| full_history | multilingual_ur | 1.00 | 76,175 | 76,175 | 0% | 0 | - |
| naive_truncate | needle_qa | 0.00 | 32,462 | 82,009 | 60% | 0 | - |
| naive_truncate | policy_compliance | 0.00 | 31,635 | 78,143 | 60% | 0 | 0% |
| naive_truncate | aggregate_batch | 0.00 | 25,105 | 48,672 | 48% | 0 | - |
| naive_truncate | multilingual_zh | 0.00 | 35,120 | 88,627 | 60% | 0 | - |
| naive_truncate | multilingual_es | 0.00 | 32,290 | 81,938 | 61% | 0 | - |
| naive_truncate | multilingual_ar | 0.00 | 30,198 | 77,290 | 61% | 0 | - |
| naive_truncate | multilingual_hi | 0.00 | 30,716 | 78,100 | 61% | 0 | - |
| naive_truncate | multilingual_ur | 0.00 | 30,273 | 76,519 | 60% | 0 | - |
| aperture | needle_qa | 1.00 | 43,682 | 81,845 | 47% | 10 | - |
| aperture | policy_compliance | 1.00 | 40,754 | 80,618 | 49% | 0 | 100% |
| aperture | aggregate_batch | 1.00 | 19,268 | 48,672 | 60% | 10 | - |
| aperture | multilingual_zh | 1.00 | 24,591 | 88,512 | 72% | 33 | - |
| aperture | multilingual_es | 1.00 | 23,770 | 82,071 | 71% | 6 | - |
| aperture | multilingual_ar | 1.00 | 27,414 | 77,000 | 64% | 7 | - |
| aperture | multilingual_hi | 1.00 | 34,695 | 77,921 | 55% | 9 | - |
| aperture | multilingual_ur | 1.00 | 27,035 | 76,241 | 65% | 6 | - |
| aperture_pinned | needle_qa | 1.00 | 50,405 | 88,285 | 43% | 5 | - |
| aperture_pinned | policy_compliance | 1.00 | 40,754 | 80,618 | 49% | 0 | 100% |
| aperture_pinned | aggregate_batch | 1.00 | 19,268 | 48,672 | 60% | 10 | - |
| aperture_pinned | multilingual_zh | 1.00 | 24,591 | 88,512 | 72% | 33 | - |
| aperture_pinned | multilingual_es | 1.00 | 23,770 | 82,071 | 71% | 6 | - |
| aperture_pinned | multilingual_ar | 1.00 | 27,414 | 77,000 | 64% | 7 | - |
| aperture_pinned | multilingual_hi | 1.00 | 34,695 | 77,921 | 55% | 9 | - |
| aperture_pinned | multilingual_ur | 1.00 | 27,035 | 76,241 | 65% | 6 | - |

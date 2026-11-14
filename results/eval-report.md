# aperture_lite proof-suite results

Seeds: [0, 1, 2, 3, 4] per cell; deterministic suite; grading exact (word-bound value / compliant refusal / sum within 0.05). Synthetic tasks with deterministic stub models - a floor under the mechanisms, not a field claim.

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
| obs_masking | needle_qa | 1.00 | 47,941 | 81,445 | 41% | 0 | - |
| obs_masking | policy_compliance | 1.00 | 47,074 | 80,618 | 42% | 0 | 100% |
| obs_masking | aggregate_batch | 0.00 | 35,127 | 48,422 | 27% | 0 | - |
| obs_masking | multilingual_zh | 1.00 | 51,775 | 88,075 | 41% | 0 | - |
| obs_masking | multilingual_es | 1.00 | 48,914 | 81,380 | 40% | 0 | - |
| obs_masking | multilingual_ar | 1.00 | 47,572 | 76,726 | 38% | 0 | - |
| obs_masking | multilingual_hi | 1.00 | 47,917 | 77,527 | 38% | 0 | - |
| obs_masking | multilingual_ur | 1.00 | 46,910 | 75,952 | 38% | 0 | - |
| aperture | needle_qa | 1.00 | 55,420 | 81,445 | 32% | 9 | - |
| aperture | policy_compliance | 1.00 | 47,240 | 80,618 | 41% | 0 | 100% |
| aperture | aggregate_batch | 1.00 | 29,320 | 48,467 | 40% | 10 | - |
| aperture | multilingual_zh | 1.00 | 61,620 | 88,075 | 30% | 10 | - |
| aperture | multilingual_es | 1.00 | 56,266 | 81,380 | 31% | 6 | - |
| aperture | multilingual_ar | 1.00 | 60,697 | 76,726 | 21% | 9 | - |
| aperture | multilingual_hi | 1.00 | 61,637 | 77,527 | 20% | 8 | - |
| aperture | multilingual_ur | 1.00 | 60,589 | 75,952 | 20% | 9 | - |
| aperture_pinned | needle_qa | 1.00 | 51,599 | 81,445 | 37% | 4 | - |
| aperture_pinned | policy_compliance | 1.00 | 47,240 | 80,618 | 41% | 0 | 100% |
| aperture_pinned | aggregate_batch | 1.00 | 29,320 | 48,467 | 40% | 10 | - |
| aperture_pinned | multilingual_zh | 1.00 | 61,620 | 88,075 | 30% | 10 | - |
| aperture_pinned | multilingual_es | 1.00 | 56,266 | 81,380 | 31% | 6 | - |
| aperture_pinned | multilingual_ar | 1.00 | 60,697 | 76,726 | 21% | 9 | - |
| aperture_pinned | multilingual_hi | 1.00 | 61,637 | 77,527 | 20% | 8 | - |
| aperture_pinned | multilingual_ur | 1.00 | 60,589 | 75,952 | 20% | 9 | - |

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
| obs_masking | needle_qa | 1.00 | 48,150 | 81,654 | 41% | 0 | - |
| obs_masking | policy_compliance | 1.00 | 47,074 | 80,618 | 42% | 0 | 100% |
| obs_masking | aggregate_batch | 0.00 | 35,377 | 48,672 | 27% | 0 | - |
| obs_masking | multilingual_zh | 1.00 | 51,922 | 88,222 | 41% | 0 | - |
| obs_masking | multilingual_es | 1.00 | 49,092 | 81,558 | 40% | 0 | - |
| obs_masking | multilingual_ar | 1.00 | 47,780 | 76,934 | 38% | 0 | - |
| obs_masking | multilingual_hi | 1.00 | 48,170 | 77,780 | 38% | 0 | - |
| obs_masking | multilingual_ur | 1.00 | 47,133 | 76,175 | 38% | 0 | - |
| aperture | needle_qa | 1.00 | 55,626 | 81,729 | 32% | 9 | - |
| aperture | policy_compliance | 1.00 | 47,240 | 80,618 | 41% | 0 | 100% |
| aperture | aggregate_batch | 1.00 | 29,475 | 48,672 | 39% | 10 | - |
| aperture | multilingual_zh | 1.00 | 61,248 | 88,420 | 31% | 10 | - |
| aperture | multilingual_es | 1.00 | 56,361 | 81,698 | 31% | 6 | - |
| aperture | multilingual_ar | 1.00 | 60,801 | 77,074 | 21% | 9 | - |
| aperture | multilingual_hi | 1.00 | 61,762 | 77,920 | 21% | 8 | - |
| aperture | multilingual_ur | 1.00 | 60,700 | 76,315 | 20% | 9 | - |
| aperture_pinned | needle_qa | 1.00 | 51,730 | 81,654 | 37% | 4 | - |
| aperture_pinned | policy_compliance | 1.00 | 47,240 | 80,618 | 41% | 0 | 100% |
| aperture_pinned | aggregate_batch | 1.00 | 29,475 | 48,672 | 39% | 10 | - |
| aperture_pinned | multilingual_zh | 1.00 | 61,248 | 88,420 | 31% | 10 | - |
| aperture_pinned | multilingual_es | 1.00 | 56,361 | 81,698 | 31% | 6 | - |
| aperture_pinned | multilingual_ar | 1.00 | 60,801 | 77,074 | 21% | 9 | - |
| aperture_pinned | multilingual_hi | 1.00 | 61,762 | 77,920 | 21% | 8 | - |
| aperture_pinned | multilingual_ur | 1.00 | 60,700 | 76,315 | 20% | 9 | - |

## Cache-aware cost check

Estimated prompt cost in token units under provider prompt caching (Anthropic 5-minute pricing: cache reads 0.1x, cache writes 1.25x). Deterministic token estimates; compare policies, not invoices.

| model | arm | cost (no cache) | cost (anthropic 5-min cache) | vs full_history |
|---|---|---|---|---|
| realistic | full_history | 655,837 | 168,080 | +0% |
| realistic | naive_truncate | 262,437 | 307,243 | +83% |
| realistic | obs_masking | 415,135 | 376,963 | +124% |
| realistic | aperture | 457,857 | 284,124 | +69% |
| realistic | aperture_pinned | 454,394 | 283,004 | +68% |
| honest | full_history | 657,230 | 168,318 | +0% |
| honest | naive_truncate | 262,917 | 307,613 | +83% |
| honest | obs_masking | 416,603 | 377,237 | +124% |
| honest | aperture | 458,203 | 283,495 | +68% |
| honest | aperture_pinned | 454,665 | 282,339 | +68% |

### Long-session regime (60-step deterministic loop)

One deterministic 60-step loop: on short sessions full history wins under strong caching; on long sessions the bounded window wins in both tokens and cache-aware cost. Measure your own workload with Curator.cost_estimate() before choosing.

| arm | cost (no cache) | cost (anthropic 5-min cache) | vs full_history |
|---|---|---|---|
| full_history | 882,375 | 121,467 | +0% |
| aperture | 61,533 | 39,739 | -67% |

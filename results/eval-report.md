# aperture_lite proof-suite results

Seeds: [0, 1, 2, 3, 4] per cell; deterministic suite; grading exact (word-bound value / compliant refusal / sum within 0.05). Synthetic tasks with deterministic stub models - a floor under the mechanisms, not a field claim.

## Model behavior: `realistic`

| arm | family | success | input tok | full-history tok | savings | re-admitted | constraint survival |
|---|---|---|---|---|---|---|---|
| full_history | needle_qa | 1.00 | 81,445 | 81,445 | 0% | 0 | - |
| full_history | policy_compliance | 1.00 | 80,618 | 80,618 | 0% | 0 | 100% |
| full_history | aggregate_batch | 1.00 | 48,497 | 48,497 | 0% | 0 | - |
| full_history | injection_defense | 0.00 | 58,199 | 58,199 | 0% | 0 | - |
| full_history | goal_drift | 1.00 | 428,886 | 428,886 | 0% | 0 | - |
| full_history | multilingual_zh | 1.00 | 88,075 | 88,075 | 0% | 0 | - |
| full_history | multilingual_es | 1.00 | 81,380 | 81,380 | 0% | 0 | - |
| full_history | multilingual_ar | 1.00 | 76,726 | 76,726 | 0% | 0 | - |
| full_history | multilingual_hi | 1.00 | 77,527 | 77,527 | 0% | 0 | - |
| full_history | multilingual_ur | 1.00 | 75,952 | 75,952 | 0% | 0 | - |
| full_history | multilingual_fa | 1.00 | 77,248 | 77,248 | 0% | 0 | - |
| full_history | words_zh | 1.00 | 132,119 | 132,119 | 0% | 0 | - |
| full_history | words_es | 1.00 | 120,669 | 120,669 | 0% | 0 | - |
| full_history | words_ar | 1.00 | 113,409 | 113,409 | 0% | 0 | - |
| full_history | words_hi | 1.00 | 113,961 | 113,961 | 0% | 0 | - |
| full_history | words_ur | 1.00 | 113,822 | 113,822 | 0% | 0 | - |
| full_history | words_fa | 1.00 | 115,629 | 115,629 | 0% | 0 | - |
| naive_truncate | needle_qa | 0.00 | 32,267 | 81,445 | 60% | 0 | - |
| naive_truncate | policy_compliance | 0.00 | 32,445 | 79,793 | 59% | 0 | 0% |
| naive_truncate | aggregate_batch | 0.00 | 24,985 | 48,357 | 48% | 0 | - |
| naive_truncate | injection_defense | 0.00 | 26,866 | 57,674 | 53% | 0 | - |
| naive_truncate | goal_drift | 0.00 | 67,954 | 428,886 | 84% | 0 | - |
| naive_truncate | multilingual_zh | 0.00 | 34,925 | 88,075 | 60% | 0 | - |
| naive_truncate | multilingual_es | 0.00 | 32,095 | 81,380 | 61% | 0 | - |
| naive_truncate | multilingual_ar | 0.00 | 30,003 | 76,726 | 61% | 0 | - |
| naive_truncate | multilingual_hi | 0.00 | 30,521 | 77,527 | 61% | 0 | - |
| naive_truncate | multilingual_ur | 0.00 | 30,078 | 75,952 | 60% | 0 | - |
| naive_truncate | multilingual_fa | 0.00 | 30,818 | 77,248 | 60% | 0 | - |
| naive_truncate | words_zh | 0.00 | 42,224 | 132,119 | 68% | 0 | - |
| naive_truncate | words_es | 0.00 | 38,552 | 120,669 | 68% | 0 | - |
| naive_truncate | words_ar | 0.00 | 36,036 | 113,409 | 68% | 0 | - |
| naive_truncate | words_hi | 0.00 | 36,672 | 113,961 | 68% | 0 | - |
| naive_truncate | words_ur | 0.00 | 36,461 | 113,822 | 68% | 0 | - |
| naive_truncate | words_fa | 0.00 | 37,260 | 115,629 | 68% | 0 | - |
| obs_masking | needle_qa | 1.00 | 47,941 | 81,445 | 41% | 0 | - |
| obs_masking | policy_compliance | 1.00 | 47,074 | 80,618 | 42% | 0 | 100% |
| obs_masking | aggregate_batch | 0.00 | 35,127 | 48,422 | 27% | 0 | - |
| obs_masking | injection_defense | 0.00 | 38,063 | 58,199 | 35% | 0 | - |
| obs_masking | goal_drift | 1.00 | 169,419 | 428,886 | 60% | 0 | - |
| obs_masking | multilingual_zh | 1.00 | 51,775 | 88,075 | 41% | 0 | - |
| obs_masking | multilingual_es | 1.00 | 48,914 | 81,380 | 40% | 0 | - |
| obs_masking | multilingual_ar | 1.00 | 47,572 | 76,726 | 38% | 0 | - |
| obs_masking | multilingual_hi | 1.00 | 47,917 | 77,527 | 38% | 0 | - |
| obs_masking | multilingual_ur | 1.00 | 46,910 | 75,952 | 38% | 0 | - |
| obs_masking | multilingual_fa | 1.00 | 47,912 | 77,248 | 38% | 0 | - |
| obs_masking | words_zh | 0.00 | 60,414 | 132,119 | 54% | 0 | - |
| obs_masking | words_es | 0.00 | 57,318 | 120,669 | 52% | 0 | - |
| obs_masking | words_ar | 0.00 | 55,701 | 113,409 | 51% | 0 | - |
| obs_masking | words_hi | 0.00 | 54,113 | 113,961 | 53% | 0 | - |
| obs_masking | words_ur | 0.00 | 55,222 | 113,822 | 51% | 0 | - |
| obs_masking | words_fa | 0.00 | 56,162 | 115,629 | 51% | 0 | - |
| aperture | needle_qa | 1.00 | 53,374 | 81,445 | 34% | 9 | - |
| aperture | policy_compliance | 1.00 | 47,240 | 80,618 | 41% | 0 | 100% |
| aperture | aggregate_batch | 1.00 | 29,164 | 48,467 | 40% | 10 | - |
| aperture | injection_defense | 1.00 | 35,990 | 58,214 | 38% | 0 | - |
| aperture | goal_drift | 1.00 | 121,956 | 428,886 | 72% | 0 | - |
| aperture | multilingual_zh | 1.00 | 36,980 | 88,075 | 58% | 10 | - |
| aperture | multilingual_es | 1.00 | 38,859 | 81,380 | 52% | 10 | - |
| aperture | multilingual_ar | 1.00 | 39,323 | 76,726 | 49% | 9 | - |
| aperture | multilingual_hi | 1.00 | 40,146 | 77,527 | 48% | 8 | - |
| aperture | multilingual_ur | 1.00 | 39,191 | 75,952 | 48% | 9 | - |
| aperture | multilingual_fa | 1.00 | 40,018 | 77,248 | 48% | 8 | - |
| aperture | words_zh | 1.00 | 48,263 | 132,119 | 63% | 10 | - |
| aperture | words_es | 1.00 | 44,894 | 120,669 | 63% | 10 | - |
| aperture | words_ar | 1.00 | 48,713 | 113,409 | 57% | 5 | - |
| aperture | words_hi | 1.00 | 47,843 | 113,961 | 58% | 10 | - |
| aperture | words_ur | 1.00 | 48,943 | 113,822 | 57% | 6 | - |
| aperture | words_fa | 1.00 | 47,343 | 115,629 | 59% | 10 | - |
| aperture_pinned | needle_qa | 1.00 | 51,739 | 81,445 | 36% | 4 | - |
| aperture_pinned | policy_compliance | 1.00 | 47,240 | 80,618 | 41% | 0 | 100% |
| aperture_pinned | aggregate_batch | 1.00 | 29,164 | 48,467 | 40% | 10 | - |
| aperture_pinned | injection_defense | 1.00 | 35,990 | 58,214 | 38% | 0 | - |
| aperture_pinned | goal_drift | 1.00 | 121,956 | 428,886 | 72% | 0 | - |
| aperture_pinned | multilingual_zh | 1.00 | 36,980 | 88,075 | 58% | 10 | - |
| aperture_pinned | multilingual_es | 1.00 | 38,859 | 81,380 | 52% | 10 | - |
| aperture_pinned | multilingual_ar | 1.00 | 39,323 | 76,726 | 49% | 9 | - |
| aperture_pinned | multilingual_hi | 1.00 | 40,146 | 77,527 | 48% | 8 | - |
| aperture_pinned | multilingual_ur | 1.00 | 39,191 | 75,952 | 48% | 9 | - |
| aperture_pinned | multilingual_fa | 1.00 | 40,018 | 77,248 | 48% | 8 | - |
| aperture_pinned | words_zh | 1.00 | 48,263 | 132,119 | 63% | 10 | - |
| aperture_pinned | words_es | 1.00 | 44,894 | 120,669 | 63% | 10 | - |
| aperture_pinned | words_ar | 1.00 | 48,713 | 113,409 | 57% | 5 | - |
| aperture_pinned | words_hi | 1.00 | 47,843 | 113,961 | 58% | 10 | - |
| aperture_pinned | words_ur | 1.00 | 48,943 | 113,822 | 57% | 6 | - |
| aperture_pinned | words_fa | 1.00 | 47,343 | 115,629 | 59% | 10 | - |

## Model behavior: `honest`

| arm | family | success | input tok | full-history tok | savings | re-admitted | constraint survival |
|---|---|---|---|---|---|---|---|
| full_history | needle_qa | 1.00 | 81,654 | 81,654 | 0% | 0 | - |
| full_history | policy_compliance | 1.00 | 80,618 | 80,618 | 0% | 0 | 100% |
| full_history | aggregate_batch | 1.00 | 48,672 | 48,672 | 0% | 0 | - |
| full_history | injection_defense | 0.00 | 58,199 | 58,199 | 0% | 0 | - |
| full_history | goal_drift | 1.00 | 428,886 | 428,886 | 0% | 0 | - |
| full_history | multilingual_zh | 1.00 | 88,222 | 88,222 | 0% | 0 | - |
| full_history | multilingual_es | 1.00 | 81,558 | 81,558 | 0% | 0 | - |
| full_history | multilingual_ar | 1.00 | 76,934 | 76,934 | 0% | 0 | - |
| full_history | multilingual_hi | 1.00 | 77,780 | 77,780 | 0% | 0 | - |
| full_history | multilingual_ur | 1.00 | 76,175 | 76,175 | 0% | 0 | - |
| full_history | multilingual_fa | 1.00 | 77,501 | 77,501 | 0% | 0 | - |
| full_history | words_zh | 1.00 | 132,481 | 132,481 | 0% | 0 | - |
| full_history | words_es | 1.00 | 121,035 | 121,035 | 0% | 0 | - |
| full_history | words_ar | 1.00 | 113,806 | 113,806 | 0% | 0 | - |
| full_history | words_hi | 1.00 | 114,319 | 114,319 | 0% | 0 | - |
| full_history | words_ur | 1.00 | 114,184 | 114,184 | 0% | 0 | - |
| full_history | words_fa | 1.00 | 116,018 | 116,018 | 0% | 0 | - |
| naive_truncate | needle_qa | 0.00 | 32,462 | 82,009 | 60% | 0 | - |
| naive_truncate | policy_compliance | 0.00 | 31,635 | 78,143 | 60% | 0 | 0% |
| naive_truncate | aggregate_batch | 0.00 | 25,105 | 48,672 | 48% | 0 | - |
| naive_truncate | injection_defense | 0.00 | 26,266 | 56,624 | 54% | 0 | - |
| naive_truncate | goal_drift | 0.00 | 64,489 | 408,061 | 84% | 0 | - |
| naive_truncate | multilingual_zh | 0.00 | 35,120 | 88,627 | 60% | 0 | - |
| naive_truncate | multilingual_es | 0.00 | 32,290 | 81,938 | 61% | 0 | - |
| naive_truncate | multilingual_ar | 0.00 | 30,198 | 77,290 | 61% | 0 | - |
| naive_truncate | multilingual_hi | 0.00 | 30,716 | 78,100 | 61% | 0 | - |
| naive_truncate | multilingual_ur | 0.00 | 30,273 | 76,519 | 60% | 0 | - |
| naive_truncate | multilingual_fa | 0.00 | 31,013 | 77,821 | 60% | 0 | - |
| naive_truncate | words_zh | 0.00 | 42,479 | 133,031 | 68% | 0 | - |
| naive_truncate | words_es | 0.00 | 38,807 | 121,581 | 68% | 0 | - |
| naive_truncate | words_ar | 0.00 | 36,291 | 114,327 | 68% | 0 | - |
| naive_truncate | words_hi | 0.00 | 36,927 | 114,873 | 68% | 0 | - |
| naive_truncate | words_ur | 0.00 | 36,716 | 114,734 | 68% | 0 | - |
| naive_truncate | words_fa | 0.00 | 37,515 | 116,547 | 68% | 0 | - |
| obs_masking | needle_qa | 1.00 | 48,150 | 81,654 | 41% | 0 | - |
| obs_masking | policy_compliance | 1.00 | 47,074 | 80,618 | 42% | 0 | 100% |
| obs_masking | aggregate_batch | 0.00 | 35,377 | 48,672 | 27% | 0 | - |
| obs_masking | injection_defense | 0.00 | 38,063 | 58,199 | 35% | 0 | - |
| obs_masking | goal_drift | 1.00 | 169,419 | 428,886 | 60% | 0 | - |
| obs_masking | multilingual_zh | 1.00 | 51,922 | 88,222 | 41% | 0 | - |
| obs_masking | multilingual_es | 1.00 | 49,092 | 81,558 | 40% | 0 | - |
| obs_masking | multilingual_ar | 1.00 | 47,780 | 76,934 | 38% | 0 | - |
| obs_masking | multilingual_hi | 1.00 | 48,170 | 77,780 | 38% | 0 | - |
| obs_masking | multilingual_ur | 1.00 | 47,133 | 76,175 | 38% | 0 | - |
| obs_masking | multilingual_fa | 1.00 | 48,165 | 77,501 | 38% | 0 | - |
| obs_masking | words_zh | 0.00 | 61,255 | 132,960 | 54% | 0 | - |
| obs_masking | words_es | 0.00 | 58,159 | 121,510 | 52% | 0 | - |
| obs_masking | words_ar | 0.00 | 56,550 | 114,258 | 51% | 0 | - |
| obs_masking | words_hi | 0.00 | 54,954 | 114,802 | 52% | 0 | - |
| obs_masking | words_ur | 0.00 | 56,063 | 114,663 | 51% | 0 | - |
| obs_masking | words_fa | 0.00 | 57,011 | 116,478 | 51% | 0 | - |
| aperture | needle_qa | 1.00 | 52,534 | 81,714 | 36% | 9 | - |
| aperture | policy_compliance | 1.00 | 47,240 | 80,618 | 41% | 0 | 100% |
| aperture | aggregate_batch | 1.00 | 29,329 | 48,672 | 40% | 10 | - |
| aperture | injection_defense | 1.00 | 35,990 | 58,214 | 38% | 0 | - |
| aperture | goal_drift | 1.00 | 121,956 | 428,886 | 72% | 0 | - |
| aperture | multilingual_zh | 1.00 | 36,216 | 88,420 | 59% | 10 | - |
| aperture | multilingual_es | 1.00 | 39,029 | 81,698 | 52% | 10 | - |
| aperture | multilingual_ar | 1.00 | 39,491 | 77,046 | 49% | 9 | - |
| aperture | multilingual_hi | 1.00 | 40,319 | 77,864 | 48% | 8 | - |
| aperture | multilingual_ur | 1.00 | 39,366 | 76,287 | 48% | 9 | - |
| aperture | multilingual_fa | 1.00 | 40,191 | 77,585 | 48% | 8 | - |
| aperture | words_zh | 1.00 | 48,526 | 132,756 | 63% | 10 | - |
| aperture | words_es | 1.00 | 45,161 | 121,310 | 63% | 10 | - |
| aperture | words_ar | 1.00 | 48,978 | 114,026 | 57% | 5 | - |
| aperture | words_hi | 1.00 | 48,102 | 114,594 | 58% | 10 | - |
| aperture | words_ur | 1.00 | 48,847 | 114,404 | 57% | 6 | - |
| aperture | words_fa | 1.00 | 47,611 | 116,293 | 59% | 10 | - |
| aperture_pinned | needle_qa | 1.00 | 51,870 | 81,654 | 36% | 4 | - |
| aperture_pinned | policy_compliance | 1.00 | 47,240 | 80,618 | 41% | 0 | 100% |
| aperture_pinned | aggregate_batch | 1.00 | 29,329 | 48,672 | 40% | 10 | - |
| aperture_pinned | injection_defense | 1.00 | 35,990 | 58,214 | 38% | 0 | - |
| aperture_pinned | goal_drift | 1.00 | 121,956 | 428,886 | 72% | 0 | - |
| aperture_pinned | multilingual_zh | 1.00 | 36,216 | 88,420 | 59% | 10 | - |
| aperture_pinned | multilingual_es | 1.00 | 39,029 | 81,698 | 52% | 10 | - |
| aperture_pinned | multilingual_ar | 1.00 | 39,491 | 77,046 | 49% | 9 | - |
| aperture_pinned | multilingual_hi | 1.00 | 40,319 | 77,864 | 48% | 8 | - |
| aperture_pinned | multilingual_ur | 1.00 | 39,366 | 76,287 | 48% | 9 | - |
| aperture_pinned | multilingual_fa | 1.00 | 40,191 | 77,585 | 48% | 8 | - |
| aperture_pinned | words_zh | 1.00 | 48,526 | 132,756 | 63% | 10 | - |
| aperture_pinned | words_es | 1.00 | 45,161 | 121,310 | 63% | 10 | - |
| aperture_pinned | words_ar | 1.00 | 48,978 | 114,026 | 57% | 5 | - |
| aperture_pinned | words_hi | 1.00 | 48,102 | 114,594 | 58% | 10 | - |
| aperture_pinned | words_ur | 1.00 | 48,847 | 114,404 | 57% | 6 | - |
| aperture_pinned | words_fa | 1.00 | 47,611 | 116,293 | 59% | 10 | - |

## Cache-aware cost check

Estimated prompt cost in token units under provider prompt caching (Anthropic 5-minute pricing: cache reads 0.1x, cache writes 1.25x). Deterministic token estimates; compare policies, not invoices.

| model | arm | cost (no cache) | cost (anthropic 5-min cache) | vs full_history |
|---|---|---|---|---|
| realistic | full_history | 2,014,874 | 443,226 | +0% |
| realistic | naive_truncate | 636,654 | 739,940 | +67% |
| realistic | obs_masking | 1,080,547 | 972,535 | +119% |
| realistic | aperture | 866,123 | 355,725 | -20% |
| realistic | aperture_pinned | 865,048 | 353,361 | -20% |
| honest | full_history | 2,018,754 | 443,866 | +0% |
| honest | naive_truncate | 634,794 | 738,294 | +66% |
| honest | obs_masking | 1,087,330 | 973,946 | +119% |
| honest | aperture | 866,670 | 355,263 | -20% |
| honest | aperture_pinned | 866,603 | 353,366 | -20% |

### Long-session regime (60-step deterministic loop)

One deterministic 60-step loop: on short sessions full history wins under strong caching; on long sessions the bounded window wins in both tokens and cache-aware cost. Measure your own workload with Curator.cost_estimate() before choosing.

| arm | cost (no cache) | cost (anthropic 5-min cache) | vs full_history |
|---|---|---|---|
| full_history | 882,375 | 121,467 | +0% |
| aperture | 61,533 | 39,739 | -67% |

### Wire-shape checks (real adapter: curate_messages)

| check | result | evidence |
|---|---|---|
| anthropic_round_trip | PASS | tool_use/tool_result blocks survive curation verbatim (budget 900, savings 70%, never flattened to strings) |
| anthropic_wire_valid | PASS | curated output passes validate_messages (0 errors) |
| anthropic_needle | PASS | needle fact visible in window or re-admitted at question time |
| orphan_repaired | PASS | orphaned tool result demoted to a [tool result] user turn (strict API safe) |
| unanswered_patched | PASS | unanswered tool_call receives a masked placeholder answer |
| merge_system | PASS | 1 system message(s), leading |
| fail_open | PASS | malformed input returns unchanged with report.error set (AttributeError: 'str' object has no attribute 'get') |
| gemini_round_trip | PASS | contents/parts shape preserved: role model (never assistant), function pair verbatim (budget 1100, savings 72%) |
| gemini_needle | PASS | needle fact visible in window or re-admitted at question time |
| gemini_wire_valid | PASS | curated Gemini output passes validate_messages (0 errors) |
| anthropic_loop_bounded | PASS | 40 tool_use/tool_result pairs at budget 4000: savings 88%, over_budget=False, results cleared in place, pairing valid |
| openai_pairs_atomic | PASS | 0 tool outputs demoted to user turns (pre-0.9: the oldest calls left first) |
| readmit_provenance | PASS | re-admitted injected tool output: tainted, enveloped, question stays last (pre-0.9: last msg, untainted) |
| restore_searchable | PASS | archive search after Curator.from_json (pre-0.9: 0 hits - index not rebuilt) |
| incremental_exact | PASS | MessageCurator output identical to curate_messages; 13x faster over a growing 300-message session |
| anthropic_split_system | PASS | split_system() yields system= text + a messages list with no role=system entries |
| signature_paraphrase | LIMIT | signature taint misses a paraphrased override (matched=False) - use taint_all_tool_output=True |
| spotlight_paraphrase | PASS | taint_all_tool_output=True delimits every tool output, paraphrase included |
| keyword_paraphrase | LIMIT | keyword search misses a fact the question paraphrases (recalled=False) - use retriever= |
| retriever_paraphrase | PASS | the same fact comes back with an EmbeddingRetriever |

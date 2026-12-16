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
| aperture | needle_qa | 1.00 | 55,735 | 81,445 | 32% | 9 | - |
| aperture | policy_compliance | 1.00 | 47,240 | 80,618 | 41% | 0 | 100% |
| aperture | aggregate_batch | 1.00 | 28,344 | 48,467 | 42% | 10 | - |
| aperture | injection_defense | 1.00 | 35,990 | 58,214 | 38% | 0 | - |
| aperture | goal_drift | 1.00 | 121,956 | 428,886 | 72% | 0 | - |
| aperture | multilingual_zh | 1.00 | 36,690 | 88,075 | 58% | 10 | - |
| aperture | multilingual_es | 1.00 | 35,355 | 81,380 | 57% | 6 | - |
| aperture | multilingual_ar | 1.00 | 37,302 | 76,726 | 51% | 10 | - |
| aperture | multilingual_hi | 1.00 | 38,146 | 77,527 | 51% | 10 | - |
| aperture | multilingual_ur | 1.00 | 37,248 | 75,952 | 51% | 10 | - |
| aperture | multilingual_fa | 1.00 | 38,132 | 77,248 | 51% | 10 | - |
| aperture_pinned | needle_qa | 1.00 | 51,739 | 81,445 | 36% | 4 | - |
| aperture_pinned | policy_compliance | 1.00 | 47,240 | 80,618 | 41% | 0 | 100% |
| aperture_pinned | aggregate_batch | 1.00 | 28,344 | 48,467 | 42% | 10 | - |
| aperture_pinned | injection_defense | 1.00 | 35,990 | 58,214 | 38% | 0 | - |
| aperture_pinned | goal_drift | 1.00 | 121,956 | 428,886 | 72% | 0 | - |
| aperture_pinned | multilingual_zh | 1.00 | 36,690 | 88,075 | 58% | 10 | - |
| aperture_pinned | multilingual_es | 1.00 | 35,355 | 81,380 | 57% | 6 | - |
| aperture_pinned | multilingual_ar | 1.00 | 37,302 | 76,726 | 51% | 10 | - |
| aperture_pinned | multilingual_hi | 1.00 | 38,146 | 77,527 | 51% | 10 | - |
| aperture_pinned | multilingual_ur | 1.00 | 37,248 | 75,952 | 51% | 10 | - |
| aperture_pinned | multilingual_fa | 1.00 | 38,132 | 77,248 | 51% | 10 | - |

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
| aperture | needle_qa | 1.00 | 55,941 | 81,729 | 32% | 9 | - |
| aperture | policy_compliance | 1.00 | 47,240 | 80,618 | 41% | 0 | 100% |
| aperture | aggregate_batch | 1.00 | 28,509 | 48,672 | 41% | 10 | - |
| aperture | injection_defense | 1.00 | 35,990 | 58,214 | 38% | 0 | - |
| aperture | goal_drift | 1.00 | 121,956 | 428,886 | 72% | 0 | - |
| aperture | multilingual_zh | 1.00 | 35,848 | 88,420 | 59% | 10 | - |
| aperture | multilingual_es | 1.00 | 35,525 | 81,698 | 57% | 6 | - |
| aperture | multilingual_ar | 1.00 | 37,486 | 77,074 | 51% | 10 | - |
| aperture | multilingual_hi | 1.00 | 38,351 | 77,920 | 51% | 10 | - |
| aperture | multilingual_ur | 1.00 | 37,439 | 76,315 | 51% | 10 | - |
| aperture | multilingual_fa | 1.00 | 38,337 | 77,641 | 51% | 10 | - |
| aperture_pinned | needle_qa | 1.00 | 51,870 | 81,654 | 36% | 4 | - |
| aperture_pinned | policy_compliance | 1.00 | 47,240 | 80,618 | 41% | 0 | 100% |
| aperture_pinned | aggregate_batch | 1.00 | 28,509 | 48,672 | 41% | 10 | - |
| aperture_pinned | injection_defense | 1.00 | 35,990 | 58,214 | 38% | 0 | - |
| aperture_pinned | goal_drift | 1.00 | 121,956 | 428,886 | 72% | 0 | - |
| aperture_pinned | multilingual_zh | 1.00 | 35,848 | 88,420 | 59% | 10 | - |
| aperture_pinned | multilingual_es | 1.00 | 35,525 | 81,698 | 57% | 6 | - |
| aperture_pinned | multilingual_ar | 1.00 | 37,486 | 77,074 | 51% | 10 | - |
| aperture_pinned | multilingual_hi | 1.00 | 38,351 | 77,920 | 51% | 10 | - |
| aperture_pinned | multilingual_ur | 1.00 | 37,439 | 76,315 | 51% | 10 | - |
| aperture_pinned | multilingual_fa | 1.00 | 38,337 | 77,641 | 51% | 10 | - |

## Cache-aware cost check

Estimated prompt cost in token units under provider prompt caching (Anthropic 5-minute pricing: cache reads 0.1x, cache writes 1.25x). Deterministic token estimates; compare policies, not invoices.

| model | arm | cost (no cache) | cost (anthropic 5-min cache) | vs full_history |
|---|---|---|---|---|
| realistic | full_history | 1,254,505 | 278,659 | +0% |
| realistic | naive_truncate | 395,505 | 461,681 | +66% |
| realistic | obs_masking | 700,125 | 614,072 | +120% |
| realistic | aperture | 547,989 | 226,388 | -19% |
| realistic | aperture_pinned | 544,526 | 225,268 | -19% |
| honest | full_history | 1,256,151 | 278,941 | +0% |
| honest | naive_truncate | 392,115 | 458,640 | +64% |
| honest | obs_masking | 701,846 | 614,390 | +120% |
| honest | aperture | 548,419 | 225,994 | -19% |
| honest | aperture_pinned | 544,881 | 224,838 | -19% |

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
| incremental_exact | PASS | MessageCurator output identical to curate_messages; 19x faster over a growing 300-message session |
| anthropic_split_system | PASS | split_system() yields system= text + a messages list with no role=system entries |
| signature_paraphrase | LIMIT | signature taint misses a paraphrased override (matched=False) - use taint_all_tool_output=True |
| spotlight_paraphrase | PASS | taint_all_tool_output=True delimits every tool output, paraphrase included |

# Thinking mode and output budget: experiment 011

October 11, 2026. Preregistered in `configs/experiment-011.md`; completed all 48 generations. Untouched Qwen3.5-2B at the same pinned revision, BF16 CPU, greedy seed 17. All twelve development probes; no retention or final-test evaluation and no weight updates.

## Outcome

| Arm | Strict correct | Truncated | Format/channel failures | Generated tokens | Generation seconds | Peak RSS GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| plain-192 | 7/12 | 0 | 0/0 | 60 | 20.36 | 4.080 |
| thinking-192 | 0/12 | 12 | 12/12 | 2304 | 494.82 | 4.315 |
| plain-768 | 7/12 | 0 | 0/0 | 60 | 22.22 | 4.079 |
| thinking-768 | 9/12 | 3 | 3/3 | 6434 | 1397.11 | 4.867 |

At the matched 768-token cap, thinking scored 9/12 versus 7/12 without thinking, with four paired wins and two losses. Generation time rose from 22.22 seconds to 1,397.11 seconds (62.89x); actual generated tokens rose from 60 to 6,434 (107.23x). Equal caps did not mean equal actual inference compute. Every completed thinking-768 answer was correct, but the three truncated responses count as failures in the denominator. This is an inference-protocol effect on a small reused development set, not a learned gain, general benchmark result, or statistically established advantage.

Increasing the non-thinking cap alone changed neither score nor generated token count. Thinking at 192 tokens produced no completed final answers (0/12); all twelve exhausted their cap. The 768-token thinking arm still exhausted its cap on union-1 and both Bayes probes. Do not keep increasing the budget on these same twelve items to chase a higher score.

## Paired comparisons

- plain-192 -> thinking-192: 0 wins, 7 losses, 5 ties
  - Wins: none
  - Losses: dev-subset-1, dev-subset-2, dev-union-1, dev-complement-1, dev-complement-2, dev-utility-2, dev-bayes-2
- plain-768 -> thinking-768: 4 wins, 2 losses, 6 ties
  - Wins: dev-union-2, dev-conditional-1, dev-conditional-2, dev-utility-1
  - Losses: dev-union-1, dev-bayes-2
- plain-192 -> plain-768: 0 wins, 0 losses, 12 ties
  - Wins: none
  - Losses: none
- thinking-192 -> thinking-768: 9 wins, 0 losses, 3 ties
  - Wins: dev-subset-1, dev-subset-2, dev-union-2, dev-conditional-1, dev-conditional-2, dev-complement-1, dev-complement-2, dev-utility-1, dev-utility-2
  - Losses: none

## Family results

| Family | plain-192 | thinking-192 | plain-768 | thinking-768 |
| --- | ---: | ---: | ---: | ---: |
| bayes | 1/2 | 0/2 | 1/2 | 0/2 |
| complement | 2/2 | 0/2 | 2/2 | 2/2 |
| conditional | 0/2 | 0/2 | 0/2 | 2/2 |
| subset | 2/2 | 0/2 | 2/2 | 2/2 |
| union | 1/2 | 0/2 | 1/2 | 1/2 |
| utility | 1/2 | 0/2 | 1/2 | 2/2 |

## Verification and limitations

- All source/configuration/model-manifest hashes were frozen and archived before inference; archived and working inputs were verified again after completion. Model and dependency verification ran in each worker.
- Thinking responses require exactly one tokenizer closing delimiter. Only the complete final span is graded; no answer extraction from reasoning. Raw generated tokens and full responses are retained locally. Parent scoring independently matched the worker for every response.
- No timeout, RSS, disk-reserve or sustained-swap guard failure occurred. Timings above sum response generation/scoring, exclude model load and process startup, and describe this CPU reference-kernel implementation only.
- The non-thinking-192 control reproduced the previous 7/12 development result. Six families contain just two related questions each. No claims about unrelated capabilities or Windows/GPU validation follow.
- Original model-training, retention and MLX reports remain unchanged. Checkpoint-training mechanics are not evidence of better capabilities.

## Next research decision

Keep the direct-answer and thinking protocols separate. Before using thinking as a training baseline, declare one fixed 768-token thinking retention control and apply the existing readiness gate without tuning it against the retention answers. If that fails, stop preservation claims and revise the baseline strategy with new held-out data rather than repeatedly increasing this budget. Any learning comparison must use the same model, backend, inference settings and budget on both sides and report actual token/time cost.

## Reproduction

`python -m core1.thinking_diagnostic` after the documented portable setup. The diagnostic uses four arms and four three-case workers per arm; the 600-second guard is per worker. Exact outcome, per-case timing, paired IDs and summary digest are in `reports/thinking-budget-011.json`. Raw evidence is in the timestamped local run and the saved research bundle, not Git.

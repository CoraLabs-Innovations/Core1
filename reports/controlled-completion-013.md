# Controlled thinking-to-answer transition: experiment 013

October 11, 2026. All twelve development cases completed under the preregistered `configs/experiment-013.md`. Untouched pinned Qwen3.5-2B, BF16 CPU, greedy seed17. No training, retention rerun or final-test execution.

## Result

- Strict whole-final-answer accuracy: **11/12**, versus the frozen experiment011 thinking-768 historical development control's **9/12**
- Completed final answers: **12/12**, versus **9/12** historically
- Paired wins: **dev-union-1, dev-bayes-2**; paired losses: **none**
- Three cases needed forced reasoning closure; two then answered correctly and one answered incorrectly
- The remaining error, dev-bayes-1, now produces a complete but wrong final answer. Completion is not correctness
- All nine naturally closing cases produced the exact same token sequences as their historical counterparts

This is useful evidence for a completion-control intervention on a tiny reused development set, not learned improvement, broad generalization, preservation or statistical significance. The control is historical, not a simultaneously rerun randomized comparison.

## Fixed budget and implementation

Total response allowance remained768 tokens, **including injected tokens**. First stage could generate at most703 thinking-stage tokens; one possible closing delimiter and64 final-answer tokens were reserved. A natural closing delimiter ended the first stage earlier. Final generation received the remaining allowance. A model EOS before closure was not repaired or retried. No reservation sweep or case selection took place.

The controller invokes generation twice and **re-prefills the prefix**. Equal output caps therefore do not establish equal total inference compute. Both calls are included in the recorded response time. The result applies to this exact implementation, not an optimized cache-reuse implementation.

## Cost ledger

- Total response tokens including injected delimiters: 6264; historically6434
- Actual model-generated tokens: 6261; controller-injected delimiters: 3
- Generation calls: 24; sum of input-prefix tokens across calls: 8225
- Sum of response generation/scoring time: 1362.62seconds; historical comparison 1397.11seconds
- Peak worker process-tree RSS: 4.894GiB; maximum system swap growth: 0.00MiB
- No resource-guard failure; no truncations or format failures

Timings exclude worker model loading and process startup. Worker batching differs between experiments and host load can vary, so the small elapsed-time difference is descriptive, **not a demonstrated speedup**. Output tokens fell modestly, but the extra prefill must not be hidden.

## Verification

Archived and working source/data/configuration/manifests matched all frozen hashes after the run. Prompt-definition, development-data, model-manifest and dependency-lock hashes also match the historical control. The parent independently regraded every response and checked the injected/generated token ledger. Unit tests cover natural and forced boundaries, reserved capacity, attention-mask extension, early EOS, invalid input and truncated final answers. The full local suite executed61 tests, with60 passing and the unavailable MLX numerical test skipped; the pure environment executed49 and skipped12 optional-dependency tests.

Exact case outcomes, controller counters and the source-summary digest are in `reports/controlled-completion-013.json`. Raw text/token IDs, frozen inputs and resource traces remain in the research bundle.

## What this supports next

A completion-aware baseline is worth validating on independently frozen data. It does **not** erase experiment012's failed retention gate, and that observed bank must not be retuned. Before training, freeze a new validity/evaluation design and compare untouched versus adapted models under the same controller, decoding, token cap and honest actual-compute accounting. Continue reviewing model-appropriate sampling as a separate factor; this experiment isolates a greedy controller.

# Experiment 002: output-order diagnostic

Internal report · October 6, 2026

With the same pinned model, twelve development cases, greedy decoding, thinking disabled and a 192-token cap, the answer-first instruction scored 4/12 and the explanation-first instruction scored 8/12. No weights changed. This is a post-baseline development diagnostic, not a held-out result or an adapter gain.

| Measure | Answer-first instruction | Explanation-first instruction |
| --- | ---: | ---: |
| Strict correct answers | 4/12 | 8/12 |
| Format failures | 1 | 2 |
| Token-limit truncations | 1 | 2 |
| Median response time | 1.536 s | 1.520 s |
| Median output tokens | 81.0 | 84.5 |
| Warm time to first token | 0.239 s | 0.241 s |
| Requested first-field compliance | 12/12 | 6/12 |

First-field compliance is observable even on truncated JSON. The explanation-first instruction was followed in only half the cases. Four cases became correct and none became incorrect relative to answer-first; four were correct in both modes and four were wrong in both. This supports retaining the stronger prompt as a candidate control, but does not isolate the causal effect of actually changing field order or establish broad reasoning improvement.

Both Bayes responses under explanation-first hit the token cap before emitting a complete final answer. The subset contradiction and one union contradiction still returned a wrong answer field with an inconsistent explanation. Explanations remain ungraded.

Peak MLX allocations were 1.134 GiB. The completed run took 50.08 seconds, with 205.32 MiB maximum observed positive system swap growth, below the 256 MiB configured limit. The first attempt stopped on sustained swap growth after two responses; its logs are retained. The retry used identical settings and succeeded after system state changed.

The exact source snapshot used for the successful run is identified by SHA-256 hashes in the machine-readable report. The original baseline source is retained in Git commit `6c5615e`; its recorded hashes were verified before committing. Source history preserves the original baseline rather than rewriting it around the later diagnostic.

Next: freeze a strongest prompt-only control on independent validation families before adapter training, review the thirty seed candidates, and retain separate execution and retention measures.

[Experiment specification](../configs/experiment-002.md) · [Machine-readable report](prompt-control-002.json) · [Seed review](../docs/seed-review.md)

Raw responses, timing and resource logs: `runs/2026-10-06T17-27-03.487289+00-00-prompt-control`. These local files are excluded from Git history.

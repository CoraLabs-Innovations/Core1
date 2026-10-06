# Experiment 001: untouched text baseline

Established October 6, 2026, before model evaluation.

**Question:** Can the pinned 4-bit Qwen3.5-2B checkpoint perform short, structured text inference within this Mac's conservative resource envelope, and how does a checking prompt affect exact answers on original development probes?

**Primary measure:** Strict final-answer correctness, reported separately for plain and checked prompts. Format compliance is a secondary diagnostic. Explanations are unscored. A successful inference smoke test verifies compatibility, not reasoning quality.

**Controls:** Same model revision, tokenizer, MLX runtime, seed 17, temperature zero, thinking disabled, 192 output tokens, fresh per-request KV state and no adapters. Cases and modes are frozen in each run's metadata. The two prompt texts are versioned in `core1/worker.py`.

**Resource gate:** Every expected response must be recorded without crossing the configured limits. Record process RSS, MLX peak allocations, system swap growth and disk headroom. One successful short run establishes compatibility only; repeated fresh-worker runs are required before claiming stable memory fit.

**Interpretation:** Twelve related development examples do not support broad capability claims or statistical significance. Do not tune on these families and then describe them as held-out. No final test set exists yet. No CRI questions are used. Upstream pretraining contamination cannot be ruled out.

**Training gate:** No training in this experiment. Choose primary learning metrics and acceptable regressions after baseline measurements and before any adapter run. Argument evaluation, execution and unrelated-task retention require separate evaluation banks and verifiers.

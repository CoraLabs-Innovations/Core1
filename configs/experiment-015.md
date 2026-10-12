# Experiment 015: latency-first inference baselines

Declared October 12, 2026 before outputs, responding to the founder's explicit speed priority. No training, paid compute, new checkpoint, old retention rerun or final-test access.

Use all 12 now-observed validation014 scenarios unchanged. This is protocol development on observed synthetic data, not fresh held-out confirmation. Freeze all source, test, configuration, pinned model-card and case hashes before inference. Same Qwen3.5-2B BF16 CPU, four threads, BARE prompt and strict whole-final-span scoring.

Seven fixed arms, in this order:
1. Direct non-thinking greedy, seed17, cap32
2–4. Direct non-thinking sampling, seeds17,23,47, cap32
5–7. Thinking sampling, seeds17,23,47, cap192

Direct sampled recipe: temperature1, top_p1, top_k20, min_p0, generated-only presence penalty2, repetition penalty1. Thinking sampled recipe: temperature1, top_p.95, top_k20, min_p0, generated-only presence penalty1.5, repetition penalty1. These are the pinned official text-task sampling recipes; our severe output caps and bare-answer prompt intentionally target latency and do NOT reproduce the model card's full maximum-capability benchmark setup. No forced controller in these arms. Both reasoning and final output count toward thinking cap. No retry, best-of-seed selection or post-hoc answer extraction.

Each arm uses three fresh workers of four cases, fixed order. Primary: exact accuracy plus median, nearest-rank p90 and maximum full-response generation/scoring time. Include all failed/truncated attempts in latency as well as accuracy. Report model-load time separately, cold first-case load+generation, and overall worker elapsed time; no TTFT claim and no serving-network latency claim. Sampling comparisons report all three seeds, mean and range, not just the winner. Arithmetic pooled means do not create independent samples.

Provisional engineering target, not a founder-approved SLA: at least9/12 exact answers, every family at least1/2, median generation time at most5seconds and p90 at most10seconds. An arm must meet all criteria to pass. If none qualifies, say so; don't relax the threshold or train anyway. A speed/quality trade-off is informative even when the target fails. No promise of cross-device speeds. CPU guards unchanged: RSS6GiB, disk reserve4GiB, sustained swap256MiB,600seconds per worker. Resource failures stop the run and preserve partial outputs. Any infrastructure recovery must be declared and retain all completed failures.

Source: https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/README.md , Sampling Parameters section, verified October12. Historical nonthinking recipe retained unchanged for experiment010 reproduction. No claim that custom Transformers processing reproduces vLLM RNG or implementation exactly.

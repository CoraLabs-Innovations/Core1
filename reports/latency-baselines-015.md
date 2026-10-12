# Latency-first inference baselines: experiment 015

Completed 2026-10-12T09:50:02.473574+00:00. Untouched pinned Qwen3.5-2B, BF16 CPU, four threads. No training or retention/final-test execution.

## Results

|Arm|Correct /12|Complete /12|Median seconds|p90 seconds|Tokens|Joint gate|
|---|---:|---:|---:|---:|---:|---|
|direct-greedy-17|1|12|2.13|2.46|78|False|
|direct-sampled-17|0|12|2.12|2.37|79|False|
|direct-sampled-23|0|10|2.77|7.49|158|False|
|direct-sampled-47|0|0|8.22|8.45|384|False|
|thinking-sampled-17|0|0|47.30|49.25|2304|False|
|thinking-sampled-23|0|0|45.95|47.09|2304|False|
|thinking-sampled-47|0|0|46.80|47.27|2304|False|

All attempts, including wrong, malformed and truncated outputs, are included in accuracy and latency. The provisional engineering gate required at least 9/12 correct, at least one correct answer in every family, median at most five seconds and p90 at most ten seconds. These are research targets, not a founder-approved SLA. No arm may be described as practically successful from speed alone.

## Protocol and limits

The 12 questions are the already-observed synthetic validation014 scenarios. This comparison develops inference protocols; it is not fresh generalization evidence. Direct-answer arms have a 32-token cap, while reasoning arms have a 192-token cap including both reasoning and final answer. This is a latency-quality comparison, not matched output budgets or FLOPs. The controller from 013/014 is not used here.

Greedy direct answers used seed17. Each sampled mode used all three fixed seeds17,23,47; no best-of-seed selection. Non-thinking text sampling used temperature1, top_p1, top_k20 and generated-only presence penalty2. Thinking text sampling used temperature1, top_p0.95, top_k20 and presence penalty1.5. min_p0 and repetition_penalty1 apply to both. Settings follow the [pinned official Qwen model card](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/README.md), but the deliberately tiny output caps and bare-answer prompt do not reproduce its maximum-capability benchmark recipe. Transformers sampling is not asserted identical to vLLM.

Each arm ran in three fresh workers with four questions each. Reported response latency covers generation and final parsing/scoring, excluding model load, prompt tokenization, network and serving queues. Model load and load-plus-first-generation estimates are reported separately in JSON; they are not full service cold-start measurements. First-token latency was not instrumented. p90 is nearest-rank over twelve cases and is descriptive. Sampling seeds and related templates are not independent evidence of broad capability.

## Interpretation

Short responses can be quick but wrong. More reasoning under a tight cap can fail to produce a final answer at all. Treat failure of the joint gate as a real negative result; do not soften accuracy requirements because speed is important, and do not call longer hidden reasoning a practical speed improvement. The earlier controller result remains a separate, much slower protocol.

Before expanded training, continue auditing the inference setup and prompt effects, then test a separately declared approach that can satisfy both quality and latency. A verified calculator or bounded tool could improve system-level reliability, but that would be a distinct tool-assisted experiment, not evidence that the model learned the mathematics. No such experiment or deployment is claimed here.

## Reproduction and integrity

Run `.venv/bin/python -m core1.speed_diagnostic` after reading `configs/experiment-015.md`. Preserve historical results rather than overwriting them. Source, tests, protocol, dependency lock, official model card, model manifest and cases were frozen before generation and checked against archived hashes afterward. Parent scoring revalidated exact final spans. Local tests: 64 total, 63 passed with one unavailable MLX numerical test skipped; pure environment 51 passed and 13 optional-dependency skips. No new human approval records or model-weight changes.

## Requirement change after this experiment

At 09:50 UTC on October 12, the founder withdrew the speed requirement. The timing gates above are preserved as historical preregistered criteria only. Future work prioritizes accuracy and reliable completion; runtime remains a reported measurement rather than a pass/fail requirement. This change does not rewrite any result or waive model/resource safety limits.

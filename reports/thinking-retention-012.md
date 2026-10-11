# Fixed thinking retention control: experiment 012

October 11, 2026. Declared in `configs/experiment-012.md` before this run. Completed all twelve existing retention cases with the untouched pinned Qwen3.5-2B, CPU BF16, greedy seed 17, thinking enabled and a fixed 768-token cap. No final-test evaluation, training, adaptive budgets or selected-case retries.

## Decision: readiness gate failed

Strict score: **6/12**. Arithmetic: **2/4**; lists: **4/4**; strings: **0/4**. The unchanged gate requires at least 6/12 AND at least one correct in every family. The overall count meets its threshold, but zero string successes fails the family requirement. Do not call this a valid preservation baseline or use it to justify expanded capability training.

All six unsuccessful responses exhausted the 768-token cap without closing the reasoning channel: two arithmetic and all four string cases. They were not completed incorrect final answers. All six responses that reached a completed final answer were correct. Truncations remain failures in the twelve-case denominator; no candidate answer was extracted from unfinished reasoning.

## Resource and scoring evidence

- Generated tokens: 6678
- Sum of response generation/scoring time: 1439.03 seconds (23.98 minutes), excluding model-load/process-start overhead
- Peak worker process-tree RSS: 4.810 GiB
- Maximum observed system swap growth: 0.00 MiB
- Minimum free disk: 21.98 GiB
- Truncations / format failures / missing final-channel boundaries: 6 / 6 / 6
- No time, memory, disk or sustained-swap guard failure

Each case ran in a fresh worker with a 600-second guard and a common system-swap baseline. The parent independently rescored every raw token sequence and matched each worker's final-span result. All frozen source/data/configuration/model-manifest hashes and archived copies were verified after completion. Model loading and installed dependency checks ran per worker. Detailed case costs and source-summary digest are in `reports/thinking-retention-012.json`.

## Interpretation

This improves the raw count over the prior direct-answer control, but the protocols and actual compute differ. It is not learning, not a fixed-compute improvement, and not preservation of a trained model. The retention bank has now been measured under several declared protocols and cannot be described as a fresh unseen final benchmark.

The practical bottleneck is unfinished reasoning under a bounded budget. Simply raising the cap on these observed questions would make the result depend on retention-driven tuning. Preserve these negative results. Do not rerun this bank to obtain a pass. The development result of 9/12 also does not override this failed gate.

## Next work

See `docs/research-next-steps.md` for a new validation design and decision gates. Keep existing reviewed training seeds, original reports, evaluation bank and model checkpoint unchanged. Newly authored training traces still require genuine human approval. A new evaluation design must be frozen before model output and must report all planned cases, not only questions that the baseline answers correctly.

## Reproduction record

Run: `runs/2026-10-11T20-43-40.267010+00-00-thinking-retention-012`. The exact frozen input files and raw outputs are retained in the private research bundle. `python -m core1.thinking_retention` is the reproduction entry point, not an instruction to rerun this already observed bank for a better score.

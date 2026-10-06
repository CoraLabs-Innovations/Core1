# Core 1 — first local baseline

Internal development report · October 6, 2026

The pinned 4-bit checkpoint completed 24 short text responses on the 8 GB M2 MacBook Air. Both the plain and checking prompts returned 4 correct structured answers out of 12 original development probes. No adapter was trained. This is a compatibility and development baseline, not a final evaluation or a CRI score.

## Configuration

- Conversion: `mlx-community/Qwen3.5-2B-4bit`.
- Commit: `674aaa7240b91e8012fcad5d791b7dfe5ba90207`; weights, tokenizer and chat template verified with SHA-256 hashes.
- Runtime: Python 3.14.7, MLX 0.32.3, MLX LM 0.32.0, Transformers 5.18.0; complete dependency lock retained.
- Decoding: seed 17, temperature zero, thinking disabled, maximum 192 generated tokens, prefill steps of 64 tokens.
- Dataset: 12 programmatically checked development probes, two per family, human review pending. Modes alternate within each case.

## Results

| Measure | Plain prompt | Checking prompt |
| --- | ---: | ---: |
| Correct final answers | 4/12 | 4/12 |
| Format failures | 1 | 1 |
| Responses hitting token limit | 1 | 1 |
| Median response time | 1.504 s | 1.757 s |
| 90th-percentile response time | 2.758 s | 2.927 s |
| Maximum response time | 3.402 s | 3.558 s |
| Median warm time to first token | 0.238 s | 0.294 s |
| Median generated tokens | 76.5 | 91.0 |

| Family | Plain | Checking |
| --- | ---: | ---: |
| bayes | 0/2 | 0/2 |
| complement | 1/2 | 1/2 |
| conditional | 0/2 | 0/2 |
| subset | 1/2 | 1/2 |
| union | 1/2 | 1/2 |
| utility | 1/2 | 1/2 |

Peak MLX allocations were 1.134 GiB; peak OS process RSS was 0.583 GiB. These are separate accounting measures and should not be added or equated with total system memory use. The full run took 52.17 seconds and observed 0 MiB of maximum positive system swap growth relative to its starting value.

The first request's time to first token was 0.457 seconds after prompt generation began, or 5.090 seconds including worker imports, artifact verification and model loading. Filesystem caches were uncontrolled; this is not a cold disk benchmark.

## Failures and interpretation

Several outputs contradict their own explanations. For example, with A a subset of B, P(A)=3/5 and P(B)=2/5, both prompts returned `consistent` while explaining that the subset condition was violated. In an expected-utility case, the answer field selected A while the explanation calculated A=3, B=4 and identified B as better. The strict grader scores the declared answer; it does not rescue an incorrect answer from its explanation.

Bayes cases also show arithmetic errors. Each prompt mode truncated one response at the output cap, resulting in invalid JSON. Explanations were inspected for these examples but were not formally graded or approved by a human.

The checking prompt produced no increase in final-answer correctness on this set. Its median response was longer. With only twelve related development examples, these observations do not establish broad performance, statistical significance or the effects of adaptation.

Before training, run a separate, predeclared prompt control that asks for the explanation before the final answer. The answer-first format may contribute to the contradictions, but this is an untested hypothesis. Preserve the present baseline rather than silently replacing it after inspecting failures.

## Resource history and reproducibility

The first smoke attempt loaded the model but was stopped after system swap grew by approximately 640 MiB and remained above the configured growth limit. It used 256-token prefill steps and a 192-token output cap. The retry used 64-token prefill steps and a 64-token output cap, then completed. A second fresh worker with those same short-run settings returned identical text. Both short responses were truncated, so this check establishes deterministic generation for that prefix only.

The full 192-token comparison completed after the retry with 64-token prefill steps and no observed positive swap growth. The machine already had substantial swap in use; startup results depend on concurrent application load. These short runs do not establish that long contexts or adapter training fit. The memory, disk and time limits were kept in place.

## Provenance and next gates

The conversion card body names Qwen/Qwen3.5-2B while its YAML metadata names Qwen/Qwen3.5-2B-Base. The original upstream checkpoint revision is unspecified. The conversion is pinned and reproducible; resolve its upstream attribution before publishing an adapted model.

Next: test the output-order control, author and manually review the planned 30 independent seed examples, add argument and bounded-execution evaluation, define family splits and retention checks, and set improvement and regression limits before any adapter training.

## Reproduction files

- [Setup and commands](../README.md).
- [Frozen experiment specification](../configs/experiment-001.md).
- [Machine-readable results and hashes](baseline-001.json).
- Full baseline logs and outputs: `runs/2026-10-06T16-42-17.749826+00-00-baseline`.
- Initial resource failure: `runs/2026-10-06T16-40-36.898024+00-00-smoke`.
- Successful short-run repeats: `runs/2026-10-06T16-41-55.794045+00-00-smoke` and `runs/2026-10-06T16-43-47.280842+00-00-smoke`.

Raw runs and model artifacts remain local and are excluded from ordinary source-control history. No server access, hosted compute, private training data or public release was used.

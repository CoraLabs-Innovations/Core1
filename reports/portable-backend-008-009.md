# Core1 portable backend: October 11, 2026

## Outcome

Core1 now has a working Linux CPU inference and LoRA training/resume path using PyTorch, Transformers and PEFT. The historical Apple Silicon MLX backend remains available. This removes the project-wide Mac-only constraint; it does not establish that every operating system or accelerator is supported.

The cloud host ran Python 3.12.14, PyTorch 2.14.1+cpu, Transformers 5.19.0 and PEFT 0.21.2. The official upstream Qwen/Qwen3.5-2B checkpoint is pinned to 15852e8c16360a2fea060d615a32b45270f8a8fc, loaded text-only in BF16 with 1,881,825,088 parameters and no missing or mismatched text weights. Public model files were checksum-verified. Inference used offline local files and no custom repository model code.

These are new CPU BF16 experiments, not a same-precision reproduction of the MLX-community 4-bit checkpoint. A score difference across them must not be called learning or a training gain.

## Experiment 008: actual model inference and retention controls

| Control | Correct | Truncated | Format failures | Peak worker RSS | Worker duration |
|---|---:|---:|---:|---:|---:|
| JSON | 1/12 | 2 | 2 | 4.32 GiB | 272.9 s |
| Bare answer | 2/12 | 0 | 0 | 4.11 GiB | 32.5 s |

Both controls failed the preregistered threshold of at least 6/12 and at least one correct answer in each family. JSON passed one string case; bare-answer passed two string cases. Arithmetic and list families passed zero cases in both controls.

Bare responses were shorter and completed cleanly, but this did not resolve the poor exact-answer accuracy. This is evidence against treating output-format compliance as the only problem. It does not identify the underlying cause, establish broad ability, or justify increasing the training budget. The timing contrast is descriptive: different outputs, fixed process order, CPU reference kernels and uncontrolled host workload prevent a general speed claim.

The initial one-case smoke encountered a loading-metadata JSON serialization error before generation. That failed run was retained; its implementation was corrected and a fresh smoke completed. The successful smoke still answered incorrectly and hit its output cap. It was never counted as a useful retention control.

## Experiment 009: actual model training and checkpoint restoration

All thirty approved transcripts were prepared whole within the 384-token cap. The four updates covered both authorized execution and approval-blocked execution:

1. seed-execution-05: 365 tokens, loss 1.1409748793
2. seed-execution-10: 349 tokens, loss 1.4855394363
3. seed-execution-01: 361 tokens, loss 1.1412144899
4. seed-execution-06: 345 tokens, loss 1.5251802206

Two updates ran in an initial worker; two ran in a fresh worker after restoring the adapter, hash-verified Adam state and CPU RNG. The next-example loss matched within the declared 1e-5 tolerance before resumed updates, and the resumed adapter hash differed from the initial adapter. The optimizer was restricted to trainable LoRA parameters; original base parameters remained non-trainable. A separate fresh-process final-adapter load also matched its stored next-example loss (1.4645320177).

Initial training peaked at 4.09 GiB RSS over 17.5 seconds of monitored worker time. Resume peaked at 4.20 GiB over 18.5 seconds. These durations include verification and loading overhead. Neither phase crossed the 6 GiB RSS, 4 GiB disk reserve, 256 MiB sustained swap-growth or 600-second limits.

This proves a small complete-trajectory training/resume workflow functions on this Linux host. It is not a capability evaluation, and four mechanics updates do not establish learned improvement.

## Engineering verification

- 50 unit/numerical tests executed: 49 passed, one historical MLX numerical test skipped
- Tiny random-model PyTorch test verifies assistant-only gradient positions, real LoRA updates, exact adapter reload outputs, optimizer/RNG restoration and next-loss agreement
- Thirty training candidates and thirty frozen evaluation cases passed their existing validators; validation did not grant new human approval
- Console installation, Python compilation and Linux `core1 doctor` passed
- Resource timeout termination, input drift rejection, immutable source archiving and checkpoint overwrite refusal covered by tests
- Frozen run inputs were retained and verified against their recorded hashes, preserving reproducibility across subsequent source edits
- Original reports, seed data, approval ledger and evaluation targets were not changed

A Linux CPU numerical CI job is prepared. Remote CI has not been run at the time this report was written. Windows, CUDA and macOS PyTorch execution remain unverified; portable training currently fails closed on non-CPU devices because accelerator RNG restoration is not implemented.

## Next scientific step

Do not scale training yet. Review checkpoint provenance, tokenizer/decoding compatibility and the deliberately short non-thinking inference protocol. Any precision or thinking-mode diagnostic needs its own declared development-data protocol and must not overwrite this result or repeatedly tune the retention bank. A later learning comparison requires a meaningful untouched-model control.

Full structured evidence: [JSON report](portable-backend-008-009.json). Setup: [portable backend](../docs/portable-backend.md). Protocols: [008](../configs/experiment-008.md), [009](../configs/experiment-009.md).

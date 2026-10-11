# Experiment 008: portable backend commissioning

Declared October 11, 2026 before model execution. Linux CPU PyTorch with pinned upstream Qwen/Qwen3.5-2B, BF16, is a separate backend/precision baseline from MLX-community 4-bit. Neither their checkpoint equivalence nor timing equivalence is assumed. No learned improvement will be inferred across these backends.

First run a one-case infrastructure smoke with the original JSON response protocol. This is a functionality check, not a retention score. If successful within guards, run twelve original retention cases, JSON then bare-answer, each in a fresh worker. The declared model revision, seed 17, greedy generation, no thinking, 192 new-token cap, four CPU threads, and resource limits are frozen in portable-cpu.json and run metadata. No prompt tuning or automatic resource-stop retry. No final-test data is loaded. No training or adapter is loaded in this experiment.

Score full responses through the existing strict completion-aware grader. Resource timeout, partial case lists, changed inputs, and parent/worker grading disagreement invalidate completion. Preserve all outputs in new ignored run directories. Report whole-run time and per-response time separately; do not claim TTFT from the unstreamed implementation. Record runtime versions, hardware, source/data/checkpoint hashes and resource samples. At least 6/12 and one correct in every retention family is needed for usable retention controls. A one-case smoke cannot satisfy that gate.

Model download is explicit and uses official Hugging Face snapshot files with upstream LFS checksums. Inference is offline and disallows remote code. Existing reports, Mac model artifacts, review approvals and evaluation targets remain unchanged. No hosted compute spending is authorized.

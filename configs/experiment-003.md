# Experiment 003: approved-data adapter smoke test

Established October 6, 2026, before training. The founder accepted all thirty current seed candidates after review; their hashes and acceptance records are retained.

**Purpose:** Verify adapter training, finite gradients, checkpoint saving and exact restoration of adapter weights, Adam state, random state and data cursor. No capability improvement is measured or claimed here. Pilot learning comparisons still require independent validation, retention and execution banks.

**Settings:** Pinned local 4-bit checkpoint; last decoder block only; query and value projections; LoRA rank 4, scale 8, dropout zero; Adam learning rate 0.00001; batch size one; seed 17; maximum complete-example length 160 tokens; ten initial updates and two resumed updates in a fresh worker. Mask the prompt and train the final assistant response. Preserve complete examples; never truncate them to fit. Execution examples longer than 160 tokens are excluded intact from this smoke run, with IDs and lengths recorded. No validation loss or test score is produced.

**Primary exit gate:** Every selected record has current human approval; all selected examples render with the pinned tokenizer and fit the sequence cap; all losses and gradient norms are finite; gradient norms are positive; adapter files save; the fresh worker restores optimizer state and checks the next-example loss against the checkpointed reference within 0.00001; subsequent updates change the adapter hash. Run two additional model inference tokens with the resumed adapter to verify load compatibility, without grading capability.

**Resource gate:** Keep the existing MLX 3 GiB allocation cap, 4 GiB process RSS limit, 4 GiB disk headroom and five-second 256 MiB swap-growth limit. Maximum 600 seconds per worker. External telemetry and library networking are disabled. No teacher, hosted compute or production fixture is used.

If the smoke run fails, preserve its logs and checkpoint if any, report the failing gate, and reduce sequence or adapter scope for a separately recorded retry. Do not weaken the resource limits. A successful smoke checkpoint remains a research artifact, not a release candidate.

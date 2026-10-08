# Experiment 006: complete execution-trajectory training feasibility

Declared October 8, 2026, before any training for this experiment. The existing twelve-update adapter did not improve reasoning. This experiment tests a corrected training mechanism and its resource requirements, not a larger learning run or a capability claim.

## Review findings and scope

Experiment 003 deliberately supervised only the final assistant response and excluded whole execution examples above its short sequence cap. Reusing that loss for longer examples would still leave tool-call tokens unsupervised. Correct the mask to supervise every generated assistant turn, including tool calls and final replies, while masking system/user/tool messages and forced assistant prefixes. Verify every tokenized prefix against the pinned template. Keep the thirty existing human-approved seed records unchanged.

Prepare all thirty full transcripts with the pinned tokenizer, thinking disabled, no truncation, maximum sequence length 384, and explicit target-token spans. Preparation may run without loading model weights. Check that each execution transcript supervises each tool-call turn and its final reply; inspect decoded spans in the preparation artifact. Tool results must have no supervised positions. Record candidate/review hashes, tokenizer/model manifest, exact prepared examples, source and dependency hashes.

For the smoke update order, first choose the longest authorized execution record and longest approval-blocked execution record (ties by ID), then one distinct remaining authorized and one distinct remaining approval-blocked record (lexical ID). Put the remaining records after those four. Train two updates in one worker, then restore and train two more updates in a fresh worker. This ensures the actual updates cover full execution traces, including approval handling. Unused prepared examples do not count as trained examples.

## Fixed training and resource settings

Start a fresh adapter from the pinned untouched quantized checkpoint, not the earlier smoke adapter. Last decoder block's value projection only, rank 2, scale 4, dropout zero, Adam learning rate 0.00001, batch size one, seed 17. Compute mean cross-entropy over all assistant target tokens. The cap applies to the complete transcript, not just supervised tokens.

Use the original 3 GiB MLX, 4 GiB RSS, 4 GiB free disk, five-second sustained 256 MiB system-swap growth and 600-second per-worker limits. Record a single system-swap baseline at the start of training and preserve it across both workers; do not reset the baseline after a phase. Any resource stop leaves the run incomplete and retains logs. No automatic retry. Insufficient disk marks the prepared plan blocked before a worker starts; the same untouched plan can be launched after the user resolves disk pressure. No hosted compute, model downloads, live servers or final-test data.

## Exit gate

All thirty approved transcripts fit intact; every action turn receives supervised tokens; no tool-result or user tokens are supervised; four prescribed execution updates have finite losses and positive finite gradients; saved adapter tensors, Adam state, RNG and cursor restore exactly; next-example loss matches within 0.00001; resumed updates change the adapter hash; inference still loads. Record actual trained IDs, token lengths, token/turn supervision coverage and resources separately from capability metrics.

Bind the checkpoint to the exact data, model, parameters and runtime hashes so a changed plan cannot resume an incompatible state. A success establishes full-trajectory training feasibility only. It does not override the failed learning gate from experiments 004/005 or authorize expansion on the strength of a smoke result.

The next capability comparison requires a useful retention baseline. For future advancement decisions, require at least 6/12 correct retention controls and at least one correct case in each retention family before assessing non-regression. Historical experiment 004/005 metrics remain as recorded. Diagnose output-protocol failures before treating the old near-zero retention scores as a model-retention test.

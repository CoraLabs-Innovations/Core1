# Experiment 003 reduced retry

Established October 6, 2026, after two initial adapter attempts stopped on sustained system swap growth. Those attempts produced finite losses and gradients but did not save a checkpoint. The second attempt repeated identical settings after system state changed; it also failed, motivating this reduction.

Keep the same approved seed bank, ten initial updates, two resumed updates, Adam learning rate 0.00001, seed 17 and all resource limits. Reduce complete-example sequence cap from 160 to 128 tokens, rank from 4 to 2, scale from 8 to 4, and adapter targets from query plus value projections to the last block's value projection alone. Exclude complete examples that do not fit; never truncate them.

Compute cross-entropy only on the final assistant response positions. This is equivalent to prompt masking but avoids allocating loss tensors for the prompt. Record selected IDs, token lengths, data hashes and source hashes. Preserve the original failed runs. Keep Experiment 003's finite-gradient, checkpoint, fresh-worker resume and inference-compatibility exit gates. No quality or generalization claim is made.

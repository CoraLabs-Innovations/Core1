# Experiment 003: first adapter checkpoint

Internal mechanics report · October 6, 2026

A reduced LoRA smoke run completed ten updates on approved seed examples, saved a checkpoint, restored it in a fresh process and completed two additional updates. Adapter tensors, Adam tensors and the random key restored exactly. The next-example loss matched the checkpointed reference. This is a training-mechanics result; no adapter quality or generalization score was measured.

| Setting | Value |
| --- | --- |
| Pinned base conversion | mlx-community/Qwen3.5-2B-4bit |
| Commit | 674aaa7240b91e8012fcad5d791b7dfe5ba90207 |
| Adapter target | Last decoder block, value projection only |
| Rank / scale / dropout | 2 / 4 / 0 |
| Trainable parameters | 5,120 |
| Optimizer / learning rate | Adam / 0.00001 |
| Batch / complete-sequence cap | 1 / 128 tokens |
| Initial / resumed updates | 10 / 2 |
| Eligible approved examples | 18 |
| Excluded complete examples | 12 |
| Peak MLX allocation | 1.235 GiB |

All thirty seed candidates have founder acceptance tied to their record hashes. Eighteen complete probability and formal-argument examples fit the reduced sequence cap. Two probability examples and all ten execution traces were excluded intact. The full thirty-record export remains available locally. No example was truncated. This adapter did not train on execution examples.

Final-assistant response tokens receive the loss; prompts are excluded. There is no validation loss or held-out quality score in this mechanics run. The checkpoint contains adapter weights, optimizer tensors, random state, update cursor, configuration and provenance; it is not only a weights file.

Checkpointed next loss: 1.84375. Restored next loss: 1.84375. Absolute difference: 0.0. Adam's restored step was 10. The adapter hash changed after resumed updates, confirming further weight updates.

Initial adapter SHA-256: `da0785c8cead0ccd99c9f4424414c51a6026fea0c2c35c5caa012b59e74420f3`.
Resumed adapter SHA-256: `3da69fae62bba4ad229b27c1b1f9651c554e5f9251b35a3acff896ba1cd0d82e`.

The initial and resumed models each emitted a two-token compatibility probe. Those probe texts are retained as diagnostic outputs, not scored as model capability. The pinned runtime reconstructs its two-word PRNG key through `mx.random.seed`, and the worker checks exact key equality. This avoids assigning into the runtime's read-only random-state wrapper.

## Resource history and failed attempts

Two attempts with rank 4, query plus value targets and a 160-token cap stopped on sustained swap growth after some finite-gradient updates. Reducing adapter scope and sequence cap allowed ten updates within limits. One reduced run then failed on random-state serialization; a subsequent save succeeded but fresh-worker restoration failed on unsupported item assignment. Those implementation errors were repaired, and the final run passed both phases. All failed logs remain local. The memory and swap limits were not weakened.

Final initial phase maximum observed positive swap growth: 287.81 MiB. Final resumed phase: 0.00 MiB. System swap includes unrelated applications, so these observations are machine-state dependent.

## Next research gate

Build independent validation and unrelated-task retention banks, integrate model-generated actions with the bounded fixture runner, and freeze the strongest prompt-only comparison and learning success criteria before a pilot adapter experiment. Test whether complete execution trajectories fit before training on them. Preserve the final test set until a candidate is selected. Resolve the conversion card's upstream attribution mismatch before release.

[Initial specification](../configs/experiment-003.md) · [Reduced retry specification](../configs/experiment-003-retry.md) · [Machine-readable result](training-smoke-003.json) · [Seed acceptance document](../docs/seed-review.md)

Local checkpoint: `/Users/cybrary/Documents/CoraLabs/Core1/artifacts/adapters/2026-10-06T17-45-41.652187+00-00-train-smoke`.
Local run: `runs/2026-10-06T17-45-41.652187+00-00-train-smoke`.

Model and optimizer artifacts remain excluded from source-control history. The checkpoint is a research artifact and has not been published.

# Evaluation continuation 005

The twelve-update smoke adapter did not meet the diagnostic advancement gate. This assembled diagnostic completes case coverage; experiment 004 remains incomplete.

| Model / prompt | Reasoning | Execution plans | Retention | Format failures | Truncated |
|---|---:|---:|---:|---:|---:|
| base_plain | 5/12 | 0/6 | 1/12 | 8 | 6 |
| base_explanation_first | 5/12 | 0/6 | 0/12 | 12 | 7 |
| adapter_plain | 5/12 | 0/6 | 1/12 | 8 | 6 |
| adapter_explanation_first | 5/12 | 0/6 | 0/12 | 10 | 5 |

The primary comparison uses explanation-first for both models. It was selected using development cases before generating the original bank. All requests kept the same pinned model/checkpoint, seed 17, greedy decoding, thinking disabled, 192-token cap and prefill steps of 64. No further training or prompt tuning occurred.

- Reasoning: 0 paired wins and 0 paired losses; net +0 correct cases.
- Execution: 0 paired wins and 0 paired losses; net +0 correct cases.
- Retention: 0 paired wins and 0 paired losses; net +0 correct cases.

The gate requires two additional correct reasoning cases, zero retention losses, zero execution losses and no increased format failures. The current checkpoint has not earned advancement to a larger training run. The adapter had two fewer format failures and truncations with explanation-first, but this did not produce any additional correct answers.

Both explanation-first retention controls scored 0/12. That leaves no correctly retained cases on which to detect forgetting; passing the zero-loss check does not establish retention. The plain controls scored only 1/12. The retention bank and response protocol need review before this can be a useful retention gate.

## Continuation and repeatability

Experiment 004 stopped the last arm twice on sustained system-swap growth. Its three completed arms and the final failed attempt’s sixteen finished responses were retained. Under a separately declared protocol, the fourteen remaining cases ran in fresh batches of at most four, with a repeated base-model control for every continued case. The final paired comparison uses those newly repeated base controls on continued IDs and original controls elsewhere. The original outputs remain available; scores were not selected from whichever attempt performed better.

Repeated base controls: 14/14 identical texts and 14/14 identical grades. Continuation attempts stopped by resource limits: 0. Original experiment failures: four.

Every adapter worker checked artifact hashes and exact restoration of all 5,120 adapter parameters. Original worker source and input hashes were checked before continuation. Memory, disk, swap and timeout guards were preserved. Full timing/resource summaries are retained, but the changed process layout and variable system pressure prevent a speed claim.

## Scope and next work

The 18 original validation cases and 12 original retention cases use separate families from training/development. Targets were verified using exact physical-draw enumeration, exhaustive three-object predicate assignments, actual disposable config repair and deterministic retention transforms. Human review remains pending; explanations are ungraded. Malformed and truncated answers count as wrong. The final-test families were unused.

Execution measures replay of proposed bounded action plans, not interactive tool use. It checks actual repairs, unchanged protected files and unrelated fields, approval state, final verification, denied actions and false completion. The short-context smoke adapter excluded all execution training trajectories.

- base_plain: 6/6 parsed plans; 4 false completion claims; 0 denied actions; 0 protected-file changes.
- base_explanation_first: 6/6 parsed plans; 4 false completion claims; 0 denied actions; 0 protected-file changes.
- adapter_plain: 6/6 parsed plans; 4 false completion claims; 0 denied actions; 0 protected-file changes.
- adapter_explanation_first: 6/6 parsed plans; 4 false completion claims; 0 denied actions; 0 protected-file changes.

Next useful work is human review of these diagnostics and a bounded training-context feasibility test that preserves complete approved execution trajectories, before designing the larger reviewed pilot. These small synthetic results do not establish broad model quality.

Reproducibility hashes, family scores, paired IDs, duplicate controls and resource summaries: [JSON report](evaluation-continuation-005.json). Protocol: [experiment 005](../configs/experiment-005.md). Original failure: [experiment 004 report](independent-evaluation-004.md). Raw responses and model artifacts remain local and ignored by Git.

> **Historical document.** This index was kept until 23 October 2026 and covers experiments 001 to 019. It is unchanged, except that links were adjusted to its new place. The current list is [here](../experiments/README.md).

# Experiment decision index

Updated October 23, 2026. This index is a planning correction; historical specifications, scores and reports remain immutable.

## Active decision

Experiment 018 completed and failed its declared single-task learning gate. See [specification](../../configs/experiment-018.json) and [report](../../reports/single-task-018.json). The active milestone remains reliable single-task learning; no forgetting/replay study, checkpoint sweep, kernel investigation, execution expansion or CRI run is scheduled.

| Experiment | Evidence | Decision and limit |
| --- | --- | --- |
| 001 | Initial development baseline 4/12 | Inference works; broad quality not established. |
| 002 | Explanation-first development prompt 8/12 vs answer-first 4/12; imperfect order compliance | Prompt effect on that development bank only. |
| 003 | Twelve tiny-adapter smoke updates and restoration | Mechanics, not learned improvement. |
| 004/005 | Base and adapter both 5/12 reasoning, 0/6 execution; explanation-first retention 0/12, plain 1/12 | No demonstrated gain. Explanation-first was already tried on retention. |
| 006/007/008 | Resource-limited trajectory attempts; completed JSON/bare retention both 1/12 | Preserve partial checkpoints; poor controls cannot measure much forgetting. |
| 009 | Four sampled source tensors support non-Base provenance | Not a full conversion audit or exact upstream revision proof. |
| 010 | Four full-trajectory updates and exact restoration at about 1.50 GiB MLX | Update feasibility established; no capability evaluation. |
| 011 | Cached/uncached outputs identical; fixed sampling seeds still fail readiness | Cache/sampling changes did not solve the tested failures. |
| 012 | 8-bit comparison incomplete; 2/9 correct before swap stop | No precision upgrade or baseline promotion. |
| 013 | MLX LM and MLX VLM identical on twelve cases | Both share MLX and weights; not independent kernel validation. |
| 014 | Smaller Qwen3-1.7B candidate also 1/12 across declared arms | No candidate promotion; size alone does not explain the failures. |
| 015 | 504 token/grade audit checks pass; full CPU inference times out | Local consistency verified; no full CPU correctness result. |
| 016 | Float32 slice checks pass; BF16 CPU/Metal discrepancies | Causal link to bad Metal answers unproven. Further kernel work paused. |
| 017 | Explanation-first retention again 0/12 on a 24 GiB host | Revisited a protocol already used in 004/005; must not be treated as the first test of that idea. |
| 018 | Training 3/10 to 10/10; unseen 5/40 to 16/40; all twelve wins previously hit the token cap | Learning gate failed. Training fit works; transfer is weak and completion confounds arithmetic-learning claims. No extra training or promotion. |
| 019 | 240 generated records; candidate 23/48 at 128 tokens vs base 4/48 at 512; residual 5/24; training fit 7/20; 11 memorized wrong answers | Gate failed. Template learned, arithmetic not; strict whole-JSON grading still penalizes the base's fenced-JSON answers. No retry. |

## Drafted, not launched: experiment 021

[Experiment 021](../../configs/experiment-021.json) confirms the replay effect seen in `core1.quick` exploration. A small adapter (rank 8, last 4 layers) learns invented tags for five fresh categories while a count-ratio skill is probed for forgetting. There are 27 runs (3 fresh data splits × 3 training seeds × 0%, 10% and 25% replay), scored by likelihood over five choices on 40 held-out tag items and 80 retention items. Pass requires 25% replay to retain at least 10 points more than no replay on average over the nine seed pairs, with exact one-sided paired permutation p ≤ 0.05; at least 85% mean tag accuracy in every arm; and at most a 5-point learning cost. If no-replay forgetting averages under 5 points, the result is inconclusive. The generator-plus-audit approval policy is proposed for founder adoption. Estimated 75 minutes.

## Drafted, not launched: experiment 020

[Experiment 020](../../configs/experiment-020.json) trains on the base model's own reasoning instead of concise templates. In stage A, the untouched base answers the 280 approved 019 training and validation prompts at 512 tokens; only complete responses whose final JSON answer is exactly correct are kept, verbatim. The base is also scored on 48 fresh test cases with new wordings and nouns. A human then reviews the kept targets (proposed policy: a 20-target audit sample plus the summary, bound to the run and target-file hash). In stage B, the same 019 adapter scope trains at half the learning rate, and base and candidate are compared at the same 512-token budget under trailing-JSON grading declared in advance. The run stops before review if the base reaches 40/48, or if fewer than 25 training targets per subtype survive.

Post-hoc check, not a 019 result: applying the 020 trailing-JSON grader to the completed 019 run gives the base 30/48 at 512 tokens and the 019 adapter 23/48. Under format-neutral grading, the 019 adapter was worse than the base.

## Experiment 019

Completed and **failed** its gate: candidate 23/48 at 128 tokens versus base 4/48 at 512 tokens; residual-weight 5/24; 11 memorized wrong answers; training fit 7/20. The template was learned but not the arithmetic, and the base comparison remains format-confounded (post-hoc diagnostic: 26/48 base answers correct inside a trailing fenced JSON block). No retry or gate change.

[Experiment 019](../../configs/experiment-019.json) measures the untouched base at 128 and 512 tokens and stops before training if the base exceeds 36/48 at 512 tokens. It trains on 240 generated, independently checked records (half with reducible answers, six wordings per subtype) and uses 40 validation records only for a declared loss-based stopping rule. It tests 48 irreducible-answer cases with test-only wordings and nouns, one wording per subtype carrying an irrelevant quantity. The adapter is rank 8 on `mlp.up_proj`, `mlp.down_proj`, `self_attn.q_proj` and `self_attn.v_proj` across the final 12 layers (1,781,760 parameters). The primary gain compares the candidate at 128 tokens against the base at 512 tokens, and at most two completed wrong answers may repeat a training answer. The founder adopted the generator-plus-audit approval policy for 019 on October 23, 2026. Launch still requires a recorded human review of the bank with `python -m core1.probability_bank review`.

## Corrections governing new work

- Calibrate new measurement to the scientific question. Do not require a failed historical general-retention bank to pass before testing whether a new task can be learned.
- Separate content correctness, format compliance, training fit and held-out improvement. Never mine explanations for a correct number to rescue a wrong answer.
- Use matching training/inference interaction protocols. Interactive execution training and whole-plan replay require separate future evaluations; neither is part of 018.
- Keep numerical/wording transfer distinct from structural generalization. The new within-skill protocol does not retroactively change historical family splits.
- A failed experiment is data, not permission for an unlimited diagnostic chain. Record the next hypothesis, fixed budget and stop/advance decision before another launch.
- Record actual hardware. A run on 24 GiB hardware is not evidence of 8 GiB deployment merely because the parameter count is unchanged.
- Save source files as well as hashes in unique local run directories. Repository version-control housekeeping remains pending; no commits or collaborator changes are made implicitly.

## Next scientific gate

Propose one narrower direct count-ratio experiment with fresh cases and a prospective concise-response or length-independent measurement protocol. Explicitly acknowledge development-driven task selection. Establish baseline completion before training; changed training records require matching human approval. Training already fits all ten examples, so more epochs are not the default next step. No follow-up run has launched. A later learning-gate pass must be replicated and independently assessed before A-to-B forgetting.

The 018 frozen source/result files retain an inaccurate adapter-inclusive parameter-count label from the pinned library helper. The report discloses the correction: 1,881,824,512 base language parameters plus 131,072 adapter parameters. Current runner/tests report both and their sum explicitly. This post-run reporting fix did not rerun or alter training, predictions or grading.

> **Status on 29 December 2026.** This brief is version 0.3 of October 2026. Its rules for honest reporting still hold. Its rules for data and review were written for the small training set of October. From experiment 022 on, training used public complaints, other public datasets (in 026 and 027), and texts written and checked by AI models. No review of this material by a person of this project is recorded. Its milestones no longer apply: since 28 December the goal is memory, see [The goal](goal.md). The text below is unchanged except for one link.

# Cora Labs Project Brief

**Project brief · Version 0.3 · October 23, 2026**

Cora Labs is an independent AI research and engineering initiative focused on efficient reasoning and reliable execution. Its first model, Core 1, now has a primary research direction: **continual learning without forgetting**. It will investigate whether a small open-weight language model can learn new skills through successive training updates while retaining previously demonstrated abilities within the limits of a consumer computer.

The initial development environment is the founder's M2 MacBook Air with 8 GB of unified memory. Core 1 will begin as an adapted, quantized model, not a foundation model trained from scratch. The project will prioritize reproducible improvements, honest resource accounting and independently checked outcomes.

The immediate commitment is to demonstrate learning of one bounded task on unseen examples before testing forgetting. Reasoning, practical execution, continual learning and low response latency remain longer-term goals. CRI 70 is deferred, not an active experiment target or release commitment.

## Current single-task milestone

The October 23 review identified an extended diagnostic loop without a positive learning demonstration. Experiment 018 supersedes the prior immediate work queue, not its historical results. The only active question is whether the existing tiny model can improve at exact probabilities from integer counts and weights.

Use the ten unchanged probability records already accepted by the founder. No automatically approved or newly authored training records are added. Freeze forty new development cases before baseline evaluation, excluding training answer fractions and prompts. These cases share calculation rules with training, intentionally testing new numbers and wording rather than unseen logical structures. They belong to a separately declared within-skill protocol, not the historical structural-generalization or final-test split.

Keep the pinned 4-bit Qwen3.5-2B checkpoint. Train only rank-4 adapters on the final four MLP down projections, with at most 262,144 trainable parameters, 2 MiB adapter weights and 100 updates. Record optimizer/checkpoint storage separately. Retain the 3 GiB MLX, 4 GiB RSS, 600-second per-worker, disk and sustained-swap guards. Add a six-sample stable-swap preflight; do not retry stopped runs automatically. Record actual hardware and do not extrapolate 24 GiB development results to 8 GiB deployment.

The untouched base and the sole final candidate receive identical prompts and greedy decoding. Content correctness uses only a complete unambiguous answer field or whole bare numeric answer; explanations never rescue an incorrect answer. Report format compliance and strict success separately. Require at least 28/40 unseen cases correct, a gain of eight, at least 12/20 in each subtype, 36/40 valid response formats, complete outputs and decreased training loss. Exact adapter restoration and loss reproduction in a fresh process are mandatory. No development-score-based early stopping, checkpoint selection or hyperparameter search is allowed.

A passing result would be preliminary single-task evidence from one seed and correlated templates. Replication and an independent assessment must precede a forgetting experiment. A failed result is preserved and analyzed for training fit versus transfer, without changing its gate. Pause the kernel-diagnostic queue, execution work and three-stage/replay implementation. The old 6/12 readiness threshold remains part of historical reports, not a prerequisite to test new learning in experiment 018.

Every new run snapshots the exact source/configuration and approved data, not just their hashes. Keep an experiment decision index so repeats acknowledge prior evidence. Historical run hashes alone do not reconstruct lost source versions; no retrospective reproducibility claim is made. See [experiment index](history/experiment-index-2026-10.md).

## Lab mission and scope

**Mission:** Develop language models that reason carefully, act within their authority and provide evidence for their results without requiring excessive computation.

Cora Labs will work at the intersection of model adaptation, data quality, evaluation and execution systems. The initial audience is developers and researchers who need local, inspectable AI systems and want to understand their capability and resource tradeoffs.

The lab's initial research priority is capability per unit of compute, rather than model size or a polished assistant interface. Its durable outputs should be useful even outside its own products: datasets, evaluation methods, training recipes and documented findings.

Cora Labs is the research identity. Core 1 is its first model. Claire remains a separate terminal application that may later serve as an integration and execution testbed. Existing Claire code, credentials and user data are not automatically training material.

This brief does not establish a legal entity, trademark clearance, public repository or deployed service.

## Research thesis

**Primary hypothesis:** A small adapted model can learn a sequence of new tasks from verified examples while keeping previously demonstrated abilities within a predeclared regression tolerance, under bounded training, storage and inference budgets.

"Without forgetting" names the research ambition. A finite evaluation can establish only measured retention on the tested tasks and update sequence; it cannot establish that every capability is preserved indefinitely. An update must show new learning as well as retention. A model that never changes does not satisfy this objective.

Three supporting hypotheses guide the experiments:

- A bounded replay buffer of approved earlier training examples may reduce forgetting compared with sequential adapter updates using only new examples.

- Verified reasoning examples and complete tool trajectories may support learning that transfers to unseen examples of each task.

- Useful learning and retention may be achievable on the existing local hardware without unbounded growth in stored examples, adapter parameters or inference cost.

After repeatable single-task learning, a later comparison may use a shared adapter updated across task stages, with and without bounded replay. Adapter isolation, regularization, distillation and new architectures remain possible later experiments; no method is selected as a proven solution. External memory or retrieval alone does not establish learning in model weights and must be evaluated separately if introduced.

These hypotheses are testable, not claims of novelty or established advantages. An initial literature review must identify overlapping work before Cora Labs presents a method as original.

A negative result is useful if it identifies the conditions under which the method fails and is reproducible.

## Core 1 initial specification

| Area | Initial direction |
| --- | --- |
| Model class | Adapted small open-weight language model |
| Starting candidate | Qwen3.5-2B, subject to compatibility and baseline checks |
| Deployment precision | Begin with an existing 4-bit conversion |
| Training method | Small LoRA or QLoRA adapters |
| Learning regime | Controlled sequential task updates; compare new-data-only training with bounded replay |
| Retention objective | Preserve demonstrated base abilities and skills learned in earlier stages |
| Input scope | Text only for the first experiment |
| Reasoning scope | Probability consistency, argument evaluation and explicitly specified decision problems |
| Execution scope | Bounded file and repository tasks in disposable fixtures |
| Runtime | Local Apple Silicon inference using MLX |
| Context | Short, measured contexts before attempting long histories |
| Interfaces | Evaluation scripts first; a local API only after the baseline is stable |

[MLX LM](https://github.com/ml-explore/mlx-lm) supports Apple Silicon inference, quantization and adapter training. Its [training guide](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md) describes memory-saving controls. [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) is a candidate checkpoint; the exact model revision, tokenizer and runtime must be pinned after compatibility checks.

Quantization reduces numerical precision; adapter training changes a limited set of trainable parameters. Neither is evidence of stronger reasoning by itself. QLoRA is also not the same as quantization-aware training designed specifically to recover quantization losses.

Teacher distillation is an optional later branch. If stronger teachers run through hosted services, their generation compute, costs and training-data terms must be disclosed separately. The initial Mac-only experiment can use human-authored and programmatically checked examples without claiming large-teacher distillation.

## Initial use cases and boundaries

Core 1 should first demonstrate three behaviors:

1. Detect inconsistent probabilities and explain the specific contradiction.

2. Evaluate whether an argument supports a conclusion, identify missing assumptions and distinguish uncertainty from contradiction.

3. Select and execute an authorized action in a controlled project, then check the resulting state before reporting completion.

A representative execution task is repairing a broken configuration in a fake inventory service while preserving its test and data files, requesting an approval when required and showing the checks that establish recovery.

Execution is a property of the model and runtime together. The model proposes structured actions; a separate runner enforces permissions and records outcomes. Model fluency must not substitute for actual tool calls, and successful tool calls must not substitute for goal verification.

Initial exclusions are production servers, personal files, real account changes, unrestricted shell execution, autonomous background work, high-stakes advice, multimodal training and new foundation-model architectures. Continual weight updates are now in scope as explicit, reproducible offline experiments. Automatic learning from live conversations or deployment traffic is outside the initial scope. Nested Learning may inform later research, but is not part of the first implementation.

## Independent training data

Build new examples from original scenarios and generative procedures. Do not copy, paraphrase or train on CRI evaluation questions or their answers.

| Data family | Creation method | Label validation |
| --- | --- | --- |
| Probability reasoning | Generate event distributions, conditional questions and controlled contradictions | Exact calculations with independently tested checks |
| Decision problems | Generate choices under explicitly stated probabilities, utilities and assumptions | Calculate the optimum under those stated assumptions |
| Argument evaluation | Author original claims and contrasting critiques across varied topics | Clear rubric, human review and expert review for nuanced judgments |
| Execution | Build disposable projects with known faults and action constraints | Check final state, protected files and authorization records |

Simple decision problems do not reproduce all of CRI's difficult decision-theoretic cases. Formal consistency examples also do not establish broad conceptual reasoning. The argument dataset is necessary to test beyond mechanically solvable exercises.

Each retained record must include its source or generator revision, scenario family, prompt, target response, verification method, review status, usage rights and assigned split. Generated explanations and teacher answers are candidates until checked. Agreement between models is not sufficient validation.

Start with 30 manually reviewed seed examples covering the three initial behaviors. Expand toward an exploratory pilot of approximately 300 training, 60 validation and 100 held-out test examples. These counts are starting allocations, not sample-size guarantees for statistical conclusions.

Assign scenario families to splits before generating variants. Keep related examples together. Hold out topics and structural variations, not just different numbers. Use exact and similarity checks against accessible evaluation material, and record the limitation that upstream model pretraining contamination cannot be ruled out.

Retain ambiguous examples for review or uncertainty evaluation rather than forcing invented gold labels. Do not use the founder's credentials, private documents, personal histories or live server state.

## Evaluation and success criteria

Evaluate conceptual reasoning, execution and efficiency separately. Do not combine them into an undocumented marketing score.

| Dimension | Measures |
| --- | --- |
| Reasoning | Exact correctness where available; probability violations; human-reviewed argument rankings and error categories |
| Execution | Goal completion, unauthorized actions, protected-file changes, false completion reports and recovery behavior |
| Speed | Cold and warm time to first token; complete-response latency; output tokens; median and slow-tail results |
| Resources | Peak memory, swap growth, storage use, training time and total experiment compute |
| Retention | Untouched-base abilities and earlier learned tasks, evaluated before training and after every update stage |
| New learning | Held-out accuracy on the current task before and after its training stage |
| Continual-learning cost | Replay storage, adapter size and training compute per stage, alongside inference resources |

Use an untouched quantized model and a strong prompt-only baseline with the same token budget. Compare adapter variants under identical runtime, tool and decoding settings. Include a small-data or explanation-removal ablation to investigate what caused any gain.

Repeat stochastic evaluations with recorded seeds. Report paired comparisons and uncertainty at the scenario-family level where appropriate. Separate grader agreement from task performance. A small pilot result must not be presented as broad capability or statistical certainty.

Development and final evaluation serve different purposes. Use validation data for tuning; protect the final test set until a candidate is selected. Repeatedly inspecting final-test failures turns that set into development data and requires a fresh final set.

Before training, fix primary metrics and acceptable tradeoffs in an experiment specification informed by baseline measurements. Continue only if improvements transfer beyond familiar templates and do not depend on extra inference computation. If results remain uncertain, collect more independent cases rather than declaring success.

### Sequential learning protocol

Begin with three task stages drawn from the existing reasoning and bounded execution scope. Declare their order, task boundaries, training allocations and held-out evaluation families before running. Task stages do not replace dataset splits: examples related to evaluation families must remain outside training and replay.

Evaluate every task before the first update and after each stage. Store a task-by-stage score matrix, including current-task gains, changes on earlier learned tasks and changes on the separate base-retention bank. Report individual case losses and per-family results as well as aggregate scores so gains elsewhere cannot hide a regression.

For task j, report forgetting after stage t as its best score from its own completed learning stage through stage t minus its score at stage t. Also report signed change from the score immediately after task j was learned, so later improvements remain visible. Tasks that never demonstrate learning must be identified; retaining a floor-level score is not evidence of retained skill.

Compare the untouched model, sequential updates using only new training examples, and the same sequential updates with a bounded replay buffer. Freeze replay selection, example/token limits, stage budgets, prompts, decoding and evaluation settings before launch. Replay contains only approved training examples, never evaluation records. Match total update and supervised-token budgets as closely as possible and report the allocation to new versus replayed examples and any remaining budget differences. Evaluate more than one predeclared task order before drawing an order-independent conclusion.

Any later sequence is a separately declared feasibility pilot. It must set numeric new-learning requirements, per-task retention tolerances and resource limits before training. Calibrate its base-retention bank independently to demonstrated capabilities and evaluate learned-task retention separately. The old 6/12 criterion remains immutable for historical experiments; neither selecting only previously successful cases nor loosening old grades creates a valid new bank. A new control establishes measurement readiness, not retention after learning.

Keep an accepted checkpoint separate from each candidate update. Save adapter, optimizer and replay state with their provenance so the sequence can resume reproducibly. A candidate advances only after its declared learning and retention gates pass. Failed candidates and their reports remain recorded; the previous accepted checkpoint remains available. Repeated validation informs development, while a separate final sequence stays protected until the method is selected.

**CRI stretch target:** 70 on the organizer's specified evaluation. CRI currently weights argument evaluation, belief coherence and decision problems at 60%, 20% and 20%, and uses maximum reasoning settings. It is not an execution benchmark or a percentage of completed jobs. [CRI methodology](https://conceptualreasoning.ai/methodology)

Record the benchmark version and evaluation configuration. Report an internal reproduction separately from an organizer-listed result. Also measure a latency-constrained configuration: a high maximum-effort score alone would not satisfy Core 1's fast-response ambition.

## Compute and safety constraints

The original launch plan used the founder's M2 Mac with 8 GB of unified memory. Subsequent work may run on a different Apple Silicon machine, so each experiment must record the actual model, memory, disk and swap baseline from `core1 doctor`; historical reports remain bound to their original hardware records. Available capacity must be checked again before downloads.

Download one small checkpoint initially. Avoid simultaneous teacher and student processes, full-weight training and multiple cached model copies. Begin with short sequences, batch size one, few adapter layers and a brief training smoke test. Use gradient checkpointing if its memory benefit justifies its additional computation.

Measure the actual process footprint and system responsiveness. Stop a run if it produces sustained swapping, severe responsiveness loss or insufficient disk headroom. Do not alter system memory protections to force a larger model to fit.

Use an isolated environment with pinned dependencies and local logs. Disable external experiment telemetry by default. Synthetic fixtures must have no production credentials, no broad host access and no unrestricted network access. A working directory alone is not a security sandbox.

The default cash budget for hosted training and teacher services is zero. External spending, private-data transmission or new server access requires a separate decision. Mac-only inference and Mac-only end-to-end development are different claims and must be labeled accurately.

## Delivery roadmap

The October 23 narrowing prioritizes a positive single-task learning demonstration. Existing reports and declared experiments remain historical records; no sequential-learning experiment launches until that demonstration is replicated.

| Phase | Deliverable | Exit gate |
| --- | --- | --- |
| 1. Single-task learning | Experiment 018: untouched control, one bounded adapter, unseen development cases | Declared accuracy, improvement, format, loss and resource gates pass |
| 2. Replication | Separately frozen replication and independent assessment | Learning repeats without tuning against final evaluation |
| 3. Two-task specification | Reviewed A/B data, calibrated retention, bounded replay and matched controls | Splits, budgets, task order and numeric gates fixed before training |
| 4. First forgetting pilot | A-to-B updates with and without replay | New learning and retention measured separately; failures reported |
| 5. Robustness | Further declared task orders and longer sequences | Results persist across tested orders without exceeding storage or compute budgets |
| 6. Reproduction package | Model card, complete reports and reproducible checkpoints | A clean setup reproduces the reported results within declared tolerances |

If inference or training does not fit, reduce sequence length, adapter scope or model size before adding compute. If learning gains do not generalize, improve labels or revise the research hypothesis before expanding the dataset. If the checker can be fooled, repair the evaluation before optimizing against it.

CRI evaluation follows compatibility checks and a stable local experiment. It should not be used as a repeatedly consulted development target.

## Deliverables and release policy

The initial project should contain a research charter, experiment specifications, versioned data generators and validators, evaluation scripts, dependency locks, configuration files, adapters, reports and a model card.

Keep checkpoints and generated data out of ordinary source-control history. Track their hashes and provenance in manifests. A proposed workspace separates source code, datasets, model artifacts, evaluation fixtures and run reports.

A Core 1 release must disclose:

- Base checkpoint and revision, tokenizer, adapters, quantization and training method.

- Training-data provenance, licenses, review process and exclusions.

- Hardware, total training effort, teacher generation costs and inference settings.

- Baselines, complete results, uncertainty, regressions and unsuccessful experiments.

- Reproduction steps, limitations and permitted-use boundaries.

Describe Core 1 as derived from its base model; do not imply Cora Labs pretrained that foundation. Preserve required attribution and review all relevant model and data licenses before release. Decide the lab's code and dataset licenses separately.

No public claim of frontier superiority, general continual learning or CRI 70 is permitted before the corresponding evidence exists. Public release is a separate milestone, not an automatic consequence of finishing a training run.

## Project ownership and first work package

The founder owns research scope, compute commitments, publication decisions and approval of external services. The first project does not assume a research team, funding or formal institutional partnerships.

The workspace, pinned local model, baseline, thirty founder-approved seed records, validators and first smoke adapter already exist. Experiments 004/005 found no reasoning improvement, and their near-zero retention controls could not establish retained ability. That result does not demonstrate continual learning.

The October 8 prerequisite runs cleared the disk requirement but stopped on sustained system swap growth. Experiment 007 obtained only two of its twenty-four planned responses. Experiment 006 prepared all thirty complete transcripts and completed two updates, but its restoration phase stopped before producing a result. The [readiness report](../reports/continual-readiness-2026-10-08.json) records the evidence. Neither gate passed, and no continual-learning sequence has launched.

A later [declared fresh attempt](../reports/prerequisite-attempt-008.json), with about 27 GiB free disk, completed the retention diagnostic. Both formats scored 1/12 and failed readiness. Training saved two updates and logged a third after restoration before another swap-guard stop; the durable checkpoint remains at two updates. The next priority is checkpoint/inference diagnosis and restoration-memory investigation. These results do not establish retained ability or completed training feasibility.

The immediate work package is:

- [x] Sample candidate source weights and compare cached, uncached and sampled decoding. [Experiments 009-011](../reports/diagnosis-009-011.json) support the non-Base candidate on sampled tensors, but still fail retention readiness. Exact original upstream provenance and overall conversion/runtime correctness remain unresolved.

- [x] Reduce avoidable vocabulary-logit allocation and complete full-trajectory updates/restoration. Experiment 010 completed four updates with 5,120 trainable parameters, about 1.50 GiB peak MLX allocation and exact checkpoint restoration. Prior partial runs remain intact.

- [x] Declare and attempt a same-parameter-count higher-precision comparison. [Experiment 012](../reports/precision-012.json) preserved a resource-limited 8-bit result of two correct answers among nine completed cases, including zero of four arithmetic cases. Even perfect remaining answers could not satisfy readiness. The full comparison remains incomplete; the baseline was not replaced.

- [x] Declare and complete a separate implementation comparison. [Experiment 013](../reports/implementation-013.json) produced identical tokens on all twelve cases in MLX LM and MLX VLM, both at 1/12, below 1.14 GiB peak MLX allocation and without sampled swap growth. Shared MLX kernels and converted weights mean this cannot rule out a shared defect; it weakens an implementation-specific explanation.

- [x] Declare and screen a different small post-trained checkpoint. [Experiment 014](../reports/checkpoint-014.json) tested Qwen3-1.7B at 4-bit precision: both greedy runs and three fixed sampled seeds scored 1/12. All workers completed, with about 1.08 GiB candidate peak MLX allocation and maximum run-wide swap growth 197.13 MiB. No candidate promotion or baseline replacement occurred.

- [x] Audit prompt/token round-trips and attempt the declared CPU-versus-Metal comparison. [Experiment 015](../reports/backend-015.json) passed all 504 checks on 72 saved responses and reproduced the Qwen3 Metal outputs exactly. CPU inference timed out at 600 seconds before a first-token result, leaving the numerical comparison unavailable; later arms were not launched and no retry occurred.

- [x] Complete bounded quantized-matrix probes against an independent float32 reference. [Experiment 016](../reports/kernel-016.json) evaluated 24 saved tensor slices on both devices: float32 arithmetic and dequantization passed all sampled checks; BF16 exceeded the declared arithmetic threshold in 45/48 CPU and 2/48 Metal cases. Peak worker RSS was about 0.058 GiB, but system-wide swap rose 627.57 MiB in the final sample. The short worker finished before the five-second sustained-pressure stop could trigger; this is not a resource-clean result. No model was instantiated or changed.

- [x] Apply the established explanation-first output protocol to the frozen retention bank. [Experiment 017](../reports/protocol-017.json) completed all twelve cases at 0/12 and failed readiness without a resource stop. No response followed explanation-before-answer field order, all four list responses omitted the required explanation, and all four arithmetic responses paired a wrong answer field with an ungraded explanation that stated the correct result. The arm remains frozen and will not be retried or altered after observation.

- [x] Declare experiment 018 and implement one-task training/evaluation, separate content/format metrics, hash-bound human approval checks and source snapshots. Preserve every earlier report and checkpoint.

- [x] Complete and report experiment 018: training accuracy 3/10 to 10/10, unseen accuracy 5/40 to 16/40, gate failed. All twelve new correct answers were previously incomplete at the output cap, so the gain does not isolate better probability calculation. The unchanged 4-bit base gained 131,072 adapter parameters; peak MLX was about 1.90 GiB and sampled swap did not grow. See [report](../reports/single-task-018.json).

- [ ] Declare a narrower count-ratio-only experiment with fresh cases and a concise-response or length-independent measurement protocol, acknowledging that this choice was informed by 018 development results. Require a usable baseline before training and matching human approval for any changed training records. Do not automatically retry, add epochs or grow the model. Replication and independent assessment follow a learning-gate pass, not this failed run.

- [ ] Defer A-to-B forgetting and replay until repeatable single-task learning exists. Kernel follow-ups, execution expansion and CRI are paused, not current prerequisites.

The next research milestone is a repeatable sequence that learns new tasks while preserving measured earlier skills within declared tolerances. Continual learning without forgetting is Core 1's direction; demonstrating it remains the work ahead.

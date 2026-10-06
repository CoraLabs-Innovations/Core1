# Cora Labs Project Brief

**Project brief · Version 0.1 · October 6, 2026**

Cora Labs is an independent AI research and engineering initiative focused on efficient reasoning and reliable execution. Its first model, Core 1, will investigate whether carefully verified training examples can improve a small open-weight language model within the limits of a consumer computer.

The initial development environment is the founder's M2 MacBook Air with 8 GB of unified memory. Core 1 will begin as an adapted, quantized model, not a foundation model trained from scratch. The project will prioritize reproducible improvements, honest resource accounting and independently checked outcomes.

The long-term stretch target is a score of 70 on the Conceptual Reasoning Index, alongside practical execution capability and low response latency. That target is not a forecast or a release commitment. The first commitment is to establish a baseline and test whether the proposed training method produces improvements on unfamiliar problems.

## Lab mission and scope

**Mission:** Develop language models that reason carefully, act within their authority and provide evidence for their results without requiring excessive computation.

Cora Labs will work at the intersection of model adaptation, data quality, evaluation and execution systems. The initial audience is developers and researchers who need local, inspectable AI systems and want to understand their capability and resource tradeoffs.

The lab's initial research priority is capability per unit of compute, rather than model size or a polished assistant interface. Its durable outputs should be useful even outside its own products: datasets, evaluation methods, training recipes and documented findings.

Cora Labs is the research identity. Core 1 is its first model. Claire remains a separate terminal application that may later serve as an integration and execution testbed. Existing Claire code, credentials and user data are not automatically training material.

This brief does not establish a legal entity, trademark clearance, public repository or deployed service.

## Research thesis

**Primary hypothesis:** Training a small model on verified examples of reasoning and action selection will improve performance on held-out problem families at a fixed inference budget, compared with the same untouched model and strong prompt-only baselines.

Three supporting hypotheses guide the experiments:

- Concise explanations that identify decisive assumptions and counterexamples may provide better learning signals than unnecessarily long answers.

- Verified tool trajectories may improve execution more reliably than training on command descriptions alone.

- The gains may survive 4-bit deployment without unacceptable regressions in latency or unrelated capabilities.

These hypotheses are testable, not claims of novelty or established advantages. An initial literature review must identify overlapping work before Cora Labs presents a method as original.

A negative result is useful if it identifies the conditions under which the method fails and is reproducible.

## Core 1 initial specification

| Area | Initial direction |
| --- | --- |
| Model class | Adapted small open-weight language model |
| Starting candidate | Qwen3.5-2B, subject to compatibility and baseline checks |
| Deployment precision | Begin with an existing 4-bit conversion |
| Training method | Small LoRA or QLoRA adapters |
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

Initial exclusions are production servers, personal files, real account changes, unrestricted shell execution, autonomous background work, high-stakes advice, multimodal training, continual weight updates and new foundation-model architectures. Nested Learning may inform later research, but is not part of the first implementation.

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
| Retention | Performance on a separate bank of unrelated tasks before and after training |

Use an untouched quantized model and a strong prompt-only baseline with the same token budget. Compare adapter variants under identical runtime, tool and decoding settings. Include a small-data or explanation-removal ablation to investigate what caused any gain.

Repeat stochastic evaluations with recorded seeds. Report paired comparisons and uncertainty at the scenario-family level where appropriate. Separate grader agreement from task performance. A small pilot result must not be presented as broad capability or statistical certainty.

Development and final evaluation serve different purposes. Use validation data for tuning; protect the final test set until a candidate is selected. Repeatedly inspecting final-test failures turns that set into development data and requires a fresh final set.

Before training, fix primary metrics and acceptable tradeoffs in an experiment specification informed by baseline measurements. Continue only if improvements transfer beyond familiar templates and do not depend on extra inference computation. If results remain uncertain, collect more independent cases rather than declaring success.

**CRI stretch target:** 70 on the organizer's specified evaluation. CRI currently weights argument evaluation, belief coherence and decision problems at 60%, 20% and 20%, and uses maximum reasoning settings. It is not an execution benchmark or a percentage of completed jobs. [CRI methodology](https://conceptualreasoning.ai/methodology)

Record the benchmark version and evaluation configuration. Report an internal reproduction separately from an organizer-listed result. Also measure a latency-constrained configuration: a high maximum-effort score alone would not satisfy Core 1's fast-response ambition.

## Compute and safety constraints

The launch plan uses the existing M2 Mac with 8 GB of unified memory. Approximately 23 GB of available storage was observed during planning; available capacity must be checked again before downloads.

Download one small checkpoint initially. Avoid simultaneous teacher and student processes, full-weight training and multiple cached model copies. Begin with short sequences, batch size one, few adapter layers and a brief training smoke test. Use gradient checkpointing if its memory benefit justifies its additional computation.

Measure the actual process footprint and system responsiveness. Stop a run if it produces sustained swapping, severe responsiveness loss or insufficient disk headroom. Do not alter system memory protections to force a larger model to fit.

Use an isolated environment with pinned dependencies and local logs. Disable external experiment telemetry by default. Synthetic fixtures must have no production credentials, no broad host access and no unrestricted network access. A working directory alone is not a security sandbox.

The default cash budget for hosted training and teacher services is zero. External spending, private-data transmission or new server access requires a separate decision. Mac-only inference and Mac-only end-to-end development are different claims and must be labeled accurately.

## Delivery roadmap

The following is a six-week planning sequence, not a guaranteed completion schedule. Each phase depends on its exit gate.

| Phase | Deliverable | Exit gate |
| --- | --- | --- |
| Week 1 | Isolated environment, pinned model and baseline report | Inference is reproducible and fits the machine without sustained memory pressure |
| Week 2 | Seed dataset, rubric, validators and family-based splits | Labels and split boundaries pass review |
| Week 3 | Training smoke test and first adapter | Checkpoint saves and resumes; training stays within the measured resource envelope |
| Week 4 | Controlled comparisons and ablations | Held-out results identify improvement, uncertainty or a clear failure mechanism |
| Week 5 | Bounded execution fixtures and runtime integration | Actions are genuinely executed and completion is checked independently |
| Week 6 | Reproduction package, model card and research report | A clean setup can reproduce the reported experiment within declared tolerances |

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

The immediate work package is:

- [ ] Establish a separate Cora Labs workspace without modifying Claire's existing implementation.

- [ ] Pin a small model and verify local text inference.

- [ ] Record baseline quality, latency, memory and storage.

- [ ] Author and review the first 30 independent examples.

- [ ] Implement validators and family-based splits.

- [ ] Set primary metrics and tradeoff limits before training.

- [ ] Run a short adapter-training smoke test.

- [ ] Publish an internal comparison report before scaling.

The first milestone is a repeatable local experiment that makes clear whether the proposed method helps. The lab earns credibility through independently reproducible work; the CRI stretch target remains an ambition to test rather than a result to assume.


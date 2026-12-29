> **Historical document.** This was the front page of the repository until 29 December 2026. It is kept unchanged, except that links were adjusted to its new place. Parts of it are out of date: the repository is public now, and the "active milestone" of October is no longer the goal. Start at the [current front page](../../README.md) or [the goal](../goal.md).

# Core 1

Core 1 is Cora Labs' first local model-adaptation experiment, focused on **continual learning without forgetting**: learning new skills through successive updates while preserving previously demonstrated abilities. Initial experiments used an M2 MacBook Air with 8 GB of unified memory; every run records the actual machine through `core1 doctor` because the execution host may change. Research scope, the sequential-learning protocol and ownership are defined in [the project brief](../research-brief.md).

This is the research direction adopted October 8, 2026, not an achieved capability. On October 23 the immediate milestone was narrowed to **learning one task before testing forgetting**. Sequential orchestration, replay, execution expansion and CRI work are deferred.

## Memory experiments, December 2026

The current direction is memory: keep a record right through many changes, and learn from each answer a person gives. All worlds in 029 to 032 are invented, the person is simulated, and none of this shows that memory is solved.

| Experiment | Question | Outcome |
|---|---|---|
| [022](../../reports/experiment-022.json) to [025](../../reports/experiment-025.json) | Learn five decisions in turn on public bank complaints | Forgetting fixed. About 2.5 points better than word counting, below the 3-point mark |
| [026](../../reports/experiment-026.json) to [028](../../reports/experiment-028.json) | Work out a changed rule from 30 reviewed cases | Best score in both tests, but the 5-point mark was missed twice (1.5 and 4.6) |
| [029](../../reports/experiment-029.json) | Keep a small record through 300 changes | Two of three marks met: 9 mistakes against 51 and 24, and 20 for a rival added afterwards |
| [030](../../reports/experiment-030.json) | How many answers until it knows a private saying? | Three of four marks met: 62 silent mistakes against 137, with about as many questions. The mark for ordinary messages was missed |
| [031](../../reports/experiment-031.json) | The same, with a calculation that weighs many simple rules | Two of four marks met: 49 silent mistakes against 128. Missed: a lead on never-practised kinds of sayings, and ordinary messages |
| [032](../../reports/experiment-032.json) | The same after three repairs, on 80 new workplaces | Two of four marks met: lower cost (0.77 of the big model's, but 0.84 and not shown if its cut-off replies count as right) and ordinary messages. Missed: clearly fewer silent mistakes (64 against 114) and a lead on never-practised kinds |

In 030 Core 1 writes many possible rules for a saying as short Python functions, a program runs each rule on every remembered answer and throws away those that fail, and Core 1 acts only when the surviving rules agree (`core1/rule_memory.py`). The plan was fixed before the final test in [its configuration](../../configs/experiment-030.json).

## Active milestone: learn one task

[Experiment 018](../../configs/experiment-018.json) tests exact probability calculation from integer counts and weights. It uses the ten unchanged founder-approved probability examples, forty new numerical/wording development cases and the existing pinned 4-bit Qwen3.5-2B base. No larger model is introduced. A single rank-4 adapter on four final MLP down projections is capped at 262,144 trainable parameters and 2 MiB of adapter weights; training is capped at 100 updates.

The declared learning gate requires at least 28/40 content-correct unseen answers, a gain of at least eight answers over the untouched control, at least 12/20 in each problem subtype, 36/40 format-valid responses, complete responses and decreased training loss. Content correctness and output compliance are separate metrics; no number is extracted from explanations. Training and evaluation share the same response protocol. This is a small, single-seed, within-skill development experiment, not broad reasoning, structural generalization or continual-learning evidence.

Source/configuration snapshots, approval hashes, rendered prompts, tokens and raw outputs accompany each unique run. Existing resource guards remain, with an additional stable-swap preflight. Development on the current 24 GiB host does not establish deployment on the original 8 GiB target. Historical scores and the old 6/12 retention gate remain recorded but do not block this separate single-task experiment. See the [experiment index](experiment-index-2026-10.md) before proposing another diagnostic.

```sh
path/to/venv/bin/python -m core1.single_task prepare
path/to/venv/bin/python -m core1.single_task run /absolute/path/printed/by/prepare
```

Each prepared plan runs once. There are no automatic retries, development-score-driven checkpoint selection or additional updates after a failed gate.

**018 outcome:** [The completed run](../../reports/single-task-018.json) fitted the training examples (3/10 to 10/10) and improved unseen end-to-end accuracy from 5/40 to 16/40, but **failed** its declared gate. All twelve newly correct unseen answers were previously incomplete at the 128-token cap; the gain cannot be attributed solely to better probability calculation. Count-ratio cases reached 13/20 and residual-weight cases 3/20. The unchanged base gained only 131,072 adapter parameters (525,254 bytes of weights); peak MLX allocation was about 1.90 GiB with no sampled positive system-swap growth. Forgetting remains deferred. The next proposal is a still narrower count-ratio task with a prospective concise-response or length-independent measurement protocol and a usable baseline, not more epochs on these ten memorized examples. Any changed training records need matching human approval.

**019 outcome:** [The completed run](../experiments/019.md) (local, not in Git) **failed** its gate. Candidate at 128 tokens scored 23/48 against 4/48 for the base at 512 tokens (20 paired wins, 1 loss), with 47/48 format-valid. Count-ratio reached 18/24 and residual-weight 5/24; 11 wrong answers repeated a training answer value (limit 2), and training-case fit was only 7/20. The adapter learned the response template but not the arithmetic: residual subtractions mostly collapsed to 1, 10, 11 or 20. The gain over the 512-token base is still confounded by format, because the base usually ended with a fenced JSON block that strict grading rejects; a post-hoc diagnostic (not a declared metric) found the correct answer in that block for 26/48. Training stopped by its validation rule after 240 updates; peak MLX allocation during training was about 3.71 GiB, above the 3 GiB soft limit, with 43.75 MiB swap growth. An earlier launch of the same bank stopped on the system-swap guard after 8 updates and is preserved.

**Local decision model (exploration, October 24):** `core1.decide` turns the pinned 4-bit Qwen3.5-2B into a private "System One" decision model. It scores every allowed answer, calibrates the probabilities per question type (temperature plus a per-token length bias, fitted with mild priors), and returns a split-conformal answer set that is never empty, deferring when more than one answer is plausible. It learns new decision tasks in sequence with a small LoRA adapter (rank 8, last 4 layers) and 25% replay of stored correct answers. Nothing leaves the machine. The run goes base → invented tags → support-ticket routing (five invented teams), and the count-ratio skill is the existing ability to keep.

Declared success criteria (3-seed means): new tasks ≥85% accuracy; at most a 5-point drop on the existing skill; calibration error ≤0.10 on every task; conformal coverage ≥88% with mean set size ≤2. After three iterations (per-task calibration and larger held-out tests; length-bias calibration with priors and non-empty sets), all criteria were met. Confirmation then ran on a fresh data split (data seed 11, training seeds 4–6) with no settings changed:

| Task | Accuracy | Calibration error | Coverage / mean set size |
|---|---|---|---|
| Count ratio (existing skill, base 70%) | 72.9% (drop −2.9 pts) | 0.095 | 92.5% / 1.82 |
| Invented tags | 99.7% | 0.008 | 99.7% / 1.00 |
| Ticket routing | 95.2% | 0.048 | 95.2% / 1.02 |

Each run takes about 12 minutes at about 1.43 GiB peak MLX allocation, and `ask` answers in about 0.24 s. Individual seeds sometimes exceed 0.10 calibration error on count ratio (max 0.112). No replay forgot 24 points of count ratio on average. Self-distillation replay was slower (2.4 GiB) and did not beat stored-answer replay. Limits: exploration-level evidence on synthetic tasks with 70–120 test questions each, and the development data seed was examined while tuning. A frozen experiment, a comparison with Strands Decider 2B, and a test on the 8 GiB machine remain.

```sh
path/to/venv/bin/python -m core1.decide run --replay gold --train-seed 1 --save
path/to/venv/bin/python -m core1.decide ask 'Support ticket: "my parcel never showed up". Which team should handle this ticket? Answer with the team name only.' --choices Orion,Vega,Lyra,Cetus,Draco --adapter runs/decide/<run>/adapter --task route
```

**Fast exploration loop (not evidence):** `core1.quick` runs a short-answer task, a small adapter and a forgetting probe in one process, in about 1–3 minutes at about 1.35 GiB peak MLX allocation, which fits the 8 GiB target. It scores held-out items by comparing the likelihood of each answer choice (no long generation), plus a short greedy-generation check. The default `labels` task teaches invented labels (zim, vok, pell, dra, quen) for five object categories and tests on unseen objects; `ratio` is a short-answer count ratio that also serves as the retention probe. Results guide which idea deserves a frozen experiment; they are never gate evidence. On October 23, 400 updates at learning rate 1e-4 moved unseen-item accuracy from 22.5% to 90% (likelihood) and 0% to 85% (generation, 20 items), while the unrelated ratio probe fell from 75% to 52.5%. 150 updates were undertrained, and 5e-4 diverged. `--replay` mixes a share of the other task's training examples into the same update budget. A same-day comparison at 400 updates and 1e-4 gave unseen-item/retention likelihood of 100%/77.5% at 0% replay, 97.5%/72.5% at 10% and 97.5%/77.5% at 25%. Adding the replay draw changed the sampling order, and that 0% rerun showed no forgetting, unlike the earlier 52.5%. Single runs are therefore too noisy to measure a replay effect; compare several training seeds per setting. `--train-seed` now varies only update order and replay draws while `--seed` fixes the items. With data seed 7 and training seeds 1–3 (mean, range), retention fell from 75% to 55% (42.5–67.5%) without replay, versus 70% (65–75%) at 10% replay and 75% (65–82.5%) at 25%. Unseen-label accuracy stayed at 90%, 95% and 91.7%. Replay matched or beat no replay in 5 of 6 seed-paired comparisons. This is exploration on 40 retention items and one data split, not gate evidence.

```sh
path/to/venv/bin/python -m core1.quick --task labels --updates 400 --lr 1e-4
```

**021 draft (not launched):** [Experiment 021](../../configs/experiment-021.json) is the frozen confirmation of the replay exploration, using fresh categories, items, tags, wordings and seeds. See the [experiment index](experiment-index-2026-10.md) for its gate.

```sh
path/to/venv/bin/python -m core1.experiment_021 write-bank
path/to/venv/bin/python -m core1.experiment_021 audit-sample
path/to/venv/bin/python -m core1.experiment_021 review --reviewer "Your name" --decision accept --note "Read generator and audit sample"
path/to/venv/bin/python -m core1.experiment_021 prepare
path/to/venv/bin/python -m core1.experiment_021 run /absolute/path/printed/by/prepare
```

**020 draft (not launched):** [Experiment 020](../../configs/experiment-020.json) fine-tunes on the base's own verified-correct 512-token reasoning and compares base and candidate at equal 512-token budgets with trailing-JSON grading. It runs in two stages with a human review between them:

```sh
path/to/venv/bin/python -m core1.experiment_020 prepare
path/to/venv/bin/python -m core1.experiment_020 harvest /absolute/path/printed/by/prepare
path/to/venv/bin/python -m core1.experiment_020 review /absolute/run/path --reviewer "Your name" --decision accept --note "Read audit-sample.md"
path/to/venv/bin/python -m core1.experiment_020 train /absolute/run/path
```

The harvest writes `audit-sample.md` in the run directory. The approval policy for model-generated targets is proposed in the specification and needs founder adoption before launch.

**019 design:** [Experiment 019](../../configs/experiment-019.json) separates response length from calculation by also measuring the base at 512 tokens, replaces the ten seeds with a generated bank and counts memorized answers. See the [experiment index](experiment-index-2026-10.md) for its design. To review and run it:

```sh
path/to/venv/bin/python -m core1.probability_bank write
path/to/venv/bin/python -m core1.probability_bank audit-sample
path/to/venv/bin/python -m core1.probability_bank review --reviewer "Your name" --decision accept --note "Read generator and audit sample"
path/to/venv/bin/python -m core1.experiment_019 prepare
path/to/venv/bin/python -m core1.experiment_019 run /absolute/path/printed/by/prepare
```

The review step records a human decision. For 019 the assistant recorded it at the founder's explicit instruction after the founder stated they had read the generator and audit sample; the ledger note says so. The founder adopted the generator-plus-audit approval policy for 019 on October 23, 2026.

## Historical evidence

The [first local baseline report](../../reports/baseline-001.md) records successful inference, the initial memory-pressure failure, repeatability checks and measured quality. Both prompt modes scored 4/12 on the small development set.

The [output-order diagnostic](../../reports/prompt-control-002.md) scored 8/12 with an explanation-first instruction and 4/12 with answer-first, at the same token budget. Actual field-order compliance was only 6/12 for explanation-first. This result is a development prompt control; it is not evidence of learned improvement.

The [first adapter smoke report](../../reports/training-smoke-003.md) records ten training updates, a checkpoint restored in a fresh process, and two more updates. Peak MLX allocation was about 1.24 GiB. The founder accepted all thirty seed candidates. The smoke adapter trained on eighteen complete short examples; execution trajectories were preserved intact and excluded from this short-context run. The [original independent comparison](../../reports/independent-evaluation-004.md) stopped on system-swap limits. A separately declared [continuation](../../reports/evaluation-continuation-005.md) completed coverage with repeated base controls and smaller fresh-worker batches. Both models scored 5/12 on reasoning and 0/6 on execution plans in both prompt modes. The smoke adapter failed the advancement gate. Retention controls scored only 0/12 with explanation-first and 1/12 with plain prompts, so this bank cannot establish retained ability.

The first implementation uses MLX LM with the [MLX community 4-bit Qwen3.5-2B conversion](https://huggingface.co/mlx-community/Qwen3.5-2B-4bit), derived from [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B). Model weights, tokenizer and template are pinned together to commit `674aaa7240b91e8012fcad5d791b7dfe5ba90207`. MLX LM loads the language component for text-only use; vision tensors are excluded by its built-in model sanitizer. No custom repository Python code is executed.

The conversion card's body names Qwen3.5-2B while its YAML metadata names Qwen3.5-2B-Base. It does not identify the original upstream revision. This experiment pins the actual conversion artifacts; upstream provenance must be resolved before publishing an adapted model.

The [October 8 code review](../../reports/review-2026-10-08.md) fixes assistant/tool-call supervision, completion-aware grading, duplicate-case handling, retention readiness, checkpoint binding and report preservation. The [continual-learning readiness run](../../reports/continual-readiness-2026-10-08.json) cleared the disk preflight but both experiments stopped on sustained system swap growth. Experiment 007 completed only two JSON-control responses and never reached the bare-answer control. Experiment 006 prepared all thirty approved transcripts (maximum 365 tokens), completed two full-trajectory updates with 5,120 trainable parameters and about 1.53 GiB peak MLX allocation, then stopped during restoration in a fresh worker. Neither prerequisite passed; the partial checkpoint is not an accepted model.

After disk headroom increased to about 27 GiB, [fresh prerequisite attempt 008](../../reports/prerequisite-attempt-008.json) completed experiment 007: both JSON and bare-answer controls scored 1/12, so neither passed retention readiness. Training again saved two updates, restored in a fresh worker and logged a third update, then stopped on sustained swap growth before saving the resumed phase. The original runs remain unchanged. Next work is checkpoint/inference diagnosis and restoration-memory investigation, not a larger learning run.

The [follow-up diagnosis, experiments 009-011](../../reports/diagnosis-009-011.json), completed full-trajectory training and exact checkpoint restoration after adding supervised-position vocabulary projection. All four updates completed, peak MLX allocation was about 1.50 GiB, and maximum sampled swap growth was 30.69 MiB under unchanged guards. The first two updates reproduced the earlier adapter and optimizer hashes. Four sampled source tensors match the non-Base Qwen3.5-2B candidate, although full upstream provenance remains unproven. Cached and uncached greedy decoding produced identical token sequences on all twelve retention cases, scoring 1/12; the fixed sampled setting scored 3/12, 1/12 and 3/12 across three seeds. Training feasibility now passes; retention readiness still fails. Forty-four tests pass.

The [8-bit precision comparison, experiment 012](../../reports/precision-012.json), kept the same 2B parameter count, matching tokenizer files and architecture. The 4-bit control again scored 1/12. The 8-bit worker completed nine cases with two correct before a swap-guard stop at 454.5 MiB growth; all four arithmetic answers were wrong. Even three further correct answers could only reach 5/12, so that attempt cannot meet readiness, although its full comparison remains incomplete. Direct upstream tokenization reproduces all twelve saved prompt token sequences. The original 4-bit baseline remains unchanged; 46 tests pass.

The [implementation comparison, experiment 013](../../reports/implementation-013.json), completed both arms using identical 4-bit weights. MLX LM 0.32.0 and separately installed MLX VLM 0.7.6 produced identical prompt tokens, generated tokens and answers on all twelve cases, both scoring 1/12. Peak MLX allocation stayed below 1.14 GiB, with no sampled positive swap growth. This makes an MLX LM-specific implementation defect less likely, but shared MLX kernels and converted weights remain unexcluded causes. Three list failures are formatting-only; the arithmetic and string failures show this is not just a formatting problem. No training or baseline replacement occurred.

The [smaller-checkpoint screening, experiment 014](../../reports/checkpoint-014.json), tested a separately pinned Qwen3-1.7B 4-bit conversion with 1,720,574,976 architecture parameters. Both greedy runs and all three fixed sampled seeds scored 1/12. Greedy output tokens reproduced exactly; neither readiness gate passed. All six arms completed under the existing guards, with candidate peak MLX allocation about 1.08 GiB and maximum run-wide swap growth 197.13 MiB. The original model and dependency lock remain unchanged. Investigate shared inference components before another checkpoint sweep; no candidate was promoted. All 52 tests pass with the optional isolated MLX VLM runtime enabled (51 pass and one skips in the main environment).

The [backend and token audit, experiment 015](../../reports/backend-015.json), passed all 504 checks across the 72 saved responses from experiment 014. Prompts, token IDs, decoded outputs and grades agree. Explicit Metal inference reproduced all twelve Qwen3 token sequences and the 1/12 score. The CPU worker hit the unchanged 600-second timeout before yielding a first token; no numerical CPU/Metal comparison is available, and the later Qwen3.5 arms did not start. No retry occurred. The next diagnostic must be bounded matrix/layer probes, not another full CPU run or a larger model. All 56 tests pass with the optional MLX VLM runtime enabled.

The [bounded kernel comparison, experiment 016](../../reports/kernel-016.json), completed 192 device evaluations on 24 saved tensor slices without instantiating a model. All float32 arithmetic and packing checks passed their declared criteria. BF16 arithmetic flagged 45/48 CPU and 2/48 Metal cases, providing a precision-specific lead but not explaining the failed retention controls. Peak worker RSS was about 0.058 GiB; system-wide swap grew 627.57 MiB in the final sample, and the short run ended before the sustained-pressure guard could trigger. No checkpoint or parameter count changed. All 59 tests pass with the optional MLX VLM runtime enabled.

The [retention output-order diagnostic, experiment 017](../../reports/protocol-017.json), completed its single explanation-first JSON control on all twelve retention cases under unchanged grading and resource guards. It scored 0/12 and failed readiness. Every response placed the answer field before the explanation despite the requested order; all four list responses omitted the explanation and failed format, while all four arithmetic responses stated the correct calculation in an ungraded explanation but put a different value in the answer field. Peak MLX allocation was about 1.13 GiB and sampled swap growth was 36.74 MiB, so the run completed without a resource stop. This result does not establish a model or runtime defect, and no retry or prompt change was made.

## Run locally

From this directory, the existing isolated environment is available at `path/to/venv`. Keep it there because its executable scripts contain absolute paths. For a clean machine, use Python 3.14 on Apple Silicon macOS and create a fresh environment:

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
```

Use that environment's Python in the following commands. On this machine:

```sh
path/to/venv/bin/python -m core1 doctor
path/to/venv/bin/python -m unittest discover -s tests -v
path/to/venv/bin/python -m core1 seed
path/to/venv/bin/python -m core1 fetch
path/to/venv/bin/python -m core1 smoke
path/to/venv/bin/python -m core1 baseline
path/to/venv/bin/python -m core1 prompt-control
path/to/venv/bin/python -m core1 validate-seeds
path/to/venv/bin/python -m core1 train-smoke --reduced
path/to/venv/bin/python -m core1 validate-evaluation
path/to/venv/bin/python -m core1 evaluate
```

`fetch` downloads about 1.63 GiB into one project-local Hugging Face cache and writes a manifest with SHA-256 hashes. It checks upstream LFS hashes when provided and reserves 4 GiB of disk space. Once downloaded, smoke and baseline workers run with Hugging Face and Transformers offline modes. These modes prevent library downloads; they are not an OS network sandbox. Telemetry and implicit Hugging Face credentials are disabled.

Each run retains configuration, package versions, dependency lock hash, source hashes, artifact manifest hash, raw prompts and outputs, grades, timing, memory and system swap samples. Failed runs retain logs and completed responses. Weights and run outputs are excluded from ordinary Git history. Run IDs and timestamps use UTC for reproducible logs.

## What this measures

The baseline consists of 12 original development probes across six families: subset consistency, union consistency, conditional probability, complements, expected utility and Bayes' rule. Each prompt runs with both a plain instruction and a stronger checking instruction, using the same seed, greedy decoding, 192-token output cap and thinking disabled. Modes alternate within each case. There are no shared prompt caches between requests.

The smoke command uses the first probe with a 64-token cap. Both commands prefill in steps of 64 tokens to reduce temporary allocations. Smoke quality scores are diagnostic and may be affected by that shorter output budget.

The grader checks a strict JSON final answer against an exact rational result or label. Format failures count as incorrect and are also reported separately. Explanations are retained but not graded. Expected labels have independent fixed-answer tests, including invalid probability assignments. Similar families cannot cross dataset splits.

These are development probes, not the 30 human-reviewed seed examples, training data, retention evaluation, argument benchmark, CRI reproduction or held-out final test. Human review is still pending. The seed command exports the same deterministic probes used by the runner; changing the exported JSONL does not change the baseline. Edit the versioned generator to change a probe.

Time to first token includes prompt prefill. Response time includes complete generation. The first request in a fresh worker is marked separately and has a startup-inclusive time to first token, including library imports, artifact verification and model loading; OS file caches are uncontrolled. Warm timings use later requests with the model already loaded. MLX allocation peaks and OS process RSS peaks are separate measures. System-wide swap growth may reflect other applications and cannot be attributed solely to Core 1.

The parent stops a worker after 600 seconds, RSS above 4 GiB, free disk below 4 GiB, or swap growth above 256 MiB sustained for five seconds. MLX has a 3 GiB allocation limit and 128 MiB cache limit. These controls are conservative experiment limits; they do not guarantee system responsiveness. Existing swap use is recorded before each run.

## Next gates

1. Experiment 018 is complete and failed its learning gate. Preserve that result. The next experiment must separate completion/verbosity effects from probability calculation, narrow to direct count-ratio problems and use fresh development cases; no general runtime investigation or automatic retry is scheduled.
2. Keep the base fixed and do not extend training on already-fitted examples. Freeze a revised measurement protocol before launch, obtain matching human approval for changed training records, and establish a usable baseline. Only after its learning gate passes, declare replication and independent assessment.
3. Only after repeatable single-task learning, declare a small A-to-B experiment with calibrated learned-task retention, a separate useful base-ability bank, matched no-replay/replay budgets and fixed tolerances. The historical twelve-case bank is not silently relabeled or made easier.
4. Defer execution, three-stage sequences, longer-term claims and CRI. Keep the base size and packed 4-bit weights fixed. Re-evaluate the intended deployment hardware separately from the development host.

### Seed review and export

The candidate bank is checked in at `data/seed/candidates.jsonl`. Exact arithmetic, exhaustive propositional truth tables and replayed fixture actions provide verification evidence in `reports/seed-verification.json`. Formal argument cases are only a starting point; they do not cover nuanced real-world argument judgments. Source rights and release licensing remain recorded in each candidate.

`seed-candidates` regenerates the bank without silently overwriting different records. Approvals are recorded separately in `data/seed/reviews.json` and tied to the full candidate SHA-256. The following command records an actual human decision after reviewing that candidate:

```sh
path/to/venv/bin/python -m core1 review-seed --id seed-probability-01 --reviewer "Your name" --decision accept --note "Reviewed prompt, label and explanation"
path/to/venv/bin/python -m core1 export-approved
```

The export refuses to proceed until all thirty current records have human acceptance. Editing a record invalidates its acceptance; a later rejection revokes it. Execution exports contain actual assistant tool calls and fixture tool results before the final completion statement. Exported training data and artifact manifests stay out of Git history.

All thirty current candidates were explicitly accepted by the founder on October 6, 2026. Their immutable candidate rows retain pending status as authored; the separate ledger is authoritative for current acceptance. The generated review document and verification report display the ledger's current approval count.

The fixture interface accepts only `read_config`, `request_approval`, the exact authorized `set_config` repair, and `verify`. It executes no model-supplied code, shell commands or network requests. Requesting approval does not grant it. The trusted caller can grant approval outside the model interface. Every fixture lives in a temporary directory and independently checks the goal, unrelated config fields and protected file hashes.

### Repository checks

The GitHub repository is private and belongs to the [CoraLabs-Innovations organization](https://github.com/CoraLabs-Innovations/Core1). The first commit, `6c5615e`, preserves the exact source hashes from the original baseline. GitHub Actions runs the standard-library tests and validates the seed and evaluation banks on Linux without downloading models or installing MLX. Actual inference and future adapter training run locally on Apple Silicon. The code and datasets have no public release license yet.

The smoke adapter remains a local research checkpoint. Its diagnostic comparison and declared continuation use 18 validation cases and 12 retention cases in `data/evaluation/pilot.jsonl`, with verified targets and human review pending. Six validation cases replay model-proposed action plans through actual disposable fixtures, checking repairs, protected files, approval and false completion. This measures plan execution; interactive tool use remains a later step. The final test families are unused. No server access, hosted training, private training data or public release was used. Code and dataset release licenses remain the founder's decision; base-model attribution must be preserved.

The continuation command accepts the original stopped run directory: `path/to/venv/bin/python -m core1.continuation /absolute/path/to/stopped-run`. It verifies the original source, input and artifact hashes, preserves completed responses, and repeats matching base controls for the remaining cases. The original experiment remains marked incomplete; continuation results document the changed process layout.

New commands: `path/to/venv/bin/python -m core1.trajectory prepare`, followed by `path/to/venv/bin/python -m core1.trajectory train /absolute/path/to/prepared-run`; and `path/to/venv/bin/python -m core1.protocol_diagnostic`. Experiment 017 uses `path/to/venv/bin/python -m core1.protocol_diagnostic --experiment 017` to run one declared explanation-first JSON control without the structurally incompatible bare-answer arm. New evaluation reports stay inside unique local run directories. Historical experiments retain their committed reports and source versions; new runs apply the retention-readiness policy declared in experiment 006.

For the optimized experiment 010 path, prepare with `path/to/venv/bin/python -m core1.trajectory prepare --selected-projection`, then train its returned directory. `path/to/venv/bin/python -m core1.provenance_audit` fetches only the declared public tensor byte ranges. `path/to/venv/bin/python -m core1.inference_diagnostic run` runs the declared five-arm inference diagnostic. All model workers retain the existing resource guards; repeated runs require an explicit experiment decision.

Experiment 012 uses `path/to/venv/bin/python -m core1.precision_diagnostic fetch` to verify or fetch the separately pinned 8-bit control and `path/to/venv/bin/python -m core1.precision_diagnostic run` for the fixed comparison. It never rewrites the baseline model manifest or loads an existing adapter into the comparison model. The completed download remains cached; the incomplete run is preserved without an automatic retry.

Experiment 013 declares its separate runtime wheel and supporting packages in `configs/experiment-013.json`. Install them with `--no-deps --target artifacts/runtime-vlm`, keeping the main environment unchanged, then use `path/to/venv/bin/python -m core1.implementation_diagnostic freeze-runtime` to verify the wheel contents and freeze installed-file hashes. `path/to/venv/bin/python -m core1.implementation_diagnostic run` runs the two guarded workers. Optional tiny-model integration tests run with `PYTHONPATH=artifacts/runtime-vlm path/to/venv/bin/python -m unittest discover -s tests -p test_implementation_diagnostic.py -v`.

Experiment 014 uses `path/to/venv/bin/python -m core1.checkpoint_diagnostic fetch` and `path/to/venv/bin/python -m core1.checkpoint_diagnostic run`. Its separate manifest never replaces the baseline manifest. Preflight checks enforce the declared parameter count, 4-bit precision and functioning native non-thinking template; all six inference arms reuse the existing guarded worker. No automatic retries or best-seed selection are performed.

Experiment 015 is implemented by `core1.backend_diagnostic`. It audits the experiment 014 responses before inference, explicitly selects both default device and generation stream, and saves first-token log-probability vectors alongside responses. Its recorded full-CPU attempt timed out; preserve that result rather than rerunning the command automatically. No dependent package or model download is needed for the diagnostic.

Experiment 016 uses `path/to/venv/bin/python -m core1.kernel_diagnostic run` for the declared small tensor-slice comparison with an independent NumPy float32 oracle. It instantiates no full model, reads bounded packed rows, records hashes and outputs, and tightens the worker limits to 0.5 GiB MLX allocation, 1 GiB RSS and 120 seconds. BF16 discrepancies are diagnostic flags, not confirmed defects or capability measurements. The completed run and its resource caveat are preserved; repeated runs require a new explicit experiment decision.

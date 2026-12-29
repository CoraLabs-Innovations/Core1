# 001 to 005: can a small model run and be trained on a laptop, and does a first tiny training help?

These are the first five experiments of the project, all run on 6 October 2026. They answer simple questions. Does the model run on an 8 GB laptop? How good is it before we touch it? Does a tiny first training make it better?

| | Question | Result | Verdict |
|---|---|---|---|
| [001](#001-how-good-is-the-untouched-model) | How good is the untouched model on 12 short probability questions? | 4 of 12 with a plain instruction, 4 of 12 with a "check your work" instruction | Exploratory (no pass mark for the score) |
| [002](#002-does-explaining-before-answering-help) | Does asking for the explanation before the answer help? | 8 of 12, against 4 of 12 for answer first, on the same 12 questions | Exploratory (no pass mark) |
| [003](#003-can-we-train-a-small-adapter-on-this-laptop) | Can we train, save and correctly restore a small adapter? | Yes: 12 training steps, exact restore | Diagnostic. All technical marks met |
| [004](#004-is-the-trained-model-better-on-new-questions) | Is the trained model better on 30 new questions? | Stopped before the end by a memory safety limit. No gain in the part that finished | Stopped |
| [005](#005-finishing-the-comparison-from-004) | The same comparison, finished in smaller batches | Trained and untouched scored the same everywhere: 5 of 12, 0 of 6, and 0 or 1 of 12 | Missed |

**The lesson of the group.** The model runs and can be trained on a small laptop. The first training did not change the number of correct answers. The better instruction from 002 did not beat the plain instruction on the new questions. The test for forgetting could not work, because the untouched model already scored 0 or 1 of 12 on it.

No confidence intervals were reported. With 12 questions, one question is one twelfth of the score, so small differences here mean little.

## What was used

| | |
|---|---|
| **Core 1 here means** | Qwen3.5-2B, an open model with about 2 billion parameters, in a 4-bit conversion made by the MLX Community, a group that prepares models for Apple computers (each weight is stored in about 4 bits to save memory). In 001 and 002 it is used as it comes. In 003 to 005 we add a small trained adapter |
| **Adapter** | A small set of extra weights trained on top of a model whose own weights stay frozen. The method is called LoRA (low-rank adaptation). Ours had 5,120 trainable numbers |
| **Compared with** | The same model without the adapter, and the same model with another instruction |
| **Data** | Invented. All questions were written by us and their answers were checked by a program. A human review of the test questions was still pending |
| **Machine** | MacBook Air M2 with 8 GB of memory |
| **Settings** | Same random seed (17), the most likely word is always chosen (called greedy decoding), at most 192 output tokens (a token is a word or a piece of a word), and the model's long "thinking mode" switched off |
| **Scoring** | Strict. The answer field must be right and the reply must be valid JSON (a fixed text format). A right number inside the explanation does not count |

**Can the order be checked?** Each plan says it was written before its run. In Git, each plan and its report arrived in the same commit, so an outsider cannot check that order.

A safety limit appears on many pages of this project. It stops a run when **swap** grows by more than 256 MiB for five seconds. Swap is memory that the computer moves to disk when it runs out of space. It is measured for the whole computer, so other programs can trigger it. MiB and GiB are units of memory, and 1 GiB is 1,024 MiB.

## 001: how good is the untouched model?

**Question.** Can the model give short, structured answers within the limits of this laptop, and does an instruction to check its work help?

**What we did.** The model answered 12 probability questions, two from each of six kinds, once with a plain instruction and once with a checking instruction. There was no pass mark for the score. The only gate was that every answer had to be recorded within the memory limits.

| | Plain instruction | Checking instruction |
|---|---:|---:|
| Correct | 4/12 | 4/12 |
| Invalid format | 1 | 1 |
| Cut off at the token limit | 1 | 1 |
| Median time per answer | 1.504 s | 1.757 s |

**Verdict: Exploratory.** The model runs in about 1.13 GiB of model memory. The checking instruction gave longer answers but no more correct ones.

**Known problems.** Several replies contradicted themselves: the explanation reached the right result and the answer field said something else. The very first attempt was stopped by the swap limit, and the run was repeated with smaller reading steps.

**Files.** [Plan](../../configs/experiment-001.md), [settings](../../configs/baseline.json), [report](../../reports/baseline-001.md), [numbers](../../reports/baseline-001.json). Code: [data.py](../../core1/data.py), [worker.py](../../core1/worker.py), [prompts.py](../../core1/prompts.py). Tests: [test_data.py](../../tests/test_data.py), [test_resources.py](../../tests/test_resources.py).

## 002: does explaining before answering help?

**Question.** The replies in 001 often answered first and then explained their way to a different result. Does asking for the explanation first give more correct answers?

**What we did.** Same model, same 12 questions, same limits. Only the requested order of the two fields changed. No weights changed.

| | Answer first | Explanation first |
|---|---:|---:|
| Correct | 4/12 | 8/12 |
| Invalid format | 1 | 2 |
| Cut off at the token limit | 1 | 2 |
| Reply really used the requested order | 12/12 | 6/12 |

Four questions became correct and none became wrong.

**Verdict: Exploratory.** The instruction helped on these 12 questions.

**Known problems.** The model followed the requested order in only half of the replies, so we cannot say the order itself caused the gain. The 12 questions had already been seen in 001, so this is not a test on new questions. In 004 and 005 the same instruction did not beat the plain one. A first attempt was stopped by the swap limit after two replies.

**Files.** [Plan](../../configs/experiment-002.md), [report](../../reports/prompt-control-002.md), [numbers](../../reports/prompt-control-002.json). Code: [prompts.py](../../core1/prompts.py). Tests: [test_prompts.py](../../tests/test_prompts.py).

## 003: can we train a small adapter on this laptop?

**Question.** Can we train an adapter, save it, and continue in a new process exactly where we stopped? No quality was measured.

**What we did.** We wrote 30 training examples: 10 on probability, 10 on formal arguments and 10 on repairing a small configuration file. The founder accepted all 30. We trained 10 steps, saved, restored in a new process and trained 2 more steps.

| Technical mark set before the test | Needed | Got | |
|---|---|---|---|
| Loss (the training error) on the next example after restoring | Within 0.00001 of the saved value | 1.84375 and 1.84375, difference 0.0 | Met |
| Training state restored | Exact | Exact | Met |
| Later steps change the adapter | Yes | Yes | Met |
| Memory limits | Not weakened | Not weakened. Peak model memory 1.235 GiB. Swap growth briefly reached 287.81 MiB, but the limit only stops growth that lasts five seconds | Met |

**Verdict: Diagnostic.** All the technical marks were met, so training works on this laptop. This says nothing about whether the model learned anything useful.

**Known problems.**

- It took five attempts. Two were stopped by the swap limit and two failed on software errors in saving and restoring. After the two swap stops we chose a smaller adapter and a shorter limit on example length, and wrote that down in a separate plan before trying again.
- Only 18 of the 30 examples were short enough to be used. All 10 repair examples were left out, so this adapter never trained on that kind of task.

**Files.** [Plan](../../configs/experiment-003.md), [reduced plan](../../configs/experiment-003-retry.md), [report](../../reports/training-smoke-003.md), [numbers](../../reports/training-smoke-003.json), [the 30 examples](../seed-review.md). Code: [training.py](../../core1/training.py), [seed_data.py](../../core1/seed_data.py). Tests: [test_training.py](../../tests/test_training.py), [test_seed_data.py](../../tests/test_seed_data.py).

## 004: is the trained model better on new questions?

**Question.** Does the adapter from 003 answer more new questions correctly, without losing anything?

**What we did.** We wrote 30 new questions of kinds that were not used in training:

- 12 reasoning questions: 6 on two-step random draws and 6 on logical arguments;
- 6 repair plans, which a program replays on a throwaway configuration file;
- 12 **retention** questions, meaning simple skills the model should not lose: arithmetic, reversing a word, and sorting a list.

We tested both models with both instructions, plain and explanation first.

**Result.** The swap limit stopped four attempts. The last of the four parts, the adapter with explanation first, was stopped twice and finished only 16 of 30 questions. In what did finish, the adapter was no better.

**Verdict: Stopped.** The report records this comparison as incomplete.

**Files.** [Plan](../../configs/experiment-004.md), [report](../../reports/independent-evaluation-004.md), [numbers](../../reports/independent-evaluation-004.json), [check of the question bank](../../reports/evaluation-bank-verification.json). Code: [evaluation.py](../../core1/evaluation.py), [evaluation_data.py](../../core1/evaluation_data.py), [fixtures.py](../../core1/fixtures.py). Tests: [test_evaluation.py](../../tests/test_evaluation.py), [test_fixtures.py](../../tests/test_fixtures.py).

## 005: finishing the comparison from 004

**Question.** What is the complete result of 004?

**What we did.** We kept every finished reply from 004 and ran the 14 missing questions in small batches, each in a new process. Nothing was trained or tuned. The untouched model answered the same 14 questions again as a control, and gave the same text on 14 of 14.

| Model and instruction | Reasoning | Repair plans | Retention | Invalid format | Cut off |
|---|---:|---:|---:|---:|---:|
| Untouched, plain | 5/12 | 0/6 | 1/12 | 8 | 6 |
| Untouched, explanation first | 5/12 | 0/6 | 0/12 | 12 | 7 |
| With adapter, plain | 5/12 | 0/6 | 1/12 | 8 | 6 |
| With adapter, explanation first | 5/12 | 0/6 | 0/12 | 10 | 5 |

The marks compare the adapter with the untouched model, both with explanation first. All four had to be met.

| Mark set before the test | Needed | Got | |
|---|---|---|---|
| Reasoning gain | At least 2 more correct | 0 more | Missed |
| Retention questions lost | 0 | 0 | Met, but the untouched model had 0 correct, so nothing could be lost |
| Repair plans lost | 0 | 0 | Met, but the untouched model had 0 correct here too |
| Invalid formats | No increase | 10 against 12 | Met |

**Verdict: Missed.** Twelve small training steps made no measurable difference.

**What this shows, and what it does not.** All five correct reasoning answers came from the logical arguments (5 of 6). The two-step draws scored 0 of 6 for every model and instruction, and 5 or 6 of those 6 replies were invalid or cut off. The result does not show that training cannot help. The adapter was tiny and saw 12 examples.

**Known problems.**

- This result is put together from two runs with different process layouts. The report says so and makes no claim about speed.
- Every model and instruction falsely claimed a finished job in 4 of its 6 repair plans.
- The forgetting check passed with 0 correct answers. A later review called this a fault of the check, and new experiments had to show a useful starting score first.
- That review on 8 October also found that cut-off replies could in principle receive credit. The stricter rule was applied to 196 stored replies and changed no grade.

**Files.** [Plan](../../configs/experiment-005.md), [report](../../reports/evaluation-continuation-005.md), [numbers](../../reports/evaluation-continuation-005.json), [the review of 8 October](../../reports/review-2026-10-08.md). Code: [continuation.py](../../core1/continuation.py). Tests: [test_review_fixes.py](../../tests/test_review_fixes.py).

## What we did next

The scores on the retention questions were too low to measure forgetting. We therefore asked why the small model scored so low, which became [experiments 006 to 017](006-017-diagnostics.md).

More words are explained in the [glossary](../glossary.md) and in [how we test](../method.md).

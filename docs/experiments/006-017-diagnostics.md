# 006 to 017: why did the small model score so low?

This was a long chain of diagnostics that produced no learning result. No experiment here made the model better, and none of them found the cause of the low scores. The runs took place on 8 October 2026, and the last one on 23 October.

It started from a real problem. To measure forgetting, we need a skill the untouched model already has. In [004 and 005](001-005-first-baseline.md#005-finishing-the-comparison-from-004) the untouched model answered only 0 or 1 of 12 simple questions correctly. We tried to find out why, changing one thing at a time.

## What it did establish

- **Training on complete examples works on an 8 GB laptop.** Four training steps, saved and restored exactly (010).
- **Several suspects are less likely.** The answers stayed the same without the generation cache, in a second program, and on a repeat run (011, 013, 014, 015). The text we fed in and the scores we gave were consistent in all 504 checks (015).
- **More precise weights did not repair the arithmetic**, and another small model scored equally low (012, 014).
- **Format was only a part of the problem.** Some lists were wrong only because of forbidden spaces, but the arithmetic answers of Qwen3.5-2B in those runs were simply wrong (008, 013).
- **These 12 questions could not be used to measure forgetting** with any setting we tried here.

## What it did not establish

The cause. No report here proves a fault in the model, in the converted weights or in the software. Two observations are worth knowing:

- In 017 the model explained all four sums correctly and still wrote a different number in the answer field.
- Every model run on this page had the model's long "thinking mode" switched off. A [side branch of the project](thinking-branch-008-015.md) tested thinking mode on the same 12 questions and got 6 of 12, which still missed the mark. It used another version of the weights and another machine, so the two results cannot be compared directly.

## The rule we took from it

On 23 October a review of the project called this "an extended diagnostic loop without a positive learning demonstration" ([research brief](../research-brief.md)). The [experiment index](../history/experiment-index-2026-10.md) of that month says that a failed experiment is not permission for an unlimited chain of diagnostics. Each new run needs a next idea, a fixed budget and a decision to stop or go on.

## Summary

The mark in most rows is the **readiness gate**: at least 6 of 12 correct, and at least one correct in each of the three kinds of question (arithmetic, reversing a word, sorting a list).

| | Question | Result | Verdict |
|---|---|---|---|
| [006](#006-does-training-on-complete-examples-fit) | Does training on complete examples fit in memory? | 2 of 4 steps, then a memory stop | Stopped |
| [007](#007-is-the-answer-format-the-problem) | Is the answer format the problem? | 2 of 24 replies, then a memory stop | Stopped |
| [008](#008-006-and-007-again-with-more-free-disk) | 006 and 007 again, with more free disk | 1 of 12 in both formats. Training stopped again | Missed (format), Stopped (training) |
| [009](#009-which-model-are-we-really-using) | Which original model do our weights come from? | 4 of 4 samples match the normal version, 0 of 4 the "Base" version | Diagnostic |
| [010](#010-training-with-less-memory) | Can training use less memory? | 4 of 4 steps, exact restore | Diagnostic. All technical marks met |
| [011](#011-is-the-way-of-generating-text-the-problem) | Is the way of generating text the problem? | 1, 1, 3, 1 and 3 of 12 | Missed |
| [012](#012-do-more-precise-weights-help) | Do more precise weights help? | 2 of 9, then a memory stop | Stopped, and the mark was already out of reach |
| [013](#013-does-another-program-give-other-answers) | Does another program give other answers? | Identical answers, 1 of 12 in both | Missed |
| [014](#014-does-another-small-model-do-better) | Does another small model do better? | 1 of 12 in all five runs | Missed |
| [015](#015-are-the-text-and-the-processor-handled-correctly) | Are the text and the processor handled correctly? | 504 of 504 checks pass. The processor comparison ran out of time | Stopped |
| [016](#016-is-the-basic-arithmetic-of-the-software-right) | Is the basic arithmetic of the software right? | Right with 32 bits per number. Differences with the 16 bits that the models use | Diagnostic |
| [017](#017-explanation-first-on-the-same-12-questions) | Explanation first, on the same 12 questions | 0 of 12 | Missed |

## What was used

| | |
|---|---|
| **Core 1 here means** | Qwen3.5-2B, an open model with about 2 billion parameters, in a 4-bit conversion by the MLX Community, a group that prepares models for Apple computers (each weight is stored in about 4 bits). All scores on this page are from untouched models used as they come. The adapters trained in 006, 008 and 010 were never scored |
| **Other models** | The 8-bit conversion of the same model (012), and Qwen3-1.7B in 4-bit, with 1,720,574,976 parameters (014 to 016) |
| **Data** | The 12 retention questions from 004: four sums, four words to reverse, four lists to sort. Written by us. They were **not** fresh: we used the same 12 again and again and had read the answers |
| **Machine** | MacBook Air M2 with 8 GB for 006 to 016. Another Mac with 24 GB for 017 |
| **Settings** | Greedy decoding (the most likely word is always chosen) unless stated otherwise, and at most 192 output tokens (a token is a word or a piece of a word) |
| **Scoring** | The whole answer must match exactly. A cut-off reply counts as wrong |

A run is stopped when **swap** grows by more than 256 MiB for five seconds. Swap is memory that the computer moves to disk when it runs out of space. It is measured for the whole computer, so other programs can cause a stop. MiB and GiB are units of memory, and 1 GiB is 1,024 MiB. We did not loosen this limit in any of these runs, and a stopped run was not repeated automatically.

No confidence intervals were reported for any of these scores.

**Can the order be checked?** By the commit times, the plans of 006 and 007 were in Git hours before their runs. The plans of 008 to 017 reached Git together with the results, on 24 October, so for those an outsider cannot check that the plan came first.

## 006: does training on complete examples fit?

**Question.** Experiment 003 trained only on the model's final reply in short examples. Can we train on complete examples, including each action the model takes, on this laptop?

**What we did.** We prepared all 30 approved examples without cutting any (the longest is 365 tokens). The plan was two training steps, a restore in a new process, and two more steps.

**Result.** Two of the four steps finished. The swap limit stopped the run during the restore.

**Verdict: Stopped.**

**Files.** [Plan](../../configs/experiment-006.md), [the review behind it](../../reports/review-2026-10-08.md), [report](../../reports/continual-readiness-2026-10-08.json). Code: [trajectory.py](../../core1/trajectory.py), [supervision.py](../../core1/supervision.py). Tests: [test_loss_mlx.py](../../tests/test_loss_mlx.py), [test_review_fixes.py](../../tests/test_review_fixes.py).

## 007: is the answer format the problem?

**Question.** Does the untouched model do better if it may give a bare answer in place of JSON (a fixed text format with named fields)?

**Result.** The swap limit stopped the run after 2 of 24 planned replies. The bare-answer part never started.

**Verdict: Stopped.**

**Files.** [Plan](../../configs/experiment-007.md), [report](../../reports/continual-readiness-2026-10-08.json). Code: [protocol_diagnostic.py](../../core1/protocol_diagnostic.py), [readiness.py](../../core1/readiness.py). Tests: [test_protocol_diagnostic.py](../../tests/test_protocol_diagnostic.py).

## 008: 006 and 007 again, with more free disk

**Question.** Do 006 and 007 finish now that the laptop has about 27 GiB of free disk? Nothing else changed.

| Format | Correct | Sums | Reversed words | Lists | Readiness gate |
|---|---:|---:|---:|---:|---|
| JSON | 1/12 | 0/4 | 0/4 | 1/4 | Missed |
| Bare answer | 1/12 | 0/4 | 1/4 | 0/4 | Missed |

The training part saved two steps, restored, logged a third step, and was then stopped by the swap limit. The saved state stayed at two steps.

**Verdict: Missed** for the format question. A bare answer did not help. **Stopped** for the training question.

**Worth knowing.** One bare answer to (7 + 5) × 3 was 14. Three of the four lists had the right numbers in the right order and were marked wrong for forbidden spaces. We did not change the scoring afterwards.

**Files.** [Declaration](../../configs/prerequisite-attempt-008.json), [report](../../reports/prerequisite-attempt-008.json).

## 009: which model are we really using?

**Question.** The page of the converted model names two different originals: Qwen3.5-2B, and Qwen3.5-2B-Base, a version without the later training to follow instructions. Which one do we have?

**What we did.** We downloaded four small pieces of weights from both originals and compared them with ours.

**Result.** All four pieces (6,160 numbers) match Qwen3.5-2B, three of them after a known shift that the conversion applies. None matches the Base version.

**Verdict: Diagnostic.** The samples support the normal version. This is not a check of the whole model, and it does not prove which exact revision was converted.

**Files.** [Plan](../../configs/experiment-009.json), [report](../../reports/diagnosis-009-011.json). Code: [provenance_audit.py](../../core1/provenance_audit.py). Tests: none of its own.

## 010: training with less memory

**Question.** Can the training from 006 finish if the program stops calculating numbers it does not need?

**What we did.** The model normally scores every word of its vocabulary at every position. We changed this to only the positions we train on. A test on tiny models showed that the training signal stays the same.

| Technical mark set before the test | Needed | Got | |
|---|---|---|---|
| Training steps | 4 | 4 | Met |
| Loss (the training error) after restoring | Within 0.00001 | 1.25 and 1.25, difference 0.0 | Met |
| Training state restored | Exact | Exact | Met |
| Memory limits | Unchanged | Unchanged. Peak model memory about 1.50 GiB, swap growth at most 30.69 MiB | Met |

**Verdict: Diagnostic.** All the technical marks were met. The trained adapter was not tested for quality. The report says we cannot credit the finish to our change alone, because the load on the computer also changed.

**Files.** [Plan](../../configs/experiment-010.json), [report](../../reports/diagnosis-009-011.json). Code: [trajectory.py](../../core1/trajectory.py), [training.py](../../core1/training.py). Tests: [test_loss_mlx.py](../../tests/test_loss_mlx.py).

## 011: is the way of generating text the problem?

**Question.** Two suspects. The program keeps a cache of earlier calculations, which could be faulty. And the makers of the model recommend choosing words with some randomness (sampling), which we did not do.

| Setting | Correct |
|---|---:|
| Greedy, with cache | 1/12 |
| Greedy, without cache | 1/12 |
| Sampling, seed 17 | 3/12 |
| Sampling, seed 29 | 1/12 |
| Sampling, seed 43 | 3/12 |

A seed fixes the random choices. Sampling could pass only if all three seeds passed the readiness gate.

**Verdict: Missed.** With and without the cache, the replies were identical on all 12 questions, so the cache is not the reason.

**Known problems.** The first run failed on a software error before any sampled reply. We wrote down the repair and ran all five settings again.

**Files.** [Plan](../../configs/experiment-011.json), [repair note](../../configs/experiment-011-retry.json), [report](../../reports/diagnosis-009-011.json). Code: [inference_diagnostic.py](../../core1/inference_diagnostic.py). Tests: [test_inference_diagnostic.py](../../tests/test_inference_diagnostic.py).

## 012: do more precise weights help?

**Question.** Storing weights in 4 bits loses precision. Does the 8-bit version of the same model score better?

| Version | Finished | Correct | Sums | Reversed words | Lists |
|---|---:|---:|---:|---:|---:|
| 4-bit | 12 of 12 | 1 | 0/4 | 1/4 | 0/4 |
| 8-bit | 9 of 12 | 2 | 0/4 | 2/4 | 0 of 1 finished |

**Verdict: Stopped** by the swap limit (454.5 MiB growth). The mark was already out of reach. Even with three more correct answers it could reach only 5 of 12, and all four sums were wrong.

**Files.** [Plan](../../configs/experiment-012.json), [report](../../reports/precision-012.json). Code: [precision_diagnostic.py](../../core1/precision_diagnostic.py). Tests: [test_precision_diagnostic.py](../../tests/test_precision_diagnostic.py).

## 013: does another program give other answers?

**Question.** We run the model with a program called MLX LM. Does a separately written program, MLX VLM, give other answers with the same weights?

**Result.** Both gave identical output on all 12 questions. Both scored 1 of 12.

**Verdict: Missed** (the readiness gate). A fault in one of the two programs is less likely. Both use the same underlying calculation library (MLX) and the same converted weights, so a shared fault is still possible.

**Worth knowing.** All four sums and three of the four reversed words were wrong in substance. Three lists were wrong only because of spaces.

**Files.** [Plan](../../configs/experiment-013.json), [report](../../reports/implementation-013.json). Code: [implementation_diagnostic.py](../../core1/implementation_diagnostic.py). Tests: [test_implementation_diagnostic.py](../../tests/test_implementation_diagnostic.py).

## 014: does another small model do better?

**Question.** Is Qwen3-1.7B, a smaller model from the same makers, a better starting point?

| Model and setting | Correct | Sums | Reversed words | Lists |
|---|---:|---:|---:|---:|
| Qwen3.5-2B, greedy | 1/12 | 0/4 | 1/4 | 0/4 |
| Qwen3-1.7B, greedy | 1/12 | 1/4 | 0/4 | 0/4 |
| Qwen3-1.7B, greedy, repeated | 1/12 | 1/4 | 0/4 | 0/4 |
| Qwen3-1.7B, sampling, three seeds | 1/12 each | 1/4 each | 0/4 each | 0/4 each |

| Mark set before the test | Needed | Got | |
|---|---|---|---|
| Both greedy runs | Pass the readiness gate and be identical | Identical, but 1 of 12 | Missed |
| All three sampled runs | Pass the readiness gate | 1 of 12 each | Missed |

**Verdict: Missed.** We kept the original model. The two models differ in many ways, so this does not show why either scored low.

**Worth knowing.** In its greedy runs Qwen3-1.7B worked out two more of the four sums correctly, but wrote an explanation where a bare answer was asked for, so they counted as wrong. All its reversed words and lists failed. The report says that format alone does not explain the score, and the marks were not changed.

**Files.** [Plan](../../configs/experiment-014.json), [report](../../reports/checkpoint-014.json). Code: [checkpoint_diagnostic.py](../../core1/checkpoint_diagnostic.py). Tests: [test_checkpoint_diagnostic.py](../../tests/test_checkpoint_diagnostic.py).

## 015: are the text and the processor handled correctly?

**Question.** Is the text turned into model input and back without errors? And do the graphics processor (reached through Apple's Metal) and the main processor (CPU) give the same results?

| Part | Result |
|---|---|
| Check of the 72 stored replies from 014 | All 504 checks passed |
| Qwen3-1.7B on the graphics processor | 1 of 12, identical to 014 |
| Qwen3-1.7B on the CPU | Stopped after 600 seconds, before the first word |
| Qwen3.5-2B on both | Not started |

**Verdict: Stopped.** The text handling and the scoring are consistent. The comparison of processors has no result. A timeout does not mean the CPU was right or wrong.

**Files.** [Plan](../../configs/experiment-015.json), [report](../../reports/backend-015.json). Code: [backend_diagnostic.py](../../core1/backend_diagnostic.py). Tests: [test_backend_diagnostic.py](../../tests/test_backend_diagnostic.py).

## 016: is the basic arithmetic of the software right?

**Question.** The full CPU run was too slow. Can we check small pieces of the calculation against an independent one?

**What we did.** We took 24 small slices of saved weights from both models and multiplied them with test numbers. We compared the results with our own separate calculation. This was done with 32 bits per number (float32) and with the 16 bits per number that these models use when they run (BF16). A **flag** means the difference was above a limit fixed before the test.

| Precision and processor | Cases | Flagged |
|---|---:|---:|
| float32, CPU | 48 | 0 |
| float32, graphics processor | 48 | 0 |
| BF16, CPU | 48 | 45 |
| BF16, graphics processor | 48 | 2 |

**Verdict: Diagnostic.** The saved weights are read correctly in every sample. With BF16 the CPU differs clearly from our calculation, so it cannot serve as a trusted reference. This does not explain the low scores. All our scores came from the graphics processor, and Qwen3-1.7B had no flags there and still scored 1 of 12.

**Not settled.** The 2 flags on the graphics processor were both on Qwen3.5-2B, our main model. They were just above the limit (0.026 and 0.023, where the limit is 0.02). The report says it is not known whether they matter for the answers of the whole model.

**Known problems.** Swap grew by 627.57 MiB in the last sample. The run ended before the five-second rule could stop it, so the report does not call it a clean run.

**Files.** [Plan](../../configs/experiment-016.json), [report](../../reports/kernel-016.json). Code: [kernel_diagnostic.py](../../core1/kernel_diagnostic.py). Tests: [test_kernel_diagnostic.py](../../tests/test_kernel_diagnostic.py).

## 017: explanation first, on the same 12 questions

**Question.** In [002](001-005-first-baseline.md#002-does-explaining-before-answering-help), asking for the explanation first raised the score from 4 to 8 of 12 on other questions. Does it help here?

| Kind of question | Correct answers | What happened |
|---|---:|---|
| Sums | 0/4 | The explanation gave the right result all four times. The answer field had another number |
| Reversed words | 0/4 | Wrong in the answer and in the explanation |
| Lists | 0/4 | The explanation was missing, so the format was invalid. One of the four lists was right apart from that |

**Verdict: Missed.** 0 of 12. The model put the answer first in all 12 replies, although the instruction asked for the explanation first.

**Known problems.**

- This idea was not new. Experiments 004 and 005 had already used the same instruction on the same 12 questions and also got 0 of 12. The plan of 017 does not mention that. The [experiment index](../history/experiment-index-2026-10.md) corrects it: 017 must not be read as the first test of the idea.
- The report says in one place that the run "failed to request" the order. The instruction printed in the same report does request it. The model did not follow it.

**Files.** [Plan](../../configs/experiment-017.json), [report](../../reports/protocol-017.json). Code: [protocol_diagnostic.py](../../core1/protocol_diagnostic.py). Tests: [test_protocol_diagnostic.py](../../tests/test_protocol_diagnostic.py).

## What we did next

We stopped this chain. The next step was to teach the model one narrow skill and test that on new questions, without needing these 12 questions first. That is [experiment 018](018.md).

More words are explained in the [glossary](../glossary.md) and in [how we test](../method.md).

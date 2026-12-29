# The side branch, P008 to P015: another machine and "thinking mode"

**Read this first: these numbers clash.** On 11 and 12 October 2026 a second line of work ran on the branch `feature/portable-research-runtime`. It used the experiment numbers 008 to 015. The main branch uses the same numbers for **different** experiments. In all our documents the side-branch experiments are called **P008 to P015** (P for "portable").

| Side branch | What it is | The main-branch experiment with the same number |
|---|---|---|
| [P008](#p008-does-the-original-model-run-on-linux) | Running the original model on a Linux computer | [008](006-017-diagnostics.md#008-006-and-007-again-with-more-free-disk): 006 and 007 again, with more free disk |
| [P009](#p009-does-training-work-on-linux) | Four training steps on Linux | [009](006-017-diagnostics.md#009-which-model-are-we-really-using): which original model our weights come from |
| [P010](#p010-does-random-word-choice-help) | Random word choice against always the most likely word | [010](006-017-diagnostics.md#010-training-with-less-memory): training with less memory |
| [P011](#p011-does-thinking-mode-help) | Thinking mode and longer answers | [011](006-017-diagnostics.md#011-is-the-way-of-generating-text-the-problem): the cache and random word choice |
| [P012](#p012-thinking-mode-on-the-retention-questions) | Thinking mode on the 12 retention questions | [012](006-017-diagnostics.md#012-do-more-precise-weights-help): 8-bit weights |
| [P013](#p013-forcing-a-final-answer) | A controller that forces a final answer | [013](006-017-diagnostics.md#013-does-another-program-give-other-answers): a second program |
| [P014](#p014-the-controller-on-new-questions) | The controller on 12 new questions | [014](006-017-diagnostics.md#014-does-another-small-model-do-better): another small model |
| [P015](#p015-can-it-be-fast-and-right) | Fast, short answers | [015](006-017-diagnostics.md#015-are-the-text-and-the-processor-handled-correctly): text checks, and processor against graphics chip |

**Why the clash happened.** The branch starts from the main branch as it was on 8 October, when the last planned number was 007, and continued with 008. The main-branch experiments 008 to 016 had run on 8 October but were only added to Git on 24 October.

**Status of the branch.** It was never merged. Pull request 1 is still an open draft (December 2026). The files exist only on the branch, so the links below go to a fixed version of it (commit `3f5bc27`).

## Results in short

| | Question | Result | Verdict |
|---|---|---|---|
| P008 | Does the original model run on Linux, and is it good enough on the retention questions? | It runs. 1 of 12 and 2 of 12 | Missed |
| P009 | Does training work there? | 4 of 4 steps, correct restore | Diagnostic. The technical marks were met |
| P010 | Does random word choice help? | 5, 6 and 5 of 12, against 7 of 12 without it | Exploratory (no pass mark) |
| P011 | Does thinking mode help? | 9 of 12 against 7 of 12, for about 63 times the time | Exploratory (no pass mark) |
| P012 | Does thinking mode make the retention questions usable? | 6 of 12, but 0 of 4 on reversed words | Missed |
| P013 | Does forcing a final answer help? | 11 of 12, against 9 of 12 in P011 | Exploratory (no pass mark) |
| P014 | Does that hold on new questions? | 5 of 12, against 0 of 12 | Passed its own small mark |
| P015 | Can answers be fast and right? | At most 1 of 12 correct | Missed by all seven settings |

**The lesson of the group.** With thinking mode on and room for 768 tokens, the untouched model scored higher (9 against 7 of 12 on one set, 6 against 2 of 12 on another), with far more computing. The second pair comes from two separate runs, and the run without thinking had a limit of 192 tokens. But it often ran out of room before it gave an answer. Forcing it to answer helped, and on new questions it was still right only 5 times out of 12. **Nothing here is a learning result.** Every score is from the untouched model.

## What was used

| | |
|---|---|
| **Core 1 here means** | Qwen3.5-2B as published by its makers, with 1,881,825,088 parameters loaded for text, stored in 16 bits per number (BF16). It is used as it comes. The only training was four steps in P009, and that adapter was never scored |
| **Different from the main branch** | The main branch used a 4-bit conversion on a Mac. The branch's own reports say the two must not be compared as if one were an improvement of the other |
| **Machine** | A Linux cloud computer, using only the main processor (CPU) |
| **Data** | Invented, written by us. Three sets of 12 questions. The **development** questions from [001](001-005-first-baseline.md#001-how-good-is-the-untouched-model) (P010, P011, P013) and the **retention** questions from [004](001-005-first-baseline.md#004-is-the-trained-model-better-on-new-questions) (P008, P012) had been seen before. The third set was new in P014 and already seen in P015 |
| **Scoring** | Strict. Only the complete final answer counts. A reply that is cut off is wrong, even if the right answer appears in the reasoning |

Words used below:

- **Thinking mode:** the model first writes a long text of reasoning, then closes it with a special marker, and then gives its answer.
- **Token:** a word or a piece of a word. The limit on tokens is the room the model has for reasoning and answer together.
- **Greedy:** always choosing the most likely next word. **Sampling:** choosing with some randomness. A **seed** fixes the random choices.
- **Readiness gate:** the mark for the retention questions. At least 6 of 12 correct, and at least one correct in each of the three kinds (sums, reversed words, lists).

The reports give no confidence intervals. With 12 questions, one question is one twelfth of the score.

**Can the order be checked?** By the commit times, the plans of P014 and P015 were in Git before their runs began, by less than half a minute. The plan of P012 was committed within a minute after its run began, and before there was a result. The other plans arrived together with their results.

## P008: does the original model run on Linux?

**Question.** Can the project run without a Mac, and does the original model pass the readiness gate?

| Answer format | Correct | Sums | Reversed words | Lists | Cut off |
|---|---:|---:|---:|---:|---:|
| JSON (a fixed text format) | 1/12 | 0/4 | 1/4 | 0/4 | 2 |
| Bare answer | 2/12 | 0/4 | 2/4 | 0/4 | 0 |

**Verdict: Missed.** The model runs within the memory limits, but neither format passed the gate. A first one-question trial failed on a software error while loading, and was repaired and run again.

**Files.** [Plan](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/configs/experiment-008.md), [settings](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/configs/portable-cpu.json), [report](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/reports/portable-backend-008-009.md), [setup guide](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/docs/portable-backend.md). Code: [portable.py](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/core1/portable.py). Tests: [test_portable.py](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/tests/test_portable.py).

## P009: does training work on Linux?

**Question.** Can we train on complete examples, save, and continue correctly in a new process?

**What we did.** All 30 approved examples from [003](001-005-first-baseline.md#003-can-we-train-a-small-adapter-on-this-laptop) were prepared without cutting any. A small adapter (extra weights on top of the frozen model) was trained for two steps, restored, and trained for two more.

**Result.** All four steps finished. The loss (the training error) on the next example matched within the declared 0.00001 after restoring. Peak memory was 4.20 GiB.

**Verdict: Diagnostic.** The technical marks were met. Four steps say nothing about a better model.

**Files.** [Plan](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/configs/experiment-009.md), [report](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/reports/portable-backend-008-009.md). Code: [portable_training.py](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/core1/portable_training.py), [torch_training.py](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/core1/torch_training.py). Tests: [test_portable.py](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/tests/test_portable.py).

## P010: does random word choice help?

**Question.** The makers of the model recommend sampling. We had always used greedy. Does their setting score better on the development questions, with thinking mode off?

| Setting | Correct |
|---|---:|
| Greedy | 7/12 |
| Sampling, seed 17 | 5/12 |
| Sampling, seed 23 | 6/12 |
| Sampling, seed 47 | 5/12 |

**Verdict: Exploratory.** Sampling was not better in any of the three runs. That does not prove greedy is better in general.

**Files.** [Plan](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/configs/experiment-010.md), [report](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/reports/decoding-diagnostic-010.md). Code: [decoding_diagnostic.py](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/core1/decoding_diagnostic.py), [decoding.py](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/core1/decoding.py). Tests: [test_portable.py](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/tests/test_portable.py).

## P011: does thinking mode help?

**Question.** Every earlier run had thinking mode off and at most 192 tokens. Is that why the scores are low?

| Setting | Correct | Cut off | Time for all 12 answers |
|---|---:|---:|---:|
| Thinking off, 192 tokens | 7/12 | 0 | 20.36 s |
| Thinking on, 192 tokens | 0/12 | 12 | 494.82 s |
| Thinking off, 768 tokens | 7/12 | 0 | 22.22 s |
| Thinking on, 768 tokens | 9/12 | 3 | 1,397.11 s |

**Verdict: Exploratory.** With 768 tokens, thinking won four questions and lost two against no thinking. It took 62.89 times as long. All nine answers that were finished were correct. With 192 tokens it never finished at all.

**Known problems.** These 12 questions had been used many times. The report calls the gain an effect of how the model is run, not of learning, and not statistically established.

**Files.** [Plan](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/configs/experiment-011.md), [report](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/reports/thinking-budget-011.md). Code: [thinking_diagnostic.py](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/core1/thinking_diagnostic.py), [thinking.py](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/core1/thinking.py). Tests: [test_thinking.py](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/tests/test_thinking.py).

## P012: thinking mode on the retention questions

**Question.** To measure forgetting, we need questions the untouched model can already answer. Does thinking mode with 768 tokens get us there?

| Mark set before the test | Needed | Got | |
|---|---|---|---|
| Correct in total | At least 6 of 12 | 6 of 12 | Met |
| Correct in each kind | At least 1 of 4 | Sums 2/4, lists 4/4, reversed words 0/4 | Missed |

**Verdict: Missed.** Both parts were needed. All six wrong replies ran out of tokens before giving an answer. All six finished answers were correct. The plan did not allow a second try or a higher limit on these questions, and none was made.

**Files.** [Plan](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/configs/experiment-012.md), [report](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/reports/thinking-retention-012.md). Code: [thinking_retention.py](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/core1/thinking_retention.py). Tests: [test_thinking.py](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/tests/test_thinking.py).

## P013: forcing a final answer

**Question.** The main problem was unfinished reasoning. What if we stop the reasoning in time and make the model answer?

**What we did.** A **controller** (a small program around the model) allows at most 703 tokens of reasoning. If the model is still reasoning, the controller adds the closing marker, and at least 64 tokens stay free for the answer. The total stays at 768. The idea comes from published work, which the branch lists in a [literature review](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/docs/literature-review-2026-10-11.md).

| | Correct | Finished |
|---|---:|---:|
| Thinking alone (the earlier P011 run) | 9/12 | 9/12 |
| Thinking with the controller | 11/12 | 12/12 |

**Verdict: Exploratory.** Two questions won, none lost. The controller had to step in three times. Two of those answers were then right and one was wrong.

**Known problems.** The questions had been seen before. The comparison is with an earlier run, not one made side by side. The controller also reads the text twice, so an equal token limit is not an equal amount of computing.

**Files.** [Plan](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/configs/experiment-013.md), [report](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/reports/controlled-completion-013.md). Code: [budget_control.py](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/core1/budget_control.py), [controlled_diagnostic.py](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/core1/controlled_diagnostic.py). Tests: [test_budget_control.py](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/tests/test_budget_control.py).

## P014: the controller on new questions

**Question.** Does the controller also help on questions nobody had used before?

**What we did.** Twelve new probability questions, two from each of six new kinds, fixed before any model saw them. Both settings ran on the same questions, taking turns to go first.

| | Correct | Finished |
|---|---:|---:|
| Thinking alone, 768 tokens | 0/12 | 0/12 |
| Thinking with the controller, 768 tokens | 5/12 | 8/12 |

| Mark set before the test | Needed | Got | |
|---|---|---|---|
| More correct in total | More than thinking alone | 5 against 0 | Met |
| No kind of question gets worse | None | None | Met |

**Verdict: Passed its own small mark.** The mark only asked for more than thinking alone, and thinking alone scored 0. The controller had to step in on all 12 questions, and 5 of 12 is still a low score.

**Known problems.**

- The same AI assistant wrote the questions and checked them, with a program that lists every possible outcome. Three wrong draft answers were found and corrected before the test. No independent person reviewed them.
- The cloud computer was interrupted during the run. Nine finished replies were kept, and only the missing ones were run, under a note written before continuing. The computing time lost in the interruption is not known, so the recorded cost is too low.

**Files.** [Plan](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/configs/experiment-014.md), [note on the interruption](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/configs/experiment-014-recovery.md), [report](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/reports/synthetic-transfer-014.md). Code: [transfer_diagnostic.py](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/core1/transfer_diagnostic.py), [validation014.py](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/core1/validation014.py). Tests: [test_validation014.py](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/tests/test_validation014.py).

## P015: can it be fast and right?

**Question.** The founder had asked for speed. Is there a short setting that is both quick and good? The questions were the 12 from P014, now already seen. The controller was not used.

A setting had to meet every mark: at least 9 of 12 correct, at least one correct in each kind, a middle (median) time of at most 5 seconds, and nine out of ten answers within 10 seconds.

| Setting | Correct | Finished | Median time | 9 of 10 within |
|---|---:|---:|---:|---:|
| Direct answer, greedy, 32 tokens | 1/12 | 12/12 | 2.13 s | 2.46 s |
| Direct answer, sampling, seed 17 | 0/12 | 12/12 | 2.12 s | 2.37 s |
| Direct answer, sampling, seed 23 | 0/12 | 10/12 | 2.77 s | 7.49 s |
| Direct answer, sampling, seed 47 | 0/12 | 0/12 | 8.22 s | 8.45 s |
| Thinking, sampling, 192 tokens, seed 17 | 0/12 | 0/12 | 47.30 s | 49.25 s |
| Thinking, sampling, 192 tokens, seed 23 | 0/12 | 0/12 | 45.95 s | 47.09 s |
| Thinking, sampling, 192 tokens, seed 47 | 0/12 | 0/12 | 46.80 s | 47.27 s |

**Verdict: Missed by all seven settings.** Short answers were quick and wrong. Short thinking was slow and never finished.

**Known problems.** The token limits were very tight on purpose, so this does not show the best the model can do. After the results, the founder withdrew the speed requirement. The marks and the result were left as they were.

**Files.** [Plan](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/configs/experiment-015.md), [report](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/reports/latency-baselines-015.md). Code: [speed_diagnostic.py](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/core1/speed_diagnostic.py). Tests: [test_speed_profile.py](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/tests/test_speed_profile.py).

## What this shows, and what it does not

- The project can run and train on an ordinary Linux processor, not only on a Mac.
- With room for 768 tokens, thinking mode raised the score on the development questions. With 192 tokens it scored 0 of 12. It also gave the highest score we have on the 12 retention questions in experiments 004 to 017 and P008 to P015. It still missed the gate.
- Finishing an answer and being right are two separate things. In P014, three of the eight finished answers were wrong or in an invalid format.
- It does not show that the model learned anything, or that thinking mode explains the low scores of the 4-bit version on the main branch. That was not tested.

## What happened next

The branch stopped on 12 October with a [list of proposed next steps](https://github.com/CoraLabs-Innovations/Core1/blob/3f5bc273999215c1b2796e3f2daf0b45ac09c519/docs/research-next-steps.md), such as a larger set of new questions. No further experiment is on it. On 23 October the project turned to teaching the model one narrow skill, on the main branch and with the 4-bit version. That is [experiment 018](018.md).

More words are explained in the [glossary](../glossary.md) and in [how we test](../method.md).

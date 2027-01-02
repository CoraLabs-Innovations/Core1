# How we test, and how to read a result

It is easy to fool oneself with a small model and a home-made test. These are the rules we follow, and the places where we did not manage to.

## The rules

1. **The plan comes first.** Before a final test we write down the question, the data, the rivals and the pass marks in a plan file. A mark is a number, for example "at most 0.80 of the rival's cost, and the upper end of the interval below 1".
2. **Missing a mark is a miss.** A lead of 4.6 where 5 was asked for is written as missed.
3. **Final test data is used once.** After that it is known data and can only be used for practice or for choosing settings. We did not keep this rule in 038, see [below](#where-we-fall-short).
4. **Rivals are taken seriously.** We aim for at least one simple method and one strong model in every test, with settings chosen for the rivals too. We did not always manage it. In 018 and 019 the only comparison was the untouched model. In the final tests of 024 and 025 it was counting words. In 029 to 032 the rivals were large models, with no simple method except the cost of always asking. If we find a stronger rival later, we add it, even when it makes our result worse.
5. **Changes are written down.** Anything changed after the plan was fixed is listed in the plan or in the report, with what had been seen by then. From 026 on the time is mostly given too.
6. **Results are recounted.** For 029 to 032 and 036 to 038, separate readers recounted the numbers from the raw rows and tried to refute the wording. These readers were AI models, not people. **No outside person has checked our results yet.**
7. **Old results are not removed.** Published plans and reports keep their results and verdicts. When something is added or a number is corrected, the file says so and says what stood there before. Corrections are also listed in [Findings](findings.md#corrections-we-made).

## Words used for results

| Word | Meaning |
|---|---|
| **Passed** | Every mark fixed before the test was met. No experiment that tests whether Core 1 learns or remembers has this yet. A few technical checks have, and so has one small test on a side branch ([P014](experiments/thinking-branch-008-015.md)) |
| **Partly met** | Some marks met, some missed. The claim as a whole is not made |
| **Missed** | The main mark was not met |
| **Tie** | The difference is inside the limit that was fixed for calling it equal |
| **Exploratory** | There was no pass mark, or the number was looked for afterwards. It can suggest an idea and cannot prove one |
| **Diagnostic** | A check of the tools or of the model as it is. Nothing was claimed |
| **Practice** or **rehearsal** | Run on data that is already known. Not a result |
| **Stopped** | Ended before it was complete |
| **Never run** | The plan exists and the run does not |

## Reading the numbers

- **95% interval,** written as 0.72 (0.61 to 0.84): the range that fits the data if we draw the test cases again and again. In 029 to 032 whole histories or whole workplaces are drawn, because mistakes inside one of them hang together. If the interval of a *share* includes 1, or the interval of a *lead* includes 0, the difference is not shown.
- **Share:** our cost divided by the rival's cost. Below 1 is better for us.
- **Cost** in 030 to 032: questions plus ten times silent mistakes. It is not money and not computing time.
- **Seeds:** the same training repeated with another random start.

## Where we fall short

- **For most experiments, nobody outside can check that the plan came first.** The commits show the plan before the result only for 006, 007, 031, 032 and 036 to 038, and for P012, P014 and P015 on the side branch. The marks of 036, 037 and 038 were published here before their runs. The plans of P014 and P015 were committed less than half a minute before their runs began. The plan of P012 was committed about 40 seconds after its run had begun. In 032 one threshold was changed about five minutes after the plan was fixed. The big model had started half a minute earlier, and nobody had looked at its replies. The checksums of the test data were added later still. The plans of 022 to 030 reached the repository together with the results, so the times written inside those files are our own word. Commit times are weak evidence in any case, because the author's computer sets them, and the repository was private for nearly all of that time.
- **030, 031 and 032 were three final tests in one night.** Each used new workplaces, and each memory was changed after reading the failures of the one before. The more tries, the likelier a lucky one.
- **Two goals were changed before the final test, after we had seen development results.** The draft of 029 said to stop if a large model alone kept the facts right. It did, and we changed the question instead of stopping. An early note for 030 allowed at most 1 silent mistake per 100 uses. That limit was left out of the plan, and Core 1 later made 1.65.
- **The people of 038 were not new.** All 114 people of that public test had been asked about in 037. For 42 of the 90 people who count, the same 35B model had answered the same questions, and we knew the results. New were the memory built from their chats and the taking back. So we call what 038 found "seen", not "shown".
- **In 038 practice changed what two marks measure.** The limits stayed as they were. [The page](experiments/038.md#what-practice-changed) lists the changes, and it was published before the first of the 90 lives ran.
- **Some rivals ran on final data before Core 1's settings were fixed,** in 026 and in 030. By our own record nobody had looked at their results.
- **We write our own exams.** From 029 to 034 the worlds, the messages and the marks are ours. From 035 on the questions and the right answers come from public tests made by others. What we chose ourselves: in 035 which questions count and how they are scored (there were no marks), in 036 and 037 the marks, and in 038 the marks, which chats are taken back, and which 223 questions are left out. In 030 to 032 half or more of the test sayings were invented by AI helpers who had not tuned the memory. That helps, but it is not the same as a test made by other people.
- **The programs, plan files, reports and raw results are not public.** The raw results contain texts from other people's datasets and sealed test material. The rest has been in a private repository since 31 December 2026. These pages give the totals, and nobody outside can check them against the records without access.

## Adding an experiment

1. Copy [the template](experiments/TEMPLATE.md) to `docs/experiments/NNN.md`. Use the next free number. The numbers 008 to 015 exist twice for historical reasons, see [the thinking branch](experiments/thinking-branch-008-015.md).
2. Write `configs/experiment-NNN.json` in the private code repository, with question, data, rivals and marks. Put the same marks on the page here. **Push both before the final test,** so that everybody can see that the marks came first.
3. Run the test once. Write `reports/experiment-NNN.json` in the code repository.
4. Finish the page, add one row to [the index](experiments/README.md), and update [Findings](findings.md) if something we believed has changed.

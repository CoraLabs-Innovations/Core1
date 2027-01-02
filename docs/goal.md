# The goal

**Build a small model that remembers.** It should keep what it was taught through many changes, learn new things from a person's answers, and ask when it is not sure. It should do this on hardware a small company can own, without sending private data away.

Language models are good at the text in front of them and bad at everything after it. What they learned in training is hard to correct. What they read in a conversation is gone when it ends. Notes kept outside the model help only if the right note is found and applied correctly. No approach we know of lasts, is easy to correct, and applies itself to new cases all at once. That gap is what this project works on. The reasons behind it are in [Principles](principles.md).

## What we mean by memory

"Solving memory" is too vague to test, so we split it into seven abilities. Each one can be measured on its own.

| Ability | In plain words | Tested in | Where it stands on 1 January 2027 |
|---|---|---|---|
| **Keep** | Learning the next thing does not damage the last thing | [022](experiments/022.md) to [025](experiments/025.md) | Partly. In 023 the 4B model lost 3.9 points on average and 5.5 in its worst run. After a repair, average forgetting stayed inside the limit of 1 point in the final tests of 024 and 025. This was measured for five decisions in one fixed order, with stored old examples to practise on |
| **Change** | When a rule changes, fix what it affects and leave the rest alone | [026](experiments/026.md) to [028](experiments/028.md) | Best score in both tests, but the 5-point lead we asked for was missed twice |
| **Last** | Stay right through hundreds of changes without rereading the past | [029](experiments/029.md) | Partly. Core 1 together with a 35B model made fewer mistakes than the two rivals named in the plan. The lead over a third rival, added after the test, is not certain. One of three marks was missed. Core 1 without the 35B model was not good enough |
| **Learn from answers** | Need few answers from a person to learn something new | [030](experiments/030.md) to [032](experiments/032.md) | Partly. Counting a silent mistake as ten questions, Core 1 needed less than a 35B model in three tests (0.72, 0.65 and 0.77 of it). No lead shown on kinds of saying it had never practised |
| **Know its doubt** | Ask a person, and do not write down something wrong in silence | [029](experiments/029.md) to [032](experiments/032.md) | Partly. Fewer silent mistakes than a 35B model in 030 and 031, not shown in 032. In 029 the team with a 35B model made fewer than the 35B model reading three times (9 against 51), and Core 1 without it made more (122). The mistakes that remain are repeated, because nobody notices them |
| **Look back** | Say what was true at an earlier date | [035](experiments/035.md), [037](experiments/037.md) | No lead for a small model. On practice questions a store of every version saved reading but did not give more right answers. With practice a 4B model learned to look things up on one kind of record, and the skill did not carry over to chats. A 35B model without training gets 73% there |
| **Take back** | When something is withdrawn, remove what was learned from it too | [038](experiments/038.md) | Met its marks with a 35B model that we did not train. Cards written again from the rest answer like cards that were never told. Up to about 1 part in 9 could still be there, because the test cannot see less |

**We have not solved memory.** Sixteen experiments that test whether Core 1 learns or remembers were run to the end against pass marks set in advance (005, 018, 019, 022 to 027, 029 to 032 and 036 to 038). None met all of its marks. [Findings](findings.md) says what we do know, and how sure we are.

## What would count as solving it

This is the bar we propose to hold ourselves to. It is deliberately higher than any test we have run.

1. **All abilities in one run.** One memory lives through long histories with its own mistakes in it. In most tests so far each message was judged alone, with the right record placed before it. 028 and 029 were longer runs. In 038 one memory did live through long histories and built itself from them, but it was not our own model, and it did not cover all abilities.
2. **Material we did not make.** Tests written by other people, about real events. So far the memory tests from 026 on use invented changes, worlds or people, except 036, which used films and ratings of real people, and the practice of 035 and 037, which used real histories of web pages and code. The material of 036 to 038 was made or collected by others.
3. **Fair rivals.** A much larger model gets the same memory, the same information and the same number of questions.
4. **Marks fixed in public first.** The marks are published in this repository before the test is run, and every one is met.
5. **Somebody else repeats it.** A person outside the project gets the same result from our code and models.

## What we work on now

| Work | Status |
|---|---|
| [033](experiments/033.md): Core 1 and the 35B model check each other | Stopped in development. Less than half of the gain we had calculated was real. No final test was run |
| [034](experiments/034.md): one stream of ordinary messages and private sayings, where no method is told which is which | Rehearsal only, on workplaces that were already used. The final test has not been run |
| [035](experiments/035.md): a public memory test made by other researchers ([MINTEval](https://arxiv.org/abs/2605.18565), two of its four parts), with a store that keeps every past version | Stopped on the practice half. A 35B open model, not Core 1, scores about 87% with our store and 86% when it reads the whole history, which is a tie. An untrained 4B model that thinks first scores 56% with the store and 65% reading the whole history. These figures cannot be compared with the scores in the paper, because we chose the questions and the scoring ourselves |
| [036](experiments/036.md): does anything learned from one person help a reader that sees that person's record | Finished, missed. Reading the record is enough on both public tests |
| [037](experiments/037.md): does the skill of looking things up carry over to a new kind of record | Finished, missed. It helps on the practised kind only |
| [038](experiments/038.md): one memory over one long life that learns, uses what it learned, and takes things back | Finished, 3 of 4 marks met. Taking back works. What was learned adds only 1.7 points over searching the record, and 3 were needed |
| The next step | Not decided yet. Two tests, 036 and 038, now say that a good reader with the whole record in reach hardly needs learned memory. We are looking for the cases where learning does beat looking things up, and for people or histories that nobody has used yet. Before any test runs, its marks will be published here |

**The question behind all of this:** can a small model with the right memory around it come close to a model many times its size? The answer is not known yet.

## What we leave out

- We do not train a model from nothing. Core 1 is a small open model (Qwen3.5, 2B or 4B) with small trained parts on top. In 038 we tested a memory around a 35B model that we did not train, because the small one could not do that test.
- We do not claim general intelligence, better reasoning than large models, or safety for important decisions.
- We do not learn from anybody's live conversations, and no company gave us its customers' data. In 022 to 025 we did train on public complaints that bank customers had sent to a US government office, see [Models and data](models-and-data.md).

## How the goal changed

| When | Direction | Why it moved on |
|---|---|---|
| 6 October 2026 | A small model that reasons and carries out tasks reliably | The first small adapter showed no gain ([001 to 005](experiments/001-005-first-baseline.md)) |
| 8 October | Continual learning without forgetting | The small model scored too low on our own test to measure forgetting ([006 to 017](experiments/006-017-diagnostics.md)) |
| 23 October | Learn one task first | Two attempts failed. After the second, the trained model did worse on our test than the untouched one when both could write a full answer ([018](experiments/018.md), [019](experiments/019.md)) |
| 24 October, tested from 27 December | A private decision model that learns a business and does not forget | The [first trials](experiments/decision-model-exploration.md) on invented tasks looked good. On real complaints forgetting was brought under a point, but the model was only about 2.5 points better than counting words ([022](experiments/022.md) to [025](experiments/025.md)) |
| 28 December | **Memory itself** | The current goal |

The October version is kept in the [research brief](research-brief.md).

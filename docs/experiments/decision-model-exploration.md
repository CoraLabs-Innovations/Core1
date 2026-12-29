# Exploration, October 2026: can a small local model pick from fixed answers and know when to ask?

**This is exploration, not proof.** All tasks are invented. The targets were met only after three rounds of tuning on the same data, and the final setup was then repeated once on a new split of the same material.

| | |
|---|---|
| **Status** | Finished 24 October 2026. It has no experiment number |
| **Verdict** | Exploratory. All targets were met in the third round and again in the one repeat. No frozen test followed |
| **Core 1 here means** | Qwen3.5-2B, a public model with 1.88 billion parameters (the adjustable numbers inside a model), in 4-bit form, plus a small adapter trained by us on the last 4 layers |
| **Compared with** | The same model before training, and the same training without repeated old examples. No other product or model was compared |
| **Data** | Invented and written by us. The first split was looked at again and again while tuning. The repeat used a new split of the same lists |

An adapter is a small set of extra numbers trained on top of a model while the model itself stays frozen.

## Why we ran it

In [019](019.md) the model did not learn to calculate, and long replies made the marking unfair. So we moved to questions with a short list of allowed answers. The program compares how likely the model finds each allowed answer and picks the most likely one. The model writes no free text, so length and form no longer affect the mark.

## Part 1: quick trials (`core1.quick`, 23 October)

The model learned five invented tags for five groups of words, such as animals and tools. We tested it on 40 words it had not seen. A second set of 40 questions, on simple probabilities, checked whether an older skill was forgotten. With five allowed answers, guessing gives 20%.

**Replay** means spending a share of the training steps on examples of the older skill. Each row is the average of three training runs on one split of the data.

| Replay share | New tags | Older skill, 75% before training | Lowest to highest run, older skill |
|---|---|---|---|
| None | 90% | 55% | 42.5% to 67.5% |
| 10% | 95% | 70% | 65% to 75% |
| 25% | 91.7% | 75% | 65% to 82.5% |

Single runs varied too much to be trusted. In one of the six paired comparisons, replay did worse than no replay. With the same settings and no replay, one run dropped to 52.5% on the older skill and another showed no loss at all. Before these runs we also tried other settings. A shorter training of 150 steps taught too little, and a faster learning rate made the training unstable.

These trials led to the plan for [021](021.md), which was never run.

## Part 2: the decision model (`core1.decide`, 24 October)

The model learned two new tasks one after the other: the invented tags, and then sending short invented customer messages to one of five invented teams. The older skill was again the probability question. A quarter of the training steps were replay of stored correct answers.

The program also did two things after training:

- **Calibration:** it adjusts how sure the model says it is, using questions kept apart for this. The calibration error is the average gap between how sure the model is and how often it is right. Zero is perfect.
- **Answer set:** when the model is unsure, it returns every answer it cannot rule out and hands the question over. Coverage is how often the right answer is in that set.

There were three rounds of tuning, each with three training runs or more:

| Round | What it was for |
|---|---|
| 1 | Compared no replay, stored answers, and replay of the model's own earlier answers. No replay lost 24 points of the older skill on average. The third way was slower, used more memory and did no better than stored answers |
| 2 | Longer training, calibration for each task separately, and larger tests |
| 3 | A correction for the length of an answer, and answer sets that are never empty. All targets were met |

Then the setup was run again with no setting changed, on a new split of the data and with three new training seeds.

## Marks

The [front page of that time](../history/readme-until-2026-12-29.md) calls these targets "declared success criteria". They were met after tuning, so they are weaker evidence than marks tested once on sealed data.

| Target, average of three training runs | Needed | Got in the repeat | Result |
|---|---|---|---|
| Accuracy on the new tasks | at least 85% | 99.7% tags, 95.2% messages | met |
| Loss on the older skill | at most 5 points | none (70% before, 72.9% after) | met |
| Calibration error, every task | at most 0.10 | 0.095, 0.008 and 0.048 | met |
| Coverage | at least 88% | 92.5%, 99.7% and 95.2% | met |
| Average size of the answer set | at most 2 | 1.82, 1.00 and 1.02 | met |

Where three numbers are given, the order is older skill, tags, messages.

## What this shows, and what it does not

- A 2-billion-parameter model on one computer can learn two small tasks in turn, and replay looked useful for keeping an older one.
- It does not show that the older skill improved. The model kept practising it through replay, and a change of 2.9 points on so few questions is small.
- The repeat did not include a run without replay. The evidence for replay comes from the quick trials and from round 1.
- It does not show that this works on real customer messages. The messages are short, were written by us and have one clear topic each.
- It does not show an advantage over any other model.

## Problems we know about

- **Tuned on the test.** The first split was examined after every round.
- **The repeat is only partly fresh.** The split and the seeds were new. The word lists, messages, tags, teams and question wordings were the same.
- **Small tests.** There were 80, 120 and 70 questions per task. They come from 40, 40 and 35 different items, each asked in two or three wordings, so they are not independent. No intervals were recorded.
- **Averages hide weaker runs.** Single runs went above the 0.10 calibration limit on the older skill, up to 0.112 in the public notes. The local files of round 3 also hold one run at 0.110 on the messages task.
- **The date of the targets is not provable.** Code, targets and results entered Git together on 24 October 2026, after the last run.
- **The raw results are not in this repository.** They are in local run folders. The figures here are from the [front page of that time](../history/readme-until-2026-12-29.md) and were checked against those files. The change from 400 to 600 training steps for each task in round 2 is recorded only in the local files. The code in this repository has 600 as its standard value.
- **No test on a small computer.** The model software used about 1.43 GiB of memory at its peak, but nothing was run on a computer with 8 GB.

## What we did next

In December the settings of the last runs were taken unchanged to public bank complaints in [022](022.md) and compared with GLiNER2.5-Decide, a public decision model. Core 1 did not win: with replay the report calls it a tie, and without replay Core 1 forgot far more.

## Files

- Plan: none. The targets are in the [front page of that time](../history/readme-until-2026-12-29.md)
- Report: none in the repository
- Code: [core1/quick.py](../../core1/quick.py), [core1/decide.py](../../core1/decide.py)
- Tests: [tests/test_quick.py](../../tests/test_quick.py), [tests/test_decide.py](../../tests/test_decide.py)

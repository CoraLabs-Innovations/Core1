# Experiments

Every experiment has one line here and a page behind it, whatever the outcome. The words in the column "Verdict" are explained in [How we test](../method.md#words-used-for-results).

"Core 1" means our trained adapters on Qwen3.5 (2B until 025, 4B from 023 on) and the programs around them. That holds up to 034. From 035 on the line "Core 1 here means" on each page says what is tested. In 038 nothing was trained by us.

## Learning from one person, and looking back as a skill (December 2026)

Steps 1, 2 and 4 of our plan for memory. Public data.

| No. | Question | Outcome | Verdict |
|---|---|---|---|
| [038](038.md) | Over one long life, can one memory learn from the record, use it, and take things back completely? | With a 35B model that we did not train. Yes to using it: cards written from the chats lean to what was learned by 33.6 points. Taken back, they answer like cards that were never told (1.3, -1.0 to 3.8), at a fifth of the cost of sorting the notes and writing all cards again. Little gain from learning: 1.7 points over searching the record alone (0.4 to 3.1), needed 3. Reading the whole life does as well | Partly met, 3 of 4 marks. The missed one is whether learning helps |
| [037](037.md) | Is looking things up a skill that carries over to a new kind of record? | On new histories of the practised kind the trained 4B gained 19 points (13 to 25). On chats it gained nothing (-3.0, -5.1 to -1.0), and every 4B model is at the level of guessing there. The 35B gets 73% without training | Missed. Of 3 marks, the main one is missed, and one is met only by the letter |
| [036](036.md) | Does anything learned from one person's past help a reader that can already see it? | Films: 0.0 points (-0.6 to 0.5), needed 3. Ratings: 0.009 stars (0.005 to 0.014), needed 0.02. Weights are no better than simpler things | Missed. Reading the record is enough on both tests |

## Memory: keep a record right, learn from answers (December 2026)

Invented workplaces, a simulated person who is never wrong. "Cost" means questions plus ten times silent mistakes (wrong changes written down without asking). It is not money. The numbers in brackets are 95% intervals, explained in [How we test](../method.md#reading-the-numbers).

| No. | Question | Outcome | Verdict |
|---|---|---|---|
| [035](035.md) | On a public test about the past, does a store of every version beat rereading everything? | Practice half only. A 35B model: a tie, 87% with the store and 86% rereading everything, with about 8 times less text to read. An untrained 4B model that thinks first: 56% with the store and 65% rereading | Stopped, no lead. Closed half not opened |
| [034](034.md) | Who remembers a workplace better when nobody gets help? | Rehearsal on known workplaces: about 15% lower cost than the 35B model, level on private sayings | Final test not run |
| [033](033.md) | Is the memory better when Core 1 and the big model check each other? | Less than half of the calculated gain was real | Stopped, no final test |
| [032](032.md) | Does the memory of 031 pass after three repairs? | 0.77 of the cost of a 35B model (0.65 to 0.93). Fewer silent mistakes (64 against 114) and a lead on never-practised kinds are not shown | Partly met, 2 of 4 marks |
| [031](031.md) | Can it know when its own rule might be wrong? | 0.65 of the cost (0.56 to 0.77), 49 silent mistakes against 128. No lead shown on never-practised kinds. Worse on ordinary messages | Partly met, 2 of 4 marks |
| [030](030.md) | How many answers until it knows a private saying? | 0.72 of the cost (0.61 to 0.84), 62 silent mistakes against 137. Worse on ordinary messages | Partly met, 3 of 4 marks |
| [029](029.md) | How many changes can a small written record survive? | Core 1 **with a 35B model**: 9 mistakes in 14,400 messages, against 51 and 24. Without it: 122 | Partly met, 2 of 3 marks |

030, 031 and 032 were three final tests in one night, each designed after reading the failures of the one before.

## Rule changes: work out what changed from 30 cases (December 2026)

Invented changes on top of public, labelled texts.

| No. | Question | Outcome | Verdict |
|---|---|---|---|
| [028](028.md) | What is left after ten changes in a row? | 93.3% right at the start, 93.2% at the end, about 2 points ahead of the best rival | Exploratory |
| [027](027.md) | Does the recipe hold on two new datasets? | 90.2 against 85.6, a lead of 4.6 points (3.5 to 5.6) where 5 were needed | Missed |
| [026](026.md) | Can it find out from 30 reviewed cases what an unannounced change covers? | 85.7. Lead of 2.9 points over the best rival declared first, 1.5 over a stronger one added later, where 5 were needed | Missed |

## Decisions learned one after another (December 2026)

Public complaints about four banks.

| No. | Question | Outcome | Verdict |
|---|---|---|---|
| [025](025.md) | Do other banks' data and several copies' answers help? | Forgetting 0.5 points (limit 1). Lead over word counting 2.5 points where 3 were needed | Partly met, 1 of 2 marks |
| [024](024.md) | Can the forgetting be stopped? | Forgetting -1.1 points (limit 1), so nothing was lost. Lead over word counting 2.4 points where 3 were needed | Partly met, 1 of 2 marks |
| [023](023.md) | Does much more data help? | 76.2%, the same as word counting. An early lead was lost through forgetting | Missed |
| [022](022.md) | Does Core 1 forget less than GLiNER2.5-Decide? | No. With practice on old examples the two were about equal. Without it Core 1 lost 27 to 31 points and GLiNER 3 to 16 | Tie |

## Learn one task first (October 2026)

| No. | Question | Outcome | Verdict |
|---|---|---|---|
| [Decision model](decision-model-exploration.md) | Can a 2B model learn two small decisions and keep an old skill? | Yes, on tasks we invented, after three rounds of tuning | Exploratory |
| [021](021.md) | Does practising old examples reduce forgetting? | Plan only | Never run |
| [020](020.md) | Can it learn from its own correct working? | Plan only | Never run |
| [019](019.md) | Do 240 generated examples teach it to calculate? | **No gain:** 23 of 48 against 30 for the untouched model with room for a full answer. The official 23 against 4 misleads | Missed |
| [018](018.md) | Do ten examples teach it to calculate? | 5 to 16 of 40, where 28 were needed | Missed |

## First baseline and diagnostics (October 2026)

| No. | Question | Outcome | Verdict |
|---|---|---|---|
| [006 to 017](006-017-diagnostics.md) | Why does the small model score 1 of 12 on our own test? | Many causes ruled out, none proven. No learning result | Diagnostic |
| [001 to 005](001-005-first-baseline.md) | Does a small model run, train and improve on a laptop? | It runs and trains. The first adapter brought no gain | Diagnostic, then missed |
| [P008 to P015](thinking-branch-008-015.md) | Does letting the model think longer help? | An unmerged branch with **its own numbers 008 to 015**. They are not the experiments with the same numbers above. Longer thinking helped on a few questions. One small test (P014) met its own mark, 5 of 12 against 0 | Mostly missed or exploratory |

## Adding one

Copy [the template](TEMPLATE.md), and follow the four steps in [How we test](../method.md#adding-an-experiment).

# Findings

What we have learned so far, with how sure we are and where the evidence is. The state of this page is 1 January 2027, after experiment 038.

**The short version:** no proven win yet. Sixteen experiments that test whether Core 1 learns or remembers were run to the end against pass marks set in advance. None met all of its marks. Some parts look good enough to build on. We know one fault that causes some of the remaining mistakes, 18 of 64 in 032. We do not know whether repairing it would be enough.

How sure we are is given in three steps:

- **Shown:** met a mark that was fixed before the test, on data that had not been used.
- **Seen:** clear in the numbers, but the mark was missed, there was no mark, it was noticed afterwards, or the data had been used before.
- **Not shown:** we looked for it and did not find it, or the test cannot tell.

## What works

### 1. Forgetting can be held under one point for five decisions in a row. Shown.

Half of the practice on old examples, plus averaging the old and new adapters, kept the average loss on earlier decisions inside the limit of 1 point on two banks that had not been used before. In 023, with less practice on old examples and no averaging, 3.9 points were lost, and with them the whole lead. Evidence: [023](experiments/023.md), [024](experiments/024.md), [025](experiments/025.md).

*Limits: five decisions, public complaints, one order of teaching, up to 2,000 old examples stored per decision. Each decision is scored after the averaging, which makes the forgetting look somewhat smaller than it is. In 025 Core 1 had already met all five decisions in other banks' complaints before the five steps began, so that test was easier than the one in 024.*

### 2. A small model can practise "a rule has changed" and use it on new data. Seen.

After practising on invented rule changes, Core 1 (4B) scored better than every rival on datasets it had never seen: 85.7 against 84.2 for the best rival in 026, and 90.2 against 85.6 in 027. The mark was a lead of 5 points, so both count as missed. Over ten changes in a row its average stayed level (93.3% to 93.2%), about 2 points above the best rival. That average hides a fall on one dataset (DBpedia) and a rise on the other (MASSIVE). Evidence: [026](experiments/026.md), [027](experiments/027.md), [028](experiments/028.md).

*Limits: the rule changes are invented on top of real, labelled texts. The large rival, Gemma 4 12B, had no practice and ran without its thinking mode, so it might do better. No frontier model was tested. 102 of the 8,722 MASSIVE texts in 027 also appear in a practice dataset.*

### 3. In one test, models made in different ways shared fewer mistakes than one model read three times. Seen.

A team of Core 1's two small readers and a 35B model made 9 unnoticed mistakes in 14,400 messages and asked 7.0 questions per 100 messages. The 35B model reading three times made 51 and asked 4.1, and two different large models made 24 and asked 7.2. The mark for more perfect memories than the two large models was missed (39 against 36 of 48). A rival added after the test, the 35B model reading five times, made 20, so the lead over it is not certain. Evidence: [029](experiments/029.md).

*Limits: this is a team result. Core 1's readers without the 35B model made 122 mistakes. The team asked 7.0 questions per 100 messages, and the 35B model reading three times asked 4.1. On kinds of change nobody had practised there was no lead, and the team asked about nearly every such message. The simulated person is never wrong. If that person were wrong 2.3% of the time, the mark against the 35B model reading three times would be lost.*

### 4. A small trained model whose guessed rules are tested by a program cost less than a 35B model. Seen.

Core 1 writes many possible rules, and a program throws away those that do not fit the remembered answers. In three tests this memory had a lower total cost than a 35B model, with about as many questions or somewhat fewer. It made fewer silent mistakes in 030 and 031. In 032 that was not shown (0.56, 0.29 to 1.02). We cannot say how much of the lead comes from testing the rules and how much from Core 1's training. "Cost" below means questions plus ten times silent mistakes, per saying. It is not money. The rival is the 35B model that always asks the first three times.

| Final test | Core 1 cost | 35B cost | Share (95% interval) | Silent mistakes | Marks met |
|---|---|---|---|---|---|
| [030](experiments/030.md) | 5.55 | 7.75 | 0.72 (0.61 to 0.84) | 62 against 137 | 3 of 4 |
| [031](experiments/031.md) | 4.81 | 7.38 | 0.65 (0.56 to 0.77) | 49 against 128 | 2 of 4 |
| [032](experiments/032.md) | 5.21 | 6.74 | 0.77 (0.65 to 0.93) | 64 against 114 | 2 of 4 |

*Limits:*

- *These were three final tests in one night, and each memory was changed after reading the failures of the one before. Everything is invented and the person is never wrong.*
- *Core 1 was trained on tens of thousands of examples of this kind of task. The large model only got instructions and solved examples.*
- *On the sayings invented by helpers, the fairer half, a lower cost was not shown in 031 (0.81, 0.63 to 1.06) or in 032 (0.82, 0.67 to 1.01).*
- *On ordinary messages the memory gave 1.8 points fewer right answers than our older readers in 030, 1.7 fewer in 031 and 0.5 fewer in 032. The large model was not run on them, so the cost of a whole memory is not known.*
- *The calculation added in 031 was not shown to be better than the memory of 030 (0.83, 0.70 to 1.00).*
- *Two attempts to go further ended without a result. In [033](experiments/033.md) Core 1 and the large model checked each other, and less than half of the calculated gain was real. In [034](experiments/034.md) nobody was told which messages use a private saying. On workplaces that were already used, Core 1 cost 543 and the large model 642, nearly all of the difference on ordinary messages and none on sayings. The final test has not been run.*
- *In 032 the share is 0.84 (0.70 to 1.01), so not shown, if every reply of the large model that ran out of room counts as right.*

### 5. What was learned from chats can be taken back, if everything made from them is written again. Seen.

In 038 a 35B model, used as it is, read 90 invented lives of 124 to 540 chats and wrote short cards about each person. Then some chats were taken back. Erasing the chats alone was not enough: the cards still gave the old answer. When every card that had been written from these chats was written again from the rest, the answers came out like those of copies that had never seen the chats. All limits were set before the run and met. We still say "seen" and not "shown", because the people were not new: in 037 other models, and for 42 of the 90 lives the same one, had already answered questions about them. Nobody had built this memory from their chats or taken anything back before. It cost a fifth of sorting the notes and writing all cards again, and answers to other questions did not get worse. Evidence: [038](experiments/038.md).

*Limits: up to about 1 part in 9 of what was learned could still be there, and the test cannot see less. Questions with four choices only, and nobody tried to draw the erased things out with tricks. A program chose the chats to erase. Other answers were checked only where the model could also search the chats. Nothing in this memory was trained by us.*

## What does not work, or is not shown

### 6. Core 1 is not clearly better on things it never practised. Not shown.

On kinds of saying it had not practised, the share of the 35B model's cost was 0.91 (0.70 to 1.20) in 030, by a split made after the test. It was 0.85 (0.63 to 1.16) in 031 and 0.88 (0.71 to 1.12) in 032. All three intervals include "no better". This is the most important open question, because a memory has to deal with what is new. Evidence: [030](experiments/030.md), [031](experiments/031.md), [032](experiments/032.md).

### 7. The remaining mistakes repeat. Seen.

In 030 all 62 silent mistakes were on 25 of 384 sayings. In 031 and again in 032, one single saying was applied wrongly ten times without a question. The cause in 032: the first reader did not notice that a private saying was used, so the careful part of the memory never saw it.

### 8. As a plain decision model Core 1 is hardly better than counting words. Shown, against us.

With 62,000 examples, Core 1 scored 76.2% and simple word counting scored 76.2%. Our plan had said beforehand what this would mean: stop building Core 1 as a standalone decision model. After the fix for forgetting the lead was 2.4 and 2.5 points. We had asked for 3 points each time. In 022 Core 1 also did not beat GLiNER2.5-Decide, a ready-made model with 340 million weights. With practice on old examples it was a tie, and without it Core 1 forgot far more. Evidence: [022](experiments/022.md) to [025](experiments/025.md).

### 9. Training on short reasoning answers did not help, and may have hurt. Seen.

The official score of 019 (23 of 48 after training against 4 of 48 before) looks like a gain and is not one. The strict format rules had rejected most right answers of the untrained model. Graded by the final answer, the untrained model had 30 of 48 and the trained one 23 of 48. Evidence: [019](experiments/019.md).

*Limits: this holds when the untrained model may write up to 512 tokens. With the 128 tokens the trained model had, the untrained one finished only 3 answers and the trained one is ahead, 23 against 3. The gap of 7 questions was not tested for chance.*

### 10. Choosing which cases a person reviews helps less than we expected. Not shown.

Chosen cases added 3.7 points in 026 and 3.2 in 027. We had said beforehand that we would claim a benefit only from 5 points up. Evidence: [026](experiments/026.md), [027](experiments/027.md).

### 11. Looking things up in a store of every version did not beat rereading. Seen, against us.

On a public test about the past, a 35B model was level with the store and without it (about 87% and 86%). An untrained 4B model that may think first did better by reading the whole history (65% against 56%). The store helped only when the 4B model had to answer without thinking (51% against 35%). What the store does save is reading, about 8 times less text for the 35B model. Evidence: [035](experiments/035.md).

*Limits: this is the practice half, on which the method was also developed. The final test was not run. A first run seemed to favour the store, because long replies were cut off, and that hurt reading more.*

### 12. Weights trained for one person add almost nothing to a reader that sees that person's record. Shown, against us.

On two public tests with 400 people, nothing learned from a person met its mark: not counts, not fitted scores, not a written profile and not weights. The gain was 0.0 points on film tags (-0.6 to 0.5, needed 3) and 0.009 stars on ratings (0.005 to 0.014, needed 0.02). The learning itself worked. Without the record in view, the weights brought back most of what the record gives. So the two hold much the same, and the record is easier to correct. Evidence: [036](experiments/036.md).

*Limits: this is about taste, with records that nearly all have 400 items or fewer, and with a reader that was schooled on other people. The ratings were new data. The film tags had been used before, for tests with plain counting programs. On ratings the reader saw only the part of the record that fitted. A look afterwards suggests that fitted scores do help where much of the record does not fit. That is a lead and not a result.*

### 13. Practice in looking things up works on the practised kind of record, and did not carry over to another kind. The first half is seen, the second half is shown, against us.

A 4B model that practised on Wikipedia and code histories went from 66.5% to 84% and 87% on new histories of that kind. Its 35B teacher gets 90%. On chats over years it stayed at the level of guessing, like the untrained model. The 35B got 73% there without any training. Looking afterwards, we saw that the 4B does not follow a reference from one chat to the next, and that our lessons had hardly shown it. Evidence: [037](experiments/037.md).

*Limits: the chat test was too hard for every 4B model, so it cannot show a small gain. It does not show that a 4B cannot learn this from better lessons. A plain program that we wrote by hand for this test gets 87% to 89% of it.*

### 14. What a 35B model learns from a life adds little to a 35B model that searches that life. The gain is seen, and it is smaller than we asked for.

In 038 cards about a person brought 1.7 more right answers in 100 than searching the same chats with as much reading (0.4 to 3.1). We had asked for 3. Most of it comes from one kind of question about food, for which we had written a rule during practice. Reading the whole life in the prompt did as well as the memory. On 100 short lives of a second public test, MEME, the cards brought nothing. Together with 036 this is the second test in which the record itself is nearly enough. Evidence: [038](experiments/038.md), [036](experiments/036.md).

*Limits: these lives fit into a prompt. Lives that do not are not tested. Most of the loss seems to lie in what the cards say and how the model uses them, so better cards could still bring more.*

## Corrections we made

We list these because a reader may meet the old figures in the plans, inside the reports or in older documents.

| Where | First said | Right |
|---|---|---|
| [019](experiments/019.md) | 23 against 4 of 48, an apparent gain | No gain shown: 23 against 30 of 48 when the format is ignored and the untrained model has room for 512 tokens |
| [026](experiments/026.md) | Lead of 4.8 points | 2.9 against the rivals declared first, 1.5 against the stronger rival added later |
| [028](experiments/028.md) | Lead of 12.6 points over the combined rival | About 2.0 points, once the rival had a fair setting |
| [025](experiments/025.md) | 77,066 training examples | 38,675. No score changes |
| [029](experiments/029.md) | A quarter of the changes are of new kinds | 8.7%. At a true quarter, the mark for questions would have been missed |
| [030](experiments/030.md) | Practice never contained the two rule parts held back for the test | Practice by helpers did contain them, in about 4 to 6% of the rule examples |
| [030](experiments/030.md) | No sign that the same memory helps the large model | No longer supported. A program fault threw away sayings that the large model had read correctly, because its reply used bold type |
| [035](experiments/035.md) | Training brought about 7 points | The two scores in the table, 53.0 and 59.4, are 6.4 apart. The range (0.9 to 13.4) was calculated in another way that we did not write down |
| [038](experiments/038.md) | The page called the long life new | Others had measured forgetting in lives as long or longer |
| [038](experiments/038.md), side check | Asked 484 questions of MEME one chat too early | Asked again. No mark hangs on them |
| This page, finding 5 | "Shown", for a few hours on 1 and 2 January 2027 | "Seen", because the people had been used before |

## What we have not tested

- **Real tickets or real rule changes of a company.** We do not have any. The only check of our small readers on a real list of duties went badly. It was made while 029 was being developed, on 168 real changes from the public list of who looks after which part of the open source project [Zephyr](https://github.com/zephyrproject-rtos/zephyr). Two development versions of the small reader got 6.0% and 53.6% right. A simple keyword script got about 82%. We found no run of the final readers on it. See [029](experiments/029.md#what-this-shows-and-what-it-does-not).
- **A person who explains a saying in words.** By a rough estimate from single messages, the 35B model alone would then cost about 5.3 per saying. Core 1 cost 5.55 in 030, without explanations.
- A person who makes mistakes or forgets. Invented people who change their mind were in 038.
- Lives that no longer fit into a prompt.
- Whether things that were taken back can be drawn out with trick questions.
- Any way in which learning from a person's record clearly beats searching it.
- Sayings inside a long history, where the memory lives with its own earlier mistakes.
- The large model with the same memory, run fairly to the end.
- Any result repeated by somebody outside the project.

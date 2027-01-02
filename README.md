# Core 1

**Research towards a small model that remembers. It should keep what it was taught, learn from a person's answers, and ask when it is not sure.**

Core 1 is a research project of Cora Labs. Language models handle the text in front of them well and handle memory badly. What they learned in training is hard to correct, and what they read in a conversation is gone when it ends. We want a memory that lasts, can be corrected, and applies what it learned to new cases, on a model small enough to run on a company's own hardware.

> **Where we are on 1 January 2027: no proven win yet.** Sixteen experiments that test whether Core 1 learns or remembers were run to the end against pass marks set in advance. None met all of its marks. The closest were 026 and 027: each met six of seven and missed the main one. For most of the sixteen, only our own record shows that the marks came first ([How we test](docs/method.md#where-we-fall-short)). Most of the memory tests use invented workplaces or invented people, and a simulated person who is never wrong. We publish the misses next to the good numbers, so that you can judge for yourself.

## The idea

1. **Facts live in a written record** outside the model, and a program carries out the changes. A wrong change can still get through without a question. We call that a **silent mistake**, and it is the main thing we count.
2. **A small trained model does what programs cannot:** it reads everyday language and guesses which rule somebody has in mind, for example behind a private phrase of a workplace. It writes many guesses, each as a few lines of code.
3. **Every guess is tested** on all remembered cases of the same phrase. Guesses that fail are thrown away.
4. **When the surviving guesses disagree, it asks a person,** and remembers the answer.

```mermaid
flowchart TD
    M[New message] --> G[Small model writes<br/>many possible rules]
    G --> T[Program tests each rule on all<br/>remembered cases of that phrase]
    T --> S{Do the<br/>survivors agree?}
    S -- yes --> W[Change the record]
    S -- no --> Q[Ask a person]
    Q --> R[Remember the answer]
    R --> T
```

More in [how the memory works](docs/how-the-memory-works.md) and in [the principles of computing and machine learning behind it](docs/principles.md).

## Results so far

"Core 1" means our small trained parts on an open 2B or 4B model (Qwen3.5) and the programs around them. "4B" means 4 billion weights, the adjustable numbers inside a model. A 35B model is about nine times larger. Where a larger model was part of the team, or was used in place of ours, the table says so.

| Question | What happened | Verdict |
|---|---|---|
| Can it learn five decisions in a row without forgetting? ([022](docs/experiments/022.md) to [025](docs/experiments/025.md)) | At first no. In 023 it lost 3.9 points on average. After a repair, average forgetting stayed within 1 point in the final tests of 024 and 025. But the lead over a simple method that only counts words was 2.4 and 2.5 points, where 3 were needed | 022 **tie,** 023 **missed,** 024 and 025 **partly met,** 1 of 2 marks each |
| Can it work out a changed rule from 30 reviewed cases? ([026](docs/experiments/026.md), [027](docs/experiments/027.md)) | Better than every rival both times, on datasets it had never seen. In 026 it led by 2.9 points over the best rival declared beforehand, and by 1.5 over a stronger team of rivals added later. In 027 it led that team by 4.6. The mark was 5 | **Missed** twice |
| Can a record stay right through 300 messages? ([029](docs/experiments/029.md)) | Core 1 **together with a 35B model** made 9 silent mistakes in 14,400 messages. Two different large models made 24. The 35B model reading three times made 51, but it asked fewer questions. Reading five times, a rival added after the test, it made 20, so that lead is not certain. Core 1 **without** the 35B model made 122 | **Partly met,** 2 of 3 marks |
| How many answers until it knows a workplace's private saying, a phrase nobody can guess from its words? ([030](docs/experiments/030.md)) | About 4 answers for a saying used ten times, much like a 35B model. It made 62 silent mistakes, the 35B model 137. On ordinary messages without a private saying it was right less often than our own readers from 029 | **Partly met,** 3 of 4 marks |
| The same with a changed memory ([031](docs/experiments/031.md), [032](docs/experiments/032.md)) | Counting a silent mistake as ten questions, it needed 0.65 and 0.77 of what the 35B model needed. No lead was shown on kinds of saying it had never practised. In 031 it was also worse on ordinary messages. In 032 fewer silent mistakes were not shown (64 against 114, which may be chance) | **Partly met,** 2 of 4 marks each |
| Does learning from one person's past help a reader that can already see that past? ([036](docs/experiments/036.md)) | Hardly. On two public tests, counts, fitted scores, a written profile and weights trained for one person added 0.0 points of 3 needed, and 0.009 stars of 0.02 needed. Reading the record is enough there | **Missed** |
| Is looking things up in a record a skill that carries over to a new kind of record? ([037](docs/experiments/037.md)) | No. After practice, a 4B model was 19 points better on new histories of the practised kind, and not better on chats. A 35B model without any training got 73% of the chat questions right with the same tool | **Missed** |
| Can one memory live through a whole life, use what it learned, and take things back? ([038](docs/experiments/038.md)) | A 35B model **as it is,** with nothing trained by us, wrote short cards from 90 invented lives of 124 to 540 chats. When chats are taken back, the cards made from them are written again. After that the memory could not be told apart from copies that never saw those chats, though up to about 1 part in 9 could still be there. This cost a fifth of sorting the notes and writing all cards again. But what it had learned gave only 1.7 more right answers in 100 than searching the chats, and 3 were needed. Reading the whole life in the prompt does as well | **Partly met,** 3 of 4 marks |

Experiments 030, 031 and 032 were three final tests in one night, each with new workplaces and each designed after reading the failures of the one before.

**[All experiments](docs/experiments/README.md)**, including the ones that failed, were stopped, or were never run. **[Findings](docs/findings.md)** says what we believe now, how sure we are, and which earlier figures we corrected.

## Find your way

| If you want to know | Read |
|---|---|
| What we are trying to do, and what would count as success | [The goal](docs/goal.md) |
| What we have learned | [Findings](docs/findings.md) |
| How the memory works | [How the memory works](docs/how-the-memory-works.md) |
| Why it is built this way | [Principles](docs/principles.md) |
| How far to trust a number here | [How we test](docs/method.md) |
| What happened in one experiment | [Experiments](docs/experiments/README.md) |
| Which models and data were used, and their licences | [Models and data](docs/models-and-data.md) |
| What a word means | [Glossary](docs/glossary.md) |

## What is here, and what is not

This repository holds the documents of the project: what we try, how we test it and what came out, including the misses.

The programs, the plan files, the recorded results and the data are in a private repository. Trained adapters and raw answers are in neither, because they contain texts from other people's datasets or have not been cleared for release. You can therefore follow what we did and what we found here, but you cannot run it or check a number against its record. Where a page names a file, such as `core1/rule_memory.py`, it means a file in the private repository.

## Licence

No licence for reuse has been chosen for these documents, so please ask first. The models and datasets we used keep their own licences, listed in [Models and data](docs/models-and-data.md).

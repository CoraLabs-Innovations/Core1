# Core 1

**Research towards a small model that remembers. It should keep what it was taught, learn from a person's answers, and ask when it is not sure.**

Core 1 is a research project of Cora Labs. Language models handle the text in front of them well and handle memory badly. What they learned in training is hard to correct, and what they read in a conversation is gone when it ends. We want a memory that lasts, can be corrected, and applies what it learned to new cases, on a model small enough to run on a company's own hardware.

> **Where we are on 29 December 2026: no proven win yet.** Thirteen experiments that test whether Core 1 learns or remembers were run to the end against pass marks set in advance. None met all of its marks. The closest were 026 and 027: each met six of seven and missed the main one. For most of the thirteen, only our own record shows that the marks came first ([How we test](docs/method.md#where-we-fall-short)). The memory tests use invented workplaces and a simulated person who is never wrong. We publish the misses next to the good numbers, so that you can judge for yourself.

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

"Core 1" means our small trained parts on an open 2B or 4B model (Qwen3.5) and the programs around them. "4B" means 4 billion weights, the adjustable numbers inside a model. A 35B model is about nine times larger. Where a larger model was part of the team, the table says so.

| Question | What happened | Verdict |
|---|---|---|
| Can it learn five decisions in a row without forgetting? ([022](docs/experiments/022.md) to [025](docs/experiments/025.md)) | At first no. In 023 it lost 3.9 points on average. After a repair, average forgetting stayed within 1 point in the final tests of 024 and 025. But the lead over a simple method that only counts words was 2.4 and 2.5 points, where 3 were needed | 022 **tie,** 023 **missed,** 024 and 025 **partly met,** 1 of 2 marks each |
| Can it work out a changed rule from 30 reviewed cases? ([026](docs/experiments/026.md), [027](docs/experiments/027.md)) | Better than every rival both times, on datasets it had never seen. In 026 it led by 2.9 points over the best rival declared beforehand, and by 1.5 over a stronger team of rivals added later. In 027 it led that team by 4.6. The mark was 5 | **Missed** twice |
| Can a record stay right through 300 messages? ([029](docs/experiments/029.md)) | Core 1 **together with a 35B model** made 9 silent mistakes in 14,400 messages. Two different large models made 24. The 35B model reading three times made 51, but it asked fewer questions. Reading five times, a rival added after the test, it made 20, so that lead is not certain. Core 1 **without** the 35B model made 122 | **Partly met,** 2 of 3 marks |
| How many answers until it knows a workplace's private saying, a phrase nobody can guess from its words? ([030](docs/experiments/030.md)) | About 4 answers for a saying used ten times, much like a 35B model. It made 62 silent mistakes, the 35B model 137. On ordinary messages without a private saying it was right less often than our own readers from 029 | **Partly met,** 3 of 4 marks |
| The same with a changed memory ([031](docs/experiments/031.md), [032](docs/experiments/032.md)) | Counting a silent mistake as ten questions, it needed 0.65 and 0.77 of what the 35B model needed. No lead was shown on kinds of saying it had never practised. In 031 it was also worse on ordinary messages. In 032 fewer silent mistakes were not shown (64 against 114, which may be chance) | **Partly met,** 2 of 4 marks each |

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
| How to run something | [Running it yourself](docs/reproduce.md) |
| Where something is in the code | [Code map](docs/code-map.md) |
| What a word means | [Glossary](docs/glossary.md) |

```
core1/     all programs
configs/   the plan of each experiment, with its pass marks
reports/   the recorded result of each experiment
docs/      the documents above, and one page per experiment
data/      questions we wrote ourselves
tests/     checks of the programs
artifacts/ empty here. Downloaded models go into it
```

## Try it

The checks need Linux or macOS, Python 3.14 and about a minute. No model is downloaded.

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.checks.txt
.venv/bin/python -m unittest discover -s tests
```

Training a small adapter on a Mac, and what is needed to repeat the larger experiments, is described in [Running it yourself](docs/reproduce.md).

## What is not here

Trained adapters, raw answers and test material are not in the repository, because they contain texts from other people's datasets or have not been cleared for release. The larger experiments can therefore be read and checked for logic, but not yet repeated from here alone.

## Licence

The code is free to use, change and share under the [Apache License 2.0](LICENSE). That covers the programs in `core1/` and `tests/` and the files that set them up. The documents, plans, reports and data files have no licence for reuse yet, so please ask first. The models and datasets we used keep their own licences, listed in [Models and data](docs/models-and-data.md).

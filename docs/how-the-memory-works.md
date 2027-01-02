# How the memory works

We have built two memories. The first part of this page describes the memory of experiments [030](experiments/030.md) to [032](experiments/032.md), which learns the private phrases of a workplace with our own small model. The second part describes the [memory of 038](#the-memory-of-038-notes-and-cards-from-a-long-life), which learns a person's ways from years of chats with a 35B model that we did not train. The words in **bold** name the parts. Most of them are also in the [glossary](glossary.md). One word has two meanings in this repository: on this page a decision is the choice to write a change or to ask. In 022 to 025 a decision is one of five questions about a bank complaint.

## The setting

A workplace has facts that keep changing: who holds which item, when a meeting is, how many of something are left, who does which duty. The memory keeps these facts in a small written **record**. Messages arrive one by one. After each message the memory may do one of three things: change the record, leave it alone, or ask a person.

A **saying** is a phrase whose meaning is private to one workplace. Nobody can guess it from the words. The person can explain it only by showing the right change, case by case.

> An example made up for this page. "Do the Friday thing with the red ladder" means, in this workplace: the ladder goes to whoever has cleaning duty, and the stock of tape drops by one. The person never says that. They only show what changed.

The first time, the memory should ask, because it cannot know the meaning. The question is how many answers it needs before it can act alone, and how often it is wrong when it does.

## The parts

```mermaid
flowchart TD
    M[New message] --> R{Does it use a private saying?}
    R -- no --> D[Small readers turn it into a change]
    D --> A{Are the readers sure enough?}
    A -- yes --> W[Program writes the change into the record]
    A -- no --> Q[Ask a person]
    R -- yes --> G[Core 1 writes many possible rules as short programs]
    G --> T[Each rule is run on every remembered case of this saying. Rules that fail are thrown away]
    T --> C[A calculation weighs a list of other simple rules that also fit]
    C --> S{Is one change likely enough?}
    S -- yes --> W
    S -- no --> Q
    Q --> N[The answer goes into the notebook of remembered cases]
    N --> W
```

| Part | What it does | Model or program | File in our private code |
|---|---|---|---|
| **Record** | Holds the current facts, one thing per line, each with its value now and the value before the latest change | Program | `core1/changing_world.py` |
| **Readers** | Turn an ordinary message into a change of the record. Four of them vote, and a change is written when it has enough weight. In 032 the two readers of 029 may settle a doubt | Core 1: small adapters on a 4B model | `core1/experiment_030.py`, `core1/experiment_029.py`, `core1/experiment_032.py` |
| **Notebook** | Keeps every answer a person gave, with the full record of that moment | Program | `core1/experiment_030.py` |
| **Rule writer** | Reads what a message names, and writes 128 possible rules for a saying at a time, each a few lines of Python. When few of them fit the remembered cases, it tries up to twice more | Core 1: small adapters on a 4B model | `core1/rule_memory.py` |
| **Rule tester** | Runs every rule on every remembered case of that saying and drops those that give a wrong answer | Program | `core1/rule_memory.py` |
| **Calculation** (since 031) | Weighs the rules from a fixed list of simple ones that also explain the answers, including ones the model did not think of. The list was written by somebody who knew our generator | Program with weights set by hand | `core1/other_rules.py` |
| **Decision** | Writes the change if it is likely enough, otherwise asks | Program with thresholds chosen on development data | `core1/experiment_031.py`, `core1/experiment_032.py` |

## Why the calculation was added

Suppose the ladder went to Oskar twice. Two rules explain that: "it goes to Oskar" and "it goes to whoever has the ticket punch", because Oskar had the punch both times. They give the same answer until the punch changes hands, and then one of them is wrong. In 030 the model sometimes wrote only the first rule, saw no disagreement, and made the same mistake again and again. The calculation looks for such twins and turns them into a question. **It is not shown that this helps on sayings from others.** In 031 the memory with the calculation was not shown to be better than the one without it (0.83 of its cost, 0.70 to 1.00). Nearly all of the difference came from sayings of our own generator, which the author of the calculation knew. On the helpers' sayings there was no gain in 031 or 032.

## What Core 1 is

"Core 1" is the name of our trained parts, not of a model made from nothing. In 022 to 025 it is Qwen3.5-2B or Qwen3.5-4B with one small adapter. In 026 to 028 it is Qwen3.5-4B with one small adapter. From 029 to 034 it is several small adapters on Qwen3.5-4B that work together (two in 029, six in 030 and 031, eight in 032). From 035 on the page of each experiment says what the name means there, and in 038 nothing was trained by us. The programs in the table belong to 030 to 032. An **adapter** is a small set of extra weights that is trained while the original model stays frozen. The trained adapters are not published yet.

In 029 the best team was Core 1 **together with** a 35B model. When we quote that result, we name both.

## What we know is weak in this memory

- **It does not always notice a saying.** If the first reader does not recognise that a private saying is used, the message is treated as an ordinary one, and the rest of the memory never sees it. 18 of the 64 silent mistakes in 032 came from this, 10 of them from one saying.
- **It can take a new saying for an ordinary message.** Since 031, four small readers may write a change without a question when they are at least 75% sure, even if nobody has explained the saying. In 031 one saying slipped through ten times this way. Since 032 the memory notes such words and asks when they come up again.
- **Nobody corrects a silent mistake,** so it repeats.
- **The assumption about rules is narrow.** Rules are short programs over the record. Reasons, exceptions explained in words, and judgement are outside it.
- **Each message was tested with the right record before it.** How mistakes pile up over a long history was measured in 029 for ordinary messages, but not yet for sayings.
- **The person is simulated and never wrong.** Real people are.

## The memory of 038: notes and cards from a long life

Here the memory reads 124 to 540 dated chats between one person and an assistant, and learns how this person wants things done. The reader and writer is Qwen4-35B-A3B as it is. None of our trained parts are in it.

```mermaid
flowchart TD
    C[Chats, all kept with their dates] --> N[Each chat is read once, alone. The model notes what it shows about this person]
    N --> M[The model sorts all notes under at most 16 matters]
    M --> K[For each matter the model writes one short card]
    K --> L[A program keeps a list: which notes, and so which chats, each card was written from]
    Q[Question] --> S[The model searches the chats with small programs and gives a first answer]
    S --> A[It reads all the cards, may search again, and gives the answer that counts]
    K --> A
    W[Chats are taken back] --> E[These chats and their notes are erased]
    E --> X[Every card on the list that was written from them is thrown away]
    X --> Y[New cards are written from the notes that stay]
    Y --> K
```

| Part | What it does | Model or program |
|---|---|---|
| **Record of chats** | Keeps every chat, exact and dated | Program |
| **Note** | What one chat shows about how this person wants things done, or nothing | 35B model |
| **Matter** | A group of notes about the same thing, for example how this person books flights | 35B model |
| **Card** | About 150 words on one matter: the usual way, since when, and in which cases something else holds | 35B model |
| **List of sources** | Says which notes and chats each card was written from | Program |

**Taking back** works because nothing is learned in a place that cannot be found again. Everything learned is a text that was made from chats we can name. So we erase the chats, throw away what was made from them, and make it again from the rest. Erasing the chats alone is not enough: the cards still gave the old answer.

**What is weak in this memory:**

- **It hardly makes the answers better.** The cards brought 1.7 more right answers in 100 than searching the chats with as much reading. Reading the whole life at once did as well as the memory.
- **Cards can mislead.** When somebody changed their mind, some cards give both the old and the new way as the usual one.
- **The model does not always see that a card applies,** even if the right way stands on it.
- **Up to about 1 part in 9 of what was taken back could still be there,** because the test cannot see less. Nobody tried to draw it out with tricks.
- **These lives still fit into a prompt.** Longer ones are not tested.
- **The people are invented,** by the makers of the public test.

All numbers are on the page of [experiment 038](experiments/038.md). The programs are in `core1/experiment_038.py`.

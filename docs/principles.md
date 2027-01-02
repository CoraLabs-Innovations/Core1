# Principles: what computing and machine learning say about memory

Memory is an old question in computing and machine learning. For each of the ideas below we ask: what does it say about memory? This page gives the answer and shows where the idea appears in Core 1.

The page was written after experiment 032. It explains the design. It is not a record of the order in which we decided things, and it is not evidence that the design works. For that, see [Findings](findings.md).

## From machine learning

### 1. Learning is compression, and the room is limited

A model that predicts text well has found its patterns, and patterns are what make text shorter to write down. [Shannon estimated in 1951](https://sites.socsci.uci.edu/~rfutrell/teaching/itl-davis/readings/shannon1951prediction.pdf) that English carries roughly one bit per letter. Language models are trained on a closely related quantity. On new text its average is:

```math
\text{average loss on new text} = H(P) + D_{KL}(P \,\|\, Q)
```

`P` is the language and `Q` is the model. `H(P)` is the randomness of the language itself, which no model can remove. The second term is how wrong the model still is. On the text it was trained on, a model can get below `H(P)`, by learning that text by heart.

**For memory:** a model keeps patterns more easily than single events, because its weights have limited room. It does learn some texts by heart, but we cannot easily choose which facts stay, or correct a single one. That is fine for grammar and bad for "the blue key moved to Ada on Tuesday". The room itself can be estimated. [One study](https://arxiv.org/abs/2505.24832) estimated that GPT-style models can memorise about 3.6 bits per parameter.

**In Core 1:** single facts are kept in a written record outside the model. The weights learn skills, such as how to read a message or how to propose a rule.

### 2. Belief should move with evidence

Bayes' rule says how to update a belief: multiply what you believed by how well it explains the new data.

```math
P(\theta \mid D_{old}, D_{new}) \propto P(D_{new} \mid \theta)\, P(\theta \mid D_{old})
```

**For memory:** `θ` is the rule we want to find. Written this way, the formula assumes that old and new data follow the same rule. When a rule changes, the old evidence for it has to be removed or given less weight. Otherwise the new evidence must first outvote it, which can take far too long.

**In Core 1:** in [026](experiments/026.md) and [027](experiments/027.md) the model practises on thousands of invented rule changes, so that it learns which old answers a correction should overturn. [028](experiments/028.md) runs the same models through ten changes in a row. The sayings of 030 to 032 are a different case, because there a rule never changes. For them, from [031](experiments/031.md) on, a calculation weighs the rules from a fixed list of simple ones, written by hand, that explain all answers so far. It gives a chance for each change that the message could make to the record.

### 3. Training walks downhill and sees only the step in front of it

```math
\theta \leftarrow \theta - \eta \, \nabla L(\theta)
```

**For memory:** this is why models forget. One small step on a new task changes the error on an old task by about

```math
\Delta L_{old} \approx -\eta \; \nabla L_{old} \cdot \nabla L_{new}
```

If the two tasks pull in opposite directions, learning one damages the other, and nothing in the step gives a warning. [Knoblauch and others proved in 2020](https://proceedings.mlr.press/v119/knoblauch20a.html) that optimal continual learning generally needs perfect memory of the past and is NP-hard, which means that no fast general method is known.

**In Core 1:** old examples are practised again next to new ones, and the old and new adapters are averaged. In [024](experiments/024.md) and [025](experiments/025.md) this kept forgetting inside a limit of 1 point.

### 4. No assumptions, no learning

Examples alone never say what to do with a case nobody has seen. Every learner fills that gap with assumptions built into it. Better assumptions need fewer examples.

**For memory:** after one answer from a person, very many rules still fit. The useful question is which of them are simple and likely.

**In Core 1:** there are two assumptions. The first is that a private rule is a short program over the record. Every saying in our tests fits it, because the sayings were made that way, so the tests cannot show what happens when it is false. The second comes from practice: Core 1 more readily proposes the kinds of rule it has practised. That is probably why it is good at those kinds and shows no lead on the others ([030](experiments/030.md) to [032](experiments/032.md)).

### 5. Attention is a soft lookup

```math
\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^{T}}{\sqrt{d}}\right)V
```

Each word asks a question, compares it with every key, and blends the matching values. This is the core of the [transformer](https://arxiv.org/abs/1706.03762), and it is a memory operation.

**For memory:** it weighs, and never picks with certainty. When an old value and a new value both match, the result can mix them or favour the wrong one. Nothing in the step says which value is the current one. In standard attention the work also grows with the square of the length.

**In Core 1:** the facts stand in a written record. Each line holds the value now and the value before the latest change, clearly marked. When a rule or an operation is carried out, a program looks up the current value exactly. One kind of reader still copies values from the record itself, which is one reason why its answer is compared with others.

### 6. A guess and a known answer should look different

A model that is always made to answer will guess. [Kalai and others argue](https://arxiv.org/abs/2509.04664) that common tests reward guessing over saying "I don't know".

**For memory:** a wrong entry written down in silence is worse than a question, because everything after it builds on it.

**In Core 1:** in 030 to 032 the main measure counts a silent mistake as ten questions. That price was fixed before the tests. The reports of these three also give the results at prices of 5 and 20.

## From computing

### 7. Keep the state small and let a program change it

A database does not ask a language model what a transfer means every time it is read. It applies one exact operation once and stores the result.

**In Core 1:** in [029](experiments/029.md) one of the two small readers turns a message into a few plain operations, and a program carries them out. The other reader writes the changed lines itself, as a second opinion. The same operations on the same record always give the same result, and every step can be inspected.

### 8. Checking is cheaper than finding

For many problems it is hard to find an answer and easy to test one.

**In Core 1:** the model writes many possible rules as short programs. A program runs each of them on every remembered case and throws away those that fail. The model may be wrong most of the time, as long as wrong rules are caught ([030](experiments/030.md)). The check has a limit. A rule that fails is wrong, but a rule that passes can still be wrong, because two rules can agree on every case seen so far. Most silent mistakes of 030 came from that.

### 9. Parts that fail differently protect each other

Two copies of the same part share the same weak spots. Parts made in different ways share fewer of them, but not none. [Knight and Leveson](https://doi.org/10.1109/TSE.1986.6312924) tested 27 separately written versions of one program in 1986, and several failed on the same input more often than chance would explain. For language models a [study from 2025](https://arxiv.org/abs/2506.07962) also found that different models often make the same mistake.

**In Core 1:** in [029](experiments/029.md) a change is written only when readers made in different ways agree. On kinds of change that had been practised, Core 1's two readers **together with a 35B model** left 1 unnoticed mistake in 13,619 messages. The 35B model reading three times left 40, two different large models 14, and Core 1's two readers without the 35B model 20. On kinds nobody had practised there was no lead.

### 10. Never overwrite what you may need again

Version control keeps every version that was saved, so an earlier one can always be looked up. Many databases write each change to a log before they change the data, so that they can rebuild the data after a crash.

**In Core 1:** we built a store that keeps every past version. In [035](experiments/035.md) a 35B model scored about 87% with it and 86% when it read the whole history, which is a tie. In [038](experiments/038.md) every chat is kept with its date, and a list says which chats each learned card was written from. That made it possible to take chats back together with what was learned from them.

### 11. What was calculated can be calculated again

If everything learned is a calculation over a record, and the record says which entries each result came from, then an entry can be taken out and its results made again without it. Databases do this with lists that are derived from other lists. In machine learning the idea is called [exact unlearning](https://arxiv.org/abs/1912.03817): train in parts, and train only the parts again that saw the withdrawn data.

**For memory:** what was learned into the weights of one model in one go cannot be taken out like this. What was written down with its sources can.

**In Core 1:** in [038](experiments/038.md) a card is thrown away when one of its chats is taken back, and it is written again from the rest. The model then answered like copies that had never seen these chats, within what the test can see.

### 12. Moving data costs more than calculating

[Over 20 years](https://arxiv.org/abs/2403.14123) the peak computing speed of server hardware grew about 60,000 times, while memory bandwidth grew about 100 times.

**For memory:** rereading the whole past for every answer is the expensive way, even where it works.

**In Core 1:** the memory of 029 to 032 reads a small record and the few cases that matter. In [038](experiments/038.md) a memory of another kind kept up with reading a whole life of up to 540 chats, but it was not clearly cheaper: most of its cost was searching. Its cards alone cost an eighth and gave 9.8 fewer right answers in 100.

## The design in one paragraph

Keep facts in an exact record, and let a program change it. Use a small trained model for the two things programs are bad at: reading everyday language and guessing which rule somebody has in mind. Test every guess against all remembered cases of the same saying. When the surviving guesses disagree, ask a person, and remember the answer. [How the memory works](how-the-memory-works.md) shows the parts.

## What is not new

Practising old examples again, learning programs from examples, asking when unsure and keeping notes outside a model are all known ideas with a long history. The memory of 030 and 031 has close relatives. [Wang and others](https://arxiv.org/abs/2309.05660) let a language model propose rules, turn them into Python programs and test them on the examples. [Le and others](https://arxiv.org/abs/1703.03539) ask the user a question when the examples still allow several programs. [Piriyakulkij and others](https://arxiv.org/abs/2402.06025) weigh rules proposed by a language model by probability and use them to choose the next experiment. We found no earlier work on the exact combination tested in 030: small trained models that write the rules, a program that tests them on a stored record, and a question to a person when they disagree. That was a short search, so it does not prove that nobody did it before.

For most of the papers linked here we read the abstract or a part, not every page.

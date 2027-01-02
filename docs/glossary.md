# Glossary

| Word | Meaning here |
|---|---|
| **Adapter** | A small set of extra weights trained on top of a frozen model. There are several kinds. All of ours are of the kind called [LoRA](https://arxiv.org/abs/2106.09685) |
| **Always asks the first three times** | The simple rule that made the 35B rival strongest in 030. It is called `duo3` or `big` in the files |
| **Calculation** | A program that weighs the rules from a fixed, hand-written list of simple ones that explain the remembered answers (`core1/other_rules.py`) |
| **Card** | In 038: a short text of about 150 words that the model wrote from its notes on one matter of a person's life |
| **Combined rival** | Three rivals of 026 to 028 deciding together. Added after 026 because it is stronger than each of them |
| **Core 1** | Our trained adapters on Qwen3.5 (2B or 4B) and the programs around them. Not a model made from nothing. From 035 on each page says what it means there. In 038 it is a record with cards around a 35B model, and nothing in it was trained by us |
| **Cost** | Questions plus ten times silent mistakes, per saying of about ten uses. Not money. In 038 it means computing: one unit is 12,000 tokens read or 2,540 written |
| **Development data** | Data used to choose settings. Numbers on it are not results |
| **Final test** | Data that was not used for anything before, scored once against marks fixed beforehand |
| **Forgetting** | Score right after a decision was taught, minus its score at the end |
| **Generator** | Our program that invents workplaces, rules and messages |
| **Helpers** | AI models (Claude agents) that invented sayings for the tests without tuning the memory |
| **Helpers' half, generator's half** | The two sources of test sayings in 030 to 032: sayings invented by AI helpers, and sayings made by our generator. In 030 and 031 each is half of the test. In 032 the helpers' part is two thirds (320 of 480). The helpers' part is the fairer one |
| **History** | A run of messages, one after the other, that change one record. In 035 and 037 it means all versions of a page, or all chats of a person |
| **Lean** | In 038: how many more times in 100 a memory gives the answer that was taken back than copies that were never told it. 0 means like a memory that never knew |
| **Mark** | A number fixed before the test that a result must reach |
| **Matter** | In 038: a group of notes about the same thing. Each matter gets one card |
| **Never told** | In 038: a memory built from nothing, without the chats that were taken back. The others are compared with it |
| **New kinds** | Changes or sayings of a kind that Core 1 never practised |
| **Note** | In 038: what the model wrote down after reading one chat |
| **Notebook** | The answers a person has given so far, kept as cases |
| **Ordinary message** | A message without a private saying |
| **Pair** | The two small readers of 029: one writes the changed lines, one writes operations |
| **Practised scorer** | A rival of 026 to 028: a small classical method trained on the same practice changes |
| **Record** | The written list of current facts, one thing per line, each with its value now and the value before the latest change. In 036 to 038 it means everything that is kept about a person or a page: the chats, ratings or versions themselves |
| **Replay** | Practising old examples again while learning something new |
| **Saying** | A phrase that means something private in one workplace and cannot be guessed |
| **Silent mistake** | A wrong change written down without asking anybody |
| **Take back** | Erase something from the record, throw away everything learned from it, and make that again from the rest |
| **Whole life** | In 038: all chats of a person in the prompt at once |
| **Word counting** | A simple rival that looks only at how often single words and pairs of neighbouring words occur in a text (TF-IDF with a linear classifier). It does not understand the text |
| **Workplace** | One invented setting with its people, items, meetings, stocks, duties and sayings |
| **2B, 4B, 35B** | The size of a model: 2, 4 or 35 billion weights, the adjustable numbers inside it |
| **Interval** | The range behind a number, written as 0.72 (0.61 to 0.84). See [How we test](method.md#reading-the-numbers) |
| **Point** | One percentage point. From 80% to 83% is 3 points |
| **Reader** | A small trained version of Core 1 that turns one message into a change of the record. From 036 on it means the model that reads the record and answers, of any size |
| **Rule writer** | The part of Core 1 that writes possible rules for a saying. The rule tester is the program that checks them |
| **Share** | Our cost divided by the rival's cost. Below 1 is better for us |
| **Token** | A word or a piece of a word |

**Names in the plan files.** The configs and reports use short team names. In 029: `all3` is Core 1's pair with the 35B model, `trio` is the 35B model reading three times, `mix` is two different large models, `five` is the 35B model reading five times, `pair` is Core 1's two readers alone, `solo` is the 35B model reading once.

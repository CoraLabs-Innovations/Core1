# Models and data

This page lists the models and outside datasets used in the published experiments 001 to 038, who made them, and under which licence. It also says which data we wrote ourselves and what is not public.

- **We did not build a language model from nothing.** Core 1 is made of small sets of extra weights, called adapters, that we trained on top of Qwen3.5-2B and Qwen3.5-4B, together with the programs around them.
- **No model file and no text from an outside dataset is stored in this repository or in our private code repository.**
- **Licences were looked up on 29 December 2026** at the source linked next to each one. Those of Qwen3.5-9B, Qwen3-Embedding-0.6B, MINTEval, LaMP and HABIT-Bench were added on 31 December 2026, and that of MEME on 1 January 2027. Where a licence could not be confirmed, the table says so. This is a careful reading, not legal advice.

## 1. Models

Size means the number of weights. "B" is a billion and "M" is a million. "Used as it comes" means that we did not train it.

| Model | Size | Made by | Licence | What it did here | Experiments |
|---|---|---|---|---|---|
| Qwen3.5-2B | 2B | Qwen team, Alibaba | [Apache 2.0](https://huggingface.co/Qwen/Qwen3.5-2B) | **Base we trained.** Also tested as it comes, and used in 026 to 028 to turn texts into numbers for the simple methods | [001 to 005](experiments/001-005-first-baseline.md), [006 to 017](experiments/006-017-diagnostics.md), [018](experiments/018.md), [019](experiments/019.md), [decision model](experiments/decision-model-exploration.md), [022](experiments/022.md) to [028](experiments/028.md), [P008 to P015](experiments/thinking-branch-008-015.md) |
| Qwen3.5-4B | 4B | Qwen team, Alibaba | [Apache 2.0](https://huggingface.co/Qwen/Qwen3.5-4B) | **Base we trained.** Also a rival as it comes in 026 and 027. In 031 and 032 nothing new was trained | [023](experiments/023.md) to [037](experiments/037.md) |
| Qwen3.5-9B | 9B | Qwen team, Alibaba | [Apache 2.0](https://huggingface.co/Qwen/Qwen3.5-9B) | Second reader, schooled by us like the 4B | [036](experiments/036.md) |
| Qwen3-Embedding-0.6B | 0.6B | Qwen team, Alibaba | [Apache 2.0](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | Used as it comes, to find the old items and the people that are most alike | [036](experiments/036.md) |
| Qwen3.5-2B-Base | 2B | Qwen team, Alibaba | [Apache 2.0](https://huggingface.co/Qwen/Qwen3.5-2B-Base) | Never run. Four small pieces of it were compared with our copy of Qwen3.5-2B, to find out where that copy came from | [009](experiments/006-017-diagnostics.md) |
| Qwen3-1.7B | 1.7B | Qwen team, Alibaba | [Apache 2.0](https://huggingface.co/Qwen/Qwen3-1.7B) | Used as it comes, to see if another small model does better | [014 to 016](experiments/006-017-diagnostics.md) |
| GLiNER2.5-Decide | 340M | Fastino | [Apache 2.0](https://huggingface.co/fastino/GLiNER2.5-Decide) | **Rival, trained by us** with its maker's training program on the same examples | [022](experiments/022.md), [023](experiments/023.md) |
| Gemma 4 12B | 12B | Google DeepMind | [Apache 2.0](https://huggingface.co/google/gemma-4-12B-it) | **Rival,** used as it comes, without its thinking mode. Also part of the combined rival | [026](experiments/026.md), [027](experiments/027.md), [028](experiments/028.md) |
| Qwen4-35B-A3B | 35B, of which 3B work at a time | Qwen team, Alibaba | [Apache 2.0](https://huggingface.co/Qwen/Qwen4-35B-A3B) | **Main rival,** used as it comes. In 029 also **part of our best team.** It worded practice messages for 029 and 030. In 036 it was a third reader, in 037 the teacher of the 4B, and in 038 the whole memory: it read, wrote the cards and answered (both with the maker's FP8 copy) | [029](experiments/029.md) to [038](experiments/038.md) |
| Qwen3.8-27B | 27B | Qwen team, Alibaba | [Apache 2.0](https://huggingface.co/Qwen/Qwen3.8-27B) | Worded practice messages, and checked that test messages were clear | [029](experiments/029.md) |
| gpt-oss-120b | 117B, of which 5.1B work at a time | OpenAI | [Apache 2.0](https://huggingface.co/openai/gpt-oss-120b) | **Worded the messages of the final tests** and checked that they were clear. In 029 also part of one rival team. Before the final test of 030 it was tried as an extra reader | [029](experiments/029.md) to [032](experiments/032.md) |
| Claude, as agents (programs that work on a task by themselves) | Not published | Anthropic | Not an open licence. Anthropic's terms of use apply. They have to be checked before adapters trained on this material are published, see section 4 | **Helpers.** They invented practice routines and test sayings, and checked them. No score on these pages is a score of Claude | [030](experiments/030.md) to [032](experiments/032.md) |

Notes on this table:

- **The person who answers questions** in 029 to 032 is simulated by a program and is never wrong.
- **Which Claude model** did the helping is not recorded. The 12 new kinds of change in 029 were invented by "an independent agent", and its model is not recorded either.
- **029 calls its large model "Qwen4-35B".** The later reports give the full name Qwen4-35B-A3B.
- **Qwen4-35B-A3B is larger on disk than its name says.** Its page counts 35B weights "plus 20B n-gram embedding and 2B MTP", which are a large lookup table for word sequences and a part that makes writing faster. The files hold 57B in all.
- **The size of GLiNER2.5-Decide** is the figure in the text of its page. The file details on the same page show 0.5B.
- **Smaller methods were made with standard tools,** without training a language model: word counting (022 to 025), and the simple methods and the practised scorer (026 to 028). Those of 026 to 028 work on numbers that the untrained Qwen3.5-2B makes from each text. Their code is in `core1/experiment_023.py` and `core1/experiment_026.py`.

### Exact versions

A revision is the fingerprint of one exact version on Hugging Face, the public site these models come from. Three of the copies are smaller, converted versions made by the MLX Community, a group that prepares models for Apple computers. "4-bit" and "8-bit" say how coarsely the weights are stored.

| Copy | Revision | Where it is fixed |
|---|---|---|
| [mlx-community/Qwen3.5-2B-4bit](https://huggingface.co/mlx-community/Qwen3.5-2B-4bit), Apache 2.0 | `674aaa7240b91e8012fcad5d791b7dfe5ba90207` | `configs/baseline.json`. Used for 001 to 019, the decision model and Core 1 in 022 |
| [mlx-community/Qwen3.5-2B-8bit](https://huggingface.co/mlx-community/Qwen3.5-2B-8bit), Apache 2.0 | `562fb8ea19bbe7565a3ddf5b7d49899ea2c88d2b` | Plan 012. That run was stopped before the end |
| [mlx-community/Qwen3-1.7B-4bit](https://huggingface.co/mlx-community/Qwen3-1.7B-4bit), Apache 2.0 | `3b1b1768f8f8cf8351c712464f906e86c2b8269e` | Plan 014 |
| Qwen/Qwen3.5-2B | `15852e8c16360a2fea060d615a32b45270f8a8fc` | Plan 009, `core1/experiment_023.py` for 023 to 025, and the unmerged branch of P008 to P015 |
| Qwen/Qwen3.5-2B-Base | `b1485b2fa6dfa1287294f269f5fb618e03d52d7c` | Plan 009 |
| Qwen/Qwen3.5-4B | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | `core1/experiment_023.py` for 023 to 025. Later programs do not fix it. The unpublished run files of 026, 027, 029 and 030 name the same revision |
| fastino/GLiNER2.5-Decide | `9d1bfb848cd16d93ee56ccbc59cd92bf0f284d90` | Plan 022, `core1/experiment_023.py` |
| google/gemma-4-12B-it | Not fixed in the programs | The unpublished run files of 026 and 027 name `43c9d014b231474fa7212dbb48a762566c2b255d` |
| Qwen4-35B-A3B, Qwen3.8-27B, gpt-oss-120b | Not recorded | |
| Qwen3.5-9B, Qwen3-Embedding-0.6B, and the FP8 copy of Qwen4-35B-A3B that its makers publish (036 to 038) | Not recorded | The programs took the newest version of the day, 30 December 2026 to 1 January 2027. The version of the program that served the models is fixed in `tools/aws/setup.sh` |

**One open question about our 4-bit copy.** The text of its page names Qwen3.5-2B as the source, and the details on the same page name Qwen3.5-2B-Base. In 009 the four pieces we compared matched Qwen3.5-2B and not the Base version. That supports the text, but it is not a check of the whole model.

## 2. Datasets made by others

None of these texts is stored in our repositories. We changed all of them for our tests: long texts were shortened or left out, repeats were removed, and in 026 to 028 the rule changes on top are our invention.

| Dataset | What it is | What we used it for | Licence | Credit it asks for |
|---|---|---|---|---|
| **CFPB complaints,** benchmark copy | Complaints about Bank of America, sent to the Consumer Financial Protection Bureau, a US government office | Training and test in [022](experiments/022.md) | [CC0 on the page of the copy](https://huggingface.co/datasets/hvgupta1/cfpb-bank-complaints-benchmark), which means free for any use | None required. We name the source |
| **CFPB complaints,** official export files, May 2018 to July 2026 | The same source, with complaints about Bank of America, JPMorgan Chase, Citibank and Wells Fargo | Training and test in [023](experiments/023.md) to [025](experiments/025.md). A development set in [026](experiments/026.md) | CC0 according to the [Bureau's own data service](https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/?size=0&no_aggs=true). Its [public page](https://www.consumerfinance.gov/data-research/consumer-complaints/) allows free use and names no licence | None required. We name the source |
| **CLINC150** | Short requests to an assistant, 150 kinds | Practice in 026 and 027 | [CC BY 3.0](https://github.com/clinc/oos-eval/blob/master/LICENSE) | Name the authors, link the licence, say what was changed |
| **Banking77** | Short questions to a bank, 77 kinds | Practice in 026 and 027 | [CC BY 4.0](https://github.com/PolyAI-LDN/task-specific-datasets/blob/master/LICENSE) | The same |
| **ABCD** | Conversations between customers and service staff. We used only what the customer says | Final test in 026, practice in 027 | [MIT](https://github.com/asappresearch/abcd/blob/master/LICENSE) | Keep the notice "Copyright (c) 2021 ASAPP Research" with any copy |
| **LEDGAR** | Clauses from contracts filed with the US stock market regulator | Final test in 026, practice in 027 | **Not confirmed.** The [page of LexGLUE](https://huggingface.co/datasets/coastalcph/lex_glue), a collection that contains it, is marked CC BY 4.0, but its section on licences is empty. We found no licence from the makers of LEDGAR | If CC BY 4.0 holds: as for Banking77 |
| **MASSIVE,** the US English part | Requests to an assistant | Final test in [027](experiments/027.md), data of [028](experiments/028.md) | [CC BY 4.0](https://github.com/alexa/massive/blob/main/NOTICE.md) | As for Banking77. It is built on SLURP, which is also CC BY 4.0 and has to be named too |
| **DBpedia classes** | Short encyclopaedia articles, 219 kinds | Final test in 027, data of 028 | **Not confirmed.** The [page of the copy](https://huggingface.co/datasets/DeveloperOats/DBPedia_Classes) says CC0. The texts come from Wikipedia through DBpedia, and [DBpedia](https://www.dbpedia.org/about/) uses CC BY-SA 3.0 and the GNU Free Documentation License | To be safe: name DBpedia and Wikipedia, and share any copy under the same licence |
| **MINTEval,** the Wikipedia and code parts | Edit histories of Wikipedia articles and of code projects, with questions about them | Practice half in [035](experiments/035.md), practice in [037](experiments/037.md) | [CC BY 4.0](https://huggingface.co/datasets/dinobby/MINTEval) | Name the authors, link the licence, say what was changed |
| **LaMP,** film tags and product ratings | Real people's film tags, and star ratings of products with the review text | Training and test in [036](experiments/036.md): readers were schooled on other people of this data, and small add-ons of weights were trained for single people | [CC BY-NC-SA 4.0](https://github.com/LaMP-Benchmark/LaMP#license) for the benchmark, which allows no commercial use. The texts and tags underneath keep their own licences, which we have **not checked** | Name the authors, link the licence, share changed versions under the same terms |
| **HABIT-Bench** | Invented chats of people over years, with questions of four choices | Test in [037](experiments/037.md) (finance, software). Food and travel were used there to choose the way of answering. Practice (24 people) and test (90 people) in [038](experiments/038.md), all four parts | [Different for each part](https://huggingface.co/datasets/hollyming/HABIT-Bench/blob/main/LICENSE): food MIT, finance and software CDLA-Permissive-1.0, travel CC BY 4.0 | As each licence asks |
| **MEME** | 100 short invented lives in which facts change, depend on each other or are to be forgotten | Side check without a mark in [038](experiments/038.md) | CC BY 4.0 according to its [paper](https://arxiv.org/abs/2605.12477) | Name the authors, link the licence, say what was changed |

CC BY is a Creative Commons licence that allows reuse when the authors are named. CC BY-SA also asks that changed versions are shared under the same terms.

Things to know about these sources:

- **The complaints were written by real people.** The Bureau says that it [does not publish personal information](https://www.consumerfinance.gov/complaint/data-use/) such as names and account numbers. On [14 August 2026](https://www.consumerfinance.gov/about-us/newsroom/the-cfpb-to-cease-discretionary-publication-of-complaint-narratives-and-visualizations/) it stopped publishing the texts in its database. The older ones are in its [archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/). We do not republish them, and we ask others not to look for the people behind them.
- **CLINC150 appears with two licences.** Its authors' own repository has CC BY 3.0. The [UCI archive](https://archive.ics.uci.edu/dataset/570/clinc150) lists CC BY 4.0. We follow the authors.
- **Experiment 028 trained nothing new.** It uses the adapters of 027, so the practice data of 027 counts for it too.
- **Practice and test overlap a little.** 102 of 8,722 MASSIVE texts also appear in CLINC150. See [027](experiments/027.md).
- **Exact versions.** The benchmark copy of the complaints is fixed at revision `2299c2b2cc02bdaa2f98573593891ab48a467920` in plan 022. For CLINC150, Banking77, ABCD and LEDGAR the copy and version are not recorded. For DBpedia classes and MASSIVE (version 1.0) they are named only in unpublished run files.
- **Real histories, for one check during the development of 029.** They were made from two public files and their change notes: the list of maintainers of [Zephyr](https://github.com/zephyrproject-rtos/zephyr) and the list of fixed package versions of [Home Assistant](https://github.com/home-assistant/core), both Apache 2.0. The scores on the first one are on the page of [029](experiments/029.md#what-this-shows-and-what-it-does-not). The files contain account names of real people, so they are not published here. The plan only calls them "the people files". Their origin comes from working notes.
- **Named but never used.** Web of Science was planned for 027, but its site refused the download. A comparison with a model called Strands Decider 2B and the CRI reasoning test appear in older documents. Neither was run.

### Credits

- CLINC150: Larson and others, "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction", 2019.
- Banking77: Casanueva and others, "Efficient Intent Detection with Dual Sentence Encoders", 2020.
- ABCD: Chen and others, "Action-Based Conversations Dataset", 2021.
- LEDGAR: Tuggener and others, ["LEDGAR: A Large-Scale Multi-label Corpus for Text Classification of Legal Provisions in Contracts"](https://aclanthology.org/2020.lrec-1.155), 2020.
- MASSIVE: FitzGerald and others, "MASSIVE: A 1M-Example Multilingual Natural Language Understanding Dataset with 51 Typologically-Diverse Languages", 2022. Copyright Amazon.com Inc. or its affiliates.
- SLURP: Bastianelli and others, "SLURP: A Spoken Language Understanding Resource Package", 2020.
- DBpedia classes: the DBpedia project and the authors of Wikipedia.
- MINTEval: Lee, Chen and others, ["MINTEval: Evaluating Memory under Multi-Target Interference in Long-Horizon Agent Systems"](https://arxiv.org/abs/2605.18565), 2026.
- LaMP: Salemi and others, ["LaMP: When Large Language Models Meet Personalization"](https://arxiv.org/abs/2304.11406), 2023.
- HABIT-Bench: Zhang and others, ["HABIT-Bench: Evaluating Habit Induction from Longitudinal Weak Evidence in Agent Memory"](https://arxiv.org/abs/2610.24520), 2026.
- MEME: Jung and others, ["MEME: Multi-entity & Evolving Memory Evaluation"](https://arxiv.org/abs/2605.12477), 2026.

### How we checked that no text was copied into our repository

All checks were made on 29 December 2026, when programs and documents were still in one repository.

| Data | Check | Found |
|---|---|---|
| Complaints | Every file version in the repository's history was compared with our local copies, about 190,000 texts. We looked for any run of nine words that occurs in both | No shared text |
| Complaints, second check | The same with a separate program, on 291 file versions and 135,867 different texts. Why the two counts of texts differ was not looked into. One program file, `core1/changing_world_final.py`, was left out | No customer's story. One phrase is shared: a category name of the complaint form, in `core1/experiment_023.py`. A few complaints contain the same words |
| The other datasets | We had no local copies, so there was **no word by word comparison**. We listed the longer texts in the programs and tests and read those of the memory programs, the dataset programs and the tests, except the one program file left out above. We listed the text fields of the plans, reports and data files. We searched all file versions for about 35 typical names of kinds from these datasets | No example text and no list of kinds |

The programs do contain category names of the complaint form, such as "Managing an account", because they have to read those files. The 100 short support messages in `core1/decide.py` were written for this project. We tried to compare them online with CLINC150 and Banking77, but the search service did not answer. We found no note, licence text or comment that points to program code copied from elsewhere.

## 3. Data we wrote ourselves

These files and programs are in our private code repository.

| Files | What it is | How it was made | Checked by a person? |
|---|---|---|---|
| `data/development` | 12 questions on probability and decisions | By a program, with exact arithmetic | No, marked as pending |
| `data/seed` | 30 training examples: 10 on probability, 10 on arguments, 10 on repairing a pretend configuration | Written in a program, answers worked out and checked by program | Yes. The founder accepted all 30 on 6 October 2026. The list of decisions counts, not the older note inside each example |
| `data/evaluation` | 30 questions for comparing before and after training: 18 for new skills, 12 for old ones | By a program, checked by a second way of calculating | No, marked as pending |
| `data/generated` | 280 probability questions for 019: 240 for training, 40 for tuning | By a program from fixed sentence patterns | Partly. The founder read the program and a sample of 28 questions, and accepted the set on 23 October 2026 |

More invented material sits inside the programs:

| Program | What it invents |
|---|---|
| `core1/quick.py`, `core1/experiment_021.py` | Made-up labels for everyday words |
| `core1/decide.py` | 100 support messages on five topics, and five made-up team names |
| `core1/probability_bank.py` | The questions of 019, including its 48 test questions |
| `core1/memory_world.py`, `core1/changing_world.py` | Small groups of people whose facts keep changing. The program works out the true record |
| `core1/changing_world_final.py` | The 12 new kinds of change for the final test of 029 |
| `core1/house_sayings.py` | Private sayings of a workplace, and the small routine each one stands for |

For 029 to 032 a program or a helper decides what happens, and a language model puts it into words. Only the programs are in the code repository. The worded messages are not.

**Two corrections to the plans.** Plan 030 says that practice never contained two of the building blocks kept for the final test. That is wrong: about 4 to 6% of the practice examples for rules contained them. Plan 029 says that a quarter of the changes in the final test are of new kinds. It was 8.7%. Both corrections are in the reports.

## 4. What is not in this repository, and why

| Missing | Why |
|---|---|
| Programs, plan files, recorded results, and the data of section 3 | They are in a private repository since 31 December 2026 |
| Model files | Their makers publish them. Use the links and revisions above |
| Trained adapters | No decision to publish them has been made. Before that, the terms of everything they were trained on have to be checked: the credits asked for by the CC BY datasets, the open question about LEDGAR, and Anthropic's terms for the practice routines written by Claude agents. **The readers and add-ons of 036 were trained on LaMP, whose licence allows no commercial use** |
| Outside datasets | They belong to others. Use the links above |
| Practice messages for 029 and 030 | They are generated files. Publishing them has not been decided |
| Raw answers of every method | For 022 to 028 and 035 to 038 they go together with texts from other people's datasets. For 029 to 034 they contain test material |
| The 119 workplaces made for the final test of 034 | They have not been used. They stay closed until they are |
| Final test worlds and messages of 029 to 032 | They were kept apart so that they could not slip into practice. These tests are finished, so this material now counts as known. Publishing it has not been decided. The plans of 030, 031 and 032 contain checksums, which are fingerprints that would show any later change to the files |

What this means: a reader can follow what we did and found, but cannot repeat it from this repository.

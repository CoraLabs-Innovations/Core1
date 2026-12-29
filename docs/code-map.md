# Code map

All programs are in [`core1/`](../core1). They sit in one flat folder on purpose. Later experiments build on earlier ones, and many runs store a checksum of the source files, so moving a file would break the link between a result and the program that made it.

Every file except `__main__.py` starts with a short explanation of what it does. For that one, run `.venv/bin/python -m core1 --help`. The groups below say where to look first.

## The memory (experiments 029 to 035)

| File | What it does |
|---|---|
| [changing_world.py](../core1/changing_world.py) | The invented worlds: facts, the small language of operations, and the program that carries them out and knows the right record |
| [memory_world.py](../core1/memory_world.py) | The first version of these worlds, replaced after a review found it too easy to read |
| [changing_world_final.py](../core1/changing_world_final.py) | The kinds of change held back for 029. They were used once |
| [house_sayings.py](../core1/house_sayings.py) | Private sayings of a workplace, drawn by program |
| [rule_memory.py](../core1/rule_memory.py) | **The core idea:** write possible rules, run each on every remembered case of the saying, act only when the survivors agree |
| [other_rules.py](../core1/other_rules.py) | The calculation that weighs a fixed list of simple rules (since 031) |
| [experiment_029.py](../core1/experiment_029.py) | Histories of 300 messages: write, check, run, score |
| [experiment_029_train.py](../core1/experiment_029_train.py), [_packs](../core1/experiment_029_packs.py), [_script](../core1/experiment_029_script.py), [_compare](../core1/experiment_029_compare.py) | Training the two readers, inventing settings, a rival without a language model, comparing methods |
| [experiment_030.py](../core1/experiment_030.py), [_wide](../core1/experiment_030_wide.py), [_after](../core1/experiment_030_after.py) | Learning sayings from answers, its third round of practice, and one check made after the test |
| [experiment_031.py](../core1/experiment_031.py), [experiment_032.py](../core1/experiment_032.py) | The memory with the calculation, and with three repairs |
| [experiment_033.py](../core1/experiment_033.py), [experiment_033_count.py](../core1/experiment_033_count.py) | Core 1 and the big model check each other |
| [experiment_034.py](../core1/experiment_034.py) | One stream of ordinary messages and sayings, without help for anybody |
| [version_store.py](../core1/version_store.py) | Keeps every version of a text with its date |
| [lookup.py](../core1/lookup.py) | Lets a model look things up in that store with short programs, in a closed sandbox |
| [experiment_035.py](../core1/experiment_035.py) | The public test about the past, and practice for the small model |

## Rule changes (026 to 028)

| File | What it does |
|---|---|
| [experiment_026.py](../core1/experiment_026.py) | Invents rule changes on public labelled texts, trains Core 1 and all rivals, scores them |
| [experiment_027.py](../core1/experiment_027.py) | The same with four practice datasets and two new test datasets |
| [experiment_028.py](../core1/experiment_028.py) | Ten changes in a row |
| [combined_rival.py](../core1/combined_rival.py) | Three rivals that decide together |

## Decisions learned one after another (October and 022 to 025)

| File | What it does |
|---|---|
| [decide.py](../core1/decide.py) | The local decision model: a score for every allowed answer, calibrated, and a way to defer |
| [quick.py](../core1/quick.py) | Fast exploration on a Mac |
| [torch_port.py](../core1/torch_port.py) | The same model on Linux and NVIDIA cards |
| [experiment_022.py](../core1/experiment_022.py) to [experiment_025.py](../core1/experiment_025.py) | Public bank complaints. The rivals are word counting in all four and GLiNER in 022 and 023 |

## One task first (018 to 021)

| File | What it does |
|---|---|
| [single_task.py](../core1/single_task.py) | 018 |
| [probability_bank.py](../core1/probability_bank.py), [experiment_019.py](../core1/experiment_019.py) | The generated questions and the run of 019 |
| [experiment_020.py](../core1/experiment_020.py), [experiment_021.py](../core1/experiment_021.py) | Written, never run |

## First baseline and diagnostics (001 to 017)

| File | What it does |
|---|---|
| [\_\_main\_\_.py](../core1/__main__.py) | The command `python -m core1` |
| [runtime.py](../core1/runtime.py), [supervisor.py](../core1/supervisor.py), [worker.py](../core1/worker.py) | Pinned model files, limits on memory and time, the offline worker |
| [data.py](../core1/data.py), [evaluation_data.py](../core1/evaluation_data.py), [seed_data.py](../core1/seed_data.py), [prompts.py](../core1/prompts.py) | Questions, answers worked out by program, prompts |
| [responses.py](../core1/responses.py), [evaluation.py](../core1/evaluation.py), [continuation.py](../core1/continuation.py), [readiness.py](../core1/readiness.py) | Grading and comparing |
| [training.py](../core1/training.py), [supervision.py](../core1/supervision.py), [trajectory.py](../core1/trajectory.py), [fixtures.py](../core1/fixtures.py) | First adapters and the small repair tasks they were tested on |
| `*_diagnostic.py`, [provenance_audit.py](../core1/provenance_audit.py) | Checks of the model, its precision, its runtime and its origin |

## Tests

[`tests/`](../tests) has a test file for most programs. Some programs are tested together with the experiment that uses them. For example, `other_rules.py` is tested in `test_experiment_031.py`. Many of them check that a perfect method gets a perfect score, that doing nothing does not, and that no method can see the answers it is scored on.

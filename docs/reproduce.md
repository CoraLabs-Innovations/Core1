# Running it yourself

There are three levels. The first needs nothing special. The second needs an Apple Silicon Mac. The third needs graphics cards and data that we cannot publish.

## 1. Run the checks (Linux or macOS, about a minute)

These test the graders, the generators, the memory's programs and the scoring. No model is downloaded.

```sh
git clone https://github.com/CoraLabs-Innovations/Core1.git
cd Core1
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.checks.txt
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m core1 validate-seeds
.venv/bin/python -m core1 validate-evaluation
```

Python 3.14 is required. Tests that need a local model or Apple's MLX library are skipped where these are missing. GitHub runs the same three commands on every push.

## 2. Train a small adapter (Apple Silicon Mac)

This teaches Qwen3.5-2B five invented labels and shows how much of another skill it loses. It takes a few minutes and about 1.4 GiB of model memory.

```sh
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -m core1 doctor
.venv/bin/python -m core1 fetch
.venv/bin/python -m core1.quick --task labels --updates 400 --lr 1e-4
```

`doctor` shows what the machine has. `fetch` downloads about 1.63 GiB from Hugging Face into `artifacts/`, pinned to one exact version, and checks the files. After that everything runs offline.

The small decision model of October works the same way. A run takes about 12 minutes:

```sh
.venv/bin/python -m core1.decide run --replay gold --train-seed 1 --save
```

**Reading the output.** For `core1.quick`, compare `before` and `after`. `task_likelihood` is the share of right answers on the new labels, and `retention_likelihood` is the same for the older skill. If `stopped` is not `null`, the run ended early and the numbers do not count. For `core1.decide`, `acc` is the share of right answers, `ece` the calibration error, `coverage` how often the right answer is in the answer set, and `set` the average size of that set. Both stop when the computer starts to move a lot of memory to disk, so close other large programs first.

These are explorations. See [the decision model page](experiments/decision-model-exploration.md) for what they showed.

## 3. Repeat an experiment from 022 on

**This is not fully possible from this repository yet.** Here is what is there and what is missing.

| Needed | In the repository? |
|---|---|
| Plan, with all marks and settings | Yes, `configs/` |
| Program that trains, runs and scores | Yes, `core1/` |
| Totals, intervals and corrections | Yes, `reports/` |
| Public datasets for 022 to 028 | No. [Models and data](models-and-data.md) says where they come from |
| Invented worlds and practice files for 029 to 032 | No. The generators are in `core1/`, the generated files are not |
| Trained adapters | No |
| Raw answers of every method | No |
| Graphics cards | 022 used four L4 cards on one server for most of its runs. 023 used three servers, one with four L40S cards and two with one card each. 026 to 028 used servers with one large card each. For 029 to 032 the cards are not recorded here |
| Software for these servers | Not listed. The programs need PyTorch, transformers and PEFT. 022 and 023 also need gliner2. 029 to 032 need a program that serves the models at a local address in the OpenAI format. The versions we used are not recorded here. `requirements.lock.txt` is for Macs only |

The starting points are `core1/experiment_NNN.py`. Each file begins with a short explanation, and `.venv/bin/python -m core1.experiment_NNN --help` lists its commands and options. Later files use earlier ones: 023 to 025 build on 022, 027 and 028 build on 026, and 030 to 032 build on 029 and on each other. The import lines of each file show exactly which. [The code map](code-map.md) says what each file does.

Publishing the adapters and the invented test worlds would let others run 029 to 032 again with Core 1. Whether to publish them has not been decided yet. An exact repeat of the rivals would still not be possible, because the versions of the large models and of the server software were not recorded.

## If something fails

Please open an [issue](https://github.com/CoraLabs-Innovations/Core1/issues) with the command, the last lines of its output, your operating system, and the output of `.venv/bin/python --version`. On an Apple Silicon Mac, add the output of `.venv/bin/python -m core1 doctor`. It works only there. Look through it first, because it describes your machine.

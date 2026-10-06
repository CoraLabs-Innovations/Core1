# Core 1

Core 1 is Cora Labs' first local model-adaptation experiment. The current milestone is a reproducible untouched-model baseline on an M2 MacBook Air with 8 GB of unified memory. Research scope and ownership are defined in [the project brief](../documentation/cora-labs-project-brief.md).

The [first local baseline report](reports/baseline-001.md) records successful inference, the initial memory-pressure failure, repeatability checks and measured quality. Both prompt modes scored 4/12 on the small development set. No adapter has been trained.

The first implementation uses MLX LM with the [MLX community 4-bit Qwen3.5-2B conversion](https://huggingface.co/mlx-community/Qwen3.5-2B-4bit), derived from [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B). Model weights, tokenizer and template are pinned together to commit `674aaa7240b91e8012fcad5d791b7dfe5ba90207`. MLX LM loads the language component for text-only use; vision tensors are excluded by its built-in model sanitizer. No custom repository Python code is executed.

The conversion card's body names Qwen3.5-2B while its YAML metadata names Qwen3.5-2B-Base. It does not identify the original upstream revision. This experiment pins the actual conversion artifacts; upstream provenance must be resolved before publishing an adapted model.

## Run locally

From this directory, the existing isolated environment is available at `path/to/venv`. Keep it there because its executable scripts contain absolute paths. For a clean machine, use Python 3.14.7 on Apple Silicon macOS and create a fresh environment:

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
```

Use that environment's Python in the following commands. On this machine:

```sh
path/to/venv/bin/python -m core1 doctor
path/to/venv/bin/python -m unittest discover -s tests -v
path/to/venv/bin/python -m core1 seed
path/to/venv/bin/python -m core1 fetch
path/to/venv/bin/python -m core1 smoke
path/to/venv/bin/python -m core1 baseline
```

`fetch` downloads about 1.63 GiB into one project-local Hugging Face cache and writes a manifest with SHA-256 hashes. It checks upstream LFS hashes when provided and reserves 4 GiB of disk space. Once downloaded, smoke and baseline workers run with Hugging Face and Transformers offline modes. These modes prevent library downloads; they are not an OS network sandbox. Telemetry and implicit Hugging Face credentials are disabled.

Each run retains configuration, package versions, dependency lock hash, source hashes, artifact manifest hash, raw prompts and outputs, grades, timing, memory and system swap samples. Failed runs retain logs and completed responses. Weights and run outputs are excluded from ordinary Git history. Run IDs and timestamps use UTC for reproducible logs.

## What this measures

The baseline consists of 12 original development probes across six families: subset consistency, union consistency, conditional probability, complements, expected utility and Bayes' rule. Each prompt runs with both a plain instruction and a stronger checking instruction, using the same seed, greedy decoding, 192-token output cap and thinking disabled. Modes alternate within each case. There are no shared prompt caches between requests.

The smoke command uses the first probe with a 64-token cap. Both commands prefill in steps of 64 tokens to reduce temporary allocations. Smoke quality scores are diagnostic and may be affected by that shorter output budget.

The grader checks a strict JSON final answer against an exact rational result or label. Format failures count as incorrect and are also reported separately. Explanations are retained but not graded. Expected labels have independent fixed-answer tests, including invalid probability assignments. Similar families cannot cross dataset splits.

These are development probes, not the 30 human-reviewed seed examples, training data, retention evaluation, argument benchmark, CRI reproduction or held-out final test. Human review is still pending. The seed command exports the same deterministic probes used by the runner; changing the exported JSONL does not change the baseline. Edit the versioned generator to change a probe.

Time to first token includes prompt prefill. Response time includes complete generation. The first request in a fresh worker is marked separately and has a startup-inclusive time to first token, including library imports, artifact verification and model loading; OS file caches are uncontrolled. Warm timings use later requests with the model already loaded. MLX allocation peaks and OS process RSS peaks are separate measures. System-wide swap growth may reflect other applications and cannot be attributed solely to Core 1.

The parent stops a worker after 600 seconds, RSS above 4 GiB, free disk below 4 GiB, or swap growth above 256 MiB sustained for five seconds. MLX has a 3 GiB allocation limit and 128 MiB cache limit. These controls are conservative experiment limits; they do not guarantee system responsiveness. Existing swap use is recorded before each run.

## Next gates

1. Repeat inference in fresh processes and check resource stability.
2. Author and manually review 30 seed examples, including arguments and bounded execution; assign independent families before creating training and final-test variants.
3. Define training success metrics and regression limits using the baseline, then run a small adapter smoke test.

No adapter has been trained. Actual tool execution needs a separate permission-enforcing runner and disposable fixtures. No server access, hosted compute, private training data, public release or remote repository is part of this milestone. Code and dataset release licenses remain the founder's decision; base-model attribution must be preserved.

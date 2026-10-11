# Core 1

Core 1 is Cora Labs' first local model-adaptation experiment. It now has a working Linux CPU PyTorch research path alongside its original Apple Silicon MLX path. The first experiments used an M2 MacBook Air with 8 GB of unified memory; hardware is an experiment setting, not the project's identity. Research scope and ownership are defined in [the project brief](docs/research-brief.md). See the [portable inference and training/resume report](reports/portable-backend-008-009.md) for the latest verified result and its limitations.

The [first local baseline report](reports/baseline-001.md) records successful inference, the initial memory-pressure failure, repeatability checks and measured quality. Both prompt modes scored 4/12 on the small development set.

The [output-order diagnostic](reports/prompt-control-002.md) scored 8/12 with an explanation-first instruction and 4/12 with answer-first, at the same token budget. Actual field-order compliance was only 6/12 for explanation-first. This result is a development prompt control; it is not evidence of learned improvement.

The [first adapter smoke report](reports/training-smoke-003.md) records ten training updates, a checkpoint restored in a fresh process, and two more updates. Peak MLX allocation was about 1.24 GiB. The founder accepted all thirty seed candidates. The smoke adapter trained on eighteen complete short examples; execution trajectories were preserved intact and excluded from this short-context run. The [original independent comparison](reports/independent-evaluation-004.md) stopped on system-swap limits. A separately declared [continuation](reports/evaluation-continuation-005.md) completed coverage with repeated base controls and smaller fresh-worker batches. Both models scored 5/12 on reasoning and 0/6 on execution plans in both prompt modes. The smoke adapter failed the advancement gate. Retention controls scored only 0/12 with explanation-first and 1/12 with plain prompts, so this bank cannot establish retained ability.

The first implementation uses MLX LM with the [MLX community 4-bit Qwen3.5-2B conversion](https://huggingface.co/mlx-community/Qwen3.5-2B-4bit), derived from [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B). Model weights, tokenizer and template are pinned together to commit `674aaa7240b91e8012fcad5d791b7dfe5ba90207`. MLX LM loads the language component for text-only use; vision tensors are excluded by its built-in model sanitizer. No custom repository Python code is executed.

The conversion card's body names Qwen3.5-2B while its YAML metadata names Qwen3.5-2B-Base. It does not identify the original upstream revision. This experiment pins the actual conversion artifacts; upstream provenance must be resolved before publishing an adapted model.

The [October 8 code review](reports/review-2026-10-08.md) fixes assistant/tool-call supervision, completion-aware grading, duplicate-case handling, retention readiness, checkpoint binding and report preservation. All thirty approved transcripts fit the next 384-token preparation cap. The complete-trajectory training test and retention-protocol diagnostic are implemented; model runs await sufficient local disk headroom.

## Portable research backend

Core1 now has a separately configured PyTorch/Transformers backend for Linux CPU commissioning, alongside the historical MLX path. See [portable setup and honest verification limits](docs/portable-backend.md) and [experiment 008](configs/experiment-008.md). Python 3.12+ supports the shared core; the historical MLX environment remains pinned to its original lock. Portable model inference and full approved-data training have separate verification gates.

## Run the historical MLX experiments locally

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
path/to/venv/bin/python -m core1 prompt-control
path/to/venv/bin/python -m core1 validate-seeds
path/to/venv/bin/python -m core1 train-smoke --reduced
path/to/venv/bin/python -m core1 validate-evaluation
path/to/venv/bin/python -m core1 evaluate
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

1. Restore local disk headroom and run the [retention-protocol diagnostic](configs/experiment-007.md). A usable control must solve at least half the retention cases and at least one in each family.
2. Run the prepared [complete-trajectory feasibility test](configs/experiment-006.md), including checkpoint restoration and four actual execution-record updates. Preparation alone does not establish training memory feasibility.
3. Review those results before building the larger pilot or extending plan replay to interactive tool feedback. Keep the final test protected until a candidate is selected.

### Seed review and export

The candidate bank is checked in at `data/seed/candidates.jsonl`. Exact arithmetic, exhaustive propositional truth tables and replayed fixture actions provide verification evidence in `reports/seed-verification.json`. Formal argument cases are only a starting point; they do not cover nuanced real-world argument judgments. Source rights and release licensing remain recorded in each candidate.

`seed-candidates` regenerates the bank without silently overwriting different records. Approvals are recorded separately in `data/seed/reviews.json` and tied to the full candidate SHA-256. The following command records an actual human decision after reviewing that candidate:

```sh
path/to/venv/bin/python -m core1 review-seed --id seed-probability-01 --reviewer "Your name" --decision accept --note "Reviewed prompt, label and explanation"
path/to/venv/bin/python -m core1 export-approved
```

The export refuses to proceed until all thirty current records have human acceptance. Editing a record invalidates its acceptance; a later rejection revokes it. Execution exports contain actual assistant tool calls and fixture tool results before the final completion statement. Exported training data and artifact manifests stay out of Git history.

All thirty current candidates were explicitly accepted by the founder on October 6, 2026. Their immutable candidate rows retain pending status as authored; the separate ledger is authoritative for current acceptance. The generated review document and verification report display the ledger's current approval count.

The fixture interface accepts only `read_config`, `request_approval`, the exact authorized `set_config` repair, and `verify`. It executes no model-supplied code, shell commands or network requests. Requesting approval does not grant it. The trusted caller can grant approval outside the model interface. Every fixture lives in a temporary directory and independently checks the goal, unrelated config fields and protected file hashes.

### Repository checks

The GitHub repository is private and belongs to the [CoraLabs-Innovations organization](https://github.com/CoraLabs-Innovations/Core1). The first commit, `6c5615e`, preserves the exact source hashes from the original baseline. GitHub Actions runs the standard-library tests and validates the seed and evaluation banks on Linux without downloading models or installing MLX. Actual inference and future adapter training run locally on Apple Silicon. The code and datasets have no public release license yet.

The smoke adapter remains a local research checkpoint. Its diagnostic comparison and declared continuation use 18 validation cases and 12 retention cases in `data/evaluation/pilot.jsonl`, with verified targets and human review pending. Six validation cases replay model-proposed action plans through actual disposable fixtures, checking repairs, protected files, approval and false completion. This measures plan execution; interactive tool use remains a later step. The final test families are unused. No server access, hosted training, private training data or public release was used. Code and dataset release licenses remain the founder's decision; base-model attribution must be preserved.

The continuation command accepts the original stopped run directory: `path/to/venv/bin/python -m core1.continuation /absolute/path/to/stopped-run`. It verifies the original source, input and artifact hashes, preserves completed responses, and repeats matching base controls for the remaining cases. The original experiment remains marked incomplete; continuation results document the changed process layout.

New commands: `path/to/venv/bin/python -m core1.trajectory prepare`, followed by `path/to/venv/bin/python -m core1.trajectory train /absolute/path/to/prepared-run`; and `path/to/venv/bin/python -m core1.protocol_diagnostic`. New evaluation reports stay inside unique local run directories. Historical experiments retain their committed reports and source versions; new runs apply the retention-readiness policy declared in experiment 006.

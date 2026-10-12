# Portable Core1 research runtime

Core1 is not an Apple-only model project. MLX is the historical acceleration backend, while a separate PyTorch/Transformers path supports commissioning on Linux CPU. CUDA selection is possible via a separately declared profile and a matching PyTorch installation; it has not been tested here. Windows and macOS PyTorch execution are not yet verified. Do not describe untested platforms as certified.

## Setup on Linux CPU

Use Python 3.12 or newer in an isolated virtual environment. Install CPU PyTorch from its official CPU wheel index, then the exact packages recorded in `requirements.portable.lock.txt` (the `torch` version includes the CPU wheel suffix). The lock captures the tested Linux/Python 3.12 environment and is not a universal GPU lock.

```
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.14.1+cpu --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.portable.lock.txt
.venv/bin/python -m core1 portable doctor
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m core1 validate-seeds
.venv/bin/python -m core1 validate-evaluation
```

The MLX-only numerical test skips without MLX. The portable test exercises real PyTorch gradients, a LoRA adapter update, safetensors save and exact restoration on a tiny randomly initialized Qwen text model. It does not load pretrained weights, train on a reviewed seed, or claim capability improvement.

## Checkpoint and experiment

`configs/portable-cpu.json` pins the official upstream Qwen model revision. `configs/experiment-008.md` declares commissioning gates before execution.

```
.venv/bin/python -m core1 portable fetch
.venv/bin/python -m core1 portable smoke
# Only after smoke completes within the guards:
.venv/bin/python -m core1 portable retention --format json
.venv/bin/python -m core1 portable retention --format answer_only
```

Fetch explicitly downloads public files without credentials and verifies LFS hashes. Workers use local files only with remote model code disabled. Tokenization, exact decoding controls, completion reasons, full-response strict grades, source/data/manifests, runtime versions, and resource samples are recorded. The supervisor terminates workers for time, process-tree RSS, disk reserve or sustained system swap limits. Its measurements are process/system evidence, not a machine security sandbox.

JSON and bare-answer retention controls must remain separate runs. A one-case smoke is never sufficient retention evidence. CPU BF16 results cannot be used as proof of improvement over historical MLX 4-bit scores. Do not silently compare latency across different machines, dtypes or backends.

## Portable training mechanics

`core1.portable_training` ports complete-trajectory preparation and a two-update/save/fresh-worker/two-update smoke test. It requires all thirty original seed approvals to match, supervises assistant calls and final replies, excludes tool/user tokens, binds source/data/checkpoint hashes, rejects overwrites, checks finite positive gradients, and verifies restored next-example loss. It only permits CPU training until accelerator RNG restoration is implemented and verified.

```
.venv/bin/python -m core1.portable_training prepare
.venv/bin/python -m core1.portable_training train runs/<returned-prepared-run>
```

Read experiment 009 first. Do not rerun a partial plan or turn mechanics success into a learning claim. A complete real CPU run on October 11 performed all four prescribed updates, including fresh-process restoration, within approximately 4.2GiB RSS. The actual selected IDs and resource evidence are in the report. Both retention controls failed, so a larger capability-training run is not justified by this result.

Historical `core1.trajectory` and MLX commands remain available for reproducing prior experiments. Nothing rewrites their reports or silently substitutes another checkpoint.

References: [PyTorch installation](https://pytorch.org/get-started/locally/), [Transformers Qwen3.5 text-only class](https://huggingface.co/docs/transformers/model_doc/qwen3_5), [PEFT LoRA](https://huggingface.co/docs/peft/package_reference/lora).

## Thinking and inference-budget diagnostics

`python -m core1.thinking_diagnostic` runs the fixed experiment-011 development comparison. Strict final-channel parsing is covered by dependency-free tests; raw token IDs remain in local evidence. It scored 7/12 without thinking at either cap, 0/12 with thinking at 192 tokens, and 9/12 at 768 tokens. The latter required about 63 times the generation time of the matched-cap direct-answer arm. Read `reports/thinking-budget-011.md` before treating this as a practical improvement.

`python -m core1.thinking_retention` implements the separately declared experiment-012 retention control at a fixed 768-token thinking budget. It does not train a model or alter the previous retention reports. It must meet the existing readiness gate before this inference protocol can support a later preservation comparison; do not rerun or tune the retention bank to improve the score.

Experiment 012 completed at 6/12: arithmetic 2/4, lists 4/4, strings 0/4. All six failures exhausted the reasoning budget before a final answer. The family-coverage readiness gate failed. See `reports/thinking-retention-012.md` and `docs/research-next-steps.md`; no expanded capability-training or preservation claim follows.

## Reserved-answer controller

Experiment013 implements a two-stage greedy controller (`core1.budget_control`) with703 thinking-stage tokens, one possible injected closing delimiter and64 reserved final-answer tokens inside a768-token total response cap. It completed all twelve development cases and scored11/12 versus9/12 in the historical thinking control, with two wins and no losses. The second generation call re-prefills its prefix; its cost is recorded. This is an inference-policy result, not learning or a validated preservation baseline. See `reports/controlled-completion-013.md`.

The exact reproduction uses `python -m core1.controlled_diagnostic` with the historical experiment011 run included in the saved research bundle. A source-only Git checkout does not include raw historical runs. Do not silently substitute another control; prepare a new declared comparison if the historical artifact is unavailable.

## Fresh synthetic near-transfer pilot

`python -m core1.transfer_diagnostic` declares experiment014: twelve new finite-space probability questions and paired contemporaneous baseline/controller workers under the same768-token response cap. Read `configs/experiment-014.md` before running; this data is now observed validation, not an unseen final test. The label generator cross-checks enumeration against independently calculated constants but has no human review.

Result: ordinary thinking0/12 correct and0/12 complete; controller5/12 correct and8/12 complete. Every controller case forced the boundary; four still truncated. An executor interruption was preserved, then only missing observations resumed with frozen settings. `configs/experiment-014-recovery.md` and `scripts/recover_transfer014.py` record that explicit recovery; the latter requires the historical original run from the bundle and is not a generic retry command. Do not silently rerun completed failures. See `reports/synthetic-transfer-014.md` for limits and lower-bound compute accounting. Expanded training remains held.

## Direct versus short sampled reasoning

`python -m core1.speed_diagnostic` reproduces the declared experiment 015 on observed validation014 cases. Direct greedy uses a 32-token cap; direct sampling uses the official non-thinking text recipe with seeds17,23,47; sampled thinking uses the official thinking text recipe with a 192-token cap and those same seeds. The default historical sampling recipe remains unchanged; `sampling_profile='thinking_text'` explicitly selects top_p0.95 and presence penalty1.5. Tests cover profile selection and legacy behavior.

All seven arms failed the experiment's joint latency/accuracy gate. This is a severe-budget protocol result, not a maximum-capability evaluation of the checkpoint. The founder subsequently withdrew the speed requirement; future protocols prioritize correctness and completion while still reporting runtime. Full outcomes and cost measurements: `reports/latency-baselines-015.md` and adjacent JSON.

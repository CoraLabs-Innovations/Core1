"""Small approved-data LoRA smoke test with a complete resumable checkpoint."""

import json
import os
from pathlib import Path
import random
import sys

from .runtime import GIB, ROOT, config, doctor, environment, save, sha256, timestamp, verified_model, verify_dependencies
from .seed_data import REVIEW_PATH, approved_rows, load_candidates, training_sample, validate_candidates
from .supervisor import monitor


def rng_seed_from_words(words):
    if len(words) != 2 or any(type(word) is not int or not 0 <= word < 2 ** 32 for word in words):
        raise ValueError("Expected the pinned MLX runtime's two uint32 key words")
    return (words[0] << 32) | words[1]


def select_complete_examples(rows, lengths, maximum):
    selected, excluded = [], []
    for row in rows:
        length = lengths[row["id"]]
        if length <= maximum:
            selected.append(row)
        else:
            excluded.append({"id": row["id"], "tokens": length, "reason": "complete example exceeds smoke sequence cap"})
    if not selected:
        raise RuntimeError("No complete approved example fits")
    return selected, excluded


def verify_resume_state(checkpoint, state, metadata):
    if metadata.get("training_binding") != state.get("training_binding"):
        raise RuntimeError("Checkpoint belongs to a different training plan")
    for name, key in (("adapters.safetensors", "adapter_sha256"), ("optimizer.safetensors", "optimizer_sha256")):
        if metadata.get("training_binding") and key not in state:
            raise RuntimeError(f"Checkpoint integrity hash missing: {name}")
        if key in state and sha256(Path(checkpoint) / name) != state[key]:
            raise RuntimeError(f"Checkpoint artifact changed: {name}")


def selected_logits(model, inputs, positions):
    """Project only supervised positions, using the pinned Qwen text forward path."""
    import mlx.core as mx
    from mlx_lm.models.qwen3_5 import Model
    if type(model) is not Model:
        raise ValueError("Selected logits require the pinned Qwen3.5 model implementation")
    language = model.language_model
    hidden = mx.take(language.model(inputs), positions, axis=1)
    return language.model.embed_tokens.as_linear(hidden) if language.args.tie_word_embeddings else language.lm_head(hidden)


def supervised_loss(model, sample, projection="full"):
    import mlx.core as mx
    import mlx.nn as nn
    tokens = mx.array([sample["tokens"]])
    if "assistant_spans" in sample:
        from .supervision import validate_spans
        positions = mx.array(validate_spans(sample["tokens"], sample["assistant_spans"]))
        if projection == "selected":
            logits = selected_logits(model, tokens[:, :-1], positions)
        elif projection == "full":
            logits = mx.take(model(tokens[:, :-1]), positions, axis=1)
        else:
            raise ValueError("Unknown loss projection")
        targets = mx.take(tokens[:, 1:], positions, axis=1)
    else:
        if projection != "full":
            raise ValueError("Selected logits require explicit assistant spans")
        # Historical experiment 003 deliberately supervised only its final reply.
        offset = max(sample["offset"] - 1, 0)
        logits = model(tokens[:, :-1])[:, offset:]
        targets = tokens[:, 1:][:, offset:]
    return mx.mean(nn.losses.cross_entropy(logits, targets, reduction="none"))


def smoke(reduced=False):
    verify_dependencies()
    rows = load_candidates()
    validate_candidates(rows)
    approved = approved_rows(rows, json.loads(REVIEW_PATH.read_text()))
    if len(approved) != 30:
        raise RuntimeError("All 30 current seed candidates need human acceptance")
    os.environ.update(environment(offline=True))
    from transformers import AutoTokenizer

    model_path = verified_model()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False, local_files_only=True)
    samples, lengths = {}, {}
    for row in approved:
        sample = training_sample(row)
        tokens = tokenizer.apply_chat_template(sample["messages"], return_dict=False)
        prefix = tokenizer.apply_chat_template(sample["messages"][:-1], add_generation_prompt=True, enable_thinking=False, return_dict=False)
        if tokens[:len(prefix)] != prefix:
            raise RuntimeError(f"Training prompt prefix does not match template: {row['id']}")
        samples[row["id"]] = {"id": row["id"], "tokens": tokens, "offset": len(prefix)}
        lengths[row["id"]] = len(tokens)
    maximum = 128 if reduced else 160
    selected, excluded = select_complete_examples(approved, lengths, maximum)
    order = [row["id"] for row in selected]
    random.Random(17).shuffle(order)
    run_dir = ROOT / "runs" / (timestamp().replace(":", "-") + "-train-smoke")
    run_dir.mkdir(parents=True)
    settings = config()
    parameters = {"num_layers": 1, "fine_tune_type": "lora", "lora_parameters": {"rank": 2 if reduced else 4, "scale": 4.0 if reduced else 8.0, "dropout": 0.0, "keys": ["self_attn.v_proj"] if reduced else ["self_attn.q_proj", "self_attn.v_proj"]}, "learning_rate": 1e-5, "max_seq_length": maximum, "seed": 17}
    checkpoint = ROOT / "artifacts/adapters" / run_dir.name
    save(run_dir / "examples.json", [samples[identifier] for identifier in order])
    base_metadata = {"kind": "adapter_smoke", "started_at": timestamp(), "status": "running", "config": settings, "parameters": parameters, "checkpoint": str(checkpoint), "model_path": str(model_path), "selected_ids": order, "excluded": excluded,
        "specification_sha256": sha256(ROOT / "configs" / ("experiment-003-retry.md" if reduced else "experiment-003.md")), "examples_sha256": sha256(run_dir / "examples.json"), "review_ledger_sha256": sha256(REVIEW_PATH), "source_hashes": {str(path.relative_to(ROOT)): sha256(path) for path in (ROOT / "core1").glob("*.py")}}
    print(f"Training run: {run_dir}; {len(order)} whole examples selected, {len(excluded)} excluded", flush=True)
    phases = []
    for phase, updates in (("initial", 10), ("resume", 2)):
        phase_dir = run_dir / phase
        phase_dir.mkdir()
        machine = doctor()
        if machine["free_disk_gib"] < settings["minimum_free_disk_gib"]:
            raise RuntimeError("Insufficient disk headroom")
        save(phase_dir / "metadata.json", {**base_metadata, "phase": phase, "updates": updates, "hardware_before": machine})
        monitor([sys.executable, "-m", "core1", "_train_worker", str(phase_dir)], phase_dir, settings, machine)
        result = json.loads((phase_dir / "result.json").read_text())
        phases.append(result)
        metadata = json.loads((phase_dir / "metadata.json").read_text())
        metadata["status"] = "complete"
        save(phase_dir / "metadata.json", metadata)
        print(f"{phase}: {result['completed_updates']} updates; peak MLX {result['peak_mlx_gib']:.3f} GiB", flush=True)
    if phases[0]["adapter_sha256"] == phases[1]["adapter_sha256"]:
        raise RuntimeError("Resumed updates did not change the adapter")
    save(run_dir / "summary.json", {"status": "complete", "run": str(run_dir), "checkpoint": str(checkpoint), "selected": len(order), "excluded": excluded, "phases": phases, "capability_evaluation": "not performed"})
    save(checkpoint / "provenance.json", {**base_metadata, "phases": phases, "base_model_id": settings["model_id"], "base_revision": settings["revision"], "model_manifest_sha256": sha256(ROOT / "artifacts/model-manifest.json"), "dependency_lock_sha256": sha256(ROOT / "requirements.lock.txt")})
    print(f"Checkpoint saved and resumed: {checkpoint}", flush=True)


def worker(phase_dir):
    import math
    import resource
    from functools import partial
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler
    from mlx_lm.tuner.utils import linear_to_lora_layers

    metadata = json.loads((phase_dir / "metadata.json").read_text())
    if "training_binding" in metadata:
        from .trajectory import verify_plan
        verify_plan(phase_dir.parent, metadata)
    parameters, limits = metadata["parameters"], metadata["config"]
    mx.set_memory_limit(int(limits["mlx_memory_limit_gib"] * GIB))
    mx.set_cache_limit(128 * 1024 ** 2)
    mx.random.seed(parameters["seed"])
    model, tokenizer = load(verified_model(), trust_remote_code=False)
    model.freeze()
    linear_to_lora_layers(model, parameters["num_layers"], parameters["lora_parameters"])
    model.train()
    optimizer = optim.Adam(learning_rate=parameters["learning_rate"])
    if sha256(phase_dir.parent / "examples.json") != metadata["examples_sha256"]:
        raise RuntimeError("Smoke examples changed after experiment preparation")
    examples = json.loads((phase_dir.parent / "examples.json").read_text())
    checkpoint = Path(metadata["checkpoint"])
    checkpoint.mkdir(parents=True, exist_ok=True)

    loss_fn = partial(supervised_loss, projection=parameters.get("loss_projection", "full"))

    def progress(stage, **details):
        record = {"stage": stage, "recorded_at": timestamp(), "active_mlx_gib": mx.get_active_memory() / GIB,
                  "peak_mlx_gib": mx.get_peak_memory() / GIB, "cache_mlx_gib": mx.get_cache_memory() / GIB,
                  "process_peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / GIB, **details}
        with (phase_dir / "progress.jsonl").open("a") as output:
            output.write(json.dumps(record) + "\n")

    progress("model_loaded")

    def encode(value, arrays):
        if isinstance(value, mx.array):
            key = f"array_{len(arrays)}"
            arrays[key] = value
            return {"$array": key}
        if isinstance(value, dict):
            return {key: encode(item, arrays) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [encode(item, arrays) for item in value]
        return value

    def decode(value, arrays):
        if isinstance(value, dict):
            return arrays[value["$array"]] if set(value) == {"$array"} else {key: decode(item, arrays) for key, item in value.items()}
        if isinstance(value, list):
            return [decode(item, arrays) for item in value]
        return value

    step = 0
    roundtrip = None
    if metadata["phase"] == "resume":
        state = json.loads((checkpoint / "state.json").read_text())
        verify_resume_state(checkpoint, state, metadata)
        saved_weights = mx.load(str(checkpoint / "adapters.safetensors"))
        model.load_weights(str(checkpoint / "adapters.safetensors"), strict=False)
        current_weights = dict(tree_flatten(model.trainable_parameters()))
        if set(current_weights) != set(saved_weights) or not all(bool(mx.all(current_weights[key] == value).item()) for key, value in saved_weights.items()):
            raise RuntimeError("Adapter weights did not restore exactly")
        arrays = mx.load(str(checkpoint / "optimizer.safetensors"))
        restored_optimizer = decode(state["optimizer"], arrays)
        optimizer.state = restored_optimizer
        saved_optimizer_arrays = {key: value for key, value in tree_flatten(restored_optimizer) if isinstance(value, mx.array)}
        current_optimizer_arrays = {key: value for key, value in tree_flatten(optimizer.state) if isinstance(value, mx.array)}
        if set(current_optimizer_arrays) != set(saved_optimizer_arrays) or not all(bool(mx.all(current_optimizer_arrays[key] == value).item()) for key, value in saved_optimizer_arrays.items()):
            raise RuntimeError("Adam state did not restore exactly")
        restored_rng = decode(state["random"], arrays)
        if len(restored_rng) != 1:
            raise RuntimeError("Unexpected MLX RNG state structure")
        mx.random.seed(rng_seed_from_words(restored_rng[0].tolist()))
        if not bool(mx.all(list(mx.random.state)[0] == restored_rng[0]).item()):
            raise RuntimeError("MLX random key did not restore exactly")
        step = state["completed_updates"]
        restored_loss = float(loss_fn(model, examples[step % len(examples)]).item())
        roundtrip = {"reference_next_loss": state["next_loss"], "restored_next_loss": restored_loss, "absolute_difference": abs(restored_loss - state["next_loss"]), "optimizer_step": int(optimizer.state["step"].item()), "adapter_tensors_exact": True, "optimizer_tensors_exact": True, "random_key_exact": True}
        if roundtrip["absolute_difference"] > 1e-5 or roundtrip["optimizer_step"] != step:
            raise RuntimeError("Checkpoint failed loss or optimizer-step roundtrip")
        save(phase_dir / "roundtrip.json", roundtrip)
        progress("restoration_verified", completed_updates=step)
        del saved_weights, current_weights, saved_optimizer_arrays, current_optimizer_arrays, arrays, restored_optimizer, restored_rng
        mx.clear_cache()
    loss_and_grad = nn.value_and_grad(model, loss_fn)
    history = []
    for _ in range(metadata["updates"]):
        sample = examples[step % len(examples)]
        if len(sample["tokens"]) > parameters["max_seq_length"]:
            raise RuntimeError("Example exceeds sequence cap; truncation is forbidden")
        loss, grads = loss_and_grad(model, sample)
        norm = mx.sqrt(sum(mx.sum(gradient * gradient) for _, gradient in tree_flatten(grads)))
        mx.eval(loss, norm)
        loss_value, norm_value = float(loss.item()), float(norm.item())
        if not math.isfinite(loss_value) or not math.isfinite(norm_value) or norm_value <= 0:
            raise RuntimeError("Nonfinite loss or invalid gradient norm")
        optimizer.update(model, grads)
        mx.eval(model.trainable_parameters(), optimizer.state)
        step += 1
        history.append({"update": step, "record": sample["id"], "loss": loss_value, "gradient_norm": norm_value,
                        "transcript_tokens": len(sample["tokens"]),
                        "supervised_tokens": sum(end - start for start, end in sample["assistant_spans"]) if "assistant_spans" in sample else len(sample["tokens"]) - sample["offset"]})
        print(f"Update {step}: loss {loss_value:.4f}, gradient {norm_value:.4f}", flush=True)
        progress("update_completed", **history[-1])
        del loss, grads, norm
        mx.clear_cache()
    weights = dict(tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(str(checkpoint / "adapters.safetensors"), weights)
    arrays = {}
    state = {"completed_updates": step, "optimizer": encode(optimizer.state, arrays), "random": encode(list(mx.random.state), arrays), "next_loss": float(loss_fn(model, examples[step % len(examples)]).item())}
    mx.save_safetensors(str(checkpoint / "optimizer.safetensors"), arrays)
    state.update({"training_binding": metadata.get("training_binding"), "adapter_sha256": sha256(checkpoint / "adapters.safetensors"), "optimizer_sha256": sha256(checkpoint / "optimizer.safetensors")})
    save(checkpoint / "state.json", state)
    save(checkpoint / "adapter_config.json", parameters)
    progress("checkpoint_saved", completed_updates=step)
    model.eval()
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": "Say ready."}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    emitted = list(stream_generate(model, tokenizer, prompt, max_tokens=2, sampler=make_sampler(temp=0), prefill_step_size=64))
    if not emitted:
        raise RuntimeError("Adapter inference emitted no response")
    save(phase_dir / "result.json", {"completed_updates": step, "history": history, "checkpoint_roundtrip": roundtrip, "peak_mlx_gib": mx.get_peak_memory() / GIB, "trainable_parameters": sum(array.size for array in weights.values()), "adapter_sha256": sha256(checkpoint / "adapters.safetensors"), "optimizer_sha256": sha256(checkpoint / "optimizer.safetensors"), "inference_probe": "".join(response.text for response in emitted)})

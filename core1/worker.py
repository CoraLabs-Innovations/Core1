"""Offline model worker; the parent monitors and terminates resource-heavy runs."""

import json
import resource
import time

from .data import grade
from .runtime import GIB, save, sha256, verified_model


def run(run_dir, cases, modes, settings, prompts, adapter=None):
    startup = time.perf_counter()
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    mx.set_memory_limit(int(settings["mlx_memory_limit_gib"] * GIB))
    mx.set_cache_limit(128 * 1024 ** 2)
    model_path = verified_model()
    load_start = time.perf_counter()
    if adapter:
        from pathlib import Path
        adapter_path = Path(adapter["path"])
        for name, digest in adapter["hashes"].items():
            if sha256(adapter_path / name) != digest:
                raise ValueError("Frozen adapter artifact changed")
    model, tokenizer = load(model_path, trust_remote_code=False, adapter_path=adapter["path"] if adapter else None)
    adapter_check = None
    if adapter:
        from mlx.utils import tree_flatten
        weights = mx.load(str(adapter_path / "adapters.safetensors"))
        loaded = {key: value for key, value in tree_flatten(model.parameters()) if key.rsplit(".", 1)[-1] in {"lora_a", "lora_b", "m"}}
        if set(weights) != set(loaded) or not all(bool(mx.all(value == loaded[key]).item()) for key, value in weights.items()):
            raise ValueError("Inference adapter tensor restoration is incomplete")
        adapter_check = {"tensors_exact": True, "parameters": sum(value.size for value in weights.values())}
    load_seconds = time.perf_counter() - load_start
    startup_seconds = time.perf_counter() - startup
    save(run_dir / "load.json", {"load_seconds": load_seconds, "worker_startup_seconds": startup_seconds, "adapter_check": adapter_check})
    with (run_dir / "responses.jsonl").open("w") as output:
        index = 0
        for case in cases:
            for mode in modes:
                mx.random.seed(settings["seed"])
                prompt = tokenizer.apply_chat_template([
                    {"role": "system", "content": prompts[mode]},
                    {"role": "user", "content": case["prompt"]},
                ], tokenize=False, add_generation_prompt=True, enable_thinking=settings["enable_thinking"])
                start = time.perf_counter()
                first = None
                parts = []
                last = None
                for response in stream_generate(model, tokenizer, prompt, max_tokens=settings["max_tokens"], sampler=make_sampler(temp=settings["temperature"]), prefill_step_size=settings["prefill_step_size"]):
                    if first is None:
                        first = time.perf_counter() - start
                    parts.append(response.text)
                    last = response
                elapsed = time.perf_counter() - start
                text = "".join(parts)
                if case["answer_kind"] == "actions":
                    from .evaluation_data import grade_case
                    grading = grade_case(text, case)
                else:
                    grading = grade(text, case)
                result = {"id": case["id"], "family": case["family"], "mode": mode, "response": text,
                    "grade": grading, "ttft_seconds": first, "response_seconds": elapsed,
                    "first_request_in_process": index == 0,
                    "startup_inclusive_ttft_seconds": startup_seconds + first if index == 0 and first is not None else None,
                    "generation_tokens": last.generation_tokens if last else 0,
                    "prompt_tokens": last.prompt_tokens if last else 0,
                    "finish_reason": last.finish_reason if last else "empty",
                    "mlx_peak_memory_gib": mx.get_peak_memory() / GIB,
                    "process_peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / GIB}
                output.write(json.dumps(result) + "\n")
                output.flush()
                print(f"{case['id']} / {mode}: {'pass' if result['grade']['correct'] else 'fail'} ({elapsed:.2f}s)", flush=True)
                index += 1
                mx.clear_cache()

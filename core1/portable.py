"""Portable PyTorch research backend. Historical MLX experiments remain frozen.

No network access during inference; fetch is an explicit separate action.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time

from .runtime import ROOT, GIB, save, sha256, timestamp, environment
from .responses import grade_generation

PROFILE = ROOT / "configs/portable-cpu.json"


def settings():
    return json.loads(PROFILE.read_text())


def doctor():
    import psutil
    result = {"platform": platform.platform(), "architecture": platform.machine(),
              "python": platform.python_version(), "cpu_count": os.cpu_count(),
              "memory_available_gib": psutil.virtual_memory().available / GIB,
              "free_disk_gib": shutil.disk_usage(ROOT).free / GIB,
              "swap_used_mib": psutil.swap_memory().used / 1024**2, "packages": {}}
    for name in ("torch", "transformers", "peft", "psutil", "safetensors", "huggingface-hub"):
        try:
            result["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result["packages"][name] = None
    return result


def fetch():
    os.environ.update(environment())
    os.environ["HF_HOME"] = str(ROOT / "artifacts/hf-cache")
    from huggingface_hub import HfApi, snapshot_download
    cfg = settings()
    if not re.fullmatch(r"[0-9a-f]{40}", cfg["revision"]):
        raise ValueError("Pin the model to a full commit before downloading")
    os.environ.update(environment())
    info = HfApi(token=False).model_info(cfg["model_id"], revision=cfg["revision"], files_metadata=True)
    if info.sha != cfg["revision"]:
        raise ValueError("Model revision mismatch")
    names = [f for f in info.siblings if f.rfilename.endswith((".safetensors", ".json", ".jinja", ".txt")) or f.rfilename in ("LICENSE", "README.md")]
    total = sum(f.size or 0 for f in names)
    if shutil.disk_usage(ROOT).free - total < cfg["minimum_free_disk_gib"] * GIB:
        raise RuntimeError("Insufficient disk for checkpoint and reserve")
    target = ROOT / "artifacts/portable-model"
    snapshot_download(cfg["model_id"], revision=cfg["revision"], local_dir=target,
                      allow_patterns=[f.rfilename for f in names], token=False, max_workers=2)
    files = {}
    for f in names:
        digest = sha256(target / f.rfilename)
        if f.lfs and digest != f.lfs.sha256:
            raise ValueError(f"Upstream checksum mismatch: {f.rfilename}")
        files[f.rfilename] = {"sha256": digest, "bytes": (target / f.rfilename).stat().st_size}
    save(ROOT / "artifacts/portable-manifest.json", {"model_id": cfg["model_id"], "revision": cfg["revision"],
         "snapshot": str(target.relative_to(ROOT)), "files": files, "downloaded_at": timestamp()})


def verified_model(cfg):
    manifest = json.loads((ROOT / "artifacts/portable-manifest.json").read_text())
    if any(cfg[k] != manifest[k] for k in ("model_id", "revision")):
        raise ValueError("Portable model manifest/profile mismatch")
    path = ROOT / manifest["snapshot"]
    for name, entry in manifest["files"].items():
        if sha256(path / name) != entry["sha256"]:
            raise ValueError(f"Portable model artifact changed: {name}")
    return path


def completion_reason(token_ids, eos_ids):
    return "stop" if token_ids and token_ids[-1] in eos_ids else "length"


def selected_cases(kind):
    # Never touch final-test data; smoke is explicitly not a retention measurement.
    from .evaluation_data import load_bank
    cases = [c for c in load_bank() if c["split"] == "retention"]
    return cases[:1] if kind == "smoke" else cases


def worker(run_dir):
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM
    from .decoding import generation_kwargs
    metadata = json.loads((run_dir / "metadata.json").read_text())
    cfg = metadata["config"]
    verify_inputs(metadata)
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(cfg["seed"])
    path = verified_model(cfg)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    started = time.monotonic()
    model, loading = Qwen3_5ForCausalLM.from_pretrained(path, dtype=getattr(torch, cfg["dtype"]),
                  local_files_only=True, trust_remote_code=False, attn_implementation="eager", output_loading_info=True)
    save(run_dir / "loading-info.json", json.loads(json.dumps(loading, default=lambda value: sorted(value) if isinstance(value, set) else str(value))))
    if loading.get("missing_keys") or loading.get("mismatched_keys") or loading.get("error_msgs"):
        raise RuntimeError("Checkpoint did not fully initialize the text model; see loading-info.json")
    model.to(cfg["device"]).eval()
    save(run_dir / "load.json", {"seconds": time.monotonic()-started, "class": type(model).__name__,
          "parameters": sum(p.numel() for p in model.parameters()), "device": cfg["device"], "dtype": cfg["dtype"]})
    from .protocol_diagnostic import BARE
    from .prompts import PLAIN
    prompt = PLAIN if metadata["response_format"] == "json" else BARE
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    with (run_dir / "responses.jsonl").open("x") as output:
        for case in metadata["cases"]:
            torch.manual_seed(cfg["seed"])
            text = tokenizer.apply_chat_template([{"role":"system", "content":prompt}, {"role":"user", "content":case["prompt"]}],
                      tokenize=False, add_generation_prompt=True, enable_thinking=cfg.get("enable_thinking", False))
            inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(cfg["device"])
            started = time.monotonic()
            control = None
            with torch.inference_mode():
                if cfg.get("answer_reserve") is not None:
                    if not cfg.get("enable_thinking") or cfg.get("sampling"):
                        raise ValueError("Reserved-answer controller currently supports greedy thinking only")
                    from .budget_control import generate_controlled
                    closing = tokenizer.encode("</think>", add_special_tokens=False)
                    if len(closing) != 1:
                        raise ValueError("Controller requires a single-token thinking boundary")
                    ids, control = generate_controlled(model, inputs, total=cfg["max_tokens"],
                        final_reserve=cfg["answer_reserve"], closing_id=closing[0], eos_ids=eos_ids,
                        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
                else:
                    sequence = model.generate(**inputs, max_new_tokens=cfg["max_tokens"], **generation_kwargs(cfg, inputs["input_ids"].shape[1]),
                              use_cache=True, pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
                    ids = sequence[0, inputs["input_ids"].shape[1]:].tolist()
            response = tokenizer.decode(ids, skip_special_tokens=True)
            reason = completion_reason(ids, eos_ids)
            extra = {"budget_control":control} if control is not None else {}
            grade = grade_generation(response, case, reason, metadata["response_format"])
            if cfg.get("thinking_diagnostic"):
                from .thinking import score_tokens
                raw = response
                response, grade, parsing = score_tokens(ids, tokenizer, case, reason, cfg["enable_thinking"])
                extra.update({"raw_response":raw, "token_ids":ids, "channel":parsing})
            row = {"id":case["id"], "family":case["family"], "response":response, "finish_reason":reason,
                   "generation_tokens":len(ids), "response_seconds":time.monotonic()-started,
                   "grade":grade, **extra}
            output.write(json.dumps(row)+"\n"); output.flush()
            print(f"{case['id']}: {row['grade']['correct']} ({row['response_seconds']:.2f}s)", flush=True)


def verify_inputs(metadata):
    for name, digest in metadata["input_hashes"].items():
        if sha256(ROOT / name) != digest:
            raise ValueError(f"Frozen portable input changed: {name}")
    actual = doctor()["packages"]
    if actual != metadata["hardware"]["packages"]:
        raise ValueError("Portable dependencies changed during run")


def monitor(run_dir, cfg, command=None, baseline_swap_mib=None):
    import psutil
    started = time.monotonic()
    baseline_swap = psutil.swap_memory().used if baseline_swap_mib is None else baseline_swap_mib * 1024**2
    pressure = None
    samples = []
    failure = None
    if shutil.disk_usage(ROOT).free / GIB < cfg["minimum_free_disk_gib"]:
        raise RuntimeError("Insufficient disk reserve before worker launch")
    with (run_dir / "worker.log").open("x") as log:
        process = subprocess.Popen(command or [sys.executable, "-m", "core1.portable", "_worker", "--run", str(run_dir)],
                  cwd=ROOT, env=environment(offline=True), stdout=log, stderr=subprocess.STDOUT)
        try:
            while process.poll() is None:
                now = time.monotonic()
                try:
                    parent = psutil.Process(process.pid)
                    rss = sum(p.memory_info().rss for p in [parent]+parent.children(recursive=True)) / GIB
                except psutil.NoSuchProcess:
                    rss = 0
                free = shutil.disk_usage(ROOT).free / GIB
                swap_growth = max(0, psutil.swap_memory().used - baseline_swap) / 1024**2
                pressure = (pressure if pressure is not None else now) if swap_growth > cfg["swap_growth_limit_mib"] else None
                sample = {"elapsed_seconds":now-started, "rss_gib":rss, "free_disk_gib":free, "swap_growth_mib":swap_growth}
                samples.append(sample)
                if now-started > cfg["timeout_seconds"]: failure = "timeout"
                elif rss > cfg["rss_limit_gib"]: failure = "memory limit"
                elif free < cfg["minimum_free_disk_gib"]: failure = "disk reserve"
                elif pressure is not None and now-pressure >= 5: failure = "sustained swap growth"
                if failure: break
                time.sleep(.5)
        finally:
            if process.poll() is None:
                process.terminate()
                try: process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait()
            save(run_dir / "resources.json", samples)
    if failure or process.returncode:
        raise RuntimeError(f"Portable worker stopped: {failure or process.returncode}; see worker.log")



def archive_inputs(run_dir, metadata):
    """Retain exact small research inputs, independently of later workspace edits."""
    for name, digest in metadata["input_hashes"].items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Frozen input must stay within the repository")
        source = ROOT / relative
        if sha256(source) != digest:
            raise ValueError(f"Input changed before archiving: {name}")
        destination = run_dir / "frozen-inputs" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as output:
            output.write(source.read_bytes())


def run(kind, response_format):
    cfg = settings()
    hardware = doctor()
    if any(v is None for v in hardware["packages"].values()):
        raise RuntimeError("Install the portable dependency environment first")
    if hardware["free_disk_gib"] < cfg["minimum_free_disk_gib"]:
        raise RuntimeError("Insufficient disk headroom")
    verified_model(cfg)
    paths = list((ROOT / "core1").glob("*.py")) + [PROFILE, ROOT / "artifacts/portable-manifest.json", ROOT / "data/evaluation/pilot.jsonl", ROOT / "configs/experiment-008.md", ROOT / "requirements.portable.lock.txt"]
    metadata = {"status":"prepared", "created_at":timestamp(), "kind":kind, "config":cfg, "hardware":hardware,
                "cases":selected_cases(kind), "response_format":response_format,
                "input_hashes":{str(p.relative_to(ROOT)):sha256(p) for p in paths},
                "scope":"New PyTorch BF16 baseline; not comparable evidence of learning against historical MLX 4-bit results"}
    run_dir = ROOT / "runs" / (timestamp().replace(":","-")+"-portable-"+kind+"-"+response_format)
    run_dir.mkdir(parents=True, exist_ok=False)
    archive_inputs(run_dir, metadata)
    save(run_dir / "metadata.json", metadata)
    print(run_dir, flush=True)
    try:
        monitor(run_dir, cfg)
        verify_inputs(metadata)
        rows = [json.loads(line) for line in (run_dir / "responses.jsonl").read_text().splitlines()]
        if [r["id"] for r in rows] != [c["id"] for c in metadata["cases"]]:
            raise ValueError("Incomplete or mismatched responses")
        # Regrade independently from the immutable case manifest; do not trust worker grades.
        for row, case in zip(rows, metadata["cases"]):
            if row["grade"] != grade_generation(row["response"], case, row["finish_reason"], response_format):
                raise ValueError("Worker/parent grade mismatch")
        from .readiness import retention_readiness
        summary = {"status":"complete", "correct":sum(r["grade"]["correct"] for r in rows), "total":len(rows),
                   "retention_readiness":retention_readiness(rows, metadata["cases"]) if kind == "retention" else None,
                   "scope":metadata["scope"], "responses_sha256":sha256(run_dir / "responses.jsonl")}
        save(run_dir / "summary.json", summary)
        metadata["status"] = "complete"
        print(json.dumps(summary, indent=2))
    except BaseException as error:
        metadata.update(status="failed", failure=str(error))
        raise
    finally:
        metadata["finished_at"] = timestamp()
        save(run_dir / "metadata.json", metadata)
    return run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["doctor","fetch","smoke","retention","_worker"])
    parser.add_argument("--format", choices=["json","answer_only"], default="json")
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    if args.command == "doctor": print(json.dumps(doctor(), indent=2))
    elif args.command == "fetch": fetch()
    elif args.command == "_worker": worker(args.run)
    else: run(args.command, args.format)


if __name__ == "__main__":
    main()

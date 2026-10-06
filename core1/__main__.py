import argparse
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

from .data import probes
from .prompts import PROMPTS
from .runtime import GIB, ROOT, config, doctor, environment, fetch, resource_failure, save, sha256, swap_mib, timestamp, verify_dependencies


def experiment(smoke=False, prompt_control=False):
    settings = config()
    if smoke:
        settings["max_tokens"] = 64
    verify_dependencies()
    machine = doctor()
    if machine["free_disk_gib"] < settings["minimum_free_disk_gib"]:
        raise RuntimeError("Insufficient disk headroom")
    if any(version is None for version in machine["packages"].values()):
        raise RuntimeError("Missing runtime dependencies; install requirements.lock.txt")
    cases = probes()[:1] if smoke else probes()
    modes = ["plain"] if smoke else ["answer_first", "explanation_first"] if prompt_control else ["plain", "checked"]
    kind = "smoke" if smoke else "prompt-control" if prompt_control else "baseline"
    spec = ROOT / "configs" / ("experiment-002.md" if prompt_control else "experiment-001.md")
    name = timestamp().replace(":", "-") + "-" + kind
    run_dir = ROOT / "runs" / name
    run_dir.mkdir(parents=True)
    save(run_dir / "metadata.json", {"started_at": timestamp(), "status": "running", "kind": kind, "config": settings, "hardware_before": machine, "cases": cases, "modes": modes,
        "system_prompts": {mode: PROMPTS[mode] for mode in modes}, "specification_sha256": sha256(spec),
        "source_hashes": {str(path.relative_to(ROOT)): sha256(path) for path in sorted((ROOT / "core1").glob("*.py"))},
        "dependency_lock_sha256": sha256(ROOT / "requirements.lock.txt"),
        "model_manifest_sha256": sha256(ROOT / "artifacts/model-manifest.json")})
    print(f"Run: {run_dir}", flush=True)
    started = time.monotonic()
    pressure_since = None
    samples = []
    failure = None
    with (run_dir / "worker.log").open("w") as log:
        process = subprocess.Popen([sys.executable, "-m", "core1", "_worker", str(run_dir)], cwd=ROOT, env=environment(offline=True), stdout=log, stderr=subprocess.STDOUT)
        try:
            while process.poll() is None:
                now = time.monotonic()
                swap = swap_mib()
                rss_text = subprocess.run(["ps", "-o", "rss=", "-p", str(process.pid)], capture_output=True, text=True, check=False).stdout.strip()
                rss = int(rss_text) * 1024 / GIB if rss_text else 0
                free = shutil.disk_usage(ROOT).free / GIB
                samples.append({"elapsed_seconds": now - started, "swap_used_mib": swap, "worker_rss_gib": rss, "free_disk_gib": free})
                pressure_since = (pressure_since or now) if swap - machine["swap_used_mib"] > settings["swap_growth_limit_mib"] else None
                failure = resource_failure(settings, now - started, rss, free, now - pressure_since if pressure_since is not None else None)
                if failure:
                    break
                time.sleep(1)
        except BaseException:
            failure = "Monitor interrupted or failed"
            raise
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            save(run_dir / "resources.json", samples)
            metadata = json.loads((run_dir / "metadata.json").read_text())
            metadata.update({"finished_at": timestamp(), "status": "failed" if failure or process.returncode else "worker_finished", "failure": failure, "worker_exit_code": process.returncode})
            save(run_dir / "metadata.json", metadata)
    if failure or process.returncode:
        raise RuntimeError(f"{failure or 'Worker failed'}. See {run_dir / 'worker.log'}")
    results = [json.loads(line) for line in (run_dir / "responses.jsonl").read_text().splitlines()]
    if len(results) != len(cases) * len(modes):
        metadata.update({"status": "failed", "failure": "Incomplete responses"})
        save(run_dir / "metadata.json", metadata)
        raise RuntimeError("Worker did not produce every expected response")
    summary = {"run": str(run_dir), "status": "complete", "dataset": "development only; no final-test or broad capability claim", "explanations": "not scored; human review required", "hardware_after": doctor(), "observed_max_swap_growth_mib": max(0, max(sample["swap_used_mib"] for sample in samples) - machine["swap_used_mib"]), "wall_seconds": time.monotonic() - started, "modes": {}}
    for mode in modes:
        rows = [row for row in results if row["mode"] == mode]
        summary["modes"][mode] = {"correct": sum(row["grade"]["correct"] for row in rows), "total": len(rows), "format_failures": sum(not row["grade"]["format_valid"] for row in rows), "median_response_seconds": statistics.median(row["response_seconds"] for row in rows), "max_response_seconds": max(row["response_seconds"] for row in rows), "median_warm_ttft_seconds": statistics.median([row["ttft_seconds"] for row in rows if not row["first_request_in_process"]]) if len(rows) > 1 else None, "peak_mlx_memory_gib": max(row["mlx_peak_memory_gib"] for row in rows), "peak_process_rss_gib": max(row["process_peak_rss_gib"] for row in rows)}
        summary["modes"][mode].update({"p90_response_seconds": sorted(row["response_seconds"] for row in rows)[math.ceil(0.9 * len(rows)) - 1], "median_output_tokens": statistics.median(row["generation_tokens"] for row in rows), "truncated_responses": sum(row["finish_reason"] == "length" for row in rows), "families": {family: {"correct": sum(row["grade"]["correct"] for row in rows if row["family"] == family), "total": sum(row["family"] == family for row in rows)} for family in sorted({row["family"] for row in rows})}})
    save(run_dir / "summary.json", summary)
    metadata["status"] = "complete"
    save(run_dir / "metadata.json", metadata)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Core 1 local research runner")
    parser.add_argument("command", choices=["doctor", "fetch", "seed", "smoke", "baseline", "prompt-control", "_worker"])
    parser.add_argument("run_dir", nargs="?")
    args = parser.parse_args()
    if args.command == "doctor":
        print(json.dumps(doctor(), indent=2))
    elif args.command == "fetch":
        fetch()
    elif args.command == "seed":
        path = ROOT / "data/development/probes.jsonl"
        path.write_text("".join(json.dumps(case) + "\n" for case in probes()))
        print(f"Wrote 12 development probes to {path}")
    elif args.command in ("smoke", "baseline", "prompt-control"):
        experiment(smoke=args.command == "smoke", prompt_control=args.command == "prompt-control")
    else:
        from .worker import run
        run_dir = Path(args.run_dir)
        metadata = json.loads((run_dir / "metadata.json").read_text())
        run(run_dir, metadata["cases"], metadata["modes"], metadata["config"], metadata.get("system_prompts", PROMPTS))


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)

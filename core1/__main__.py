import argparse
import json
import math
import platform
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
    from .supervisor import monitor
    started, samples = monitor([sys.executable, "-m", "core1", "_worker", str(run_dir)], run_dir, settings, machine)
    metadata = json.loads((run_dir / "metadata.json").read_text())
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
    if len(sys.argv) > 1 and sys.argv[1] == "portable":
        from .portable import main as portable_main
        sys.argv.pop(1)
        return portable_main()
    parser = argparse.ArgumentParser(description="Core 1 local research runner")
    parser.add_argument("command", choices=["doctor", "fetch", "seed", "smoke", "baseline", "prompt-control", "seed-candidates", "validate-seeds", "review-seed", "export-approved", "train-smoke", "_train_worker", "evaluation-bank", "validate-evaluation", "evaluate", "_worker"])
    parser.add_argument("run_dir", nargs="?")
    parser.add_argument("--id")
    parser.add_argument("--reviewer")
    parser.add_argument("--decision", choices=["accept", "reject"])
    parser.add_argument("--note")
    parser.add_argument("--reduced", action="store_true")
    args = parser.parse_args()
    if args.command == "doctor":
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            print(json.dumps(doctor(), indent=2))
        else:
            from .portable import doctor as portable_doctor
            try:
                print(json.dumps(portable_doctor(), indent=2))
            except ModuleNotFoundError as error:
                raise RuntimeError("Install requirements.portable.lock.txt for the portable backend") from error
    elif args.command == "fetch":
        fetch()
    elif args.command == "seed":
        path = ROOT / "data/development/probes.jsonl"
        path.write_text("".join(json.dumps(case) + "\n" for case in probes()))
        print(f"Wrote 12 development probes to {path}")
    elif args.command in ("smoke", "baseline", "prompt-control"):
        experiment(smoke=args.command == "smoke", prompt_control=args.command == "prompt-control")
    elif args.command in ("seed-candidates", "validate-seeds", "review-seed", "export-approved"):
        from .seed_data import build, export_approved, load_candidates, record_review, validate_candidates
        if args.command == "seed-candidates":
            build()
        elif args.command == "validate-seeds":
            rows = load_candidates()
            validate_candidates(rows)
            print(f"Verified {len(rows)} candidates; this check does not grant human approval.")
        elif args.command == "review-seed":
            if not all((args.id, args.reviewer, args.decision, args.note)):
                parser.error("review-seed requires --id, --reviewer, --decision and --note")
            record_review(args.id, args.reviewer, args.decision, args.note)
        else:
            export_approved()
    elif args.command in ("train-smoke", "_train_worker"):
        from .training import smoke, worker
        if args.command == "train-smoke":
            smoke(reduced=args.reduced)
        else:
            worker(Path(args.run_dir))
    elif args.command in ("evaluation-bank", "validate-evaluation", "evaluate"):
        from .evaluation_data import build, load_bank
        if args.command == "evaluation-bank":
            build()
        elif args.command == "validate-evaluation":
            print(f"Verified {len(load_bank())} frozen evaluation cases; no human approval implied.")
        else:
            from .evaluation import experiment
            experiment()
    else:
        from .worker import run
        run_dir = Path(args.run_dir)
        metadata = json.loads((run_dir / "metadata.json").read_text())
        run(run_dir, metadata["cases"], metadata["modes"], metadata["config"], metadata.get("system_prompts", PROMPTS), metadata.get("adapter"))


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)

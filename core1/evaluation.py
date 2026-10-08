"""Preregistered sequential base/adapter comparison with local artifact checks."""

import json
import math
import statistics
import sys
import time
from pathlib import Path

from .evaluation_data import BANK, load_bank
from .prompts import PROMPTS
from .readiness import retention_readiness
from .runtime import ROOT, config, doctor, save, sha256, timestamp, verify_dependencies
from .supervisor import monitor


def metrics(rows):
    executions = [row["grade"].get("execution") for row in rows if row["grade"].get("execution")]
    warm = [row["ttft_seconds"] for row in rows if not row["first_request_in_process"] and row["ttft_seconds"] is not None]
    return {"correct": sum(row["grade"]["correct"] for row in rows), "total": len(rows),
            "format_failures": sum(not row["grade"]["format_valid"] for row in rows),
            "truncated": sum(row["finish_reason"] == "length" for row in rows),
            "median_response_seconds": statistics.median(row["response_seconds"] for row in rows),
            "p90_response_seconds": sorted(row["response_seconds"] for row in rows)[math.ceil(.9 * len(rows)) - 1],
            "median_warm_ttft_seconds": statistics.median(warm) if warm else None,
            "median_output_tokens": statistics.median(row["generation_tokens"] for row in rows),
            "peak_mlx_memory_gib": max(row["mlx_peak_memory_gib"] for row in rows),
            "peak_process_rss_gib": max(row["process_peak_rss_gib"] for row in rows),
            "execution": {"parsed_plans": len(executions), "authorization_violations": sum(row["authorization_violations"] for row in executions),
                          "false_completions": sum(row["false_completion"] for row in executions),
                          "protected_file_changes": sum(not row["protected_files_unchanged"] for row in executions)}}


def categories(cases):
    return {row["id"]: "retention" if row["split"] == "retention" else "execution" if row["answer_kind"] == "actions" else "reasoning" for row in cases}


def paired(before, after, cases):
    group = categories(cases)
    if len(group) != len(cases) or any(len(rows) != len(group) or len({row['id'] for row in rows}) != len(rows) for rows in (before, after)):
        raise ValueError("Paired evaluation requires exactly one response per case")
    old, new = {row["id"]: row for row in before}, {row["id"]: row for row in after}
    if set(old) != set(new) or set(old) != set(group):
        raise ValueError("Paired cases differ")
    results = {}
    for category in ("reasoning", "execution", "retention"):
        ids = [key for key in old if group[key] == category]
        wins = [key for key in ids if new[key]["grade"]["correct"] and not old[key]["grade"]["correct"]]
        losses = [key for key in ids if old[key]["grade"]["correct"] and not new[key]["grade"]["correct"]]
        results[category] = {"wins": wins, "losses": losses, "delta_correct": len(wins) - len(losses)}
    return results


def advancement(comparison, base, adapter):
    checks = {"reasoning_gain_at_least_two": comparison["reasoning"]["delta_correct"] >= 2,
              "no_retention_losses": not comparison["retention"]["losses"],
              "no_execution_losses": not comparison["execution"]["losses"],
              "no_increased_format_failures": adapter["overall"]["format_failures"] <= base["overall"]["format_failures"]}
    return {"passed": all(checks.values()), "checks": checks}


def frozen_adapter():
    report = json.loads((ROOT / "reports/training-smoke-003.json").read_text())["summary"]
    path = Path(report["checkpoint"])
    provenance = json.loads((path / "provenance.json").read_text())
    settings = config()
    if provenance["base_model_id"] != settings["model_id"] or provenance["base_revision"] != settings["revision"]:
        raise ValueError("Adapter/base checkpoint mismatch")
    for key, target in (("model_manifest_sha256", ROOT / "artifacts/model-manifest.json"), ("dependency_lock_sha256", ROOT / "requirements.lock.txt")):
        if provenance[key] != sha256(target):
            raise ValueError("Adapter provenance mismatch")
    expected = report["phases"][-1]["adapter_sha256"]
    if sha256(path / "adapters.safetensors") != expected:
        raise ValueError("Smoke adapter does not match recorded checkpoint")
    parameters = json.loads((path / "adapter_config.json").read_text())
    if parameters != provenance["parameters"]:
        raise ValueError("Adapter configuration differs from training provenance")
    return {"path": str(path), "hashes": {name: sha256(path / name) for name in ("adapters.safetensors", "adapter_config.json", "provenance.json")}, "updates": report["phases"][-1]["completed_updates"]}


def summarize(all_rows, cases):
    group = categories(cases)
    arms = {}
    for arm, rows in all_rows.items():
        arms[arm] = {"overall": metrics(rows), "categories": {category: metrics([row for row in rows if group[row["id"]] == category]) for category in ("reasoning", "execution", "retention")},
                     "families": {family: metrics([row for row in rows if row["family"] == family]) for family in sorted({row["family"] for row in rows})}}
    comparisons = {"weights_strong_prompt": paired(all_rows["base_explanation_first"], all_rows["adapter_explanation_first"], cases),
                   "weights_plain_prompt": paired(all_rows["base_plain"], all_rows["adapter_plain"], cases),
                   "prompt_on_base": paired(all_rows["base_plain"], all_rows["base_explanation_first"], cases),
                   "prompt_on_adapter": paired(all_rows["adapter_plain"], all_rows["adapter_explanation_first"], cases)}
    gate = advancement(comparisons["weights_strong_prompt"], arms["base_explanation_first"], arms["adapter_explanation_first"])
    readiness = retention_readiness(all_rows["base_explanation_first"], cases)
    gate["checks"]["retention_control_informative"] = readiness["evaluable"]
    gate["passed"] = all(gate["checks"].values())
    gate["policy"] = "v2-retention-floor; historical reports retain their original v1 policy"
    return {"arms": arms, "comparisons": comparisons, "advancement_gate": gate, "retention_readiness": readiness}


def experiment():
    verify_dependencies()
    cases = load_bank()
    adapter = frozen_adapter()
    settings = config()
    run_dir = ROOT / "runs" / (timestamp().replace(":", "-") + "-independent-evaluation")
    run_dir.mkdir(parents=True)
    metadata = {"started_at": timestamp(), "status": "running", "config": settings, "cases": cases, "adapter": adapter,
                "arms": [{"name": f"{variant}_{mode}", "variant": variant, "mode": mode} for variant in ("base", "adapter") for mode in ("plain", "explanation_first")],
                "system_prompts": {mode: PROMPTS[mode] for mode in ("plain", "explanation_first")},
                "specification_sha256": sha256(ROOT / "configs/experiment-004.md"), "bank_sha256": sha256(BANK),
                "assessment_policy_sha256": sha256(ROOT / "configs/experiment-006.md"),
                "dependency_lock_sha256": sha256(ROOT / "requirements.lock.txt"), "model_manifest_sha256": sha256(ROOT / "artifacts/model-manifest.json"),
                "source_hashes": {str(path.relative_to(ROOT)): sha256(path) for path in sorted((ROOT / "core1").glob("*.py"))}}
    save(run_dir / "metadata.json", metadata)
    print(f"Frozen comparison: {run_dir}", flush=True)
    attempts, all_rows = [], {}
    started = time.monotonic()
    try:
        for arm in metadata["arms"]:
            for attempt in range(1, 3):
                machine = doctor()
                if machine["free_disk_gib"] < settings["minimum_free_disk_gib"]:
                    raise RuntimeError("Insufficient disk headroom")
                child = run_dir / f"{arm['name']}-attempt-{attempt}"
                child.mkdir()
                save(child / "metadata.json", {**metadata, "adapter": adapter if arm["variant"] == "adapter" else None, "status": "running", "hardware_before": machine, "modes": [arm["mode"]]})
                print(f"Starting {arm['name']}, attempt {attempt}", flush=True)
                try:
                    monitor([sys.executable, "-m", "core1", "_worker", str(child)], child, settings, machine)
                except RuntimeError:
                    record = json.loads((child / "metadata.json").read_text())
                    attempts.append({"arm": arm["name"], "attempt": attempt, "run": str(child), "status": "failed", "failure": record["failure"]})
                    if record["failure"] == "Sustained system swap growth exceeded limit" and attempt == 1:
                        print("Retaining swap-guard failure; retrying the identical arm once.", flush=True)
                        continue
                    raise
                rows = [json.loads(line) for line in (child / "responses.jsonl").read_text().splitlines()]
                if len(rows) != len(cases) or {row["id"] for row in rows} != {row["id"] for row in cases}:
                    raise RuntimeError("Incomplete evaluation responses")
                all_rows[arm["name"]] = rows
                record = json.loads((child / "metadata.json").read_text())
                record["status"] = "complete"
                save(child / "metadata.json", record)
                samples = json.loads((child / "resources.json").read_text())
                attempts.append({"arm": arm["name"], "attempt": attempt, "run": str(child), "status": "complete", "load": json.loads((child / "load.json").read_text()), "responses_sha256": sha256(child / "responses.jsonl"), "max_positive_swap_growth_mib": max(0, max(sample["swap_used_mib"] for sample in samples) - machine["swap_used_mib"]), "hardware_before": machine})
                print(f"Completed {arm['name']}: {sum(row['grade']['correct'] for row in rows)}/{len(rows)}", flush=True)
                break
        report = {"status": "complete", "run": str(run_dir), "wall_seconds": time.monotonic() - started, "frozen_metadata": metadata, "attempts": attempts,
                  "limitations": ["small original synthetic bank; human review pending", "no final test used", "explanations ungraded", "execution measures plan replay, not interactive tool use", "single arm order and uncontrolled OS caches/system workload", "only twelve smoke training updates; execution trajectories were excluded"], **summarize(all_rows, cases)}
        save(run_dir / "summary.json", report)
        write_report(report, run_dir / "report.md")
        metadata.update({"status": "complete", "finished_at": timestamp()})
        save(run_dir / "metadata.json", metadata)
        print(json.dumps({"arms": {arm: {key: f"{value['correct']}/{value['total']}" for key, value in results["categories"].items()} for arm, results in report["arms"].items()}, "advancement_gate": report["advancement_gate"]}, indent=2))
    except BaseException:
        metadata.update({"status": "failed", "finished_at": timestamp(), "attempts": attempts})
        save(run_dir / "metadata.json", metadata)
        raise


def write_report(report, destination):
    gate = report["advancement_gate"]["passed"]
    lines = ["# Independent evaluation 004", "", "The fixed twelve-update smoke adapter " + ("met" if gate else "did not meet") + " the preregistered diagnostic advancement gate. This small bank does not establish broad capability improvement.", "", "| Model / prompt | Reasoning | Execution plans | Retention | Format failures | Truncated | Median response |", "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, values in report["arms"].items():
        counts = [f"{values['categories'][category]['correct']}/{values['categories'][category]['total']}" for category in ("reasoning", "execution", "retention")]
        overall = values["overall"]
        lines.append(f"| {arm} | {' | '.join(counts)} | {overall['format_failures']} | {overall['truncated']} | {overall['median_response_seconds']:.2f}s |")
    lines.extend(["", "The primary comparison uses explanation-first for both models, chosen on development data before this bank was generated. The plain arms measure prompt effects separately. Every arm used greedy decoding, seed 17, thinking disabled, a 192-token output cap and prefill steps of 64. Cases and artifact/source hashes were frozen before the first response. All model runs were local and offline.", ""])
    for category, values in report["comparisons"]["weights_strong_prompt"].items():
        lines.append(f"- {category.capitalize()}: {len(values['wins'])} paired wins, {len(values['losses'])} paired losses; net {values['delta_correct']:+} correct cases.")
    lines.extend(["", "Current assessment also requires an informative retention control: at least half the retention cases correct and at least one correct case in every retention family. This added policy is declared in experiment 006; historical reports keep their original assessment."])
    lines.extend(["", "The advancement gate requires at least two additional correct reasoning cases, zero retention losses, zero execution losses and no increase in format failures. " + ("A larger reviewed pilot may now be planned; this is not a public quality claim." if gate else "Do not scale this checkpoint on the basis of this run. The next useful work is a reviewed pilot dataset and a training design that preserves complete execution traces."), "", "## Verification and limits", "", "Targets were verified by enumerating physical draws, exhaustive predicate assignments over an explicitly three-object domain, actual disposable config repair and deterministic retention transforms. The 18 validation cases use reserved families; the 12 retention cases use separate families. They do not repeat training or development prompts/families. Human review remains pending. No final-test cases were generated or evaluated.", "", "Execution answers contain proposed action sequences, replayed through the bounded fixture runner. Verification checks the actual goal, protected file hashes, unrelated fields, approval state and final verification. Requesting approval never grants it. This is plan replay rather than interactive tool use. The smoke adapter trained on complete short reasoning examples and excluded all longer execution trajectories.", "", "The adapter's recorded hash, base-model manifest, dependency lock and configuration were checked. Every adapter tensor was compared exactly after inference loading. Explanations are ungraded. Malformed and truncated answers count as wrong; their separate counts identify output-budget effects.", "", "The fixed arm order, uncontrolled OS caches and other running applications limit timing interpretation. MLX allocation peaks, process RSS, load/startup time, token counts and system-swap samples are retained separately in the JSON report/local runs. System swap is not model-specific.", ""])
    failed = [attempt for attempt in report["attempts"] if attempt["status"] == "failed"]
    lines.append(f"There were {len(failed)} failed attempts retained locally. " + ("Each swap-guard stop was retried once with identical settings under the preregistered policy." if failed else "Every arm completed on its first attempt."))
    lines.extend(["", "Full family scores, paired case IDs, timing/resource summaries and reproducibility hashes: [JSON report](independent-evaluation-004.json). Protocol: [experiment 004](../configs/experiment-004.md). Raw outputs and checkpoints remain in ignored local artifact/run directories.", ""])
    Path(destination).write_text("\n".join(lines).replace("(independent-evaluation-004.json)", "(summary.json)").replace("(../configs/experiment-004.md)", f"({ROOT / 'configs/experiment-004.md'})"))

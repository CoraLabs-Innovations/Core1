"""Shared local worker monitor for inference and adapter experiments."""

import json
import shutil
import subprocess
import time

from .runtime import GIB, ROOT, environment, resource_failure, save, swap_mib, timestamp


def monitor(command, run_dir, settings, machine):
    started = time.monotonic()
    pressure_since, failure = None, None
    samples = []
    with (run_dir / "worker.log").open("w") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=environment(offline=True), stdout=log, stderr=subprocess.STDOUT)
        try:
            while process.poll() is None:
                now = time.monotonic()
                swap = swap_mib()
                rss_text = subprocess.run(["ps", "-o", "rss=", "-p", str(process.pid)], capture_output=True, text=True).stdout.strip()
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
    return started, samples

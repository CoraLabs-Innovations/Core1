"""Metadata, pinned artifacts and conservative local resource accounting."""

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
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024 ** 3


def config():
    return json.loads((ROOT / "configs/baseline.json").read_text())


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def command(args):
    return subprocess.check_output(args, text=True).strip()


def swap_mib():
    value = command(["sysctl", "vm.swapusage"])
    match = re.search(r"used = ([\d.]+)([MG])", value)
    if not match:
        raise RuntimeError("Could not read macOS swap usage")
    return float(match[1]) * (1024 if match[2] == "G" else 1)


def doctor():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("This experiment requires Apple Silicon macOS")
    versions = {}
    for package in ("mlx", "mlx-lm", "transformers", "huggingface-hub"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "recorded_at": timestamp(), "machine": command(["sysctl", "-n", "hw.model"]),
        "os": platform.platform(), "python": sys.version, "packages": versions,
        "memory_gib": int(command(["sysctl", "-n", "hw.memsize"])) / GIB,
        "free_disk_gib": shutil.disk_usage(ROOT).free / GIB,
        "swap_used_mib": swap_mib(),
    }


def verify_dependencies():
    for line in (ROOT / "requirements.lock.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        package, expected = line.split("==", 1)
        try:
            actual = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            actual = "missing"
        if actual != expected:
            raise RuntimeError(f"Dependency drift: {package} expected {expected}, got {actual}")


def resource_failure(settings, elapsed, rss, free_disk, pressure_seconds):
    if elapsed > settings["run_timeout_seconds"]:
        return "Run timeout"
    if rss > settings["rss_limit_gib"]:
        return "Worker RSS limit exceeded"
    if free_disk < settings["minimum_free_disk_gib"]:
        return "Insufficient disk headroom"
    if pressure_seconds is not None and pressure_seconds >= settings["swap_growth_grace_seconds"]:
        return "Sustained system swap growth exceeded limit"
    return None


def environment(offline=False):
    env = os.environ.copy()
    env.update({"HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_XET": "1", "TOKENIZERS_PARALLELISM": "false"})
    if offline:
        env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    return env


def fetch():
    os.environ.update(environment())
    from huggingface_hub import HfApi, snapshot_download

    settings = config()
    if not re.fullmatch(r"[0-9a-f]{40}", settings["revision"]):
        raise ValueError("Model revision must be a commit hash")
    info = HfApi(token=False).model_info(settings["model_id"], revision=settings["revision"], files_metadata=True)
    if info.sha != settings["revision"]:
        raise RuntimeError("Hub returned a different revision")
    selected = [file for file in info.siblings if file.rfilename.endswith((".json", ".jinja", ".safetensors")) or file.rfilename == "README.md"]
    size = sum(file.size or 0 for file in selected)
    manifest_path = ROOT / "artifacts/model-manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing["model_id"] == settings["model_id"] and existing["revision"] == settings["revision"]:
            verified_model()
            print("Pinned model already downloaded and verified.", flush=True)
            return
    if shutil.disk_usage(ROOT).free - size < settings["minimum_free_disk_gib"] * GIB:
        raise RuntimeError("Insufficient disk headroom for checkpoint")
    print(f"Downloading {settings['model_id']} at {info.sha} ({size / GIB:.2f} GiB)", flush=True)
    path = Path(snapshot_download(settings["model_id"], revision=settings["revision"], cache_dir=ROOT / "artifacts/hub", allow_patterns=[file.rfilename for file in selected], token=False, max_workers=2))
    files = {}
    for file in selected:
        digest = sha256(path / file.rfilename)
        if file.lfs and digest != file.lfs.sha256:
            raise RuntimeError(f"Upstream hash mismatch: {file.rfilename}")
        files[file.rfilename] = {"sha256": digest, "bytes": (path / file.rfilename).stat().st_size}
    save(manifest_path, {"model_id": settings["model_id"], "revision": info.sha, "snapshot": str(path.relative_to(ROOT)), "downloaded_at": timestamp(), "files": files, "license": "apache-2.0 (model card); review attribution before release", "base_provenance": "Conversion card body names Qwen/Qwen3.5-2B; YAML metadata names Qwen/Qwen3.5-2B-Base. Original upstream revision is unspecified. Resolve before release."})
    print("Pinned checkpoint downloaded; artifact hashes verified.", flush=True)


def verified_model():
    manifest = json.loads((ROOT / "artifacts/model-manifest.json").read_text())
    settings = config()
    if any(manifest[key] != settings[key] for key in ("model_id", "revision")):
        raise RuntimeError("Manifest does not match experiment configuration")
    path = ROOT / manifest["snapshot"]
    for name, metadata in manifest["files"].items():
        if sha256(path / name) != metadata["sha256"]:
            raise RuntimeError(f"Artifact changed: {name}")
    return path

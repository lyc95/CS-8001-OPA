"""Record environment, versions, hardware and ACT defaults -> outputs/env_info.json, pip_freeze.txt (T1.6)."""
from __future__ import annotations

import dataclasses
import importlib.metadata as md
import json
import platform
import subprocess
import sys

from common import OUTPUTS, git_state, load_config, now_iso, write_json

PACKAGES = ["torch", "torchvision", "torchcodec", "lerobot", "gym-pusht", "gymnasium",
            "numpy", "av", "accelerate", "opencv-python", "pymunk", "datasets", "huggingface-hub"]


def _version(pkg: str) -> str | None:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def _jsonable(v):
    try:
        json.dumps(v)
        return v
    except TypeError:
        return repr(v)


def main() -> None:
    import psutil
    import torch
    from lerobot.policies.act.configuration_act import ACTConfig

    cfg = load_config()
    gpu = {}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        gpu = {"name": p.name, "memory_gb": round(p.total_memory / 1024**3, 2),
               "capability": f"{p.major}.{p.minor}"}
        smi = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, check=False).stdout.strip()
        gpu["driver"] = smi or None

    act = ACTConfig(device="cpu")
    act_defaults = {f.name: _jsonable(getattr(act, f.name)) for f in dataclasses.fields(act)
                    if f.name not in ("input_features", "output_features")}

    info = {
        "collected_at": now_iso(),
        "os": platform.platform(),
        "cpu": platform.processor(),
        "cpu_count": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 1024**3, 1),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "packages": {p: _version(p) for p in PACKAGES},
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_available": torch.cuda.is_available(),
        "gpu": gpu,
        "dataset": {"repo_id": cfg["dataset_repo_id"], "revision": cfg["dataset_revision"]},
        "act_defaults": act_defaults,
        "act_overrides": cfg["policy_overrides"],
        **git_state(),
    }
    write_json(OUTPUTS / "env_info.json", info)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True,
                            text=True, check=True).stdout
    (OUTPUTS / "pip_freeze.txt").write_text(freeze, encoding="utf-8", newline="\n")
    print(json.dumps({k: info[k] for k in ("python", "packages", "gpu", "git_commit", "git_dirty")}, indent=1))


if __name__ == "__main__":
    main()

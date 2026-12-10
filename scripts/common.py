"""Shared helpers: paths, config, run naming, git state, subprocess environment."""
from __future__ import annotations

import datetime as _dt
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment.yaml"
OUTPUTS = PROJECT_ROOT / "outputs"
RUNS_DIR = OUTPUTS / "runs"
SMOKE_DIR = OUTPUTS / "smoke_test"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

# Keep the Hugging Face cache on D: even in terminals opened before `setx HF_HOME` (C: is nearly full).
os.environ.setdefault("HF_HOME", r"D:\cache\huggingface")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_id(n_demos: int, seed: int) -> str:
    return f"n{n_demos}_s{seed}"


def now_iso() -> str:
    return _dt.datetime.now().replace(microsecond=0).isoformat()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")


def read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def git_state() -> dict[str, Any]:
    """Current commit hash and whether tracked files have uncommitted changes."""

    def _git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False
        ).stdout.strip()

    commit = _git("rev-parse", "--short", "HEAD") or None
    # Dirty = any change to tracked files, or untracked files in the code/config folders
    # (an untracked script means the commit hash does not describe the code that ran).
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no")) or bool(
        _git("status", "--porcelain", "--untracked-files=all", "--", "scripts", "configs"))
    return {"git_commit": commit, "git_dirty": dirty if commit else None}


def subprocess_env() -> dict[str, str]:
    """Environment for LeRobot subprocesses: FFmpeg DLLs on PATH, caches on D:, quiet progress bars."""
    env = dict(os.environ)
    prefix = Path(sys.prefix)
    extra = [str(prefix / "Library" / "bin"), str(prefix / "Scripts"), str(prefix)]
    env["PATH"] = os.pathsep.join(extra + [env.get("PATH", "")])
    env.setdefault("HF_HOME", r"D:\cache\huggingface")
    env["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    env["TQDM_DISABLE"] = "1"          # keep logs line-based and small
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def episode_lengths(repo_id: str, revision: str | None = None) -> list[int]:
    """Length (frames) of every episode, from dataset metadata only (no video decoding)."""
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata(repo_id, revision=revision)
    return [int(meta.episodes[i]["length"]) for i in range(meta.total_episodes)]

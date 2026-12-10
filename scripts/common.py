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


def disable_power_throttling() -> bool:
    """Opt this process out of Windows power throttling (EcoQoS / "efficiency mode").

    Windows 11 throttles windowless background processes, which on this hybrid CPU (P- and E-cores)
    made training ~1.8x and CPU evaluation ~1.7x slower (0.079 vs 0.045 s/step, measured on a live
    run). Scheduling only: results are unchanged. Returns True on success (always False off Windows).
    """
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    class _State(ctypes.Structure):
        _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    # Declare HANDLE types: by default ctypes truncates the 64-bit pseudo-handle (-1) to a 32-bit int.
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k.SetProcessInformation.restype = wintypes.BOOL
    # Version 1; control EXECUTION_SPEED (0x1) and IGNORE_TIMER_RESOLUTION (0x4); state 0 = not throttled
    state = _State(1, 0x1 | 0x4, 0x0)
    return bool(k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state)))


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

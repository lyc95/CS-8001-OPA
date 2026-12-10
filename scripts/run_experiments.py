"""Run the demonstration-efficiency experiments: train -> parse log -> eval -> offline val -> metrics.

Each run lives in its own self-contained directory (docs/output_data_plan.md, section 2).
A run is complete when it contains DONE; incomplete run directories are wiped and rerun.
Summary CSVs are never appended here: aggregate.py rebuilds them from the run directories.

Usage:
  python scripts/run_experiments.py --smoke              # tiny end-to-end check -> outputs/smoke_test/
  python scripts/run_experiments.py --dry-run            # print the planned commands only
  python scripts/run_experiments.py [--include-extension] [--only n10_s1]
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

from common import (OUTPUTS, PROJECT_ROOT, SCRIPTS_DIR, SMOKE_DIR, episode_lengths, git_state, load_config,
                    now_iso, read_json, run_id, subprocess_env, write_json)


def step_id(step: int, total: int) -> str:
    """Checkpoint directory name, as lerobot.common.train_utils.get_step_identifier."""
    return f"{step:0{max(6, len(str(total)))}d}"


def plan_runs(cfg: dict, smoke: bool, extension: bool, only: str | None) -> list[dict]:
    if smoke:
        s = cfg["smoke"]
        runs = [{"n_demos": s["n_demos"], "seed": s["seed"]}]
    else:
        ns = list(cfg["core_n_demos"]) + (list(cfg["extension_n_demos"]) if extension else [])
        core = [{"n_demos": n, "seed": sd} for sd in cfg["train_seeds"] for n in cfg["core_n_demos"]]
        ext = [{"n_demos": n, "seed": sd} for sd in cfg["train_seeds"] for n in ns
               if n not in cfg["core_n_demos"]]
        runs = core + ext   # seed-major: an interruption leaves complete curves
    for r in runs:
        r["run_id"] = run_id(r["n_demos"], r["seed"])
    if only:
        runs = [r for r in runs if r["run_id"] == only]
        if not runs:
            sys.exit(f"--only {only}: no such run in the plan")
    return runs


def run_settings(cfg: dict, smoke: bool) -> dict:
    s = cfg["smoke"] if smoke else {}
    return {
        "steps": s.get("steps", cfg["steps"]),
        "save_freq": s.get("save_freq", cfg["save_freq"]),
        "log_freq": s.get("log_freq", cfg["log_freq"]),
        "eval_episodes": s.get("eval_episodes", cfg["eval_episodes"]),
        "eval_batch_size": s.get("eval_batch_size", cfg["eval_batch_size"]),
    }


def build_commands(cfg: dict, st: dict, n: int, seed: int, run_dir: Path) -> tuple[list[str], list[str], str]:
    py = sys.executable
    episodes = "[" + ",".join(str(i) for i in range(n)) + "]"
    train = [
        py, str(SCRIPTS_DIR / "lerobot_train_win.py"),
        f"--dataset.repo_id={cfg['dataset_repo_id']}",
        f"--dataset.revision={cfg['dataset_revision']}",
        f"--dataset.episodes={episodes}",
        f"--policy.type={cfg['policy_type']}",
        *[f"--policy.{k}={v}" for k, v in cfg["policy_overrides"].items()],
        f"--policy.device={cfg['device']}",
        "--policy.push_to_hub=false",
        f"--env.type={cfg['env_type']}",
        f"--seed={seed}",
        f"--steps={st['steps']}",
        f"--batch_size={cfg['batch_size']}",
        f"--num_workers={cfg['num_workers']}",
        f"--log_freq={st['log_freq']}",
        f"--save_freq={st['save_freq']}",
        "--env_eval_freq=0",
        f"--cudnn_deterministic={str(cfg['cudnn_deterministic']).lower()}",
        "--trackio.enable=false",
        f"--output_dir={run_dir / 'train'}",
    ]
    last = step_id(st["steps"], st["steps"])
    eval_ = [
        py, str(SCRIPTS_DIR / "lerobot_eval_det.py"),
        f"--policy.path={run_dir / 'train' / 'checkpoints' / last / 'pretrained_model'}",
        f"--env.type={cfg['env_type']}",
        f"--eval.n_episodes={st['eval_episodes']}",
        f"--eval.batch_size={st['eval_batch_size']}",
        f"--eval.use_async_envs={str(cfg['eval_use_async_envs']).lower()}",
        f"--seed={cfg['eval_seed']}",
        f"--policy.device={cfg['eval_device']}",
        f"--output_dir={run_dir / 'eval'}",
    ]
    return train, eval_, last


# A tqdm progress-bar update, e.g. "Training:  45%|████▌     | 90/200 [00:30<00:12,  9.1step/s]".
# LeRobot ignores TQDM_DISABLE, and at 40k steps these fragments would make train.log ~4 MB.
PROGRESS_RE = re.compile(r"[A-Za-z][\w ]{0,60}:\s+\d{1,3}%\|[^|\n]{0,80}\|\s*\d+/\d+\s*\[[^\]\n]{0,80}\]")
CONFIG_FILES = ("config.json", "train_config.json", "policy_preprocessor.json", "policy_postprocessor.json",
                "policy_preprocessor_step_3_normalizer_processor.safetensors",
                "policy_postprocessor_step_0_unnormalizer_processor.safetensors")


def clean_log(raw: Path, clean: Path) -> None:
    """Write `clean` = `raw` without progress-bar fragments (raw is kept locally, not in git)."""
    text = PROGRESS_RE.sub("", raw.read_text(encoding="utf-8", errors="replace"))
    lines = [ln.rstrip() for ln in text.replace("\r", "\n").splitlines()]
    clean.write_text("\n".join(ln for ln in lines if ln.strip()) + "\n", encoding="utf-8", newline="\n")


def run_logged(cmd: list[str], log: Path) -> tuple[int, float]:
    """Run a command; full output goes to <name>_raw.log, a progress-bar-free copy to `log`.
    Returns (returncode, minutes)."""
    raw = log.with_name(log.stem + "_raw" + log.suffix)
    t0 = time.perf_counter()
    with open(raw, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# {now_iso()}  $ {subprocess.list2cmdline(cmd)}\n")
        f.flush()
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=PROJECT_ROOT,
                              env=subprocess_env(), check=False)
    minutes = (time.perf_counter() - t0) / 60
    clean_log(raw, log)
    return proc.returncode, minutes


def copy_configs(pretrained_dir: Path, dest: Path) -> None:
    """Keep the resolved configs and normalization stats in git (checkpoints/ is git-ignored)."""
    dest.mkdir(parents=True, exist_ok=True)
    for name in CONFIG_FILES:
        if (pretrained_dir / name).exists():
            shutil.copy2(pretrained_dir / name, dest / name)


def tail(path: Path, n: int = 40) -> str:
    try:
        return "".join(path.read_text(encoding="utf-8", errors="replace").splitlines(True)[-n:])
    except OSError:
        return ""


def dir_size_mb(path: Path) -> float:
    return round(sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1024**2, 1)


class RunError(Exception):
    def __init__(self, stage: str, detail: str):
        super().__init__(f"{stage}: {detail}")
        self.stage = stage


def execute_run(cfg: dict, st: dict, r: dict, runs_root: Path, lengths: list[int], skip_val: bool) -> None:
    n, seed, rid = r["n_demos"], r["seed"], r["run_id"]
    run_dir = runs_root / rid
    train_cmd, eval_cmd, last = build_commands(cfg, st, n, seed, run_dir)
    run_dir.mkdir(parents=True)
    write_json(run_dir / "manifest.json", {
        "run_id": rid, "n_demos": n, "n_frames": sum(lengths[:n]),
        "train_episodes": list(range(n)), "holdout_episodes": cfg["holdout_episodes"],
        "train_seed": seed, "eval_seed": cfg["eval_seed"], **st,
        "batch_size": cfg["batch_size"], "num_workers": cfg["num_workers"],
        "config_snapshot": cfg,
        "train_command": subprocess.list2cmdline(train_cmd),
        "eval_command": subprocess.list2cmdline(eval_cmd),
        "dataset_repo_id": cfg["dataset_repo_id"], "dataset_revision": cfg["dataset_revision"],
        **git_state(), "lerobot_version": _lerobot_version(), "python": sys.executable,
        "started_at": now_iso(),
    })

    # 1. train
    print(f"[{rid}] training ({st['steps']} steps) ...", flush=True)
    rc, train_min = run_logged(train_cmd, run_dir / "train.log")
    if rc != 0:
        raise RunError("train", f"exit code {rc}\n{tail(run_dir / 'train.log')}")
    ckpt_root = run_dir / "train" / "checkpoints"
    expected = [step_id(s, st["steps"]) for s in range(st["save_freq"], st["steps"] + 1, st["save_freq"])]
    if step_id(st["steps"], st["steps"]) not in expected:
        expected.append(step_id(st["steps"], st["steps"]))
    missing = [c for c in expected if not (ckpt_root / c / "pretrained_model").is_dir()]
    if missing:
        raise RunError("train", f"missing checkpoints {missing}")
    copy_configs(ckpt_root / last / "pretrained_model", run_dir / "config")

    # 2. parse training log
    rc = subprocess.run([sys.executable, str(SCRIPTS_DIR / "parse_logs.py"), str(run_dir / "train.log"),
                         str(run_dir / "train_curve.csv"), "--log-freq", str(st["log_freq"]),
                         "--steps", str(st["steps"])], cwd=PROJECT_ROOT, check=False).returncode
    if rc != 0:
        raise RunError("parse_logs", "training log could not be parsed or failed validation")

    # 3. evaluate the final checkpoint
    print(f"[{rid}] evaluating {st['eval_episodes']} episodes ...", flush=True)
    rc, eval_min = run_logged(eval_cmd, run_dir / "eval.log")
    if rc != 0 or not (run_dir / "eval" / "eval_info.json").exists():
        raise RunError("eval", f"exit code {rc}\n{tail(run_dir / 'eval.log')}")

    # 4. offline held-out error (optional; never fails the run)
    val_ok, val_min = None, None
    val_script = SCRIPTS_DIR / "offline_val.py"
    if cfg["offline_val"]["enabled"] and not skip_val and val_script.exists():
        print(f"[{rid}] offline held-out error ...", flush=True)
        rc, val_min = run_logged([sys.executable, str(val_script), "--run-dir", str(run_dir)],
                                 run_dir / "offline_val.log")
        val_ok = rc == 0

    # 5. run-level metrics
    import csv
    with open(run_dir / "train_curve.csv", encoding="utf-8") as f:
        curve = list(csv.DictReader(f))
    tc = read_json(run_dir / "config" / "train_config.json") if (run_dir / "config" / "train_config.json").exists() else {}
    eval_info = read_json(run_dir / "eval" / "eval_info.json")
    overall = {k: v for k, v in eval_info["overall"].items() if not k.endswith("video_paths")}
    write_json(run_dir / "metrics.json", {
        "run_id": rid, "status": "ok",
        "train_minutes": round(train_min, 3), "eval_minutes": round(eval_min, 3),
        "offline_val_minutes": round(val_min, 3) if val_min is not None else None,
        "final_loss": _f(curve[-1].get("loss")), "final_l1_loss": _f(curve[-1].get("l1_loss")),
        "peak_gpu_mem_gb": max((_f(c.get("gpu_mem_gb")) or 0) for c in curve),
        "obs_type": (tc.get("env") or {}).get("obs_type"),
        "checkpoint_steps": [int(c) for c in expected],
        "checkpoint_size_mb": dir_size_mb(ckpt_root / last),
        "offline_val_ok": val_ok,
        "eval_overall": overall,
        "finished_at": now_iso(),
    })
    (run_dir / "DONE").write_text(now_iso() + "\n", encoding="utf-8")
    print(f"[{rid}] done: success {overall['pc_success']:.1f}%  avg_max_reward {overall['avg_max_reward']:.3f}  "
          f"train {train_min:.1f} min  eval {eval_min:.1f} min", flush=True)


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _lerobot_version() -> str | None:
    import importlib.metadata as md
    try:
        return md.version("lerobot")
    except md.PackageNotFoundError:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--include-extension", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only")
    ap.add_argument("--skip-offline-val", action="store_true")
    a = ap.parse_args()

    cfg = load_config()
    st = run_settings(cfg, a.smoke)
    root = SMOKE_DIR if a.smoke else OUTPUTS
    runs_root = root / "runs"
    runs = plan_runs(cfg, a.smoke, a.include_extension, a.only)

    if a.dry_run:
        for r in runs:
            tr, ev, _ = build_commands(cfg, st, r["n_demos"], r["seed"], runs_root / r["run_id"])
            print(f"## {r['run_id']}\n{subprocess.list2cmdline(tr)}\n{subprocess.list2cmdline(ev)}\n")
        print(f"{len(runs)} runs planned -> {runs_root}")
        return 0

    gs = git_state()
    if not a.smoke and gs["git_dirty"] is not False:
        print(f"WARNING: code is not at a clean commit ({gs}); results will record git_dirty.", flush=True)

    lengths = episode_lengths(cfg["dataset_repo_id"], cfg["dataset_revision"])
    failed = []
    for r in runs:
        run_dir = runs_root / r["run_id"]
        if (run_dir / "DONE").exists():
            print(f"[{r['run_id']}] already done, skipping")
            continue
        if run_dir.exists():
            print(f"[{r['run_id']}] incomplete directory found, removing and rerunning")
            shutil.rmtree(run_dir)
        try:
            execute_run(cfg, st, r, runs_root, lengths, a.skip_offline_val)
        except KeyboardInterrupt:
            print(f"\n[{r['run_id']}] interrupted; its directory will be rerun next time")
            raise
        except Exception as e:  # record and continue with the next run
            stage = getattr(e, "stage", "runner")
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "ERROR.txt").write_text(f"{stage}: {str(e).splitlines()[0] if str(e) else type(e).__name__}\n\n"
                                               f"{e}\n\n{traceback.format_exc()}", encoding="utf-8")
            print(f"[{r['run_id']}] FAILED at {stage}: {str(e).splitlines()[0] if str(e) else e}", flush=True)
            failed.append(r["run_id"])
        subprocess.run([sys.executable, str(SCRIPTS_DIR / "aggregate.py"), "--root", str(root)],
                       cwd=PROJECT_ROOT, check=False)

    print(f"\nfinished: {len(runs) - len(failed)}/{len(runs)} ok" + (f"; failed: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

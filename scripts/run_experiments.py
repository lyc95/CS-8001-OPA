"""Run the demonstration-efficiency experiments (docs/implementation_plan.md, section 4.2).

Two phases per run, overlapped across runs:
  training phase   (main thread, GPU):  manifest -> train -> check checkpoints -> parse log -> copy configs -> TRAINED
  evaluation phase (worker thread, CPU): offline held-out error -> closed-loop evals of each eval checkpoint
                                         on the test and select sets -> metrics.json -> DONE -> aggregate
While run k is evaluated, run k+1 trains. Evaluation is pinned to a fixed CPU thread count, so the results
do not depend on the overlap (T3.11).

Resume: DONE -> skip; TRAINED without DONE -> redo the evaluation phase only; otherwise retrain from scratch.
Summary CSVs are never appended here: aggregate.py rebuilds them from the run directories.

Usage:
  python scripts/run_experiments.py --smoke              # tiny end-to-end check -> outputs/smoke_test/
  python scripts/run_experiments.py --dry-run            # print the planned commands only
  python scripts/run_experiments.py [--include-extension] [--only n10_s1] [--serial]
"""
from __future__ import annotations

import argparse
import csv
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from common import (OUTPUTS, PROJECT_ROOT, SCRIPTS_DIR, SMOKE_DIR, disable_power_throttling, episode_lengths,
                    git_state, load_config, now_iso, read_json, run_id, subprocess_env, write_json)
from subsets import holdout_episodes, train_episodes

_PROCS: set[subprocess.Popen] = set()
_PROCS_LOCK = threading.Lock()
_AGG_LOCK = threading.Lock()
_FAILED_LOCK = threading.Lock()


def log(msg: str) -> None:
    print(f"{now_iso()} {msg}", flush=True)


def keep_system_awake() -> None:
    """Stop Windows from sleeping while this (main) thread lives; released automatically on exit."""
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.SetThreadExecutionState.argtypes = [wintypes.DWORD]
    k.SetThreadExecutionState.restype = wintypes.DWORD
    es_continuous, es_system_required = 0x80000000, 0x00000001
    if not k.SetThreadExecutionState(es_continuous | es_system_required):
        log("WARNING: could not prevent system sleep; disable sleep manually for long runs")


def step_id(step: int, total: int) -> str:
    """Checkpoint directory name, as lerobot.common.train_utils.get_step_identifier."""
    return f"{step:0{max(6, len(str(total)))}d}"


# ----------------------------------------------------------------------------- planning

def plan_runs(cfg: dict, smoke: bool, extension: bool, only: str | None) -> list[dict]:
    if smoke:
        runs = [{"n_demos": n, "seed": s} for n, s in cfg["smoke"]["runs"]]
    else:
        core = [{"n_demos": n, "seed": sd} for sd in cfg["train_seeds"] for n in cfg["core_n_demos"]]
        ext = [{"n_demos": n, "seed": sd} for sd in cfg["train_seeds"] for n in cfg["extension_n_demos"]]
        runs = core + (ext if extension else [])   # seed-major: an interruption leaves complete curves
    for r in runs:
        r["run_id"] = run_id(r["n_demos"], r["seed"])
    if only:
        runs = [r for r in runs if r["run_id"] == only]
        if not runs:
            sys.exit(f"--only {only}: no such run in the plan")
    return runs


def run_settings(cfg: dict, smoke: bool) -> dict:
    s = cfg["smoke"] if smoke else {}
    keys = ("steps", "save_freq", "log_freq", "eval_checkpoints", "eval_sets", "eval_batch_size")
    st = {k: s.get(k, cfg[k]) for k in keys}
    saved = set(range(st["save_freq"], st["steps"] + 1, st["save_freq"])) | {st["steps"]}
    if not set(st["eval_checkpoints"]) <= saved or st["steps"] not in st["eval_checkpoints"]:
        sys.exit(f"eval_checkpoints {st['eval_checkpoints']} must be saved checkpoints and include the last step")
    return st


def eval_plan(st: dict) -> list[dict]:
    """Evaluations of one run, last checkpoint first (the primary result is available earliest)."""
    return [{"tag": f"{step_id(step, st['steps'])}_{name}", "step": step, "eval_set": name, **es}
            for step in sorted(st["eval_checkpoints"], reverse=True) for name, es in st["eval_sets"].items()]


def primary_tag(st: dict) -> str:
    return f"{step_id(st['steps'], st['steps'])}_test"


def build_train_command(cfg: dict, st: dict, episodes: list[int], seed: int, run_dir: Path) -> list[str]:
    return [
        sys.executable, str(SCRIPTS_DIR / "lerobot_train_win.py"),
        f"--dataset.repo_id={cfg['dataset_repo_id']}",
        f"--dataset.revision={cfg['dataset_revision']}",
        "--dataset.episodes=[" + ",".join(str(i) for i in episodes) + "]",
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


def build_eval_command(cfg: dict, st: dict, run_dir: Path, ev: dict) -> list[str]:
    ckpt = run_dir / "train" / "checkpoints" / step_id(ev["step"], st["steps"]) / "pretrained_model"
    return [
        sys.executable, str(SCRIPTS_DIR / "lerobot_eval_det.py"), "--num-threads", str(cfg["eval_threads"]),
        f"--policy.path={ckpt}",
        f"--env.type={cfg['env_type']}",
        f"--eval.n_episodes={ev['n_episodes']}",
        f"--eval.batch_size={min(st['eval_batch_size'], ev['n_episodes'])}",
        f"--eval.use_async_envs={str(cfg['eval_use_async_envs']).lower()}",
        f"--seed={ev['seed']}",
        f"--policy.device={cfg['eval_device']}",
        f"--output_dir={run_dir / 'eval' / ev['tag']}",
    ]


# ----------------------------------------------------------------------------- subprocess helpers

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


def run_logged(cmd: list[str], log_path: Path) -> tuple[int, float]:
    """Run a command; full output goes to <name>_raw.log, a progress-bar-free copy to `log_path`.
    Returns (returncode, minutes)."""
    raw = log_path.with_name(log_path.stem + "_raw" + log_path.suffix)
    t0 = time.perf_counter()
    with open(raw, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# {now_iso()}  $ {subprocess.list2cmdline(cmd)}\n")
        f.flush()
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=PROJECT_ROOT, env=subprocess_env())
        with _PROCS_LOCK:
            _PROCS.add(proc)
        try:
            rc = proc.wait()
        finally:
            with _PROCS_LOCK:
                _PROCS.discard(proc)
    minutes = (time.perf_counter() - t0) / 60
    clean_log(raw, log_path)
    return rc, minutes


def kill_children() -> None:
    with _PROCS_LOCK:
        procs = list(_PROCS)
    for p in procs:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True, check=False)
        else:
            p.kill()


def aggregate(root: Path) -> None:
    with _AGG_LOCK:
        subprocess.run([sys.executable, str(SCRIPTS_DIR / "aggregate.py"), "--root", str(root)],
                       cwd=PROJECT_ROOT, check=False)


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


def record_failure(run_dir: Path, e: BaseException) -> str:
    stage = getattr(e, "stage", "runner")
    first = str(e).splitlines()[0] if str(e) else type(e).__name__
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "ERROR.txt").write_text(f"{stage}: {first}\n\n{e}\n\n{traceback.format_exc()}", encoding="utf-8")
    log(f"[{run_dir.name}] FAILED at {stage}: {first}")
    return stage


def clean_eval_outputs(run_dir: Path) -> None:
    """Remove everything the evaluation phase writes, so it can be redone without retraining."""
    if (run_dir / "eval").exists():
        shutil.rmtree(run_dir / "eval")
    for pattern in ("eval_*.log", "offline_val*.log", "val_curve.csv", "metrics.json", "ERROR.txt", "DONE"):
        for p in run_dir.glob(pattern):
            p.unlink()


# ----------------------------------------------------------------------------- phases

def train_phase(cfg: dict, st: dict, r: dict, runs_root: Path, lengths: list[int]) -> None:
    n, seed, rid = r["n_demos"], r["seed"], r["run_id"]
    run_dir = runs_root / rid
    total = len(lengths)
    episodes = train_episodes(cfg, n, seed, total)
    train_cmd = build_train_command(cfg, st, episodes, seed, run_dir)
    evs = eval_plan(st)
    run_dir.mkdir(parents=True)
    write_json(run_dir / "manifest.json", {
        "run_id": rid, "n_demos": n, "n_frames": sum(lengths[i] for i in episodes),
        "train_episodes": episodes, "holdout_episodes": holdout_episodes(cfg, total),
        "train_seed": seed, "subset_rng_seed": seed, **st,
        "eval_seed": st["eval_sets"]["test"]["seed"], "primary_eval": primary_tag(st),
        "evals": [{k: e[k] for k in ("tag", "step", "eval_set", "n_episodes", "seed")} for e in evs],
        "batch_size": cfg["batch_size"], "num_workers": cfg["num_workers"], "eval_threads": cfg["eval_threads"],
        "config_snapshot": cfg,
        "train_command": subprocess.list2cmdline(train_cmd),
        "eval_commands": {e["tag"]: subprocess.list2cmdline(build_eval_command(cfg, st, run_dir, e)) for e in evs},
        "offline_val_command": subprocess.list2cmdline(
            [sys.executable, str(SCRIPTS_DIR / "offline_val.py"), "--run-dir", str(run_dir)]),
        "dataset_repo_id": cfg["dataset_repo_id"], "dataset_revision": cfg["dataset_revision"],
        **git_state(), "lerobot_version": _lerobot_version(), "python": sys.executable,
        "started_at": now_iso(),
    })

    log(f"[{rid}] training ({st['steps']} steps, {n} demos, {sum(lengths[i] for i in episodes)} frames) ...")
    rc, train_min = run_logged(train_cmd, run_dir / "train.log")
    if rc != 0:
        raise RunError("train", f"exit code {rc}\n{tail(run_dir / 'train.log')}")
    ckpt_root = run_dir / "train" / "checkpoints"
    expected = sorted(set(range(st["save_freq"], st["steps"] + 1, st["save_freq"])) | {st["steps"]})
    missing = [s for s in expected if not (ckpt_root / step_id(s, st["steps"]) / "pretrained_model").is_dir()]
    if missing:
        raise RunError("train", f"missing checkpoints {missing}")
    last = step_id(st["steps"], st["steps"])
    copy_configs(ckpt_root / last / "pretrained_model", run_dir / "config")

    rc = subprocess.run([sys.executable, str(SCRIPTS_DIR / "parse_logs.py"), str(run_dir / "train.log"),
                         str(run_dir / "train_curve.csv"), "--log-freq", str(st["log_freq"]),
                         "--steps", str(st["steps"])], cwd=PROJECT_ROOT, check=False).returncode
    if rc != 0:
        raise RunError("parse_logs", "training log could not be parsed or failed validation")

    write_json(run_dir / "TRAINED", {"train_minutes": round(train_min, 3), "trained_at": now_iso(),
                                     "checkpoint_steps": expected,
                                     "checkpoint_size_mb": dir_size_mb(ckpt_root / last)})
    log(f"[{rid}] trained in {train_min:.1f} min")


def eval_phase(cfg: dict, st: dict, run_dir: Path, skip_val: bool) -> None:
    rid = run_dir.name
    trained = read_json(run_dir / "TRAINED")

    # 1. offline held-out error (optional; never fails the run)
    val_ok, val_min = None, None
    val_script = SCRIPTS_DIR / "offline_val.py"
    if cfg["offline_val"]["enabled"] and not skip_val and val_script.exists():
        log(f"[{rid}] offline held-out error ...")
        rc, val_min = run_logged([sys.executable, str(val_script), "--run-dir", str(run_dir)],
                                 run_dir / "offline_val.log")
        val_ok = rc == 0

    # 2. closed-loop evaluations
    evals, eval_minutes = {}, {}
    for ev in eval_plan(st):
        log(f"[{rid}] evaluating {ev['tag']} ({ev['n_episodes']} episodes, env seeds "
            f"{ev['seed']}-{ev['seed'] + ev['n_episodes'] - 1}) ...")
        log_path = run_dir / f"eval_{ev['tag']}.log"
        rc, minutes = run_logged(build_eval_command(cfg, st, run_dir, ev), log_path)
        info_path = run_dir / "eval" / ev["tag"] / "eval_info.json"
        if rc != 0 or not info_path.exists():
            raise RunError("eval", f"{ev['tag']}: exit code {rc}\n{tail(log_path)}")
        ov = read_json(info_path)["overall"]
        if ov["n_episodes"] != ev["n_episodes"]:
            raise RunError("eval", f"{ev['tag']}: {ov['n_episodes']} episodes, expected {ev['n_episodes']}")
        evals[ev["tag"]] = {k: v for k, v in ov.items() if not k.endswith("video_paths")}
        eval_minutes[ev["tag"]] = round(minutes, 3)

    # 3. run-level metrics
    with open(run_dir / "train_curve.csv", encoding="utf-8") as f:
        curve = list(csv.DictReader(f))
    tc_path = run_dir / "config" / "train_config.json"
    tc = read_json(tc_path) if tc_path.exists() else {}
    write_json(run_dir / "metrics.json", {
        "run_id": rid, "status": "ok",
        "train_minutes": trained["train_minutes"], "trained_at": trained["trained_at"],
        "eval_minutes": round(sum(eval_minutes.values()), 3), "eval_minutes_by_tag": eval_minutes,
        "offline_val_minutes": round(val_min, 3) if val_min is not None else None,
        "final_loss": _f(curve[-1].get("loss")), "final_l1_loss": _f(curve[-1].get("l1_loss")),
        "peak_gpu_mem_gb": max((_f(c.get("gpu_mem_gb")) or 0) for c in curve),
        "obs_type": (tc.get("env") or {}).get("obs_type"),
        "checkpoint_steps": trained["checkpoint_steps"],
        "checkpoint_size_mb": trained["checkpoint_size_mb"],
        "offline_val_ok": val_ok,
        "evals": evals,
        "finished_at": now_iso(),
    })
    (run_dir / "DONE").write_text(now_iso() + "\n", encoding="utf-8")
    p = evals[primary_tag(st)]
    log(f"[{rid}] done: {primary_tag(st)} success {p['pc_success']:.1f}%  avg_max_reward "
        f"{p['avg_max_reward']:.3f}  (eval {sum(eval_minutes.values()):.1f} min)")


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


# ----------------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--include-extension", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only")
    ap.add_argument("--serial", action="store_true", help="evaluate each run right after training it")
    ap.add_argument("--skip-offline-val", action="store_true")
    a = ap.parse_args()

    cfg = load_config()
    st = run_settings(cfg, a.smoke)
    root = SMOKE_DIR if a.smoke else OUTPUTS
    runs_root = root / "runs"
    runs = plan_runs(cfg, a.smoke, a.include_extension, a.only)
    lengths = episode_lengths(cfg["dataset_repo_id"], cfg["dataset_revision"])

    if a.dry_run:
        for r in runs:
            run_dir = runs_root / r["run_id"]
            eps = train_episodes(cfg, r["n_demos"], r["seed"], len(lengths))
            print(f"## {r['run_id']}  ({len(eps)} episodes, {sum(lengths[i] for i in eps)} frames)")
            print(subprocess.list2cmdline(build_train_command(cfg, st, eps, r["seed"], run_dir)))
            for ev in eval_plan(st):
                print(subprocess.list2cmdline(build_eval_command(cfg, st, run_dir, ev)))
            print()
        print(f"{len(runs)} runs planned, {len(eval_plan(st))} evaluations each -> {runs_root}")
        return 0

    gs = git_state()
    if not a.smoke and gs["git_dirty"] is not False:
        log(f"WARNING: code is not at a clean commit ({gs}); results will record git_dirty.")

    keep_system_awake()
    if not disable_power_throttling() and sys.platform == "win32":
        log("WARNING: could not opt out of Windows power throttling; runs may be ~1.8x slower")
    parallel = cfg["parallel_eval"] and not a.serial
    failed: list[str] = []

    def evaluate(run_dir: Path) -> None:
        try:
            eval_phase(cfg, st, run_dir, a.skip_offline_val)
        except Exception as e:  # noqa: BLE001  record and continue
            record_failure(run_dir, e)
            with _FAILED_LOCK:
                failed.append(run_dir.name)
        aggregate(root)

    jobs: queue.Queue = queue.Queue()

    def worker() -> None:
        while (run_dir := jobs.get()) is not None:
            evaluate(run_dir)

    def submit(run_dir: Path) -> None:
        if parallel:
            jobs.put(run_dir)
        else:
            evaluate(run_dir)

    thread = threading.Thread(target=worker, name="eval", daemon=True)
    if parallel:
        thread.start()
    log(f"{len(runs)} runs; evaluation {'in parallel with training' if parallel else 'after each training'}")

    try:
        to_train = []
        for r in runs:   # first, re-queue runs that are trained but not evaluated
            run_dir = runs_root / r["run_id"]
            if (run_dir / "DONE").exists():
                log(f"[{r['run_id']}] already done, skipping")
            elif (run_dir / "TRAINED").exists():
                log(f"[{r['run_id']}] trained but not evaluated: redoing the evaluation only")
                clean_eval_outputs(run_dir)
                submit(run_dir)
            else:
                to_train.append(r)
        for r in to_train:
            run_dir = runs_root / r["run_id"]
            if run_dir.exists():
                log(f"[{r['run_id']}] incomplete training found, removing and retraining")
                shutil.rmtree(run_dir)
            try:
                train_phase(cfg, st, r, runs_root, lengths)
            except Exception as e:  # noqa: BLE001  record and continue with the next run
                record_failure(run_dir, e)
                failed.append(r["run_id"])
                aggregate(root)
                continue
            submit(run_dir)
        if parallel:
            jobs.put(None)
            while thread.is_alive():   # join with a timeout so Ctrl+C still works on Windows
                thread.join(1.0)
    except KeyboardInterrupt:
        log("interrupted: stopping all child processes; rerun the same command to resume")
        kill_children()
        raise

    log(f"finished: {len(runs) - len(failed)}/{len(runs)} ok" + (f"; failed: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

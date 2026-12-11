"""Post-hoc supplement (docs/supplement_80k.md): resume the N = 196 runs from 40k to 80k steps and evaluate.

Reads the main runs (outputs/runs/n196_s*) without writing to them; everything goes to
outputs/supplement_80k/runs/n196_s*/ in the same layout as a main run, so offline_val.py and aggregate.py work
unchanged. Resuming is exact (S1: bit-identical to continuous training). Training and evaluation overlap as in
run_experiments.py, and the same resume rules apply (DONE -> skip; TRAINED -> redo evaluation; else retrain).

Usage: python scripts/run_supplement.py [--dry-run] [--only n196_s1]
"""
from __future__ import annotations

import argparse
import queue
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from common import (OUTPUTS, PROJECT_ROOT, SCRIPTS_DIR, disable_power_throttling, git_state, load_config,
                    now_iso, read_json, write_json)
from run_experiments import (_FAILED_LOCK, RunError, aggregate, build_eval_command, clean_eval_outputs,
                             copy_configs, dir_size_mb, eval_phase, eval_plan, keep_system_awake, kill_children,
                             log, record_failure, run_logged, step_id, tail)

N_DEMOS = 196
START, STEPS = 40000, 80000
EVAL_CHECKPOINTS = [60000, 80000]
ROOT = OUTPUTS / "supplement_80k"


def settings(cfg: dict) -> dict:
    return {"steps": STEPS, "save_freq": cfg["save_freq"], "log_freq": cfg["log_freq"],
            "eval_checkpoints": EVAL_CHECKPOINTS, "eval_sets": cfg["eval_sets"],
            "eval_batch_size": cfg["eval_batch_size"]}


def source_checkpoint(rid: str) -> Path:
    return OUTPUTS / "runs" / rid / "train" / "checkpoints" / step_id(START, START) / "pretrained_model"


def train_command(rid: str, run_dir: Path) -> list[str]:
    return [sys.executable, str(SCRIPTS_DIR / "lerobot_train_win.py"), "--resume=true",
            f"--config_path={source_checkpoint(rid) / 'train_config.json'}",
            f"--steps={STEPS}", f"--output_dir={run_dir / 'train'}"]


def train(cfg: dict, st: dict, rid: str, run_dir: Path) -> None:
    main_man = read_json(OUTPUTS / "runs" / rid / "manifest.json")
    cmd = train_command(rid, run_dir)
    evs = eval_plan(st)
    run_dir.mkdir(parents=True)
    keep = ("n_demos", "n_frames", "train_episodes", "holdout_episodes", "train_seed", "subset_rng_seed",
            "batch_size", "num_workers", "config_snapshot", "dataset_repo_id", "dataset_revision")
    write_json(run_dir / "manifest.json", {
        "run_id": rid, **{k: main_man[k] for k in keep}, **st, "eval_threads": cfg["eval_threads"],
        "supplement": "post hoc, docs/supplement_80k.md", "resumed_from": str(source_checkpoint(rid).parent),
        "resumed_from_step": START, "main_run_git_commit": main_man["git_commit"],
        "eval_seed": st["eval_sets"]["test"]["seed"], "primary_eval": f"{step_id(STEPS, STEPS)}_test",
        "evals": [{k: e[k] for k in ("tag", "step", "eval_set", "n_episodes", "seed")} for e in evs],
        "train_command": subprocess.list2cmdline(cmd),
        "eval_commands": {e["tag"]: subprocess.list2cmdline(build_eval_command(cfg, st, run_dir, e)) for e in evs},
        "offline_val_command": subprocess.list2cmdline(
            [sys.executable, str(SCRIPTS_DIR / "offline_val.py"), "--run-dir", str(run_dir)]),
        **git_state(), "lerobot_version": main_man.get("lerobot_version"), "python": sys.executable,
        "started_at": now_iso(),
    })
    log(f"[{rid}] resuming {START} -> {STEPS} steps ...")
    rc, minutes = run_logged(cmd, run_dir / "train.log")
    if rc != 0:
        raise RunError("train", f"exit code {rc}\n{tail(run_dir / 'train.log')}")
    ckpt_root = run_dir / "train" / "checkpoints"
    expected = list(range(START + st["save_freq"], STEPS + 1, st["save_freq"]))
    missing = [s for s in expected if not (ckpt_root / step_id(s, STEPS) / "pretrained_model").is_dir()]
    if missing:
        raise RunError("train", f"missing checkpoints {missing}")
    last = step_id(STEPS, STEPS)
    copy_configs(ckpt_root / last / "pretrained_model", run_dir / "config")
    rc = subprocess.run([sys.executable, str(SCRIPTS_DIR / "parse_logs.py"), str(run_dir / "train.log"),
                         str(run_dir / "train_curve.csv"), "--log-freq", str(st["log_freq"]),
                         "--steps", str(STEPS), "--start-step", str(START)], cwd=PROJECT_ROOT, check=False).returncode
    if rc != 0:
        raise RunError("parse_logs", "training log could not be parsed or failed validation")
    write_json(run_dir / "TRAINED", {"train_minutes": round(minutes, 3), "trained_at": now_iso(),
                                     "checkpoint_steps": expected,
                                     "checkpoint_size_mb": dir_size_mb(ckpt_root / last)})
    log(f"[{rid}] trained in {minutes:.1f} min")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only")
    a = ap.parse_args()
    cfg = load_config()
    st = settings(cfg)
    rids = [f"n{N_DEMOS}_s{s}" for s in cfg["train_seeds"]]
    if a.only:
        rids = [r for r in rids if r == a.only] or sys.exit(f"--only {a.only}: not a supplement run")
    for rid in rids:
        if not source_checkpoint(rid).is_dir():
            sys.exit(f"missing source checkpoint {source_checkpoint(rid)}")
    runs_root = ROOT / "runs"
    if a.dry_run:
        for rid in rids:
            print(subprocess.list2cmdline(train_command(rid, runs_root / rid)))
            for ev in eval_plan(st):
                print(subprocess.list2cmdline(build_eval_command(cfg, st, runs_root / rid, ev)))
        return 0

    keep_system_awake()
    disable_power_throttling()
    failed: list[str] = []
    jobs: queue.Queue = queue.Queue()

    def worker() -> None:
        while (run_dir := jobs.get()) is not None:
            try:
                eval_phase(cfg, st, run_dir, skip_val=False)
            except Exception as e:  # noqa: BLE001
                record_failure(run_dir, e)
                with _FAILED_LOCK:
                    failed.append(run_dir.name)
            aggregate(ROOT)

    thread = threading.Thread(target=worker, name="eval", daemon=True)
    thread.start()
    log(f"supplement: {len(rids)} runs, {START} -> {STEPS} steps, evaluating {EVAL_CHECKPOINTS}")
    try:
        for rid in rids:
            run_dir = runs_root / rid
            if (run_dir / "DONE").exists():
                log(f"[{rid}] already done, skipping")
                continue
            if (run_dir / "TRAINED").exists():
                log(f"[{rid}] trained but not evaluated: redoing the evaluation only")
                clean_eval_outputs(run_dir)
                jobs.put(run_dir)
                continue
            if run_dir.exists():
                log(f"[{rid}] incomplete training found, removing and retraining")
                shutil.rmtree(run_dir)
            try:
                train(cfg, st, rid, run_dir)
            except Exception as e:  # noqa: BLE001
                record_failure(run_dir, e)
                failed.append(rid)
                continue
            jobs.put(run_dir)
        jobs.put(None)
        while thread.is_alive():
            thread.join(1.0)
    except KeyboardInterrupt:
        log("interrupted: stopping all child processes; rerun the same command to resume")
        kill_children()
        raise
    log(f"finished: {len(rids) - len(failed)}/{len(rids)} ok" + (f"; failed: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

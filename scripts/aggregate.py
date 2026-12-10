"""Rebuild all summary tables from the run directories (idempotent; overwrites, never appends).

Reads <root>/runs/*/ and writes:
  <root>/results.csv       one row per run (completed or failed)
  <root>/episodes.csv      one row per run x evaluation episode
  <root>/train_curves.csv  all train_curve.csv files stacked
  <root>/val_curves.csv    all val_curve.csv files stacked (if any)

Run directories without DONE or ERROR.txt are in progress and skipped.
Usage: python scripts/aggregate.py [--root outputs]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from common import OUTPUTS, read_json

RESULT_COLS = [
    "run_id", "n_demos", "n_frames", "train_seed", "eval_seed", "steps", "batch_size", "epochs_equiv",
    "n_action_steps", "eval_episodes", "n_success", "pc_success", "pc_success_ci95_lo", "pc_success_ci95_hi",
    "avg_max_reward", "avg_sum_reward", "final_loss", "final_l1_loss", "val_l1_final", "val_l1_best_step",
    "peak_gpu_mem_gb", "train_minutes", "eval_minutes", "checkpoint_size_mb", "obs_type",
    "lerobot_version", "git_commit", "git_dirty", "finished_at", "status", "error",
]
EPISODE_COLS = ["run_id", "n_demos", "train_seed", "episode_ix", "env_seed", "success", "max_reward",
                "sum_reward", "outcome_bin", "video_path"]


def outcome_bin(success: bool, max_reward: float) -> str:
    if success:
        return "success"
    if max_reward < 0.1:
        return "none"
    if max_reward < 0.5:
        return "partial"
    return "close"


def episode_lists(eval_info: dict) -> tuple[list, list, list]:
    """Per-episode sum/max rewards and successes from eval_info.json (single PushT task)."""
    tasks = eval_info.get("per_task") or []
    if len(tasks) != 1:
        raise ValueError(f"expected exactly one task in eval_info, found {len(tasks)}")
    t = tasks[0]
    m = t.get("metrics", t)
    return list(m["sum_rewards"]), list(m["max_rewards"]), list(m["successes"])


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], cols: list[str] | None = None) -> None:
    if cols is None:
        cols = []
        for r in rows:
            cols += [k for k in r if k not in cols]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})


def sort_key(run_dir: Path):
    man = run_dir / "manifest.json"
    if man.exists():
        m = read_json(man)
        return (m.get("train_seed", 0), m.get("n_demos", 0))
    return (0, 0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(OUTPUTS))
    root = Path(ap.parse_args().root)
    runs_root = root / "runs"
    run_dirs = sorted((d for d in runs_root.glob("*") if d.is_dir()), key=sort_key) if runs_root.exists() else []

    results, episodes, train_curves, val_curves = [], [], [], []
    for d in run_dirs:
        done, err = (d / "DONE").exists(), (d / "ERROR.txt").exists()
        if not (done or err) or not (d / "manifest.json").exists():
            continue
        man = read_json(d / "manifest.json")
        base = {"run_id": man["run_id"], "n_demos": man["n_demos"], "train_seed": man["train_seed"]}
        row = {
            **base, "n_frames": man["n_frames"], "eval_seed": man["eval_seed"], "steps": man["steps"],
            "batch_size": man["batch_size"],
            "epochs_equiv": round(man["steps"] * man["batch_size"] / man["n_frames"], 3),
            "n_action_steps": man["config_snapshot"]["policy_overrides"].get("n_action_steps"),
            "lerobot_version": man.get("lerobot_version"), "git_commit": man.get("git_commit"),
            "git_dirty": man.get("git_dirty"),
        }
        if err and not done:
            row["status"] = "failed"
            row["error"] = (d / "ERROR.txt").read_text(encoding="utf-8").splitlines()[0]
            results.append(row)
            continue

        met = read_json(d / "metrics.json")
        ov = met["eval_overall"]
        ci = ov.get("pc_success_ci95") or ["", ""]
        val = read_csv(d / "val_curve.csv")
        best = min(val, key=lambda v: float(v["val_l1"])) if val else None
        row.update({
            "eval_episodes": ov["n_episodes"], "n_success": ov["n_success"], "pc_success": ov["pc_success"],
            "pc_success_ci95_lo": ci[0], "pc_success_ci95_hi": ci[1],
            "avg_max_reward": ov["avg_max_reward"], "avg_sum_reward": ov["avg_sum_reward"],
            "final_loss": met.get("final_loss"), "final_l1_loss": met.get("final_l1_loss"),
            "val_l1_final": val[-1]["val_l1"] if val else "", "val_l1_best_step": best["step"] if best else "",
            "peak_gpu_mem_gb": met.get("peak_gpu_mem_gb"), "train_minutes": met.get("train_minutes"),
            "eval_minutes": met.get("eval_minutes"), "checkpoint_size_mb": met.get("checkpoint_size_mb"),
            "obs_type": met.get("obs_type"), "finished_at": met.get("finished_at"), "status": "ok", "error": "",
        })
        results.append(row)

        info = read_json(d / "eval" / "eval_info.json")
        sums, maxs, succ = episode_lists(info)
        videos = info["overall"].get("video_paths") or []
        for i, (s, m, ok) in enumerate(zip(sums, maxs, succ, strict=True)):
            vp = ""
            if i < len(videos):
                try:
                    vp = Path(videos[i]).resolve().relative_to(root.resolve()).as_posix()
                except ValueError:
                    vp = videos[i]
            episodes.append({**base, "episode_ix": i, "env_seed": man["eval_seed"] + i, "success": int(bool(ok)),
                             "max_reward": m, "sum_reward": s, "outcome_bin": outcome_bin(bool(ok), float(m)),
                             "video_path": vp})
        train_curves += [{**base, **r} for r in read_csv(d / "train_curve.csv")]
        val_curves += [{**base, **r} for r in val]

    root.mkdir(parents=True, exist_ok=True)
    write_csv(root / "results.csv", results, RESULT_COLS)
    write_csv(root / "episodes.csv", episodes, EPISODE_COLS)
    write_csv(root / "train_curves.csv", train_curves)
    if val_curves:
        write_csv(root / "val_curves.csv", val_curves)
    n_ok = sum(r["status"] == "ok" for r in results)
    print(f"aggregate: {n_ok} ok, {len(results) - n_ok} failed, {len(episodes)} episode rows -> {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

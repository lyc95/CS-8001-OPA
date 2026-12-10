"""Verify the nested first-N training subsets and the held-out set -> outputs/subset_info.csv (T2.1-T2.4, T2.7).

Loads each subset through LeRobotDataset(episodes=...), exactly as training does,
and checks episode count, episode indices, frame count, nesting and disjointness
from the held-out episodes. Exits non-zero on any failure.
"""
from __future__ import annotations

import csv
import sys

from common import OUTPUTS, episode_lengths, load_config


def main() -> int:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    cfg = load_config()
    repo, rev = cfg["dataset_repo_id"], cfg["dataset_revision"]
    lengths = episode_lengths(repo, rev)
    total = len(lengths)
    holdout = list(cfg["holdout_episodes"])
    all_n = sorted(set(cfg["core_n_demos"]) | set(cfg["extension_n_demos"]))
    steps, bs = cfg["steps"], cfg["batch_size"]

    failures: list[str] = []
    rows = []
    prev: set[int] = set()
    print(f"dataset: {total} episodes, {sum(lengths)} frames")
    for n in all_n:
        if n > total:
            failures.append(f"N={n} exceeds dataset size {total}")
            continue
        ds = LeRobotDataset(repo, revision=rev, episodes=list(range(n)))
        ep_ids = sorted({int(e) for e in ds.hf_dataset["episode_index"]})
        expected = list(range(n))
        n_frames = len(ds)
        exp_frames = sum(lengths[:n])
        ok_ids = ep_ids == expected
        ok_frames = n_frames == exp_frames
        nested = prev.issubset(set(ep_ids))
        disjoint = not (set(ep_ids) & set(holdout))
        for cond, msg in [(ds.num_episodes == n, "num_episodes"), (ok_ids, "episode ids"),
                          (ok_frames, f"frames {n_frames} != {exp_frames}"),
                          (nested, "nesting"), (disjoint, "overlaps holdout")]:
            if not cond:
                failures.append(f"N={n}: {msg}")
        prev = set(ep_ids)
        rows.append({
            "n_demos": n, "episode_first": ep_ids[0], "episode_last": ep_ids[-1],
            "n_frames": n_frames, "mean_episode_len": round(n_frames / n, 2),
            "epochs_equiv": round(steps * bs / n_frames, 2),
            "disjoint_from_holdout": disjoint,
        })
        print(f"N={n:>3}: episodes {ep_ids[0]}..{ep_ids[-1]} frames {n_frames} "
              f"epochs@{steps} {steps * bs / n_frames:.1f}  ids_ok={ok_ids} nested={nested} disjoint={disjoint}")

    if max(holdout) >= total:
        failures.append("holdout episode index out of range")
    h_frames = sum(lengths[i] for i in holdout)
    rows.append({"n_demos": "holdout", "episode_first": holdout[0], "episode_last": holdout[-1],
                 "n_frames": h_frames, "mean_episode_len": round(h_frames / len(holdout), 2),
                 "epochs_equiv": "", "disjoint_from_holdout": ""})
    print(f"holdout: episodes {holdout[0]}..{holdout[-1]} frames {h_frames}")

    OUTPUTS.mkdir(exist_ok=True)
    # Per-episode lengths: lets the report compare the first-N subsets with the whole dataset.
    with open(OUTPUTS / "dataset_episodes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["episode_index", "length", "is_holdout", "smallest_n_containing"])
        for i, ln in enumerate(lengths):
            w.writerow([i, ln, int(i in holdout), next((n for n in all_n if i < n), "")])
    with open(OUTPUTS / "subset_info.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    if failures:
        print("FAILED:\n  " + "\n  ".join(failures))
        return 1
    print("ALL SUBSET CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())

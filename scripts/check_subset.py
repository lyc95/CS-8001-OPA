"""Verify the held-out set and the per-seed random training subsets (T2.1-T2.4, T2.7).

Loads every (N, seed) subset through LeRobotDataset(episodes=...), exactly as training does, and checks:
episode count and indices, frame count, nesting within a seed, that seeds draw different subsets,
disjointness from the held-out set, and that the subsets are reproducible.
Writes outputs/subset_info.csv and outputs/dataset_episodes.csv. Exits non-zero on any failure.
"""
from __future__ import annotations

import csv
import itertools
import sys

from common import OUTPUTS, episode_lengths, load_config
from subsets import holdout_episodes, permutation, train_episodes, train_pool


def main() -> int:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    cfg = load_config()
    repo, rev = cfg["dataset_repo_id"], cfg["dataset_revision"]
    lengths = episode_lengths(repo, rev)
    total = len(lengths)
    holdout = holdout_episodes(cfg, total)
    pool = train_pool(cfg, total)
    seeds = list(cfg["train_seeds"])
    all_n = sorted(set(cfg["core_n_demos"]) | set(cfg["extension_n_demos"]))
    steps, bs = cfg["steps"], cfg["batch_size"]
    print(f"dataset: {total} episodes, {sum(lengths)} frames; holdout {holdout}; pool {len(pool)}")

    failures: list[str] = []
    if permutation(cfg, 1, total) != permutation(cfg, 1, total) or holdout != holdout_episodes(cfg, total):
        failures.append("subsets are not reproducible")
    if len(holdout) != cfg["holdout"]["n_episodes"] or len(set(holdout)) != len(holdout):
        failures.append("holdout size")

    rows, subsets = [], {}
    for seed in seeds:
        prev: set[int] = set()
        for n in all_n:
            if n > len(pool):
                failures.append(f"N={n} exceeds the training pool ({len(pool)})")
                continue
            expected = train_episodes(cfg, n, seed, total)
            ds = LeRobotDataset(repo, revision=rev, episodes=expected)
            ep_ids = sorted({int(e) for e in ds.hf_dataset["episode_index"]})
            n_frames, exp_frames = len(ds), sum(lengths[i] for i in expected)
            nested, disjoint = prev <= set(ep_ids), not (set(ep_ids) & set(holdout))
            for cond, msg in [(ds.num_episodes == n, "num_episodes"), (ep_ids == expected, "episode ids"),
                              (n_frames == exp_frames, f"frames {n_frames} != {exp_frames}"),
                              (nested, "not nested in the previous N"), (disjoint, "overlaps holdout")]:
                if not cond:
                    failures.append(f"N={n} s={seed}: {msg}")
            subsets[(n, seed)] = set(ep_ids)
            prev = set(ep_ids)
            rows.append({"n_demos": n, "train_seed": seed, "n_episodes": len(ep_ids), "n_frames": n_frames,
                         "mean_episode_len": round(n_frames / n, 2), "epochs_equiv": round(steps * bs / n_frames, 2),
                         "disjoint_from_holdout": disjoint, "nested_in_next_n": ""})
            print(f"N={n:>3} s={seed}: frames {n_frames:>5}  epochs@{steps} {steps * bs / n_frames:6.1f}  "
                  f"ids_ok={ep_ids == expected} nested={nested} disjoint={disjoint}")
    for r in rows:   # filled once all subsets are known
        nxt = [m for m in all_n if m > r["n_demos"] and (m, r["train_seed"]) in subsets]
        if nxt:
            r["nested_in_next_n"] = subsets[(r["n_demos"], r["train_seed"])] <= subsets[(nxt[0], r["train_seed"])]

    print("pairwise overlap between seeds (episodes shared):")
    for n in all_n:
        if n > len(pool):
            continue
        ov = {f"s{a}&s{b}": len(subsets[(n, a)] & subsets[(n, b)]) for a, b in itertools.combinations(seeds, 2)}
        print(f"  N={n:>3}: {ov}")
        if n < len(pool) and any(subsets[(n, a)] == subsets[(n, b)] for a, b in itertools.combinations(seeds, 2)):
            failures.append(f"N={n}: two seeds drew the same subset")

    h_frames = sum(lengths[i] for i in holdout)
    rows.append({"n_demos": "holdout", "train_seed": "", "n_episodes": len(holdout), "n_frames": h_frames,
                 "mean_episode_len": round(h_frames / len(holdout), 2), "epochs_equiv": "",
                 "disjoint_from_holdout": "", "nested_in_next_n": ""})
    print(f"holdout: {len(holdout)} episodes, {h_frames} frames")

    OUTPUTS.mkdir(exist_ok=True)
    pos = {s: {e: i for i, e in enumerate(permutation(cfg, s, total))} for s in seeds}
    with open(OUTPUTS / "dataset_episodes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["episode_index", "length", "is_holdout", *[f"perm_pos_s{s}" for s in seeds]])
        for i, ln in enumerate(lengths):
            w.writerow([i, ln, int(i in holdout), *[pos[s].get(i, "") for s in seeds]])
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

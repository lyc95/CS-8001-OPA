"""The single definition of the held-out set and the per-seed training subsets.

- Held-out set: `holdout.n_episodes` episodes drawn once from all episodes with
  numpy.random.default_rng(holdout.rng_seed); never used for training.
- Training pool: every other episode.
- For train seed s: perm_s = numpy.random.default_rng(s).permutation(pool);
  the (N, s) training subset is perm_s[:N]. Nested within a seed, different across seeds.

Every other script (run_experiments, check_subset, offline_val via manifest.json) uses these functions.
"""
from __future__ import annotations

import numpy as np


def holdout_episodes(cfg: dict, total: int) -> list[int]:
    h = cfg["holdout"]
    rng = np.random.default_rng(h["rng_seed"])
    return sorted(int(i) for i in rng.choice(total, size=h["n_episodes"], replace=False))


def train_pool(cfg: dict, total: int) -> list[int]:
    held = set(holdout_episodes(cfg, total))
    return [i for i in range(total) if i not in held]


def permutation(cfg: dict, seed: int, total: int) -> list[int]:
    pool = np.array(train_pool(cfg, total))
    return [int(i) for i in np.random.default_rng(seed).permutation(pool)]


def train_episodes(cfg: dict, n: int, seed: int, total: int) -> list[int]:
    """Sorted episode indices of the (n, seed) training subset."""
    perm = permutation(cfg, seed, total)
    if n > len(perm):
        raise ValueError(f"N={n} exceeds the training pool ({len(perm)} episodes)")
    return sorted(perm[:n])

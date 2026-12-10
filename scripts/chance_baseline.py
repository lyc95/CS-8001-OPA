"""Chance-level baselines on the exact evaluation start states (T4.6).

Episode i is reset with env seed eval_seed + i, matching lerobot-eval
(lerobot_eval.py: seeds = range(start_seed + batch_ix * num_envs, ...)).
Policies: "random" (uniform action) and "stay" (target = current agent position).
Outputs: outputs/chance_baseline.csv, outputs/chance_baseline_episodes.csv
"""
from __future__ import annotations

import csv

import gymnasium as gym
import gym_pusht  # noqa: F401  (registers the env)
import numpy as np

from common import OUTPUTS, load_config


def initial_reward(env, seed: int) -> float:
    """Reward of the start state: one 'stay' step right after reset."""
    obs, _ = env.reset(seed=seed)
    _, r, _, _, _ = env.step(obs["agent_pos"].astype(np.float32))
    return float(r)


def rollout(env, policy: str, seed: int) -> tuple[bool, float, float]:
    obs, _ = env.reset(seed=seed)
    success, max_r, sum_r = False, 0.0, 0.0
    while True:
        a = env.action_space.sample() if policy == "random" else obs["agent_pos"].astype(np.float32)
        obs, r, term, trunc, info = env.step(a)
        max_r, sum_r = max(max_r, float(r)), sum_r + float(r)
        success = success or bool(info.get("is_success", False))
        if term or trunc:
            return success, max_r, sum_r


def main() -> None:
    cfg = load_config()
    test = cfg["eval_sets"]["test"]          # same start states as the reported results
    n_ep, seed0 = test["n_episodes"], test["seed"]
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos")
    env.action_space.seed(seed0)
    init = [initial_reward(env, seed0 + i) for i in range(n_ep)]

    ep_rows, summary = [], []
    for policy in ("random", "stay"):
        res = [rollout(env, policy, seed0 + i) for i in range(n_ep)]
        for i, (s, m, t) in enumerate(res):
            ep_rows.append({"policy": policy, "episode_ix": i, "env_seed": seed0 + i, "success": int(s),
                            "max_reward": m, "sum_reward": t, "initial_reward": init[i]})
        summary.append({"policy": policy, "n_episodes": n_ep,
                        "pc_success": 100 * np.mean([r[0] for r in res]),
                        "avg_max_reward": float(np.mean([r[1] for r in res])),
                        "avg_sum_reward": float(np.mean([r[2] for r in res]))})
    env.close()

    OUTPUTS.mkdir(exist_ok=True)
    for name, rows in (("chance_baseline.csv", summary), ("chance_baseline_episodes.csv", ep_rows)):
        with open(OUTPUTS / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    for s in summary:
        print(f"{s['policy']:6s} success {s['pc_success']:.1f}%  avg_max_reward {s['avg_max_reward']:.4f}")
    print(f"initial reward: mean {np.mean(init):.4f}, max {np.max(init):.4f}")


if __name__ == "__main__":
    main()

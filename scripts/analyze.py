"""Statistical analysis exactly as pre-registered (docs/preregistration.md, sections 4-5).

Reads the tables written by aggregate.py (plus the chance baselines) and writes:
  <root>/summary.csv, <root>/summary.tex   one row per N
  <root>/report_numbers.json              every number the report quotes, with its method; key "hypotheses"
                                          holds the H1-H4 decisions
  <root>/analysis/*.csv                   small derived tables read by plot_results.py
                                          (efficiency fit, thresholds, steps, outcomes, start states, E2 pairs)

Primary data: 40k checkpoint ("final step"), test set, 200 episodes per run.
Usage: python scripts/analyze.py [--root outputs] [--bootstrap-seed 0] [--n-boot 10000] [--n-boot-fit 2000]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import OUTPUTS

THRESHOLDS = [0.70, 0.80, 0.90, 0.95]   # E4; 0.95 = LeRobot's own success flag
H1_PAIRS = [(10, 50), (10, 100)]


# ----------------------------------------------------------------------------- statistics helpers

def hier_boot(mat: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Hierarchical bootstrap of the grand mean: resample seeds (rows), then episodes within each seed."""
    s, e = mat.shape
    si = rng.integers(0, s, size=(n_boot, s))
    ei = rng.integers(0, e, size=(n_boot, s, e))
    return mat[si[:, :, None], ei].mean(axis=(1, 2))


def paired_boot(d: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap over start states of the mean paired difference d (one value per start state)."""
    return d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)


def ci(samples: np.ndarray) -> list[float]:
    return [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))]


def wilson(k: int, n: int, z: float = 1.959964) -> list[float]:
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [100 * (c - h), 100 * (c + h)]


def spearman(x, y) -> tuple[float, float, int]:
    from scipy.stats import spearmanr
    r = spearmanr(x, y)
    return float(r.statistic), float(r.pvalue), len(x)


# ----------------------------------------------------------------------------- E3: logistic efficiency fit

def _nll(theta, log_n, y, m):
    a = 1 / (1 + np.exp(-theta[0]))
    k = np.exp(theta[1])
    p = np.clip(a / (1 + np.exp(-k * (log_n - theta[2]))), 1e-9, 1 - 1e-9)
    return -np.sum(y * np.log(p) + (m - y) * np.log(1 - p))


def fit_logistic(log_n, y, m, starts=None):
    """MLE of p(N) = A / (1 + exp(-k (log N - log N50))). Returns (A, k, logN50, converged) or None."""
    from scipy.optimize import minimize
    if starts is None:
        starts = [(a, kk, ln) for a in (-1.0, 1.0, 3.0) for kk in (0.0, 1.0) for ln in (math.log(30), math.log(150), math.log(600))]
    best = None
    for s in starts:
        r = minimize(_nll, np.array(s, float), args=(log_n, y, m), method="Nelder-Mead",
                     options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 4000})
        if best is None or r.fun < best.fun:
            best = r
    if best is None or not best.success or not np.all(np.isfinite(best.x)):
        return None
    return 1 / (1 + math.exp(-best.x[0])), math.exp(best.x[1]), float(best.x[2]), best.x


# ----------------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(OUTPUTS))
    ap.add_argument("--bootstrap-seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--n-boot-fit", type=int, default=2000)
    a = ap.parse_args()
    root = Path(a.root)
    rng = np.random.default_rng(a.bootstrap_seed)

    res = pd.read_csv(root / "results.csv")
    res = res[res["status"] == "ok"]
    cp = pd.read_csv(root / "checkpoint_results.csv")
    ep = pd.read_csv(root / "episodes.csv")
    val = pd.read_csv(root / "val_curves.csv") if (root / "val_curves.csv").exists() else pd.DataFrame()
    chance = pd.read_csv(root / "chance_baseline.csv")
    chance_ep = pd.read_csv(root / "chance_baseline_episodes.csv")
    final_step = int(res["steps"].max())
    if res["steps"].nunique() != 1:
        sys.exit("runs differ in training steps")
    ns = sorted(res["n_demos"].unique().tolist())
    chance_reward = float(chance["avg_max_reward"].max())
    chance_success = float(chance["pc_success"].max())

    test = ep[(ep["eval_set"] == "test")]
    prim = test[test["step"] == final_step]

    def mat(df: pd.DataFrame, n: int, col: str) -> np.ndarray:
        """seeds x start states matrix for one N (rows sorted by seed, columns by env seed)."""
        p = df[df["n_demos"] == n].pivot(index="train_seed", columns="env_seed", values=col).sort_index()
        if p.isna().any().any():
            sys.exit(f"N={n}: runs do not share the same start states")
        return p.sort_index(axis=1).to_numpy(float)

    env_sets = {tuple(sorted(g["env_seed"])) for _, g in prim.groupby("run_id")}
    if len(env_sets) != 1:
        sys.exit("runs were not evaluated on the same test start states")
    n_ep = len(next(iter(env_sets)))

    out: dict = {"meta": {"value": {"runs_ok": int(len(res)), "n_values": ns, "final_step": final_step,
                                    "test_episodes_per_run": n_ep, "bootstrap_seed": a.bootstrap_seed,
                                    "n_boot": a.n_boot, "n_boot_fit": a.n_boot_fit,
                                    "git_commits": sorted(res["git_commit"].astype(str).unique().tolist()),
                                    "any_git_dirty": bool(res["git_dirty"].astype(str).str.lower().eq("true").any())},
                          "method": "inputs of this analysis"}}

    def put(key, value, method, unit=None, ci95=None, **extra):
        d = {"value": value, "method": method}
        if unit:
            d["unit"] = unit
        if ci95 is not None:
            d["ci95"] = ci95
        d.update(extra)
        out[key] = d

    put("chance_reward_random", float(chance.set_index("policy").loc["random", "avg_max_reward"]),
        "random actions on the 200 test start states")
    put("chance_reward_stay", float(chance.set_index("policy").loc["stay", "avg_max_reward"]),
        "agent stays still on the 200 test start states")
    put("chance_success_max", chance_success, "max success of the two chance baselines", unit="%")

    # ---------------- 5.1 primary result per N
    rows, success_mats, reward_mats = [], {}, {}
    for n in ns:
        r = res[res["n_demos"] == n]
        sm, rm = mat(prim, n, "success"), mat(prim, n, "max_reward")
        success_mats[n], reward_mats[n] = sm, rm
        per_seed_s, per_seed_r = 100 * sm.mean(axis=1), rm.mean(axis=1)
        bs, br = 100 * hier_boot(sm, a.n_boot, rng), hier_boot(rm, a.n_boot, rng)
        k, tot = int(sm.sum()), sm.size
        cpn = cp[cp["n_demos"] == n]
        row = {
            "n_demos": n, "n_seeds": len(r), "n_frames_mean": r["n_frames"].mean(),
            "epochs_equiv_mean": r["epochs_equiv"].mean(),
            "success_mean": per_seed_s.mean(), "success_std": per_seed_s.std(ddof=1) if len(r) > 1 else float("nan"),
            "success_ci95_lo": ci(bs)[0], "success_ci95_hi": ci(bs)[1],
            "success_pooled_wilson_lo": wilson(k, tot)[0], "success_pooled_wilson_hi": wilson(k, tot)[1],
            "reward_mean": per_seed_r.mean(), "reward_std": per_seed_r.std(ddof=1) if len(r) > 1 else float("nan"),
            "reward_ci95_lo": ci(br)[0], "reward_ci95_hi": ci(br)[1],
        }
        row["above_chance"] = bool(row["reward_mean"] - row["reward_std"] > chance_reward)
        for step in sorted(cp["step"].unique()):
            if step != final_step:
                v = cpn[(cpn["step"] == step) & (cpn["eval_set"] == "test")]["pc_success"]
                row[f"success_{step // 1000}k_mean"] = v.mean()
        row["success_best_mean"] = r["pc_success_best"].mean()
        row["val_l1_final_mean"] = r["val_l1_final"].mean()
        row["train_minutes_mean"] = r["train_minutes"].mean()
        rows.append(row)
        put(f"success_mean_n{n}", row["success_mean"], f"mean over {len(r)} seeds of the test success rate "
            f"({n_ep} episodes each) at step {final_step}", unit="%", ci95=[row["success_ci95_lo"], row["success_ci95_hi"]],
            std=row["success_std"], per_seed=per_seed_s.tolist())
        put(f"reward_mean_n{n}", row["reward_mean"], "mean over seeds of avg_max_reward; CI: hierarchical bootstrap",
            ci95=[row["reward_ci95_lo"], row["reward_ci95_hi"]], std=row["reward_std"], per_seed=per_seed_r.tolist())
        put(f"success_pooled_wilson_n{n}", 100 * k / tot, f"pooled {tot} episodes, Wilson 95% interval "
            "(ignores seed-to-seed variance)", unit="%", ci95=wilson(k, tot))
    summary = pd.DataFrame(rows)

    # ---------------- 5.2 paired comparisons (adjacent N and the H1 pairs)
    pairs = sorted(set(zip(ns[:-1], ns[1:])) | {p for p in H1_PAIRS if p[0] in ns and p[1] in ns})
    for lo, hi in pairs:
        for metric, mats, scale, unit in (("success", success_mats, 100, "percentage points"),
                                          ("reward", reward_mats, 1, None)):
            d = scale * (mats[hi].mean(axis=0) - mats[lo].mean(axis=0))
            b = paired_boot(d, a.n_boot, rng)
            put(f"delta_{metric}_n{hi}_vs_n{lo}", float(d.mean()),
                f"paired bootstrap over {len(d)} start states (each averaged over seeds)", unit=unit, ci95=ci(b),
                hypothesis="H1" if (lo, hi) in H1_PAIRS and metric == "success" else None)

    # "flattening" (5.2): CI includes 0 and point estimate < 5 points
    for lo, hi in zip(ns[:-1], ns[1:]):
        dd = out[f"delta_success_n{hi}_vs_n{lo}"]
        put(f"flat_n{lo}_to_n{hi}", bool(dd["ci95"][0] <= 0 <= dd["ci95"][1] and dd["value"] < 5),
            "pre-registered flattening rule: 95% CI of the paired difference includes 0 and estimate < 5 points")

    # ---------------- seed-aware comparison (exploratory, added after review; NOT pre-registered)
    # The 5.2 intervals condition on the three trained models (evaluation noise only). Subsets are nested within a
    # seed, so seed s at N_lo and seed s at N_hi form a natural pair: report the per-seed differences, how many are
    # positive, and a hierarchical paired bootstrap (resample seeds, then start states). Separate RNG, so every
    # pre-registered number above and below is unchanged.
    rng_sa = np.random.default_rng([a.bootstrap_seed, 5])
    for lo, hi in pairs:
        for metric, mats, scale, unit in (("success", success_mats, 100, "percentage points"),
                                          ("reward", reward_mats, 1, None)):
            dm = scale * (mats[hi] - mats[lo])           # seeds x start states, rows paired by seed
            per_seed = dm.mean(axis=1)
            put(f"seedaware_delta_{metric}_n{hi}_vs_n{lo}", float(dm.mean()),
                "exploratory, post hoc (review): per-seed paired differences (seed s at both N); CI: hierarchical "
                "paired bootstrap resampling seeds, then start states", unit=unit,
                ci95=ci(hier_boot(dm, a.n_boot, rng_sa)), per_seed=per_seed.tolist(),
                n_seeds_positive=int((per_seed > 0).sum()), n_seeds=int(len(per_seed)))

    # ---------------- seed variance (H2)
    n_lo, n_hi = min(ns), max(ns)
    s_lo, s_hi = summary.set_index("n_demos").loc[n_lo], summary.set_index("n_demos").loc[n_hi]
    for metric in ("success", "reward"):
        sd_hi = s_hi[f"{metric}_std"]
        put(f"seed_std_ratio_{metric}_n{n_lo}_over_n{n_hi}",
            float(s_lo[f"{metric}_std"] / sd_hi) if sd_hi > 0 else None,
            f"sample std over seeds at N={n_lo} divided by that at N={n_hi}")

    # ---------------- 5.3 best checkpoint (reference only)
    for n in ns:
        r = res[res["n_demos"] == n]
        put(f"success_best_ckpt_mean_n{n}", float(r["pc_success_best"].mean()),
            "test success at the checkpoint chosen on the selection set (upper reference, not the primary result)",
            unit="%", best_steps=r["best_step"].astype(int).tolist())

    # ---------------- E1: success vs training step
    steps_rows = []
    for n in ns:
        cpn = cp[(cp["n_demos"] == n) & (cp["eval_set"] == "test")]
        for step, g in cpn.groupby("step"):
            steps_rows.append({"n_demos": n, "step": int(step), "success_mean": g["pc_success"].mean(),
                               "success_std": g["pc_success"].std(ddof=1), "reward_mean": g["avg_max_reward"].mean(),
                               "reward_std": g["avg_max_reward"].std(ddof=1), "n_seeds": len(g)})
        for step in sorted(test["step"].unique()):
            if step == final_step:
                continue
            m_step = mat(test[test["step"] == step], n, "success")
            d = 100 * (m_step.mean(axis=0) - success_mats[n].mean(axis=0))
            put(f"E1_delta_success_n{n}_step{step // 1000}k_vs_final", float(d.mean()),
                "exploratory (E1): paired bootstrap over start states", unit="percentage points",
                ci95=ci(paired_boot(d, a.n_boot, rng)))

    # ---------------- E2: offline error vs closed-loop success
    if not val.empty:
        m = cp[cp["eval_set"] == "test"].merge(val[["run_id", "step", "val_l1"]], on=["run_id", "step"])
        e2 = m[["run_id", "n_demos", "train_seed", "step", "val_l1", "pc_success", "avg_max_reward"]]
        for col in ("pc_success", "avg_max_reward"):
            rho, p, k = spearman(e2["val_l1"], e2[col])
            put(f"E2_spearman_val_l1_vs_{col}", rho, f"exploratory (E2): Spearman over {k} run x checkpoint pairs "
                "(checkpoints of one run are not independent)", p_value=p, n=k)
    else:
        e2 = pd.DataFrame()

    # ---------------- E3: data-efficiency fit
    eff_rows, e3 = [], {}
    log_n = np.log(np.repeat(ns, [success_mats[n].shape[0] for n in ns]).astype(float))
    y = np.concatenate([success_mats[n].sum(axis=1) for n in ns])
    m_ = np.concatenate([np.full(success_mats[n].shape[0], success_mats[n].shape[1]) for n in ns]).astype(float)
    top_success = summary.set_index("n_demos").loc[n_hi, "success_mean"]
    fit = fit_logistic(log_n, y, m_) if top_success >= 10 else None
    note = f"only {len(ns)} values of N" if len(ns) <= 3 else ""
    if top_success < 10:
        e3 = {"reported": False, "reason": f"success at the largest N is {top_success:.1f}% < 10% (pre-registered rule)"}
    elif fit is None:
        e3 = {"reported": False, "reason": "fit did not converge (pre-registered rule)"}
    else:
        A, k, ln50, x0 = fit
        boots = []
        for _ in range(a.n_boot_fit):
            yb = []
            for n in ns:
                sm = success_mats[n]
                s, e = sm.shape
                rs = rng.integers(0, s, size=s)
                yb.append(np.array([sm[i][rng.integers(0, e, size=e)].sum() for i in rs]))
            fb = fit_logistic(log_n, np.concatenate(yb), m_, starts=[tuple(x0)])
            if fb is not None:
                boots.append(fb[:3])
        boots = np.array(boots)
        n50, n90 = math.exp(ln50), math.exp(ln50) * 9 ** (1 / k)
        b50, b90 = np.exp(boots[:, 2]), np.exp(boots[:, 2]) * 9 ** (1 / boots[:, 1])

        def fmt(v):
            return v if v <= n_hi else f"> {n_hi} (extrapolated estimate {v:.0f})"

        e3 = {"reported": True, "A": A, "A_ci95": ci(boots[:, 0]), "k": k, "N50": fmt(n50), "N50_ci95": ci(b50),
              "N90": fmt(n90), "N90_ci95": ci(b90), "n_boot_converged": int(len(boots)), "note": note}
        grid = np.exp(np.linspace(math.log(min(ns)), math.log(n_hi), 60))
        curves = boots[:, 0:1] / (1 + np.exp(-boots[:, 1:2] * (np.log(grid)[None] - boots[:, 2:3])))
        for g, lo_, hi_ in zip(grid, np.percentile(curves, 2.5, axis=0), np.percentile(curves, 97.5, axis=0)):
            eff_rows.append({"n": g, "p_hat": 100 * A / (1 + math.exp(-k * (math.log(g) - ln50))),
                             "p_lo": 100 * lo_, "p_hi": 100 * hi_})
    put("E3_efficiency_fit", e3, "exploratory (E3): binomial MLE of p(N) = A / (1 + exp(-k (log N - log N50))); "
        "N90 = N50 * 9^(1/k); CIs from a hierarchical bootstrap with refits")

    # ---------------- E4: success-threshold sensitivity
    thr_rows = []
    for tau in THRESHOLDS:
        col = f"succ_{tau:.2f}"
        df = prim.copy()
        df[col] = df["success"] if tau == 0.95 else (df["max_reward"] >= tau / 0.95 - 1e-9).astype(int)
        mats = {n: mat(df, n, col) for n in ns}
        for n in ns:
            per_seed = 100 * mats[n].mean(axis=1)
            b = 100 * hier_boot(mats[n], a.n_boot, rng)
            thr_rows.append({"threshold": tau, "n_demos": n, "success_mean": per_seed.mean(),
                             "success_std": per_seed.std(ddof=1), "ci95_lo": ci(b)[0], "ci95_hi": ci(b)[1]})
        for lo, hi in H1_PAIRS:
            if lo in ns and hi in ns:
                d = 100 * (mats[hi].mean(axis=0) - mats[lo].mean(axis=0))
                put(f"E4_delta_success_n{hi}_vs_n{lo}_tau{tau:.2f}", float(d.mean()),
                    f"exploratory (E4): coverage threshold {tau}; paired bootstrap over start states",
                    unit="percentage points", ci95=ci(paired_boot(d, a.n_boot, rng)))

    # ---------------- outcomes, start-state difficulty, cost
    outcome_rows = []
    for n in ns:
        g = prim[prim["n_demos"] == n]
        fr = g["outcome_bin"].value_counts(normalize=True)
        outcome_rows.append({"n_demos": n, **{b: float(fr.get(b, 0.0)) for b in ("none", "partial", "close", "success")}})
    init = chance_ep[chance_ep["policy"] == "stay"][["env_seed", "initial_reward"]]
    ss = prim.pivot_table(index="env_seed", columns="n_demos", values="success", aggfunc="mean")
    ss_r = prim.pivot_table(index="env_seed", columns="n_demos", values="max_reward", aggfunc="mean")
    start = init.set_index("env_seed").join(ss.add_prefix("success_n")).join(ss_r.add_prefix("reward_n"))
    start["success_all"] = prim.groupby("env_seed")["success"].mean()
    start["reward_all"] = prim.groupby("env_seed")["max_reward"].mean()
    for col in ("success_all", "reward_all"):
        rho, p, k = spearman(start["initial_reward"], start[col])
        put(f"start_state_spearman_initial_reward_vs_{col}", rho,
            f"Spearman over {k} start states (mean over all runs at the final step)", p_value=p)
    put("total_train_hours", float(res["train_minutes"].sum() / 60), "sum of training wall-clock time", unit="h")
    put("total_eval_hours", float(res["eval_minutes"].sum() / 60), "sum of closed-loop evaluation wall-clock time", unit="h")
    put("train_minutes_per_run", float(res["train_minutes"].mean()), "mean training wall-clock time per run",
        unit="min")

    # ---------------- pre-registered hypotheses
    hyp = {}
    h1 = {f"n{hi}_vs_n{lo}": out.get(f"delta_success_n{hi}_vs_n{lo}") for lo, hi in H1_PAIRS}
    if all(v is not None for v in h1.values()):
        hyp["H1"] = {"supported": all(v["ci95"][0] > 0 for v in h1.values()),
                     "rule": "both paired-bootstrap 95% CIs (success) exclude 0, positive direction",
                     "evidence": {k_: {"value": v["value"], "ci95": v["ci95"]} for k_, v in h1.items()}}
    if 10 in ns and 100 in ns:
        st = summary.set_index("n_demos")
        hyp["H2"] = {"supported": bool(st.loc[10, "success_std"] > st.loc[100, "success_std"]),
                     "rule": "descriptive: seed std of success at N=10 > at N=100 (3 seeds: no formal test)",
                     "evidence": {"std_n10": st.loc[10, "success_std"], "std_n100": st.loc[100, "success_std"],
                                  "reward_std_n10": st.loc[10, "reward_std"],
                                  "reward_std_n100": st.loc[100, "reward_std"]}}
    if not val.empty and 10 in ns and 100 in ns:
        v10 = val[val["n_demos"] == 10]
        best10 = {int(s): int(g.loc[g["val_l1"].idxmin(), "step"]) for s, g in v10.groupby("train_seed")}
        v100 = val[val["n_demos"] == 100]
        mid = final_step // 2
        ok100 = {int(s): bool(g.set_index("step").loc[final_step, "val_l1"] <= g.set_index("step").loc[mid, "val_l1"])
                 for s, g in v100.groupby("train_seed")}
        part_a = sum(b < final_step for b in best10.values()) >= 2
        part_b = sum(ok100.values()) >= 2
        hyp["H3"] = {"supported": bool(part_a and part_b), "part_a_n10_min_before_final": part_a,
                     "part_b_n100_final_not_above_mid": part_b,
                     "rule": f"majority of seeds: N=10 val_l1 minimum before {final_step}; "
                             f"N=100 val_l1({final_step}) <= val_l1({mid})",
                     "evidence": {"n10_best_step_by_seed": best10, "n100_final_le_mid_by_seed": ok100}}
    big = [n for n in ns if n >= 50]
    st = summary.set_index("n_demos")
    hyp["H4"] = {"supported": bool(all(st.loc[n, "reward_mean"] - st.loc[n, "reward_std"] > chance_reward for n in big)),
                 "rule": "for every N >= 50: mean - std of avg_max_reward > max chance baseline",
                 "evidence": {f"n{n}": st.loc[n, "reward_mean"] - st.loc[n, "reward_std"] for n in big} |
                             {"chance_max": chance_reward}}
    out["hypotheses"] = hyp

    # ---------------- write
    an = root / "analysis"
    an.mkdir(parents=True, exist_ok=True)
    summary.to_csv(root / "summary.csv", index=False)
    pd.DataFrame(steps_rows).to_csv(an / "success_vs_steps.csv", index=False)
    pd.DataFrame(thr_rows).to_csv(an / "threshold_sensitivity.csv", index=False)
    pd.DataFrame(outcome_rows).to_csv(an / "outcomes.csv", index=False)
    pd.DataFrame(eff_rows, columns=["n", "p_hat", "p_lo", "p_hi"]).to_csv(an / "efficiency_fit.csv", index=False)
    start.reset_index().to_csv(an / "start_states.csv", index=False)
    if not e2.empty:
        e2.to_csv(an / "val_l1_vs_success.csv", index=False)
    write_tex(summary, root / "summary.tex", n_ep, final_step)
    with open(root / "report_numbers.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=_json_default)
        f.write("\n")

    print(summary[["n_demos", "n_seeds", "success_mean", "success_std", "success_ci95_lo", "success_ci95_hi",
                   "reward_mean", "reward_std", "above_chance"]].round(3).to_string(index=False))
    for h, v in hyp.items():
        print(f"{h}: {'supported' if v['supported'] else 'not supported'}  ({v['rule']})")
    print(f"E3: {e3 if not e3.get('reported') else {k_: e3[k_] for k_ in ('A', 'N50', 'N50_ci95', 'N90', 'N90_ci95')}}")
    return 0


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def write_tex(s: pd.DataFrame, path: Path, n_ep: int, final_step: int) -> None:
    lines = [r"\begin{tabular}{rrrlll}", r"\toprule",
             r"$N$ & frames & epochs & success (\%) & avg.\ max reward & best-ckpt success (\%) \\", r"\midrule"]
    for _, r in s.iterrows():
        lines.append(
            f"{int(r.n_demos)} & {r.n_frames_mean:,.0f} & {r.epochs_equiv_mean:.0f} & "
            f"{r.success_mean:.1f} $\\pm$ {r.success_std:.1f} [{r.success_ci95_lo:.1f}, {r.success_ci95_hi:.1f}] & "
            f"{r.reward_mean:.3f} $\\pm$ {r.reward_std:.3f} [{r.reward_ci95_lo:.3f}, {r.reward_ci95_hi:.3f}] & "
            f"{r.success_best_mean:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              f"% mean $\\pm$ sample std over seeds; [hierarchical bootstrap 95% CI]; {n_ep} test episodes per run at "
              f"step {final_step}. Generated by scripts/analyze.py"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    sys.exit(main())

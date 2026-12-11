"""Analysis of the post-hoc 80k supplement (docs/supplement_80k.md, section 3) for N = 196.

Combines the main runs' 10k/20k/40k evaluations (outputs/) with the supplement's 60k/80k (outputs/supplement_80k/),
on the same 200 test start states. Writes outputs/supplement_80k/{supplement_numbers.json, steps_n196.csv} and
outputs/supplement_80k/figures/steps_n196.{pdf,png}.

Usage: python scripts/analyze_supplement.py [--n-boot 10000] [--bootstrap-seed 0]
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from analyze import ci, hier_boot, paired_boot
from common import OUTPUTS

N = 196
BASE = 40000
SUPP = OUTPUTS / "supplement_80k"


def load(name: str) -> pd.DataFrame:
    a, b = pd.read_csv(OUTPUTS / name), pd.read_csv(SUPP / name)
    return pd.concat([a[a["n_demos"] == N], b], ignore_index=True)


def mat(ep: pd.DataFrame, step: int, col: str, seeds=None) -> np.ndarray:
    g = ep[(ep["step"] == step) & (ep["eval_set"] == "test")]
    p = g.pivot(index="train_seed", columns="env_seed", values=col).sort_index()
    return (p if seeds is None else p.loc[seeds]).to_numpy(dtype=float)


def seeds_at(ep: pd.DataFrame, step: int) -> list[int]:
    return sorted(ep[(ep["step"] == step) & (ep["eval_set"] == "test")]["train_seed"].unique())


def verdict(d: float, lo: float, hi: float) -> str:
    if lo <= 0 <= hi:
        return "no discernible gain from 40k (CI includes 0)"
    if lo > 0 and d >= 5:
        return "clearly undertrained at 40k (CI excludes 0, gain >= 5 points)"
    return "small change from 40k (CI excludes 0, |gain| < 5 points)" if lo > 0 or hi < 0 else "n/a"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--bootstrap-seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.bootstrap_seed)

    ep, cp = load("episodes.csv"), load("checkpoint_results.csv")
    steps = sorted(ep["step"].unique())
    out: dict = {"meta": {"n_demos": N, "steps": [int(s) for s in steps], "baseline_step": BASE,
                          "n_boot": a.n_boot, "bootstrap_seed": a.bootstrap_seed,
                          "note": "post hoc supplement, docs/supplement_80k.md"}}

    rows = []
    for s in steps:
        sm, rm = mat(ep, s, "success"), mat(ep, s, "max_reward")
        ps, pr = 100 * sm.mean(axis=1), rm.mean(axis=1)
        bs, br = 100 * hier_boot(sm, a.n_boot, rng), hier_boot(rm, a.n_boot, rng)
        rows.append({"step": int(s), "n_seeds": sm.shape[0], "success_mean": ps.mean(), "success_std": ps.std(ddof=1),
                     "success_ci95_lo": ci(bs)[0], "success_ci95_hi": ci(bs)[1], "reward_mean": pr.mean(),
                     "reward_std": pr.std(ddof=1), "reward_ci95_lo": ci(br)[0], "reward_ci95_hi": ci(br)[1],
                     "success_per_seed": " ".join(f"{v:.1f}" for v in ps),
                     "source": "main" if s <= BASE else "supplement"})
    tab = pd.DataFrame(rows)
    tab.to_csv(SUPP / "steps_n196.csv", index=False, float_format="%.4f")
    out["by_step"] = tab.to_dict(orient="records")

    # paired comparisons vs 40k: 5.2 method (seed-averaged, bootstrap over start states) + hierarchical paired
    for s in [x for x in steps if x > BASE]:
        common = sorted(set(seeds_at(ep, s)) & set(seeds_at(ep, BASE)))   # pair only seeds present at both steps
        for metric, col, scale in (("success", "success", 100), ("reward", "max_reward", 1)):
            dm = scale * (mat(ep, s, col, common) - mat(ep, BASE, col, common))     # seeds x start states
            d = dm.mean(axis=0)
            lo, hi = ci(paired_boot(d, a.n_boot, rng))
            hlo, hhi = ci(hier_boot(dm, a.n_boot, rng))
            rec = {"value": float(d.mean()), "ci95": [lo, hi], "ci95_hierarchical": [hlo, hhi],
                   "seeds": [int(x) for x in common], "per_seed": [float(v) for v in dm.mean(axis=1)]}
            if metric == "success":
                rec["verdict"] = verdict(rec["value"], lo, hi)
            out[f"delta_{metric}_{s // 1000}k_vs_40k"] = rec

    # best checkpoint on the select set over all five steps (preregistration 5.3 rule)
    best = {}
    for seed, g in cp.groupby("train_seed"):
        sel = g[g["eval_set"] == "select"].sort_values(["pc_success", "avg_max_reward", "step"])
        bstep = int(sel.iloc[-1]["step"])
        test = g[(g["eval_set"] == "test") & (g["step"] == bstep)].iloc[0]
        best[int(seed)] = {"best_step": bstep, "test_success": float(test["pc_success"]),
                           "test_reward": float(test["avg_max_reward"])}
    out["best_checkpoint_by_seed"] = best
    out["best_checkpoint_test_success_mean"] = float(np.mean([v["test_success"] for v in best.values()]))

    # offline held-out error
    vc = load("val_curves.csv")
    vm = vc.groupby("step")["val_l1"].agg(["mean", "std"]).reset_index()
    vm.to_csv(SUPP / "val_l1_n196.csv", index=False, float_format="%.5f")
    out["val_l1"] = {f"{int(r.step) // 1000}k": round(float(r["mean"]), 4) for _, r in vm.iterrows()
                     if int(r.step) in (5000, 20000, 40000, 60000, 80000)}

    # reference: the next-smaller N at the primary step
    res = pd.read_csv(OUTPUTS / "results.csv")
    r100 = res[res["n_demos"] == 100]
    out["reference_n100_40k"] = {"success_mean": float(r100["pc_success"].mean()),
                                 "reward_mean": float(r100["avg_max_reward"].mean())}
    (SUPP / "supplement_numbers.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")

    print(tab[["step", "success_mean", "success_std", "success_ci95_lo", "success_ci95_hi", "reward_mean",
               "reward_std", "success_per_seed"]].round(3).to_string(index=False))
    for k, v in out.items():
        if k.startswith("delta_"):
            print(f"{k}: {v['value']:+.3f}  CI [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  hier [{v['ci95_hierarchical'][0]:+.3f}, "
                  f"{v['ci95_hierarchical'][1]:+.3f}]  per seed {[round(x, 2) for x in v['per_seed']]}"
                  + (f"  -> {v['verdict']}" if "verdict" in v else ""))
    print("best checkpoint (select set):", best, "| test success mean", out["best_checkpoint_test_success_mean"])
    print("val_l1:", out["val_l1"])
    plot(tab, vm, out)
    return 0


def plot(tab: pd.DataFrame, vm: pd.DataFrame, out: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plot_results as pr   # shared style (rcParams) and colours

    ep = load("episodes.csv")
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.8))
    x = tab["step"] / 1000
    for ax, key, col, scale, lab in ((axes[0], "success", "success", 100, "test success rate (%)"),
                                     (axes[1], "reward", "max_reward", 1, "test avg. max reward")):
        ax.axvspan(BASE / 1000 + 10, 85, color="#f2f2f2", lw=0, zorder=0)
        ax.fill_between(x, tab[f"{key}_ci95_lo"], tab[f"{key}_ci95_hi"], color=pr.BAND, lw=0,
                        label="95% CI (hier. bootstrap)")
        g = ep[ep["eval_set"] == "test"].groupby(["step", "train_seed"])[col].mean().reset_index()
        ax.plot(g["step"] / 1000 + 0.9 * (g["train_seed"] - 2), scale * g[col], "o", ms=3.5, color=pr.NEUTRAL,
                label="single seed", zorder=2)
        ax.errorbar(x, tab[f"{key}_mean"], yerr=tab[f"{key}_std"], color=pr.BLUE, marker="o", ms=5, capsize=2.5,
                    lw=1.8, zorder=3, label="mean ± SD over seeds")
        ref = out["reference_n100_40k"][f"{key}_mean"]
        ax.axhline(ref, color=pr.INK2, ls=(0, (3, 2)), lw=1)
        ax.annotate("N = 100 at 40k", (80, ref), xytext=(-4, -2), textcoords="offset points", fontsize=6.5,
                    color=pr.INK2, va="top", ha="right")
        ax.set_xticks(x, [f"{int(v)}k" for v in x])
        ax.set_xlabel("training step")
        ax.set_ylabel(lab)
        ax.set_ylim(bottom=0)
        ax.text(0.99, 0.02, "supplement\n(post hoc)", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=6.5, color=pr.INK2)
    axes[0].legend(loc="upper left")
    axes[2].plot(vm["step"] / 1000, vm["mean"], color=pr.BLUE, marker="o", ms=3.5)
    axes[2].fill_between(vm["step"] / 1000, vm["mean"] - vm["std"], vm["mean"] + vm["std"], color=pr.BAND, lw=0)
    axes[2].axvspan(BASE / 1000 + 2.5, 82.5, color="#f2f2f2", lw=0, zorder=0)
    axes[2].set_xticks([10, 20, 40, 60, 80], ["10k", "20k", "40k", "60k", "80k"])
    axes[2].set_xlabel("training step")
    axes[2].set_ylabel("held-out action L1 error")
    axes[2].set_title("offline error (mean ± SD)")
    d = out["delta_success_80k_vs_40k"]
    fig.suptitle(f"N = 196 trained to 80k steps (post-hoc supplement): success 80k − 40k = {d['value']:+.1f} points "
                 f"(95% CI {d['ci95'][0]:+.1f} to {d['ci95'][1]:+.1f})", y=1.02)
    fig.tight_layout()
    figs = SUPP / "figures"
    figs.mkdir(exist_ok=True)
    pr.save(fig, figs, "steps_n196")


if __name__ == "__main__":
    sys.exit(main())

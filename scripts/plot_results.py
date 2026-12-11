"""Draw every figure in docs/output_data_plan.md section 6 from the analysis outputs (PDF + PNG).

Reads only <root>/*.csv, <root>/analysis/*.csv and <root>/report_numbers.json (written by aggregate.py and
analyze.py). Figure 6 additionally needs the local evaluation videos; without them it is skipped with a note.

Colour: N is an ordered magnitude, so series coloured by N use one ordinal blue ramp (validated: monotone
lightness, single hue, light end 2.06:1 on white) and are always direct-labelled; seeds and chance levels
are neutral gray. Usage: python scripts/plot_results.py [--root outputs]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import OUTPUTS  # noqa: E402

INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
BLUE, BAND = "#257de0", "#cce3fd"
RAMP5 = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]   # ordinal: one step per N, light -> dark
RAMP4 = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]              # ordinal: four ordered categories
SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "lines.linewidth": 1.6, "lines.markersize": 5, "legend.frameon": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def n_colors(ns: list[int]) -> dict[int, str]:
    """Ordinal ramp across the N values present (5 N -> RAMP5; fewer -> evenly spaced steps)."""
    idx = np.linspace(0, len(RAMP5) - 1, len(ns)).round().astype(int) if len(ns) > 1 else [2]
    return {n: RAMP5[i] for n, i in zip(ns, idx)}


def log_n_axis(ax, ns):
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.minorticks_off()
    ax.set_xlabel("number of demonstrations N (log scale)")


def save(fig, out: Path, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print(f"  {name}.pdf/.png")


def end_label(ax, x, y, text, color=INK2):
    """Queue a direct label at a line end; label_ends() places all queued labels without overlap."""
    ax.__dict__.setdefault("_end_labels", []).append((x, y, text, color))


def label_ends(ax, min_gap_pt: float = 8.5) -> None:
    """Place queued end labels, spreading them vertically so neighbours keep min_gap_pt apart (call last)."""
    items = ax.__dict__.pop("_end_labels", [])
    if not items:
        return
    ax.figure.canvas.draw()
    pt = ax.figure.dpi / 72
    disp = [ax.transData.transform((x, y))[1] for x, y, _, _ in items]
    order = sorted(range(len(items)), key=lambda i: disp[i])
    placed = {}
    for i in order:                      # push up from the bottom
        prev = max(placed.values()) if placed else -1e9
        placed[i] = max(disp[i], prev + min_gap_pt * pt)
    shift = (sum(placed.values()) - sum(disp)) / len(items)
    for i in order:                      # recentre the group on its data
        x, y, text, color = items[i]
        dy = (placed[i] - shift - disp[i]) / pt
        ax.annotate(text, (x, y), xytext=(4, dy), textcoords="offset points", va="center", fontsize=7, color=color)


# ----------------------------------------------------------------------------- figures

def fig_curve(s, res, rn, out):
    ns = s["n_demos"].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7))
    specs = [("success", "pc_success", "success rate (%)", 1.0, "chance_success_max"),
             ("reward", "avg_max_reward", "avg. max reward (normalized coverage)", 1.0, None)]
    for ax, (key, col, ylabel, _, _c) in zip(axes, specs):
        ax.fill_between(ns, s[f"{key}_ci95_lo"], s[f"{key}_ci95_hi"], color=BAND, lw=0, label="95% CI (hier. bootstrap)")
        for _, r in res.iterrows():
            ax.plot(r["n_demos"] * (1 + 0.04 * (r["train_seed"] - 2)), r[col], "o", ms=3.5, color=NEUTRAL, zorder=2,
                    label="single seed" if _ == res.index[0] else None)
        ax.errorbar(ns, s[f"{key}_mean"], yerr=s[f"{key}_std"], color=BLUE, marker="o", ms=5, capsize=2.5,
                    lw=1.8, zorder=3, label="mean ± SD over seeds")
        log_n_axis(ax, ns)
        ax.set_ylabel(ylabel)
    rr, rs = rn["chance_reward_random"]["value"], rn["chance_reward_stay"]["value"]
    hi_v, lo_v = max(rr, rs), min(rr, rs)
    for v, t_ in ((rr, "chance: random actions"), (rs, "chance: stay still")):
        axes[1].axhline(v, color=INK2, ls=(0, (3, 2)), lw=1)
        up = v == hi_v
        axes[1].annotate(t_, (ns[-1], v), xytext=(0, 2 if up else -2), textcoords="offset points", fontsize=6.5,
                         color=INK2, va="bottom" if up else "top", ha="right")
    axes[0].axhline(0, color=INK2, ls=(0, (3, 2)), lw=1)
    axes[0].annotate("chance (both baselines 0%)", (ns[-1], 0), xytext=(0, -2), textcoords="offset points",
                     fontsize=6.5, color=INK2, va="top", ha="right")
    axes[0].set_ylim(bottom=-1.6)
    axes[1].set_ylim(0, 1)
    axes[0].legend(loc="upper left")
    few = s[s["n_seeds"] < 3]
    if len(few):
        fig.text(0.01, -0.02, f"Fewer than 3 seeds at N = {', '.join(map(str, few['n_demos']))}", fontsize=7, color=INK2)
    fig.suptitle(f"ACT on PushT: closed-loop performance vs. number of demonstrations "
                 f"({int(res['eval_episodes'].iloc[0])} test episodes per seed, step {int(res['steps'].iloc[0]):,})",
                 fontsize=9, y=1.02)
    fig.tight_layout()
    save(fig, out, "curve")


def fig_seed_variance(s, out):
    ns = s["n_demos"].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3))
    for ax, key, title, lab in ((axes[0], "success_std", "success rate", "SD over seeds (pp)"),
                                (axes[1], "reward_std", "avg. max reward", "SD over seeds")):
        ax.plot(ns, s[key], color=BLUE, marker="o")
        log_n_axis(ax, ns)
        ax.set_title(title)
        ax.set_ylabel(lab)
        ax.set_ylim(bottom=0)
    fig.suptitle("Seed-to-seed variability (each seed = different initialization and demonstration subset)", y=1.06)
    fig.tight_layout()
    save(fig, out, "seed_variance")


def fig_overfitting(val, out):
    ns = sorted(val["n_demos"].unique())
    col = n_colors(ns)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7), sharey=True)
    for ax, key, title in ((axes[0], "val_l1", "held-out episodes (never trained on)"),
                           (axes[1], "train_l1", "own training episodes")):
        for n in ns:
            g = val[val["n_demos"] == n].groupby("step")[key].agg(["mean", "std"]).reset_index()
            ax.fill_between(g["step"], g["mean"] - g["std"].fillna(0), g["mean"] + g["std"].fillna(0),
                            color=col[n], alpha=0.18, lw=0)
            ax.plot(g["step"], g["mean"], color=col[n], marker="o", ms=3.5, label=f"N = {n}")
            end_label(ax, g["step"].iloc[-1], g["mean"].iloc[-1], f"N={n}")
        ax.set_title(title)
        ax.set_xlabel("training step")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
    axes[0].set_ylabel("action L1 error (normalized, eval mode)")
    axes[1].legend(loc="upper right", ncol=1)
    for ax in axes:
        label_ends(ax)
    fig.suptitle("Offline action error by checkpoint (mean ± SD over seeds)", y=1.02)
    fig.tight_layout()
    save(fig, out, "overfitting")


def fig_outcomes(oc, out):
    bins = [("none", "no push (< 0.1)"), ("partial", "partial (0.1–0.5)"), ("close", "close (≥ 0.5, no success)"),
            ("success", "success")]
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    x = np.arange(len(oc))
    bottom = np.zeros(len(oc))
    for (b, lab), c in zip(bins, RAMP4):
        ax.bar(x, 100 * oc[b], bottom=bottom, color=c, width=0.62, edgecolor="white", linewidth=1.5, label=lab)
        bottom += 100 * oc[b].to_numpy()
    ax.set_xticks(x, [str(n) for n in oc["n_demos"]])
    ax.set_xlabel("number of demonstrations N")
    ax.set_ylabel("share of test episodes (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), title="max normalized coverage", title_fontsize=7.5)
    ax.set_title("Episode outcomes at the final checkpoint")
    save(fig, out, "outcomes")


def fig_start_states(ss, out):
    ns = sorted(int(c.split("success_n")[1]) for c in ss.columns if c.startswith("success_n"))
    ss = ss.sort_values("initial_reward").reset_index(drop=True)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ)
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 4.2), sharey=True)
    for ax, pre, title, vmax in ((axes[0], "success_n", "success rate", 1.0),
                                 (axes[1], "reward_n", "avg. max reward", 1.0)):
        m = ss[[f"{pre}{n}" for n in ns]].to_numpy()
        im = ax.imshow(m, aspect="auto", cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
        ax.set_xticks(range(len(ns)), [str(n) for n in ns])
        ax.set_xlabel("N")
        ax.set_title(f"{title} (mean over seeds)")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    axes[0].set_ylabel(f"{len(ss)} test start states, sorted by initial coverage (low → high)")
    axes[0].set_yticks([])
    fig.tight_layout()
    save(fig, out, "start_state_difficulty")


def fig_steps(st, out):
    ns = sorted(st["n_demos"].unique())
    col = n_colors(ns)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7))
    for ax, key, lab in ((axes[0], "success", "success rate (%)"), (axes[1], "reward", "avg. max reward")):
        for n in ns:
            g = st[st["n_demos"] == n].sort_values("step")
            ax.errorbar(g["step"], g[f"{key}_mean"], yerr=g[f"{key}_std"], color=col[n], marker="o", ms=4,
                        capsize=2, label=f"N = {n}")
            end_label(ax, g["step"].iloc[-1], g[f"{key}_mean"].iloc[-1], f"N={n}")
        ax.set_xticks(sorted(st["step"].unique()), [f"{s // 1000}k" for s in sorted(st["step"].unique())])
        ax.set_xlabel("training step (checkpoint)")
        ax.set_ylabel(lab)
    axes[0].legend(loc="upper left")
    for ax in axes:
        label_ends(ax)
    fig.suptitle("Test performance by checkpoint (E1, exploratory; mean ± SD over seeds)", y=1.02)
    fig.tight_layout()
    save(fig, out, "success_vs_steps")


def fig_val_vs_success(e2, rn, out):
    ns = sorted(e2["n_demos"].unique())
    col = n_colors(ns)
    marks = {s: m for s, m in zip(sorted(e2["step"].unique()), ("o", "s", "^", "D"))}
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8))
    for ax, key, lab, rk in ((axes[0], "pc_success", "test success rate (%)", "E2_spearman_val_l1_vs_pc_success"),
                             (axes[1], "avg_max_reward", "test avg. max reward", "E2_spearman_val_l1_vs_avg_max_reward")):
        for n in ns:
            for step, mk in marks.items():
                g = e2[(e2["n_demos"] == n) & (e2["step"] == step)]
                ax.scatter(g["val_l1"], g[key], color=col[n], marker=mk, s=26, edgecolors="white", linewidths=0.8)
        r = rn.get(rk, {})
        if r:
            ax.text(0.98, 0.95, f"Spearman ρ = {r['value']:.2f} (n = {r['n']})", transform=ax.transAxes,
                    ha="right", va="top", fontsize=7.5)
        ax.set_xlabel("held-out action L1 error")
        ax.set_ylabel(lab)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=col[n], marker="o", ls="", label=f"N = {n}") for n in ns]
    h += [Line2D([], [], color=INK2, marker=m, ls="", label=f"step {s // 1000}k") for s, m in marks.items()]
    axes[1].legend(handles=h, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("Does offline error predict closed-loop performance? (E2, exploratory; run × checkpoint)", y=1.02)
    fig.tight_layout()
    save(fig, out, "val_l1_vs_success")


def fig_efficiency(s, fit, rn, out):
    ns = s["n_demos"].tolist()
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    e3 = rn["E3_efficiency_fit"]["value"]
    if len(fit) and e3.get("reported"):
        ax.fill_between(fit["n"], fit["p_lo"], fit["p_hi"], color=BAND, lw=0, label="fit, 95% bootstrap band")
        ax.plot(fit["n"], fit["p_hat"], color=BLUE, lw=1.8, label="logistic fit in log N")
        for key in ("N50", "N90"):
            v = e3[key]
            if isinstance(v, (int, float)):
                ax.axvline(v, color=INK2, ls=(0, (3, 2)), lw=1)
                ax.annotate(f"{key} ≈ {v:.0f}", (v, ax.get_ylim()[1] * 0.92), xytext=(3, 0),
                            textcoords="offset points", fontsize=7, color=INK2)
        txt = (f"Fitted asymptote A = {100 * e3['A']:.0f}% success.  N50 / N90 = N reaching 50% / 90% of A:  "
               f"N50 {_fmt(e3['N50'])} (95% CI {e3['N50_ci95'][0]:.0f}–{e3['N50_ci95'][1]:.0f}),  N90 {_fmt(e3['N90'])}.\n"
               "With the curve still rising at the largest N, A and N90 are weakly identified (wide intervals).")
    else:
        txt = f"Fit not reported: {e3.get('reason', 'n/a')}"
    ax.errorbar(ns, s["success_mean"], yerr=s["success_std"], color=INK, marker="o", ls="", capsize=2.5,
                label="observed mean ± SD")
    log_n_axis(ax, ns)
    ax.set_ylabel("success rate (%)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left")
    ax.set_title("Data-efficiency fit (E3, exploratory)")
    fig.text(0.01, -0.13, txt, fontsize=6.5, color=INK2, va="top")
    save(fig, out, "efficiency_fit")


def _fmt(v):
    return f"{v:.0f}" if isinstance(v, (int, float)) else str(v)


def fig_thresholds(th, out):
    taus = sorted(th["threshold"].unique())
    cols = {t: c for t, c in zip(taus, RAMP4)}
    ns = sorted(th["n_demos"].unique())
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    for t in taus:
        g = th[th["threshold"] == t].sort_values("n_demos")
        ax.errorbar(g["n_demos"], g["success_mean"], yerr=g["success_std"], color=cols[t], marker="o", ms=4,
                    capsize=2, label=f"coverage ≥ {t:.2f}" + (" (default)" if t == 0.95 else ""))
        end_label(ax, g["n_demos"].iloc[-1], g["success_mean"].iloc[-1], f"{t:.2f}")
    log_n_axis(ax, ns)
    ax.set_ylabel("success rate (%)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left")
    label_ends(ax)
    ax.set_title("Sensitivity to the success threshold (E4, exploratory)")
    save(fig, out, "threshold_sensitivity")


def fig_train_loss(tc, out):
    ns = sorted(tc["n_demos"].unique())
    col = n_colors(ns)
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for (n, rid), g in tc.groupby(["n_demos", "run_id"]):
        ax.plot(g["step"], g["loss"], color=col[n], lw=0.8, alpha=0.85,
                label=f"N = {n}" if rid == tc[tc["n_demos"] == n]["run_id"].iloc[0] else None)
    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("training loss (L1 + KL term, log scale)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
    ax.legend(loc="upper right")
    ax.set_title("Training loss, all runs")
    save(fig, out, "train_loss")


def fig_qualitative(ep, root, out):
    """Key frames of a success, a close miss and a no-push episode from the largest N (needs local videos)."""
    import av
    final = ep["step"].max()
    cand = ep[(ep["eval_set"] == "test") & (ep["step"] == final) & ep["video_path"].notna()]
    cand = cand[cand["n_demos"] == cand["n_demos"].max()]
    picks = []
    for b, title in (("success", "success"), ("close", "close miss"), ("none", "no push")):
        g = cand[cand["outcome_bin"] == b].sort_values(["train_seed", "episode_ix"])
        g = g[[(root / p).exists() for p in g["video_path"]]]
        if len(g):
            picks.append((title, g.iloc[0]))
    if not picks:
        print("  qualitative: skipped (no local evaluation videos for the largest N)")
        return
    fig, axes = plt.subplots(len(picks), 4, figsize=(6.0, 1.6 * len(picks)))
    axes = np.atleast_2d(axes)
    for row, (title, r) in zip(axes, picks):
        with av.open(str(root / r["video_path"])) as c:
            frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
        idx = np.linspace(0, len(frames) - 1, 4).round().astype(int)
        for ax, i in zip(row, idx):
            ax.imshow(frames[i])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(f"t = {i}", fontsize=7, color=INK2)
        row[0].set_ylabel(f"{title}\nN={int(r['n_demos'])}, seed {int(r['train_seed'])}\n"
                          f"max cov. {r['max_reward']:.2f}", fontsize=7)
    fig.suptitle("Example test episodes at the final checkpoint", y=1.01)
    fig.tight_layout()
    save(fig, out, "qualitative")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(OUTPUTS))
    root = Path(ap.parse_args().root)
    out = root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    an = root / "analysis"
    s = pd.read_csv(root / "summary.csv")
    res = pd.read_csv(root / "results.csv")
    res = res[res["status"] == "ok"]
    rn = json.loads((root / "report_numbers.json").read_text(encoding="utf-8"))
    print(f"figures -> {out}")
    fig_curve(s, res, rn, out)
    fig_seed_variance(s, out)
    if (root / "val_curves.csv").exists():
        fig_overfitting(pd.read_csv(root / "val_curves.csv"), out)
    fig_outcomes(pd.read_csv(an / "outcomes.csv"), out)
    fig_start_states(pd.read_csv(an / "start_states.csv"), out)
    fig_qualitative(pd.read_csv(root / "episodes.csv"), root, out)
    fig_steps(pd.read_csv(an / "success_vs_steps.csv"), out)
    if (an / "val_l1_vs_success.csv").exists():
        fig_val_vs_success(pd.read_csv(an / "val_l1_vs_success.csv"), rn, out)
    fig_efficiency(s, pd.read_csv(an / "efficiency_fit.csv"), rn, out)
    fig_thresholds(pd.read_csv(an / "threshold_sensitivity.csv"), out)
    fig_train_loss(pd.read_csv(root / "train_curves.csv"), out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

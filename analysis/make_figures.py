"""Figures 1 and 2 of the paper from results/analysis/all_*.csv (run analyze_all.py first)."""
import os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
R = os.path.join(ROOT, "results/analysis/"); OUT = os.path.join(ROOT, "figures"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400})
S, P = pd.read_csv(R + "all_summary.csv"), pd.read_csv(R + "all_parent.csv")
DS = [("ToN-IoT", "NF-ToN-IoT-v2"), ("CIC2018", "NF-CSE-CIC-IDS2018-v2")]

# Fig. 1: robust detection vs budget, argmax rule
models = [("MLP", "#4d4d4d", "-", "o"), ("INT8 PTQ", "#d55e00", "-", "s"), ("INT8 PTQ-pct", "#e69f00", "--", "s"),
          ("prune 80%", "#009e73", "-", "^"), ("XGB 300/d8", "#56b4e9", "-", "D"), ("AT MLP", "#0072b2", "-", "o"),
          ("AT scratch 32-16", "#cc79a7", "-", "v")]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for ax, (ds, ttl), L in zip(axes, DS, "ab"):
    d = S[(S.dataset == ds) & (S.op == "argmax")]
    for m, c, ls, mk in models:
        g = d[d.model == m].sort_values("rho")
        ax.errorbar(g.rho, g.robust_det_mean, yerr=g.robust_det_std, color=c, ls=ls, marker=mk, ms=4, lw=1.2, capsize=2, label=m)
    ax.set_xticks([0.1, 0.5, 1.0]); ax.set_xlabel("Attack budget ρ"); ax.set_title(ttl, loc="left"); ax.set_ylim(0, 1)
    ax.text(-0.15, 1.04, L, transform=ax.transAxes, fontweight="bold", fontsize=9)
axes[0].set_ylabel("Robust detection"); axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_budget_curves.png"), bbox_inches="tight"); plt.close(fig)

# Fig. 2: change vs parent at rho = 0.5, three decision rules
order = ["FP16", "INT8 PTQ", "INT8 PTQ-pct", "INT8 QAT", "INT4 PTQ-pct", "prune 50%", "prune 80%", "prune 90%", "prune 95%",
         "AT INT8 PTQ", "AT INT8 PTQ-pct", "AT INT8 QAT", "AT INT4 PTQ-pct", "AT prune 80%", "AT prune 90%",
         "KD 64-32", "KD 32-16", "KD 16-8", "XGB 100/d6", "XGB 30/d4", "XGB 10/d3", "DT d12", "DT d6"]
ops = [("argmax", "#4d4d4d", "o", -0.22), ("FPR 5%", "#0072b2", "s", 0.0), ("FPR 1%", "#d55e00", "D", 0.22)]
y = np.arange(len(order))[::-1]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 5.4), sharey=True)
for ax, (ds, ttl), L in zip(axes, DS, "ab"):
    d = P[(P.dataset == ds) & (P.rho == 0.5)].set_index(["op", "a"])
    for op, c, mk, off in ops:
        v = np.array([d.loc[(op, m), "d_robust_det"] for m in order]); s = np.array([d.loc[(op, m), "p_holm"] < 0.05 for m in order])
        ax.scatter(v[s], y[s] + off, color=c, marker=mk, s=16, label=op, zorder=3)
        ax.scatter(v[~s], y[~s] + off, facecolor="white", edgecolor=c, marker=mk, s=16, zorder=3)
    ax.axvline(0, color="#999999", lw=0.8)
    for yy in (y[8] - 0.5, y[14] - 0.5, y[17] - 0.5): ax.axhline(yy, color="#dddddd", lw=0.6)
    ax.set_xlabel("Δ robust detection vs parent"); ax.set_title(ttl, loc="left")
    ax.text(-0.05 if L == "b" else -0.25, 1.02, L, transform=ax.transAxes, fontweight="bold", fontsize=9)
axes[0].set_yticks(y); axes[0].set_yticklabels(order)
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, title="Decision rule (filled: Holm p < 0.05)", loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.55, -0.04))
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(os.path.join(OUT, "fig_compression_effects.png"), bbox_inches="tight"); plt.close(fig)
print("figures written to", OUT)

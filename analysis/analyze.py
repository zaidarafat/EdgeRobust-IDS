"""EdgeRobust-IDS statistics from results/kaggle/main_*.jsonl.

Outputs (results/analysis/):
  summary.csv          mean and sd over 5 seeds of every metric, per model and rho
  paired_parent.csv    compressed model vs its parent: paired Wilcoxon over
                       (seed, attack class) pairs of robust detection, Holm per rho
  paired_contrasts.csv named contrasts (KD vs scratch, ARD vs KD-from-AT, ...)
  hidden_gap.csv       per compressed model: change in macro-F1 vs change in
                       robust detection relative to the parent (mean over seeds)
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = os.path.join(ROOT, "results/analysis")
os.makedirs(OUT, exist_ok=True)
rows = [json.loads(l) for f in sorted(glob.glob(os.path.join(ROOT, "results/kaggle/main_*.jsonl"))) for l in open(f) if l.strip()]
df = pd.DataFrame([{k: v for k, v in r.items() if k != "by_class"} for r in rows])
cls = pd.DataFrame([{"seed": r["seed"], "rho": r["rho"], "model": r["model"], "cls": c, "n": v["n"],
                     "clean": v["clean"], "robust": v["robust"]} for r in rows for c, v in r["by_class"].items()])
assert df.groupby(["model", "rho"]).seed.nunique().eq(5).all()

metrics = ["macro_f1", "benign_fpr", "clean_det", "robust_det", "asr_white", "asr_black",
           "asr_transfer_MLP", "asr_transfer_ATMLP", "size_kb", "lat_b1_ms"]
summ = df.groupby(["family", "model", "rho"], sort=False)[metrics].agg(["mean", "std"])
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ.reset_index().to_csv(f"{OUT}/summary.csv", index=False)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[o])
    out = np.empty(m); out[o] = np.minimum(adj, 1)
    return out


def paired(a, b, rho):
    """robust detection of model a minus model b over (seed, class) pairs."""
    x = cls[(cls.model == a) & (cls.rho == rho)].set_index(["seed", "cls"]).robust
    y = cls[(cls.model == b) & (cls.rho == rho)].set_index(["seed", "cls"]).robust
    d = (x - y.reindex(x.index)).dropna()
    p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
    fa = df[(df.model == a) & (df.rho == rho)].set_index("seed")
    fb = df[(df.model == b) & (df.rho == rho)].set_index("seed")
    return {"a": a, "b": b, "rho": rho, "n_pairs": len(d), "mean_diff_class": d.mean(), "median_diff_class": d.median(),
            "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "p": p,
            "d_robust_det": (fa.robust_det - fb.robust_det).mean(), "d_macro_f1": (fa.macro_f1 - fb.macro_f1).mean(),
            "d_clean_det": (fa.clean_det - fb.clean_det).mean(), "d_benign_fpr": (fa.benign_fpr - fb.benign_fpr).mean()}


par = df[df.parent.notna()][["model", "parent"]].drop_duplicates()
res = []
for rho in sorted(df.rho.unique()):
    block = [paired(m, p, rho) for m, p in par.itertuples(index=False)]
    for r, ph in zip(block, holm([r["p"] for r in block])):
        r["p_holm"] = ph
    res += block
pp = pd.DataFrame(res)
pp.to_csv(f"{OUT}/paired_parent.csv", index=False)

contr = [("KD 64-32", "scratch 64-32"), ("KD 32-16", "scratch 32-16"), ("KD 16-8", "scratch 16-8"),
         ("KD-from-AT 32-16", "KD 32-16"), ("ARD 32-16", "KD-from-AT 32-16"), ("AT scratch 32-16", "ARD 32-16"),
         ("AT scratch 32-16", "scratch 32-16"), ("AT MLP", "MLP"), ("AT INT8 PTQ", "INT8 PTQ"),
         ("INT8 PTQ-pct", "INT8 PTQ"), ("INT8 QAT", "INT8 PTQ-pct"), ("XGB 300/d8", "MLP")]
res = []
for rho in sorted(df.rho.unique()):
    block = [paired(a, b, rho) for a, b in contr]
    for r, ph in zip(block, holm([r["p"] for r in block])):
        r["p_holm"] = ph
    res += block
pc = pd.DataFrame(res)
pc.to_csv(f"{OUT}/paired_contrasts.csv", index=False)

hg = pp[["a", "b", "rho", "d_macro_f1", "d_robust_det", "d_clean_det"]].copy()
hg.to_csv(f"{OUT}/hidden_gap.csv", index=False)
for rho in sorted(df.rho.unique()):
    h = hg[hg.rho == rho]
    r, p = spearmanr(h.d_macro_f1, h.d_robust_det)
    print(f"rho={rho}: Spearman(dF1, dRobust) over {len(h)} compressed models = {r:.2f} (p={p:.3f})")
print("benign FPR range across models:", df.benign_fpr.min().round(3), df.benign_fpr.max().round(3))

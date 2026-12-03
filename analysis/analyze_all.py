"""Statistics for all runs: NF-ToN-IoT-v2 (argmax: main_*; fixed FPR: main_op_*) and
NF-CSE-CIC-IDS2018-v2 (cic_*: argmax and fixed FPR). Writes results/analysis/all_*.csv."""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon
ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = os.path.join(ROOT, "results/analysis"); os.makedirs(OUT, exist_ok=True)
rows = []
for f in sorted(glob.glob(os.path.join(ROOT, "results/kaggle/*.jsonl"))):
    ds = "CIC2018" if os.path.basename(f).startswith("cic") else "ToN-IoT"
    for l in open(f):
        if l.strip():
            r = json.loads(l); r["dataset"] = ds; r["op"] = "argmax" if r.get("op_fpr") is None else f"FPR {r['op_fpr']:.0%}"
            rows.append(r)
# FP16 at the fixed-FPR operating points, NF-ToN-IoT-v2 seed 2: one validation flow whose feature was
# constant in the training split standardises to ~1e6, the half-precision logits overflow to NaN and the
# threshold is undefined (the detector then labels every flow benign). These rows are excluded and reported.
bad = lambda r: r["dataset"] == "ToN-IoT" and r["op"] != "argmax" and r["seed"] == 2 and r["model"] in ("FP16", "AT FP16")
print("excluded rows:", sum(bad(r) for r in rows)); rows = [r for r in rows if not bad(r)]
df = pd.DataFrame([{k: v for k, v in r.items() if k != "by_class"} for r in rows])
cls = pd.DataFrame([{"dataset": r["dataset"], "op": r["op"], "seed": r["seed"], "rho": r["rho"], "model": r["model"], "cls": c,
                     "robust": v["robust"]} for r in rows for c, v in r["by_class"].items()])
K = ["dataset", "op", "rho"]
n_seeds = df.groupby(K + ["model"]).seed.nunique(); print("configs with <5 seeds:", (n_seeds < 5).sum())
m = ["macro_f1", "benign_fpr", "clean_det", "robust_det", "size_kb"]
s = df.groupby(K + ["family", "model"], sort=False)[m].agg(["mean", "std"]); s.columns = [f"{a}_{b}" for a, b in s.columns]
s.reset_index().to_csv(f"{OUT}/all_summary.csv", index=False)

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); n = len(p)
    a = np.maximum.accumulate((n - np.arange(n)) * p[o]); out = np.empty(n); out[o] = np.minimum(a, 1); return out
def paired(key, a, b):
    sel = lambda mm: cls[(cls.dataset == key[0]) & (cls.op == key[1]) & (cls.rho == key[2]) & (cls.model == mm)].set_index(["seed", "cls"]).robust
    x, y = sel(a), sel(b); d = (x - y.reindex(x.index)).dropna()
    p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
    fa = df[(df.dataset == key[0]) & (df.op == key[1]) & (df.rho == key[2]) & (df.model == a)].set_index("seed")
    fb = df[(df.dataset == key[0]) & (df.op == key[1]) & (df.rho == key[2]) & (df.model == b)].set_index("seed")
    return dict(zip(K, key), a=a, b=b, d_robust_det=(fa.robust_det - fb.robust_det).mean(), d_macro_f1=(fa.macro_f1 - fb.macro_f1).mean(),
                d_class=d.mean(), wins=int((d > 0).sum()), losses=int((d < 0).sum()), p=p)
par = df[df.parent.notna()][["model", "parent"]].drop_duplicates().values.tolist()
contr = [["KD 64-32", "scratch 64-32"], ["KD 32-16", "scratch 32-16"], ["KD 16-8", "scratch 16-8"], ["ARD 32-16", "KD-from-AT 32-16"],
         ["AT scratch 32-16", "ARD 32-16"], ["AT scratch 32-16", "scratch 32-16"], ["AT MLP", "MLP"], ["INT8 PTQ-pct", "INT8 PTQ"]]
for name, pairs in (("parent", par), ("contrasts", contr)):
    res = []
    for key, _ in df.groupby(K):
        blk = [paired(key, a, b) for a, b in pairs]
        for r, ph in zip(blk, holm([r["p"] for r in blk])): r["p_holm"] = ph
        res += blk
    pd.DataFrame(res).to_csv(f"{OUT}/all_{name}.csv", index=False)
pp = pd.read_csv(f"{OUT}/all_parent.csv")
for key, h in pp.groupby(K):
    r, p = spearmanr(h.d_macro_f1, h.d_robust_det); print(key, f"Spearman(dF1,dRobust)={r:.2f} p={p:.3f}")

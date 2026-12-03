"""One-seed CPU pilot: does compression change feasible-evasion robustness?"""
import json
import sys
import time

import numpy as np
import torch
import xgboost as xgb
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, ".")
from edgerobust.features import Encoder, dedup, load, split
from edgerobust import models as M
from edgerobust.attacks import blackbox, cpgd, evaded

SEED, RHO, PER_CLASS = 0, 0.5, 300
t0 = time.time()
d, info = dedup(load(sys.argv[1] if len(sys.argv) > 1 else "data/nf_ton_iot_v2_unique.csv.gz"))
print(info, flush=True)
S = split(d, SEED)
enc = Encoder().fit(S["train"])
classes = sorted(d.Attack.unique()); cid = {c: i for i, c in enumerate(classes)}; BEN = cid["Benign"]
X = {k: enc.transform(v) for k, v in S.items()}
y = {k: v.Attack.map(cid).to_numpy() for k, v in S.items()}
K = len(classes)
te = S["test"]
att_idx = np.concatenate([np.where(y["test"] == c)[0][:PER_CLASS] for c in range(K) if c != BEN])
xa = te.iloc[att_idx].reset_index(drop=True); ya = y["test"][att_idx]
print("attack eval flows", len(xa), "features", X["train"].shape[1], flush=True)

rows = []
def evaluate(name, family, predict_fn, net=None, cost=None, src_u=None):
    yp = predict_fn(X["test"])
    det0 = predict_fn(enc.transform(xa)) != BEN
    worst = ~det0.copy()   # evaded already when clean-missed
    res = {"model": name, "family": family,
           "macro_f1": f1_score(y["test"], yp, average="macro"),
           "clean_det": det0.mean()}
    if net is not None:
        u = cpgd(net, enc, xa, BEN, RHO, seed=SEED)
        e = evaded(predict_fn, enc, xa, u, BEN, RHO); res["asr_white"] = e[det0].mean(); worst |= e
    if src_u is not None:
        e = evaded(predict_fn, enc, xa, src_u, BEN, RHO); res["asr_transfer"] = e[det0].mean(); worst |= e
    u = blackbox(predict_fn, enc, xa, BEN, RHO, queries=200, seed=SEED)
    e = evaded(predict_fn, enc, xa, u, BEN, RHO); res["asr_black"] = e[det0].mean(); worst |= e
    res["robust_det"] = 1 - worst.mean()
    res["robust_det_by_class"] = {classes[c]: float(1 - worst[ya == c].mean()) for c in np.unique(ya)}
    res.update(cost or {})
    rows.append(res)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()
                      if k != "robust_det_by_class"}), f"[{time.time()-t0:.0f}s]", flush=True)

nnp = lambda net: (lambda A: M.predict(net, A))
Xtr, ytr = X["train"], y["train"]
full = M.train(M.mlp(Xtr.shape[1], K), Xtr, ytr, K, epochs=15, seed=SEED)
u_src = cpgd(full, enc, xa, BEN, RHO, seed=SEED + 1)
evaluate("MLP-256-128", "full", nnp(full), full, M.nn_cost(full, 32, X=Xtr))
for nm, q in [("FP16", M.QuantMLP(full, Xtr[:20000], fp16=True)),
              ("INT8 (w8a8)", M.QuantMLP(full, Xtr[:20000], 8, 8)),
              ("INT4 (w4a8)", M.QuantMLP(full, Xtr[:20000], 4, 8))]:
    bits = 16 if "FP16" in nm else int(nm[3])
    evaluate(nm, "quant", nnp(q), q, M.nn_cost(full, bits), u_src)
for f in (0.5, 0.8, 0.9, 0.95):
    p = M.prune(full, f, Xtr, ytr, K, epochs=5, seed=SEED)
    evaluate(f"prune {int(f*100)}%", "prune", nnp(p), p, M.nn_cost(p, 32, sparse=True, X=Xtr), u_src)
for h in [(64, 32), (32, 16), (16, 8)]:
    s = M.train(M.mlp(Xtr.shape[1], K, h), Xtr, ytr, K, epochs=15, seed=SEED, teacher=full)
    evaluate(f"KD {h[0]}-{h[1]}", "distill", nnp(s), s, M.nn_cost(s, 32, X=Xtr), u_src)
s = M.train(M.mlp(Xtr.shape[1], K, (32, 16)), Xtr, ytr, K, epochs=15, seed=SEED)
evaluate("scratch 32-16", "distill", nnp(s), s, M.nn_cost(s, 32, X=Xtr), u_src)

for nm, kw in [("XGB 300/d8", dict(n_estimators=300, max_depth=8)), ("XGB 50/d6", dict(n_estimators=50, max_depth=6)),
               ("XGB 10/d3", dict(n_estimators=10, max_depth=3))]:
    m = xgb.XGBClassifier(**kw, learning_rate=0.1 if kw["n_estimators"] >= 50 else 0.3, tree_method="hist",
                          n_jobs=2, random_state=SEED)
    m.fit(Xtr, ytr, sample_weight=M.class_weights(ytr, K).numpy()[ytr])
    evaluate(nm, "trees", m.predict, cost=M.tree_cost(m, Xtr), src_u=u_src)
dt = DecisionTreeClassifier(max_depth=12, class_weight="balanced", random_state=SEED).fit(Xtr, ytr)
evaluate("DT d12", "trees", dt.predict, cost=M.tree_cost(dt, Xtr), src_u=u_src)

json.dump(rows, open(sys.argv[2] if len(sys.argv) > 2 else "results/pilot_unique_seed0.json", "w"), indent=1, default=float)
print("done", f"{time.time()-t0:.0f}s")

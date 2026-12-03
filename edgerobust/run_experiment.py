"""Full EdgeRobust-IDS experiment for one or more seeds.

Per seed: split, encode, train the float MLP and an adversarially trained
(AT) MLP, derive every compressed variant, train the tree family, then attack
each model at every budget rho. One JSON line per (seed, model, rho), with
per-class robust detection so that paired tests can use (seed, class) pairs.
"""
import argparse
import json
import time

import numpy as np
import torch
import xgboost as xgb
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

from . import models as M
from .attacks import blackbox, cpgd, evaded, make_adv
from .features import Encoder, dedup, load, split


def run(data, seed, rhos, out, per_class=300, epochs=15, queries=200, smoke=False, threads=None, fprs=None):
    if threads:
        torch.set_num_threads(threads)
    t0 = time.time()
    d, _ = dedup(load(data))
    if smoke:
        d = d.groupby("Attack", group_keys=False).apply(lambda g: g.sample(min(len(g), 3000), random_state=0))
    S = split(d, seed)
    enc = Encoder().fit(S["train"])
    classes = sorted(d.Attack.unique()); cid = {c: i for i, c in enumerate(classes)}; BEN = cid["Benign"]
    K = len(classes)
    X = {k: enc.transform(v) for k, v in S.items()}
    y = {k: v.Attack.map(cid).to_numpy() for k, v in S.items()}
    Xtr, ytr = X["train"], y["train"]
    rng = np.random.default_rng(seed)
    att_idx = np.concatenate([rng.permutation(np.where(y["test"] == c)[0])[:per_class] for c in range(K) if c != BEN])
    xa = S["test"].iloc[att_idx].reset_index(drop=True); ya = y["test"][att_idx]
    fh = open(out, "a")
    log = lambda *a: print(f"[seed {seed} {time.time()-t0:.0f}s]", *a, flush=True)

    models = []      # (name, family, parent, predict_fn, net or None, cost)
    nnp = lambda net: (lambda A: M.predict(net, A))
    full = M.train(M.mlp(Xtr.shape[1], K), Xtr, ytr, K, epochs=epochs, seed=seed)
    adv = make_adv(enc, S["train"], Xtr, ytr, BEN, 0.5, seed=seed)
    at = M.train(M.mlp(Xtr.shape[1], K), Xtr, ytr, K, epochs=epochs, seed=seed, adv=adv)
    log("float + AT trained")
    for tag, base in (("", full), ("AT ", at)):
        fam = "AT" if tag else "float"
        models.append((f"{tag}MLP", fam + "-base", None, nnp(base), base, M.nn_cost(base, 32, X=Xtr)))
        models.append((f"{tag}FP16", fam + "-quant", f"{tag}MLP", nnp(q := M.QuantMLP(base, Xtr[:20000], fp16=True)), q, M.nn_cost(base, 16)))
        models.append((f"{tag}INT8 PTQ", fam + "-quant", f"{tag}MLP", nnp(q := M.QuantMLP(base, Xtr[:20000], 8, 8)), q, M.nn_cost(base, 8)))
        models.append((f"{tag}INT8 PTQ-pct", fam + "-quant", f"{tag}MLP", nnp(q := M.QuantMLP(base, Xtr[:20000], 8, 8, pct=0.9999)), q, M.nn_cost(base, 8)))
        models.append((f"{tag}INT8 QAT", fam + "-quant", f"{tag}MLP", nnp(q := M.qat(base, Xtr, ytr, K, seed=seed)), q, M.nn_cost(base, 8)))
        models.append((f"{tag}INT4 PTQ-pct", fam + "-quant", f"{tag}MLP", nnp(q := M.QuantMLP(base, Xtr[:20000], 4, 8, pct=0.9999)), q, M.nn_cost(base, 4)))
        for f in ((0.5, 0.8, 0.9, 0.95) if not tag else (0.8, 0.9)):
            p = M.prune(base, f, Xtr, ytr, K, epochs=5, seed=seed)
            models.append((f"{tag}prune {int(f*100)}%", fam + "-prune", f"{tag}MLP", nnp(p), p, M.nn_cost(p, 32, sparse=True, X=Xtr)))
    log("quant + prune done")
    for h in [(64, 32), (32, 16), (16, 8)]:
        s = M.train(M.mlp(Xtr.shape[1], K, h), Xtr, ytr, K, epochs=epochs, seed=seed, teacher=full)
        models.append((f"KD {h[0]}-{h[1]}", "float-distill", "MLP", nnp(s), s, M.nn_cost(s, 32, X=Xtr)))
        s = M.train(M.mlp(Xtr.shape[1], K, h), Xtr, ytr, K, epochs=epochs, seed=seed)
        models.append((f"scratch {h[0]}-{h[1]}", "float-distill", None, nnp(s), s, M.nn_cost(s, 32, X=Xtr)))
    s = M.train(M.mlp(Xtr.shape[1], K, (32, 16)), Xtr, ytr, K, epochs=epochs, seed=seed, teacher=at)
    models.append(("KD-from-AT 32-16", "AT-distill", "AT MLP", nnp(s), s, M.nn_cost(s, 32, X=Xtr)))
    st = M.mlp(Xtr.shape[1], K, (32, 16))
    s = M.train(st, Xtr, ytr, K, epochs=epochs, seed=seed, teacher=at, adv=make_adv(enc, S["train"], Xtr, ytr, BEN, 0.5, seed=seed))
    models.append(("ARD 32-16", "AT-distill", "AT MLP", nnp(s), s, M.nn_cost(s, 32, X=Xtr)))
    s = M.train(M.mlp(Xtr.shape[1], K, (32, 16)), Xtr, ytr, K, epochs=epochs, seed=seed, adv=make_adv(enc, S["train"], Xtr, ytr, BEN, 0.5, seed=seed))
    models.append(("AT scratch 32-16", "AT-distill", None, nnp(s), s, M.nn_cost(s, 32, X=Xtr)))
    log("distillation done")
    sw = M.class_weights(ytr, K).numpy()[ytr]
    for nm, n, dep, lr in [("XGB 300/d8", 300, 8, 0.1), ("XGB 100/d6", 100, 6, 0.1), ("XGB 30/d4", 30, 4, 0.2), ("XGB 10/d3", 10, 3, 0.3)]:
        m = xgb.XGBClassifier(n_estimators=n, max_depth=dep, learning_rate=lr, tree_method="hist",
                              n_jobs=threads or 2, random_state=seed).fit(Xtr, ytr, sample_weight=sw)
        models.append((nm, "trees", None if n == 300 else "XGB 300/d8", m.predict, m, M.tree_cost(m, Xtr)))
    for dep in (12, 6):
        m = DecisionTreeClassifier(max_depth=dep, class_weight="balanced", random_state=seed).fit(Xtr, ytr)
        models.append((f"DT d{dep}", "trees", "XGB 300/d8", m.predict, m, M.tree_cost(m, Xtr)))
    log(f"{len(models)} models trained")

    is_net = lambda o: isinstance(o, torch.nn.Module)
    ops = [None] if not fprs else [None if f < 0 else f for f in fprs]   # -1 = plain argmax rule
    for fpr in ops:
      if fpr is None:
        cur = models
      else:
        # operating point: BENIGN iff logit margin (benign - best attack) >= t, with t set on
        # validation benign flows so that a fraction `fpr` of them is flagged as attacks
        cur, vb = [], X["val"][y["val"] == BEN]
        for name, fam, parent, fn, obj, cost in models:
            lgf = M.logits_fn(obj)
            t = float(np.quantile(M.benign_margin(lgf(vb), BEN), fpr))
            if is_net(obj):
                w = M.OffsetNet(obj, BEN, t)
                cur.append((name, fam, parent, nnp(w), w, cost))
            else:
                cur.append((name, fam, parent, M.offset_predict(lgf, BEN, t), None, cost))
        net_of = {n: o for n, _, _, _, o, _ in cur}
        full_w, at_w = net_of["MLP"], net_of["AT MLP"]
      for rho in rhos:
        sf, sa = (full, at) if fpr is None else (full_w, at_w)
        src = {"MLP": cpgd(sf, enc, xa, BEN, rho, seed=seed + 1), "AT MLP": cpgd(sa, enc, xa, BEN, rho, seed=seed + 1)}
        for name, fam, parent, fn, net, cost in cur:
            if net is not None and not is_net(net):
                net = None
            yp = fn(X["test"])
            det0 = fn(enc.transform(xa)) != BEN
            worst = ~det0
            r = {"seed": seed, "rho": rho, "op_fpr": fpr, "model": name, "family": fam, "parent": parent,
                 "macro_f1": f1_score(y["test"], yp, average="macro"),
                 "benign_fpr": float((yp[y["test"] == BEN] != BEN).mean()),
                 "clean_det": float(det0.mean())}
            if net is not None:
                e = evaded(fn, enc, xa, cpgd(net, enc, xa, BEN, rho, seed=seed), BEN, rho)
                r["asr_white"] = float(e[det0].mean()); worst = worst | e
            for sname in ("MLP", "AT MLP"):
                e = evaded(fn, enc, xa, src[sname], BEN, rho)
                r[f"asr_transfer_{sname.replace(' ', '')}"] = float(e[det0].mean()); worst = worst | e
            e = evaded(fn, enc, xa, blackbox(fn, enc, xa, BEN, rho, queries=queries, seed=seed), BEN, rho)
            r["asr_black"] = float(e[det0].mean()); worst = worst | e
            r["robust_det"] = float(1 - worst.mean())
            r["by_class"] = {classes[c]: {"n": int((ya == c).sum()), "clean": float(det0[ya == c].mean()),
                                          "robust": float(1 - worst[ya == c].mean())} for c in np.unique(ya)}
            r.update(cost)
            fh.write(json.dumps(r) + "\n"); fh.flush()
        log(f"fpr {fpr} rho {rho} done")
    fh.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--rhos", type=float, nargs="+", default=[0.1, 0.5, 1.0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--fprs", type=float, nargs="*", default=None,
                    help="benign false-positive rates of the operating points; -1 = argmax rule (default)")
    a = ap.parse_args()
    for s in a.seeds:
        if a.smoke:
            run(a.data, s, a.rhos, a.out, per_class=60, epochs=3, queries=30, smoke=True, threads=a.threads, fprs=a.fprs)
        else:
            run(a.data, s, a.rhos, a.out, threads=a.threads, fprs=a.fprs)

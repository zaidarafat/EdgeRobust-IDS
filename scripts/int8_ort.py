"""Real integer inference with ONNX Runtime for the float MLP and a 32-16 network (NF-ToN-IoT-v2, seed 0).

Exports each trained network to ONNX, quantises it statically to INT8 with ONNX Runtime (per-channel
symmetric INT8 weights, asymmetric UINT8 activations; MinMax and Percentile calibration on 20,000
training flows), and reports file size, single-thread latency at batch 1 and per flow at batch 256,
macro-F1, and agreement of the INT8 predictions with this repository's simulated quantisation.
Robustness: transfer (CPGD on the float network) and 200-query black-box attacks at rho = 0.5, argmax rule.
Usage: python scripts/int8_ort.py data/nf_ton_iot_v2_unique.csv.gz results/int8_ort.json
"""
import json, os, sys, tempfile, time
import numpy as np, onnx, onnxruntime as ort, torch
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from sklearn.metrics import f1_score
sys.path.insert(0, ".")
from edgerobust.features import Encoder, dedup, load, split
from edgerobust import models as M
from edgerobust.attacks import blackbox, cpgd, evaded, make_adv

def to_onnx(net, path, d_in):
    lins = [m for m in net if isinstance(m, torch.nn.Linear)]
    nodes, inits, cur = [], [], "x"
    for i, m in enumerate(lins):
        W, b = m.weight.detach().numpy().astype(np.float32), m.bias.detach().numpy().astype(np.float32)
        inits += [numpy_helper.from_array(W, f"W{i}"), numpy_helper.from_array(b, f"b{i}")]
        out = f"h{i}" if i < len(lins) - 1 else "logits"
        nodes.append(helper.make_node("Gemm", [cur, f"W{i}", f"b{i}"], [out + ("_pre" if out != "logits" else "")], transB=1, name=f"gemm{i}"))
        if out != "logits":
            nodes.append(helper.make_node("Relu", [out + "_pre"], [out], name=f"relu{i}")); cur = out
    g = helper.make_graph(nodes, "mlp", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, d_in])],
                          [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [None, lins[-1].out_features])], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]); m.ir_version = 8; onnx.save(m, path)

class Reader(CalibrationDataReader):
    def __init__(self, X): self.it = iter([{"x": X[i:i + 500]} for i in range(0, len(X) - 499, 500)])
    def get_next(self): return next(self.it, None)

def session(path):
    o = ort.SessionOptions(); o.intra_op_num_threads = 1; o.inter_op_num_threads = 1
    return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])

def latency(s, X):
    x1, x256 = X[:1], X[:256]
    for _ in range(200): s.run(None, {"x": x1})
    t = time.perf_counter(); n = 3000
    for _ in range(n): s.run(None, {"x": x1})
    l1 = (time.perf_counter() - t) / n * 1e3
    t = time.perf_counter()
    for _ in range(300): s.run(None, {"x": x256})
    return l1, (time.perf_counter() - t) / 300 / 256 * 1e3

def main(data, out, seeds="0"):
    d, _ = dedup(load(data))
    cl = sorted(d.Attack.unique()); cid = {c: i for i, c in enumerate(cl)}
    K, BEN, RHO, allres, tmp = len(cl), cid["Benign"], 0.5, [], tempfile.mkdtemp()
    variants = (("minmax", CalibrationMethod.MinMax, False), ("percentile", CalibrationMethod.Percentile, False),
                ("percentile, float output layer", CalibrationMethod.Percentile, True))
    for seed in map(int, seeds.split(",")):
        S = split(d, seed); enc = Encoder().fit(S["train"])
        X = {k: enc.transform(v) for k, v in S.items()}; y = {k: v.Attack.map(cid).to_numpy() for k, v in S.items()}
        rng = np.random.default_rng(seed)
        att = np.concatenate([rng.permutation(np.where(y["test"] == c)[0])[:300] for c in range(K) if c != BEN])
        xa = S["test"].iloc[att].reset_index(drop=True)

        def robust(fn, u_src):
            det0 = fn(enc.transform(xa)) != BEN
            worst = ~det0 | evaded(fn, enc, xa, u_src, BEN, RHO) | evaded(fn, enc, xa, blackbox(fn, enc, xa, BEN, RHO, queries=200, seed=seed), BEN, RHO)
            return float(det0.mean()), float(1 - worst.mean())

        ofn = lambda s_: (lambda A: s_.run(None, {"x": A})[0].argmax(1))
        for name, hidden, at in (("MLP 256-128", (256, 128), False), ("AT MLP 256-128", (256, 128), True), ("MLP 32-16", (32, 16), False)):
            adv = make_adv(enc, S["train"], X["train"], y["train"], BEN, 0.5, seed=seed) if at else None
            net = M.train(M.mlp(X["train"].shape[1], K, hidden), X["train"], y["train"], K, epochs=15, seed=seed, adv=adv)
            fp = os.path.join(tmp, "f.onnx"); to_onnx(net, fp, X["train"].shape[1])
            sim = {CalibrationMethod.MinMax: M.QuantMLP(net, X["train"][:20000], 8, 8),
                   CalibrationMethod.Percentile: M.QuantMLP(net, X["train"][:20000], 8, 8, pct=0.9999)}
            u_src = cpgd(net, enc, xa, BEN, RHO, seed=1)
            sf = session(fp); pf = sf.run(None, {"x": X["test"]})[0].argmax(1)
            l1, l256 = latency(sf, X["test"])
            r = {"seed": seed, "model": name, "engine": "ORT float32", "size_kb": os.path.getsize(fp) / 1024, "lat_b1_ms": l1,
                 "lat_b256_ms_per_flow": l256, "macro_f1": f1_score(y["test"], pf, average="macro")}
            r["clean_det"], r["robust_det"] = robust(ofn(sf), u_src); rows = [r]
            for cal, method, float_out in variants:
                qp = os.path.join(tmp, f"q.onnx")
                quantize_static(fp, qp, Reader(X["train"][:20000]), quant_format=QuantFormat.QOperator, per_channel=True,
                                weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8, calibrate_method=method,
                                extra_options={"CalibPercentile": 99.99} if method == CalibrationMethod.Percentile else {},
                                nodes_to_exclude=[f"gemm{len(hidden)}"] if float_out else [])
                sq = session(qp); pq = sq.run(None, {"x": X["test"]})[0].argmax(1); ps = M.predict(sim[method], X["test"])
                l1, l256 = latency(sq, X["test"])
                r = {"seed": seed, "model": name, "engine": f"ORT INT8 ({cal})", "size_kb": os.path.getsize(qp) / 1024, "lat_b1_ms": l1,
                     "lat_b256_ms_per_flow": l256, "macro_f1": f1_score(y["test"], pq, average="macro"),
                     "macro_f1_simulated": f1_score(y["test"], ps, average="macro"), "agree_with_simulated": float((pq == ps).mean()),
                     "agree_with_float": float((pq == pf).mean())}
                r["clean_det"], r["robust_det"] = robust(ofn(sq), u_src)
                r["clean_det_simulated"], r["robust_det_simulated"] = robust(lambda A, q=sim[method]: M.predict(q, A), u_src)
                rows.append(r)
            for r in rows: print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
            allres += rows
            json.dump(allres, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])

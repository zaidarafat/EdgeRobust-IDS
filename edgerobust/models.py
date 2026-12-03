"""Models and compression operators.

Every neural model is a torch nn.Module mapping encoded flows to logits, so
the same white-box attack applies to all of them (quantised models through a
straight-through estimator, i.e. BPDA).
"""
import copy
import io
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(max(1, torch.get_num_threads()))


def mlp(d_in, n_out, hidden=(256, 128)):
    layers, d = [], d_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


def class_weights(y, n):
    c = np.bincount(y, minlength=n).astype(float)
    w = (c.sum() / np.maximum(c, 1)) ** 0.5          # sqrt-inverse frequency
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def train(net, X, y, n_cls, epochs=20, bs=512, lr=1e-3, seed=0, teacher=None, T=4.0, alpha=0.7,
          masks=None, adv=None, log=None):
    """Cross-entropy training; with `teacher`, knowledge distillation
    (alpha*KL(T) + (1-alpha)*CE); with `masks`, pruned weights stay zero;
    with `adv(xb_idx, net)` returning adversarial inputs, adversarial training
    on half of each batch."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Xt, yt = torch.as_tensor(X), torch.as_tensor(y, dtype=torch.long)
    w = class_weights(y, n_cls)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        net.train()
        for b in np.array_split(rng.permutation(len(X)), max(1, len(X) // bs)):
            xb, yb = Xt[b], yt[b]
            if adv is not None and ep >= 2:
                h = len(b) // 2
                xb = torch.cat([xb[:h], adv(b[h:], net)])
            out = net(xb)
            loss = F.cross_entropy(out, yb, weight=w)
            if teacher is not None:
                with torch.no_grad():
                    pt = F.softmax(teacher(xb) / T, 1)
                kd = F.kl_div(F.log_softmax(out / T, 1), pt, reduction="batchmean") * T * T
                loss = alpha * kd + (1 - alpha) * loss
            opt.zero_grad(); loss.backward(); opt.step()
            if masks is not None:
                with torch.no_grad():
                    for p, m in masks:
                        p.mul_(m)
        sched.step()
    net.eval()
    return net


@torch.no_grad()
def predict(net, X, bs=8192):
    net.eval()
    return np.concatenate([net(torch.as_tensor(X[i:i + bs])).argmax(1).numpy() for i in range(0, len(X), bs)])


# ---------------- pruning -----------------
def prune(net, frac, X, y, n_cls, epochs=5, seed=0):
    """Global magnitude pruning of Linear weights, then masked fine-tuning."""
    net = copy.deepcopy(net)
    ws = [m.weight for m in net if isinstance(m, nn.Linear)]
    allw = torch.cat([w.detach().abs().flatten() for w in ws])
    thr = torch.quantile(allw, frac) if allw.numel() < 2 ** 24 else allw.kthvalue(int(frac * allw.numel())).values
    masks = [(w, (w.detach().abs() > thr).float()) for w in ws]
    with torch.no_grad():
        for w, m in masks:
            w.mul_(m)
    return train(net, X, y, n_cls, epochs=epochs, lr=3e-4, seed=seed, masks=masks)


# ---------------- quantisation (simulated, integer-exact) -----------------
class _RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, g):
        return g


def _fq(x, scale, zp, qmin, qmax):
    return (torch.clamp(_RoundSTE.apply(x / scale) + zp, qmin, qmax) - zp) * scale


class QuantMLP(nn.Module):
    """Post-training quantisation of an MLP: symmetric per-output-channel
    weights (wbits) and asymmetric per-tensor activations at every Linear
    input (abits, None = float activations), calibrated on train data
    (min/max). fp16=True instead casts weights and activations to half."""

    def __init__(self, net, X_cal, wbits=8, abits=8, fp16=False, pct=None):
        super().__init__()
        self.net, self.wbits, self.abits, self.fp16 = copy.deepcopy(net), wbits, abits, fp16
        self.lins = [m for m in self.net if isinstance(m, nn.Linear)]
        with torch.no_grad():
            for m in self.lins:
                if fp16:
                    m.weight.copy_(m.weight.half().float()); m.bias.copy_(m.bias.half().float())
                else:
                    q = 2 ** (wbits - 1) - 1
                    s = m.weight.abs().amax(1, keepdim=True).clamp(min=1e-8) / q
                    m.weight.copy_(torch.clamp(torch.round(m.weight / s), -q, q) * s)
        self.act = []
        if abits and not fp16:
            ins, hooks = [], []
            for m in self.lins:
                hooks.append(m.register_forward_pre_hook(lambda mod, inp, ins=ins: ins.append(inp[0].detach())))
            with torch.no_grad():
                self.net(torch.as_tensor(X_cal))
            for h in hooks:
                h.remove()
            qmax = 2 ** abits - 1
            for a in ins:
                if pct is None:
                    lo, hi = float(a.min()), float(a.max())
                else:                                  # percentile calibration, robust to outliers
                    f = a.flatten()[torch.randperm(a.numel())[:1_000_000]]
                    lo, hi = float(torch.quantile(f, 1 - pct)), float(torch.quantile(f, pct))
                lo, hi = min(lo, 0.0), max(hi, 0.0)
                s = max(hi - lo, 1e-8) / qmax
                self.act.append((s, round(-lo / s), 0, qmax))

    def forward(self, x):
        i = 0
        for m in self.net:
            if isinstance(m, nn.Linear):
                if self.fp16:
                    x = x.half().float()
                elif self.act:
                    x = _fq(x, *self.act[i])
                i += 1
            x = m(x)
        return x.half().float() if self.fp16 else x


class _QATNet(nn.Module):
    """Fake-quantised training graph: per-channel weight quantisation and the
    fixed activation ranges of a calibrated QuantMLP, rounding by STE."""

    def __init__(self, q):
        super().__init__()
        self.net, self.act, self.wbits = q.net, q.act, q.wbits

    def forward(self, x):
        i, qm = 0, 2 ** (self.wbits - 1) - 1
        for m in self.net:
            if isinstance(m, nn.Linear):
                x = _fq(x, *self.act[i])
                s = m.weight.abs().amax(1, keepdim=True).clamp(min=1e-8).detach() / qm
                x = F.linear(x, torch.clamp(_RoundSTE.apply(m.weight / s), -qm, qm) * s, m.bias)
                i += 1
            else:
                x = m(x)
        return x


def qat(net, X, y, n_cls, wbits=8, abits=8, epochs=5, seed=0):
    """Quantisation-aware fine-tuning from the float model, then PTQ of the
    result with the same activation ranges (integer-exact)."""
    q = QuantMLP(net, X[:20000], wbits, abits, pct=0.9999)
    train(_QATNet(q), X, y, n_cls, epochs=epochs, lr=1e-4, seed=seed)
    q2 = QuantMLP(q.net, X[:20000], wbits, abits, pct=0.9999)
    q2.act = q.act
    return q2


# ---------------- cost metrics -----------------
def nn_cost(net, bits=32, sparse=False, X=None):
    """Storage in KB (weights at `bits`, biases at 32; pruned nets stored as
    non-zeros + 1-bit mask) and single-thread CPU latency (ms) at batch 1 and
    per-flow at batch 256 for the float graph."""
    lins = [m for m in (net.net if isinstance(net, QuantMLP) else net) if isinstance(m, nn.Linear)]
    nw = sum(m.weight.numel() for m in lins)
    nb = sum(m.bias.numel() for m in lins)
    nnz = sum(int((m.weight != 0).sum()) for m in lins)
    kb = ((nnz * bits + nw) if sparse else nw * bits) / 8 / 1024 + nb * 4 / 1024
    out = {"size_kb": kb, "params": nw + nb, "nnz": nnz + nb}
    if X is not None:
        out.update(_latency(lambda a: net(torch.as_tensor(a)), X))
    return out


def _latency(fn, X, reps=200):
    nt = torch.get_num_threads(); torch.set_num_threads(1)
    with torch.no_grad():
        x1, x256 = X[:1], X[:256]
        for _ in range(20):
            fn(x1)
        t = time.perf_counter()
        for _ in range(reps):
            fn(x1)
        l1 = (time.perf_counter() - t) / reps * 1e3
        t = time.perf_counter()
        for _ in range(20):
            fn(x256)
        l256 = (time.perf_counter() - t) / 20 / 256 * 1e3
    torch.set_num_threads(nt)
    return {"lat_b1_ms": l1, "lat_b256_ms_per_flow": l256}


def tree_cost(model, X):
    import pickle
    if hasattr(model, "get_booster"):
        kb = len(model.get_booster().save_raw("ubj")) / 1024
    else:
        kb = len(pickle.dumps(model)) / 1024
    out = {"size_kb": kb}
    out.update(_latency(lambda a: model.predict(a), X, reps=50))
    return out


# ---------------- operating points -----------------
def logits_fn(obj):
    """Encoded matrix -> class scores: logits for nets, log-probabilities for trees."""
    if isinstance(obj, nn.Module):
        @torch.no_grad()
        def f(A, bs=8192):
            obj.eval()
            return np.concatenate([obj(torch.as_tensor(A[i:i + bs])).numpy() for i in range(0, len(A), bs)])
        return f
    return lambda A: np.log(obj.predict_proba(A) + 1e-12)


def benign_margin(L, ben):
    return L[:, ben] - np.delete(L, ben, 1).max(1)


def safe_quantile(m, q):
    """Threshold from finite margins only (half precision can overflow on out-of-range inputs)."""
    m = m[np.isfinite(m)]
    return float(np.quantile(m, q))


class OffsetNet(nn.Module):
    """Shifts the benign logit by -t: argmax then says BENIGN iff margin >= t."""

    def __init__(self, net, ben, t):
        super().__init__()
        self.net, self.ben, self.t = net, ben, t

    def forward(self, x):
        out = self.net(x).clone()
        out[:, self.ben] = out[:, self.ben] - self.t
        return out


def offset_predict(lgf, ben, t):
    def f(A):
        L = lgf(A).copy(); L[:, ben] -= t
        return L.argmax(1)
    return f

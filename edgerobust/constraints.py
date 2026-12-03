"""Feasible evasion in NetFlow v2: forward packet injection.

The attacker controls the client side of a malicious flow and may add dummy
forward (src->dst) packets inside the flow's existing time window. The control
vector u in [0,1]^10 is
    u[0:5]  how many packets go to each size bin (histogram bins of NetFlow v2)
    u[5:10] where in that bin the packets' IP size lies
with k_j = B * u_j / max(1, sum u) dummy packets of size s_j in bin j, and the
budget B = max(1, floor(rho * IN_PKTS)).

Derived NetFlow fields are updated exactly:
    IN_PKTS += sum k;  IN_BYTES += sum k*s
    NUM_PKTS_<bin j> += k_j
    LONGEST_FLOW_PKT, MAX_IP_PKT_LEN = max(old, s_j for active j)
    SHORTEST_FLOW_PKT, MIN_IP_PKT_LEN = min(old, s_j for active j)
    TCP: CLIENT_TCP_FLAGS, TCP_FLAGS |= ACK
    SRC_TO_DST_SECOND_BYTES, SRC_TO_DST_AVG_THROUGHPUT scaled by bytes ratio
Durations, the response direction, ports, protocols, TTLs, windows,
retransmissions and application fields are immutable (timing fields in v2
are unreliable, so no delay control is offered).
"""
import numpy as np
import pandas as pd
import torch

from .features import BIN_HI, BIN_LO, HIST_COLS, RAW_CAP

N_CTRL = 10
ACK = 16
MUTABLE = ["IN_BYTES", "IN_PKTS", *HIST_COLS, "LONGEST_FLOW_PKT", "SHORTEST_FLOW_PKT",
           "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN", "SRC_TO_DST_SECOND_BYTES",
           "SRC_TO_DST_AVG_THROUGHPUT", "TCP_FLAGS", "CLIENT_TCP_FLAGS"]


def budget(x0, rho):
    return np.maximum(1, np.floor(rho * x0["IN_PKTS"].to_numpy(float)))


def controls_to_ks(u, B):
    """Integer packet counts and sizes from u (the projection)."""
    u = np.clip(np.asarray(u, float), 0, 1)
    w = u[:, :5] / np.maximum(1.0, u[:, :5].sum(1, keepdims=True))
    k = np.rint(w * B[:, None])
    over = k.sum(1) - B
    for i in np.where(over > 0)[0]:          # rounding may exceed B by a few
        while k[i].sum() > B[i]:
            k[i, np.argmax(k[i])] -= 1
    s = np.rint(BIN_LO + u[:, 5:] * (BIN_HI - BIN_LO))
    return k, s


def identity_controls(n):
    u = np.zeros((n, N_CTRL)); u[:, 5:] = 0.5
    return u


def apply_controls(x0: pd.DataFrame, u, rho) -> pd.DataFrame:
    x = x0.copy()
    B = budget(x0, rho)
    k, s = controls_to_ks(u, B)
    dpk, dby = k.sum(1), (k * s).sum(1)
    act = k > 0
    smax = np.where(act, s, -np.inf).max(1)
    smin = np.where(act, s, np.inf).min(1)
    by0 = x0["IN_BYTES"].to_numpy(float)
    x["IN_PKTS"] = x0["IN_PKTS"].to_numpy() + dpk.astype(np.int64)
    x["IN_BYTES"] = (by0 + dby).astype(np.int64)
    for j, c in enumerate(HIST_COLS):
        x[c] = x0[c].to_numpy() + k[:, j].astype(np.int64)
    for c in ("LONGEST_FLOW_PKT", "MAX_IP_PKT_LEN"):
        x[c] = np.maximum(x0[c].to_numpy(float), smax).astype(np.int64)
    for c in ("SHORTEST_FLOW_PKT", "MIN_IP_PKT_LEN"):
        x[c] = np.minimum(x0[c].to_numpy(float), smin).astype(np.int64)
    r = (by0 + dby) / np.maximum(by0, 1.0)
    x["SRC_TO_DST_SECOND_BYTES"] = x0["SRC_TO_DST_SECOND_BYTES"].to_numpy(float) * r   # float field in v2
    x["SRC_TO_DST_AVG_THROUGHPUT"] = np.rint(x0["SRC_TO_DST_AVG_THROUGHPUT"].to_numpy(float) * r).astype(np.int64)
    tcp = (x0["PROTOCOL"].to_numpy() == 6) & (dpk > 0)
    for c in ("TCP_FLAGS", "CLIENT_TCP_FLAGS"):
        v = x0[c].to_numpy().copy(); v[tcp] |= ACK; x[c] = v
    return x


def check(x: pd.DataFrame, x0: pd.DataFrame = None, rho: float = None):
    """Boolean feasibility per flow: the NetFlow identities that hold on 100%
    (and the histogram rule, 99%) of clean flows, plus, given the original,
    immutables unchanged, monotone injection and the budget."""
    g = lambda c: x[c].to_numpy(np.float64)
    ok = (g("SHORTEST_FLOW_PKT") <= g("LONGEST_FLOW_PKT"))
    ok &= g("LONGEST_FLOW_PKT") == g("MAX_IP_PKT_LEN")
    ok &= g("IN_BYTES") + g("OUT_BYTES") <= g("LONGEST_FLOW_PKT") * (g("IN_PKTS") + g("OUT_PKTS"))
    ok &= (x["CLIENT_TCP_FLAGS"].to_numpy() | x["SERVER_TCP_FLAGS"].to_numpy()) == x["TCP_FLAGS"].to_numpy()
    ok &= ~((g("OUT_BYTES") > 0) & (g("OUT_PKTS") == 0))
    if x0 is not None:
        h = lambda c: x0[c].to_numpy(np.float64)
        hist0 = sum(h(c) for c in HIST_COLS) == h("IN_PKTS") + h("OUT_PKTS")
        hist = sum(g(c) for c in HIST_COLS) == g("IN_PKTS") + g("OUT_PKTS")
        ok &= hist | ~hist0                       # keep the rule where it held
        fixed = [c for c in x0.columns if c not in MUTABLE]
        ok &= (x[fixed].to_numpy() == x0[fixed].to_numpy()).all(1) if fixed else True
        dp = g("IN_PKTS") - h("IN_PKTS")
        ok &= (dp >= 0) & (g("IN_BYTES") - h("IN_BYTES") >= 40 * dp) & (g("IN_BYTES") - h("IN_BYTES") <= 1500 * dp)
        if rho is not None:
            ok &= dp <= budget(x0, rho)
    return ok


# ---------------- differentiable twin -----------------
class TorchTwin:
    """Maps (x0, u) to the encoded model input, differentiably in u.

    Packet counts stay continuous here; the exact (rounded) projection is
    apply_controls. Max/min sizes use bins with k_j >= 0.5 as active."""

    def __init__(self, enc, x0: pd.DataFrame, rho, device="cpu"):
        self.enc, self.dev = enc, device
        self.idx = {c: i for i, c in enumerate(enc.num)}
        self.raw = torch.as_tensor(np.clip(x0[enc.num].to_numpy(np.float64), 0, RAW_CAP), dtype=torch.float32, device=device)
        x_ack = apply_controls(x0, np.c_[np.ones((len(x0), 5)), np.full((len(x0), 5), 0.5)], rho)
        self.bits = torch.as_tensor(enc.transform(x_ack)[:, len(enc.num):], device=device)
        self.B = torch.as_tensor(budget(x0, rho), dtype=torch.float32, device=device)
        self.mu = torch.as_tensor(enc.mu[:len(enc.num)], dtype=torch.float32, device=device)
        self.sd = torch.as_tensor(enc.sd[:len(enc.num)], dtype=torch.float32, device=device)
        self.lo = torch.as_tensor(BIN_LO, dtype=torch.float32, device=device)
        self.hi = torch.as_tensor(BIN_HI, dtype=torch.float32, device=device)

    def __call__(self, u):
        g = lambda c: self.raw[:, self.idx[c]]
        k = self.B[:, None] * u[:, :5] / torch.clamp(u[:, :5].sum(1, keepdim=True), min=1.0)
        s = self.lo + u[:, 5:] * (self.hi - self.lo)
        act = k >= 0.5
        smax = torch.where(act, s, torch.full_like(s, -1.0)).max(1).values
        smin = torch.where(act, s, torch.full_like(s, 1e9)).min(1).values
        by0 = g("IN_BYTES"); dby = (k * s).sum(1)
        r = (by0 + dby) / torch.clamp(by0, min=1.0)
        new = {"IN_PKTS": g("IN_PKTS") + k.sum(1), "IN_BYTES": by0 + dby,
               "LONGEST_FLOW_PKT": torch.maximum(g("LONGEST_FLOW_PKT"), smax),
               "MAX_IP_PKT_LEN": torch.maximum(g("MAX_IP_PKT_LEN"), smax),
               "SHORTEST_FLOW_PKT": torch.minimum(g("SHORTEST_FLOW_PKT"), smin),
               "MIN_IP_PKT_LEN": torch.minimum(g("MIN_IP_PKT_LEN"), smin),
               "SRC_TO_DST_SECOND_BYTES": g("SRC_TO_DST_SECOND_BYTES") * r,
               "SRC_TO_DST_AVG_THROUGHPUT": g("SRC_TO_DST_AVG_THROUGHPUT") * r}
        for j, c in enumerate(HIST_COLS):
            new[c] = g(c) + k[:, j]
        cols = torch.stack([new.get(c, g(c)) for c in self.enc.num], 1)
        num = (torch.log1p(torch.clamp(cols, 0, RAW_CAP)) - self.mu) / self.sd
        return torch.cat([num, self.bits], 1)

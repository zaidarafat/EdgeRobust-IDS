"""NetFlow-v2 feature handling for EdgeRobust-IDS.

Raw columns are kept in a pandas frame (the "flow space"); the model sees an
encoded matrix (log1p numerics, TCP flag bitmasks expanded to bits).
Attacks act in flow space and are re-encoded, so every adversarial example
is a realisable NetFlow record.
"""
import numpy as np
import pandas as pd

ID_COLS = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT", "DNS_QUERY_ID"]
LABEL_COLS = ["Label", "Attack"]
FLAG_COLS = ["TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS"]
CAT_COLS = ["PROTOCOL", "L7_PROTO", "ICMP_TYPE", "ICMP_IPV4_TYPE", "DNS_QUERY_TYPE", "FTP_COMMAND_RET_CODE"]
HIST_COLS = ["NUM_PKTS_UP_TO_128_BYTES", "NUM_PKTS_128_TO_256_BYTES", "NUM_PKTS_256_TO_512_BYTES",
             "NUM_PKTS_512_TO_1024_BYTES", "NUM_PKTS_1024_TO_1514_BYTES"]
# histogram bin bounds (inclusive upper edge), and the IP-packet size range an attacker may use
BIN_LO = np.array([40, 129, 257, 513, 1025], float)
BIN_HI = np.array([128, 256, 512, 1024, 1500], float)
RAW_CAP = 1e15   # v2 holds corrupt rate values up to 1e261; capped before log1p


def load(path):
    d = pd.read_csv(path)
    d["Attack"] = d["Attack"].astype(str)
    return d


def flow_columns(d):
    return [c for c in d.columns if c not in ID_COLS + LABEL_COLS]


def dedup(d):
    """Drop exact duplicate flows, then feature vectors that carry >1 label."""
    cols = flow_columns(d)
    n0 = len(d)
    d = d.drop_duplicates(subset=cols + ["Attack"])
    n1 = len(d)
    nlab = d.groupby(cols, sort=False)["Attack"].transform("nunique")
    d = d[nlab == 1].reset_index(drop=True)
    return d, {"rows_in": n0, "after_exact_dup": n1, "after_conflicts": len(d)}


class Encoder:
    """flow frame -> float32 matrix. Fitted standardisation on the train split.
    clip_z (default None, as in the reported runs) bounds standardised values; use e.g. 50
    in deployment: a feature constant in training otherwise maps unseen values to ~1e6."""

    def __init__(self, clip_z=None):
        self.clip_z = clip_z

    def fit(self, d):
        self.cols = flow_columns(d)
        self.num = [c for c in self.cols if c not in FLAG_COLS]
        X = self._raw(d)
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-6
        self.names = self.num + [f"{c}_b{b}" for c in FLAG_COLS for b in range(8)]
        return self

    def _raw(self, d):
        num = np.log1p(np.clip(d[self.num].to_numpy(np.float64), 0, RAW_CAP))
        bits = [((d[c].to_numpy(np.int64)[:, None] >> np.arange(8)) & 1) for c in FLAG_COLS]
        return np.hstack([num] + bits).astype(np.float64)

    def transform(self, d):
        z = (self._raw(d) - self.mu) / self.sd
        if self.clip_z is not None:
            z = np.clip(z, -self.clip_z, self.clip_z)
        return z.astype(np.float32)


def split(d, seed, frac=(0.6, 0.2, 0.2)):
    """Stratified random split by Attack (NetFlow v2 has no timestamps)."""
    rng = np.random.default_rng(seed)
    parts = {"train": [], "val": [], "test": []}
    for _, g in d.groupby("Attack"):
        idx = rng.permutation(g.index.to_numpy())
        a = int(round(frac[0] * len(idx)))
        b = a + int(round(frac[1] * len(idx)))
        parts["train"].append(idx[:a]); parts["val"].append(idx[a:b]); parts["test"].append(idx[b:])
    return {k: d.loc[np.concatenate(v)].reset_index(drop=True) for k, v in parts.items()}

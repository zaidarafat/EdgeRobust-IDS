"""Build the deduplicated NF-ToN-IoT-v2 sample from the full 16.94M-row CSV.

pass 1  hash every flow's features (IPs, ports, DNS_QUERY_ID and labels
        excluded) in 100 MB pieces; pass 2 keep the first occurrence of each
        feature vector, drop vectors seen with >1 label, and sample
        120k Benign + up to 40k per attack class (all of the rarer ones),
        rng seed 20261203. Usage: python dedup_full.py NF-ToN-IoT-v2.csv out.csv.gz
"""
import io, json, os, sys
import numpy as np, pandas as pd

ID = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT", "DNS_QUERY_ID", "Label", "Attack"]
CL = ["Benign", "backdoor", "ddos", "dos", "injection", "mitm", "password", "ransomware", "scanning", "xss"]
CAP = np.array([120000] + [40000] * 9)


def pieces(path, step=100_000_000):
    sz = os.path.getsize(path); f = open(path, "rb"); hdr = f.readline(); offs = [f.tell()]; p = offs[0]
    while p + step < sz:
        p += step; f.seek(p); f.readline(); offs.append(f.tell())
    offs.append(sz)
    for a, b in zip(offs[:-1], offs[1:]):
        f.seek(a); yield pd.read_csv(io.BytesIO(hdr + f.read(b - a)))


def main(src, out):
    H, L = [], []
    for d in pieces(src):
        H.append(pd.util.hash_pandas_object(d[[c for c in d.columns if c not in ID]], index=False).to_numpy())
        L.append(d["Attack"].map({c: j for j, c in enumerate(CL)}).to_numpy(np.int8))
    h, lab = np.concatenate(H), np.concatenate(L)
    u, first, inv = np.unique(h, return_index=True, return_inverse=True)
    nl = np.bincount(np.unique(inv.astype(np.int64) * 16 + lab) // 16, minlength=len(u))
    keep = np.zeros(len(h), bool); keep[first] = True; keep &= nl[inv] == 1
    print(json.dumps({"rows": len(h), "unique": len(u), "conflicting": int((nl > 1).sum()),
                      **{CL[c]: int((keep & (lab == c)).sum()) for c in range(10)}}))
    rng = np.random.default_rng(20261203); sel = np.zeros(len(h), bool)
    for c in range(10):
        idx = np.where(keep & (lab == c))[0]
        sel[rng.choice(idx, min(CAP[c], len(idx)), replace=False)] = True
    parts, start = [], 0
    for d in pieces(src):
        s = sel[start:start + len(d)]; start += len(d); parts.append(d[s])
    pd.concat(parts, ignore_index=True).to_csv(out, index=False, compression="gzip")


if __name__ == "__main__":
    main(*sys.argv[1:3])

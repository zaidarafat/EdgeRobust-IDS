"""Build the deduplicated NetFlow v2 samples used in the paper from the full CSV files.

pass 1  hash every flow's features (IPs, ports, DNS_QUERY_ID and labels excluded) in
        100 MB pieces, caching each piece's hashes in --work (resumable);
pass 2  keep the first occurrence of each feature vector, drop vectors seen with more
        than one label, drop classes with fewer than --min-unique distinct records, and
        sample 120,000 Benign and up to 40,000 records per attack class (rng seed 20261203).

The paper's samples are reproduced exactly by
  python scripts/dedup_full.py NF-ToN-IoT-v2.csv nf_ton_iot_v2_unique.csv.gz --order sorted
  python scripts/dedup_full.py NF-CSE-CIC-IDS2018-v2.csv nf_cse_cic_ids2018_v2_unique.csv.gz --order appearance
(--order fixes the order in which classes draw from the random generator).
--max-seconds stops pass 1 early (exit code 3) so that it can be resumed by running again.
"""
import argparse, io, json, os, sys, time
import numpy as np, pandas as pd

ID = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT", "DNS_QUERY_ID", "Label", "Attack"]


def offsets(path, work, step=100_000_000):
    f = os.path.join(work, "offsets.json")
    if not os.path.exists(f):
        sz = os.path.getsize(path); h = open(path, "rb"); hdr = h.readline(); offs = [h.tell()]; p = offs[0]
        while p + step < sz:
            p += step; h.seek(p); h.readline(); offs.append(h.tell())
        offs.append(sz); json.dump({"hdr": hdr.decode(), "offs": offs}, open(f, "w"))
    return json.load(open(f))


def piece(path, o, i):
    h = open(path, "rb"); h.seek(o["offs"][i])
    return pd.read_csv(io.BytesIO(o["hdr"].encode() + h.read(o["offs"][i + 1] - o["offs"][i])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("out")
    ap.add_argument("--work", default="dedup_work")
    ap.add_argument("--order", choices=["sorted", "appearance"], required=True)
    ap.add_argument("--min-unique", type=int, default=100)
    ap.add_argument("--cap-benign", type=int, default=120000)
    ap.add_argument("--cap", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--max-seconds", type=float, default=None)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    o = offsets(a.src, a.work); n = len(o["offs"]) - 1; t0 = time.time()
    cf = os.path.join(a.work, "classes.json")
    CL = json.load(open(cf)) if os.path.exists(cf) else []
    for i in range(n):                                    # pass 1
        f = os.path.join(a.work, f"h{i:03d}.npz")
        if os.path.exists(f):
            continue
        if a.max_seconds and time.time() - t0 > a.max_seconds:
            print(f"pass 1 paused at piece {i}/{n}; run again to resume"); sys.exit(3)
        d = piece(a.src, o, i)
        for c in d.Attack.astype(str).unique():
            if c not in CL:
                CL.append(c)
        h = pd.util.hash_pandas_object(d[[c for c in d.columns if c not in ID]], index=False).to_numpy()
        lab = d.Attack.astype(str).map({c: j for j, c in enumerate(CL)}).to_numpy(np.int16)
        np.savez(f, h=h, lab=lab); json.dump(CL, open(cf, "w"))
    H, L = zip(*[(z["h"], z["lab"]) for z in (np.load(os.path.join(a.work, f"h{i:03d}.npz")) for i in range(n))])
    h, lab = np.concatenate(H), np.concatenate(L).astype(np.int64)
    u, first, inv = np.unique(h, return_index=True, return_inverse=True)
    nl = np.bincount(np.unique(inv.astype(np.int64) * 1024 + lab) // 1024, minlength=len(u))
    keep = np.zeros(len(h), bool); keep[first] = True; keep &= nl[inv] == 1
    stats = {"rows": int(len(h)), "unique": int(len(u)), "conflicting": int((nl > 1).sum()),
             "distinct_per_class": {c: int((keep & (lab == j)).sum()) for j, c in enumerate(CL)}}
    print(json.dumps(stats))
    rng = np.random.default_rng(a.seed); sel = np.zeros(len(h), bool)
    order = sorted(CL) if a.order == "sorted" else CL
    for c in order:                                       # pass 2
        idx = np.where(keep & (lab == CL.index(c)))[0]
        if len(idx) < a.min_unique:
            continue
        cap = a.cap_benign if c == "Benign" else a.cap
        sel[rng.choice(idx, min(cap, len(idx)), replace=False)] = True
    parts, start = [], 0
    for i in range(n):
        m = len(np.load(os.path.join(a.work, f"h{i:03d}.npz"))["h"]); s = sel[start:start + m]; start += m
        if s.any():
            d = piece(a.src, o, i); assert len(d) == m; parts.append(d[s])
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(a.out, index=False, compression="gzip")
    print(len(out), out.Attack.value_counts().to_dict())


if __name__ == "__main__":
    main()

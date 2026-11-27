"""CHO tuned when the preparations are counted in the objective.

The objective J does not count the signaling of any scheme. CHO can prepare cells
that are never used, so here the CHO setting is tuned with
    J_sig = J - (w_HO / 2) * (preparation rate - HO rate),
that is, a preparation that is not followed by an HO costs half of an executed HO
(the cost of an executed HO already includes its own preparation). Same grid, validation and test
episodes as bench6.py. Results are paired with the tuned A3 event of bench6.

Usage: python cho_signaling.py s1|s2|s3
"""
import os, sys, json, pickle
import numpy as onp

scen = sys.argv[1]
import bench6 as B6
from bench_summary import ci, per_episode

B = B6.B
W = B6.WEIGHTS


def Jsig(r, w):
    a, _ = W[w]
    return B.J(r, w) - 0.5 * a * max(r["prep"] - r["ho"], 0.0)


val_eps = [B.episode(200 + i) for i in range(B6.CFG["n_val"])]
test_eps = [B.episode(300 + i) for i in range(20)]
combos = [(e, d, tt) for e in B6.GRID["A3"] for d in B6.CHO_D for tt in B6.TTT if e - d >= B6.DP_MIN]   # v9 grid
runner = lambda ep, k: B6.run(ep, None, 0.0, k[2], cho=(k[0] - k[1], k[0]))
val = {k: [runner(ep, k) for ep in val_eps] for k in combos}
raw6 = pickle.load(open(os.path.join(B6.RAW_DIR, f"bench6_raw_{scen}{B6.TAG}.pkl"), "rb"))["raw"]
out = {}
for w in W:
    key = max(val, key=lambda k: onp.mean([Jsig(r, w) for r in val[k]]))
    res = [runner(ep, key) for ep in test_eps]
    a3 = per_episode(raw6["A3"], f"tuned_{w}", lambda r: B.J(r, w))
    a3sig = a3  # A3 has no preparation
    j = onp.array([B.J(r, w) for r in res])
    js = onp.array([Jsig(r, w) for r in res])
    out[w] = dict(setting=list(key), J=ci(j), J_sig=ci(js), J_minus_A3=ci(j - a3), Jsig_minus_A3=ci(js - a3sig),
                  prep=ci([r["prep"] for r in res]), ho=ci([r["ho"] for r in res]), hof=ci([r["hof"] for r in res]),
                  rlf=ci([r["rlf"] for r in res]), thr=ci([r["thr"] for r in res]))
    print(scen + B6.TAG, w, key, {k: [round(x, 2) for x in v] if isinstance(v, tuple) else v for k, v in out[w].items()}, flush=True)
json.dump(out, open(f"cho_signaling_{scen}{B6.TAG}.json", "w"), indent=1)

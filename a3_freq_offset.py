"""A3 event with a frequency-specific offset for the LEO carrier (S2, S3).

In 3GPP the A3 entry condition is Mn + Ofn + Ocn - Hys > Mp + Ofp + Ocp + Off, where Ofn
and Ofp are the offsets of the neighbour and serving frequencies. Here the offset of
the LEO carrier O_LEO is tuned together with the A3 offset and the TTT (the terrestrial
and UAV carrier has offset 0). Same validation and test episodes, objectives and
failure model as bench6.py; paired with the tuned A3 event and with the tuned
two-stage GAT+TOPSIS of bench6 (and, from v11, with the DDQN).

Usage: python a3_freq_offset.py s2|s3   (CMD_FAIL=0 for the model without command loss)
"""
import os, sys, json, pickle
import numpy as onp

scen = sys.argv[1]
import bench6 as B6
from bench_summary import ci, per_episode

B, V, M = B6.B, B6.V, B6.M
W = B6.WEIGHTS
LEO = (M.DOM == 3).astype(float)
OFS = [-6.0, -3.0, 0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0, 30.0]


def a3_ofs(o):
    def pol(ep, t, serving, loads):
        U = len(serving)
        r = ep["rsrp"][t] + o * LEO[None]
        best = onp.argmax(r, 1)
        return best, r[onp.arange(U), best] - r[onp.arange(U), serving]
    return pol


val_eps = [B.episode(200 + i) for i in range(B6.CFG["n_val"])]
test_eps = [B.episode(300 + i) for i in range(20)]
combos = [(o, m, tt) for o in OFS for m in B6.GRID["A3"] for tt in B6.TTT]
runner = lambda ep, k: B6.run(ep, a3_ofs(k[0]), k[1], k[2])
val = {k: [runner(ep, k) for ep in val_eps] for k in combos}
raw6 = pickle.load(open(os.path.join(B6.RAW_DIR, f"bench6_raw_{scen}{B6.TAG}.pkl"), "rb"))["raw"]
out, cache = {}, {}
for w in W:
    key = max(val, key=lambda k: onp.mean([B.J(r, w) for r in val[k]]))
    if key not in cache:
        cache[key] = [runner(ep, key) for ep in test_eps]
    res = cache[key]
    j = onp.array([B.J(r, w) for r in res])
    a3 = per_episode(raw6["A3"], f"tuned_{w}", lambda r: B.J(r, w))
    two = per_episode(raw6["Two-stage GAT+TOPSIS + DAgger"], f"tuned_{w}", lambda r: B.J(r, w))
    extra = {}
    if "DDQN" in raw6:  # v11: paired difference with the DDQN baseline
        extra["ddqn_minus"] = ci(per_episode(raw6["DDQN"], f"tuned_{w}", lambda r: B.J(r, w)) - j)
    out[w] = dict(setting=list(key), J=ci(j), minus_A3=ci(j - a3), two_stage_minus=ci(two - j), **extra,
                  **{k: ci([r[k] for r in res]) for k in ["ho", "pp", "rlf", "hof", "thr", "thr5", "share_leo"]})
    print(scen + B6.TAG, w, key, {k: [round(x, 2) for x in v] if isinstance(v, tuple) else v for k, v in out[w].items()}, flush=True)
json.dump(out, open(f"a3_freq_offset_{scen}{B6.TAG}.json", "w"), indent=1)

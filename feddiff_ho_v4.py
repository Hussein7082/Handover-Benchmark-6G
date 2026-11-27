"""
FedDiff-HO v4: hindsight label aligned with the evaluation objective.

v3 showed that the label charged a handover (0.15) but not a radio link
failure (RLF). In v4 the label simulates, for every candidate, the same RLF
rule as the evaluation (3-slot mean SINR below Qout for T310 slots), sets the
rate to zero for the 1 s outage, then uses the best-RSRP cell after
re-attachment. An RLF costs 10x a handover, the same ratio as in the
evaluation objective (0.2 per HO vs 2.0 per RLF). Applied to all methods.

Usage:
  python feddiff_ho_v4.py data
  python feddiff_ho_v4.py train <two|dfl|clf> <seed>
  python feddiff_ho_v4.py dagger <two|dfl|clf> <seed>
  python feddiff_ho_v4.py eval
"""
import os, sys
import numpy as onp
import feddiff_ho_pilot as P

D4 = os.path.join(P.OUT, "v4")
os.makedirs(D4, exist_ok=True)
P.OUT = D4
import feddiff_ho_v2 as V
V.OUT = D4
import feddiff_ho_v3 as V3
V3.OUT = D4
V3.GRID = {"A3": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0],
           "cc": [0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60],
           "prob": [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]}
CFG = P.CFG
RLF_PEN = 10 * CFG["ho_pen"]


def oracle_v4(ep, t, cand, serving, loads_traj):
    U, K = cand.shape
    W = CFG["W"]
    idx = onp.arange(U)[:, None]
    full = ep["sinr"][t - 1:t + 1 + W][:, idx, cand]  # W+2, U, K
    fut = full[2:]
    sm = (full[2:] + full[1:-1] + full[:-2]) / 3
    bad = sm < CFG["qout"]
    run = onp.zeros((U, K), int)
    rlf_t = onp.full((U, K), W)
    for i in range(W):
        run = onp.where(bad[i], run + 1, 0)
        rlf_t = onp.where((run >= CFG["t310"]) & (rlf_t == W), i, rlf_t)
    n = loads_traj[t + 1:t + 1 + W][:, cand] + (cand != serving[:, None])[None]
    rate = onp.log2(1 + 10 ** (fut / 10)) / onp.maximum(n, 1)
    wi = onp.arange(W)[:, None]
    best = onp.argmax(ep["rsrp"][t + 1:t + 1 + W], 2)  # W, U
    bs = ep["sinr"][t + 1:t + 1 + W][wi, onp.arange(U)[None], best]
    bl = loads_traj[t + 1:t + 1 + W][wi, best] + 1
    brate = onp.log2(1 + 10 ** (bs / 10)) / bl
    i3 = onp.arange(W)[:, None, None]
    eff = onp.where(i3 <= rlf_t[None], rate,
                    onp.where(i3 <= rlf_t[None] + CFG["rlf_outage"], 0.0, brate[:, :, None]))
    ho = cand != serving[:, None]
    hof_risk = (fut[:CFG["ttt"] + 1] < CFG["qout"]).any(0)
    return (eff.mean(0) * (1 - ho * CFG["ho_interrupt"] / W) - CFG["ho_pen"] * ho
            - RLF_PEN * (rlf_t < W) - 1.0 * ho * hof_risk)


P.oracle_utility = oracle_v4

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "data":
        P.stage_data()
    elif cmd == "train":
        V.train(sys.argv[2], int(sys.argv[3]))
    elif cmd == "dagger":
        V3.dagger(sys.argv[2], int(sys.argv[3]))
    elif cmd == "eval":
        V3.stage_eval()

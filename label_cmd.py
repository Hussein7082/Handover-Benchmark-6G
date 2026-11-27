"""
Learned schemes trained with the same failure model as the evaluation (v8).

The v4 label (feddiff_ho_v4.oracle_v4) charges the risk that the target link fails
during the TTT, but not the loss of the HO command on the serving link. Here:
  - the label adds the command loss: an HO to k != s has the HOF cost c_HOF when the
    3-slot mean SINR of the serving cell is below Qout at least once in slots
    t+1 .. t+N_TTT+1 (the same window as the target-side risk); the two risks are
    not added twice;
  - the data are collected with the A3 event, and the DAgger states with the learned
    policy, both with rollout6 and the command loss (CMD_FAIL = True).
Outputs go to v4c/ (S1), v5c/ (S2), v7c/ (S3); the v4/v5/v7 models are not changed.

Usage: python label_cmd.py s1|s2|s3 data | train <m> <seed> | dagger <m> <seed>
"""
import os, sys, time, pickle
import numpy as onp

SCEN = sys.argv[1]
if SCEN == "s1":
    import feddiff_ho_v4 as M
    DIR = M.D4
    P, V, V3 = M.P, M.V, M.V3
    EXTRA = DOM = None
else:
    M = __import__("feddiff_ho_v5" if SCEN == "s2" else "feddiff_ho_v7")
    DIR = M.D5 if SCEN == "s2" else M.D7
    P, V, V3 = M.P, M.V, M.V3
    EXTRA, DOM = M.EXTRA, M.DOM
CFG = P.CFG
DC = DIR.rstrip("/") + "c"
os.makedirs(DC, exist_ok=True)
P.OUT = V.OUT = V3.OUT = DC
import rollout6 as R
R.CMD_FAIL = True
ROLL = R.make_rollout(P, CFG, extra=EXTRA, dom=DOM)
V.rollout = ROLL
ORACLE = P.oracle_utility  # oracle_v4


def oracle_cmd(ep, t, cand, serving, loads_traj):
    U, K = cand.shape
    ttt = CFG["ttt"]
    idx = onp.arange(U)
    base = ORACLE(ep, t, cand, serving, loads_traj)
    ho = cand != serving[:, None]
    tgt_risk = (ep["sinr"][t + 1:t + 2 + ttt][:, idx[:, None], cand] < CFG["qout"]).any(0)  # U, K
    ss = ep["sinr"][t - 1:t + 2 + ttt][:, idx, serving]                                     # ttt+3, U
    sm = (ss[2:] + ss[1:-1] + ss[:-2]) / 3                                                  # slots t+1 .. t+ttt+1
    cmd_risk = (sm < CFG["qout"]).any(0)[:, None]
    return base - 1.0 * ho * cmd_risk * (~tgt_risk)


P.oracle_utility = oracle_cmd


def stage_data():
    t0 = time.time()
    sets = {}
    for name, n, base in [("train", CFG["n_train"], 100), ("val", CFG["n_val"], 200)]:
        parts = []
        for i in range(n):
            ep = P.episode(base + i)
            parts.append(V3.build_samples(ep, *ROLL(ep, V.a3, CFG["a3_offset"], CFG["ttt"], record=True)))
        sets[name] = {k: onp.concatenate([p[k] for p in parts]) for k in parts[0]}
        print(f"[{SCEN}] {name}: {len(sets[name]['X'])} samples ({time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(DC, "data.pkl"), "wb") as f:
        pickle.dump(sets, f)


if __name__ == "__main__":
    cmd = sys.argv[2]
    if cmd == "data":
        stage_data()
    elif cmd == "train":
        V.train(sys.argv[3], int(sys.argv[4]))
    elif cmd == "dagger":
        V3.dagger(sys.argv[3], int(sys.argv[4]))

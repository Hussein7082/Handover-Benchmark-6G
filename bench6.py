"""
Benchmark v6: ten schemes under one protocol, with the HO command failure model
(v11: eleven schemes, the DDQN baseline of ddqn.py is added).

Changes from bench.py / a5_a2a3.py / weak_a3.py (all merged here):
  - rollout6: a legacy HO fails when the filtered serving SINR is below Qout at
    execution (HO command lost). CMD_FAIL=0 in the environment switches it off
    (sensitivity check, same model as the earlier results).
  - two new schemes: conditional handover (CHO, Rel-16) and velocity-adaptive TOPSIS.
  - the learned schemes are the DAgger versions (5 seeds each).
Every scheme: default setting, and tuned setting chosen on the same validation
episodes for each of the three objective weightings; tested on the same 20 episodes.

Usage: python bench6.py s1|s2|s3
"""
import os, sys, time, pickle, itertools
import numpy as onp

SCEN = sys.argv[1]
sys.argv = [sys.argv[0], "s2" if SCEN == "s3" else SCEN]
import bench as B
import rollout6 as R
if SCEN == "s3":  # S3: edge of the terrestrial network (feddiff_ho_v7); same cells and code as S2
    import feddiff_ho_v7 as M7
    B.episode, B.DIR = M7.episode7, M7.D7

R.CMD_FAIL = os.environ.get("CMD_FAIL", "1") == "1"
OBJ = os.environ.get("OBJ", "mean")          # "tail": objective with the 5th-percentile throughput
LABEL = os.environ.get("LABEL", "v4")        # "cmd": learned models trained with the command-loss label (label_cmd.py)
TAG = ("" if R.CMD_FAIL else "_nocmd") + ("_tail" if OBJ == "tail" else "") + ("_lv4" if (LABEL == "v4" and R.CMD_FAIL) else "")
RAW_DIR = B.DIR                              # raw results always go to v4/, v5/, v7/
if LABEL == "cmd":
    B.DIR = B.DIR.rstrip("/") + "c"
    B.P.OUT = B.V.OUT = B.DIR                # data.pkl of the command-loss label (two-stage weight grid)
P, V, M, CFG = B.P, B.V, B.M, B.CFG
MULTI = SCEN in ("s2", "s3")
ROLL = R.make_rollout(P, CFG, extra=(M.EXTRA if MULTI else None), dom=(M.DOM if MULTI else None))
V.rollout = ROLL
QUICK = os.environ.get("QUICKB") == "1"
ONLY = os.environ.get("ONLY", "")             # "ddqn": run the DDQN only and add it to the stored raw results
import ddqn_net as DQN
SEEDS = [1] if QUICK else [1, 2, 3, 4, 5]
TTT = [1, 2, 4, 8, 16]                       # v9: 100 to 1600 ms (one slot is the shortest TTT)
CHO_D = [1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 30.0, 40.0]   # v9: difference d_e - d_p
DP_MIN = -15.0                               # 3GPP range of the A3 offset: d_p = d_e - d >= -15 dB
WEIGHTS = B.WEIGHTS
if OBJ == "tail":
    # J_tail = (mean + 5th-percentile throughput) / 2 - w_HO * HO rate - w_F * (RLF + HOF) rates, base weights
    WEIGHTS = {"base": B.WEIGHTS["base"]}
    def _jtail(r, w):
        a, b = WEIGHTS[w]
        return 0.5 * (r["thr"] + r["thr5"]) - a * r["ho"] - b * (r["rlf"] + r["hof"])
    B.J = _jtail
# grids of bench.py extended with 0 (and 0.5 dB for A3): with the command failure model a
# small offset can be the best choice, and a tuned value must not sit on the grid edge.
# v9: the grids were extended again after the grid-edge check (edge_check.py, edge_check2.py,
# cho_retune.py); the stored results were updated with patch_v9.py and match a full run.
GRID = {"A3": [0.0, 0.5] + B.GRID["A3"], "cc": [0.0] + B.GRID["cc"] + [0.8, 1.0], "prob": [0.0] + B.GRID["prob"],
        "q": [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]}   # v11: Q-value margin of the DDQN


# ---------------------------------------------------------------- generic evaluation
def run(ep, pol, mg, tt, cho=None):
    tp = B.Timed(pol) if pol is not None else None
    r = ROLL(ep, tp, mg, tt, cho=cho)
    r["interrupt_ms"] = (r["ho"] * CFG["ho_interrupt"] + (r["rlf"] + r["hof"]) * CFG["rlf_outage"]) * CFG["dt"] * 1000
    r["decision_ms"] = 1000 * tp.t / max(tp.n, 1) if tp is not None else 0.0
    return r


def evaluate(runner, combos, default, val_eps, test_eps):
    """runner(ep, key) -> result dict. Tune key on validation episodes for each weighting."""
    val = {k: [runner(ep, k) for ep in val_eps] for k in combos}
    chosen = {w: max(val, key=lambda k: onp.mean([B.J(r, w) for r in val[k]])) for w in WEIGHTS}
    settings = {"default": default} | {f"tuned_{w}": chosen[w] for w in WEIGHTS}
    cache, out = {}, {}
    for name, key in settings.items():
        if key not in cache:
            cache[key] = [runner(ep, key) for ep in test_eps]
        out[name] = cache[key]
    return out, {k: list(v) for k, v in settings.items()}


# ---------------------------------------------------------------- schemes
def a5(t1, t2):
    def pol(ep, t, serving, loads):
        U = len(serving)
        r = ep["rsrp"][t]
        rs = r[onp.arange(U), serving]
        rn = r.copy()
        rn[onp.arange(U), serving] = -1e9
        best = onp.argmax(rn, 1)
        ok = (rs < t1) & (rn[onp.arange(U), best] > t2)
        return best, onp.where(ok, 1.0, -1.0)
    return pol


def a2a3(a2, off):
    def pol(ep, t, serving, loads):
        best, gap = V.a3(ep, t, serving, loads)
        rs = ep["rsrp"][t][onp.arange(len(serving)), serving]
        return best, onp.where(rs < a2, gap - off, -1e9)
    return pol


W_LOW = onp.array([0.50, 0.10, 0.20, 0.20])   # capacity, RSRP trend, load, HO cost
W_HIGH = onp.array([0.25, 0.25, 0.10, 0.40])
V_MAX = 120 / 3.6


def va_topsis_score(ep, t, serving, loads, cand, X):
    """Velocity-adaptive TOPSIS: the weights move from W_LOW to W_HIGH with the UE speed.
    A fast UE gives more weight to the HO cost and to the RSRP trend of the candidate."""
    U = len(serving)
    idx = onp.arange(U)[:, None]
    h = CFG["hist"]
    cap = onp.log2(1 + 10 ** (ep["sinr"][t][idx, cand] / 10)) + 0.05
    trend = (ep["rsrp"][t][idx, cand] - ep["rsrp"][t - h][idx, cand]) / (h * CFG["dt"])
    trend = onp.clip(trend, -20.0, 20.0) + 20.5                       # benefit, > 0
    Xd = onp.stack([cap, trend, loads[cand] / 10 + 0.1, P.hocost(cand, serving)], -1)
    a = onp.clip(ep["v"] / V_MAX, 0, 1)[:, None]
    w = (1 - a) * W_LOW + a * W_HIGH
    return P.topsis_cc(Xd, w)


def add_ddqn(add, pol_runner, combos, grid):
    """DDQN baseline (ddqn.py): Q-values of the candidates as scores, same execution rule and
    feasibility filter as the other learned schemes. Default: margin 0 and a TTT of one slot,
    the setting used during its training."""
    for seed in SEEDS:
        par = pickle.load(open(os.path.join(B.DIR, f"params_ddqn_s{seed}.pkl"), "rb"))
        add("DDQN", pol_runner(V.scored(DQN.q_score(par))), combos(grid["q"]), (0.0, 1), seed)


def main():
    t0 = time.time()
    n_test = 2 if QUICK else 20
    val_eps = [B.episode(200 + i) for i in range(CFG["n_val"])]
    test_eps = [B.episode(300 + i) for i in range(n_test)]
    data = P.load_data()
    raw, params = {}, {}

    def add(name, runner, combos, default, seed=0):
        res, st = evaluate(runner, combos, default, val_eps, test_eps)
        raw.setdefault(name, {})[seed] = res
        params.setdefault(name, {})[seed] = st
        print(f"[{SCEN}{TAG}] {name} s{seed}: {st} ({time.time() - t0:.0f}s)", flush=True)

    grid = GRID if not QUICK else {k: v[:2] for k, v in GRID.items()}
    combos = lambda g: [(m, t) for m in g for t in TTT]
    pol_runner = lambda pol: (lambda ep, k: run(ep, pol, k[0], k[1]))

    raw_path = os.path.join(RAW_DIR, f"bench6_raw_{SCEN}{TAG}.pkl")
    if ONLY == "ddqn":  # v11: add the DDQN to the stored results of the other schemes (same episodes and protocol)
        old = pickle.load(open(raw_path, "rb"))
        raw, params = old["raw"], old["params"]
        raw.pop("DDQN", None)
        params.pop("DDQN", None)
        add_ddqn(add, pol_runner, combos, grid)
        old.update(raw=raw, params=params)
        with open(raw_path, "wb") as f:
            pickle.dump(old, f)
        print(f"[{SCEN}{TAG}] DDQN added to {raw_path} ({time.time() - t0:.0f}s)", flush=True)
        return
    add("A3", pol_runner(V.a3), combos(grid["A3"]), (3.0, 2))
    T1S = [-75.0, -70.0, -66.0, -62.0, -58.0, -54.0, -50.0, -46.0]
    T2S = [-80.0, -75.0, -70.0, -66.0, -62.0, -58.0, -54.0, -50.0]
    A2S = [-75.0, -70.0, -66.0, -62.0, -58.0, -54.0, -50.0, -45.0, -40.0, -35.0, -30.0]
    if QUICK:
        T1S, T2S, A2S = T1S[:2], T2S[:2], A2S[:2]
    add("A2+A3", lambda ep, k: run(ep, a2a3(k[0], k[1]), 0.0, k[2]),
        [(a, o, tt) for a in A2S for o in grid["A3"] for tt in TTT], (-66.0, 3.0, 2))
    add("A5", lambda ep, k: run(ep, a5(k[0], k[1]), 0.0, k[2]),
        [(a, b, tt) for a in T1S for b in T2S for tt in TTT], (-66.0, -70.0, 2))
    if MULTI:
        add("A3 + time condition", pol_runner(M.a3_time), combos(grid["A3"]), (3.0, 2))
    add("CHO", lambda ep, k: run(ep, None, 0.0, k[2], cho=(k[0] - k[1], k[0])),
        [(e, d, tt) for e in grid["A3"] for d in CHO_D for tt in TTT if e - d >= DP_MIN], (3.0, 2.0, 2))
    add("Entropy-TOPSIS", pol_runner(V.scored(V.entropy_score)), combos(grid["cc"]), (0.0, 2))
    add("Velocity-adaptive TOPSIS", pol_runner(V.scored(va_topsis_score)), combos(grid["cc"]), (0.0, 2))
    names = {"two": "Two-stage GAT+TOPSIS", "clf": "Black-box GAT classifier", "dfl": "GAT + differentiable TOPSIS"}
    for seed in SEEDS:
        par = {m: pickle.load(open(os.path.join(B.DIR, f"params_{m}_dag_s{seed}.pkl"), "rb")) for m in names}
        w_two, _ = P.grid_weights(par["two"], data["val"])
        for m, nm in names.items():
            pol = V.scored(V.learned_score(m, par[m], w_two))
            add(nm + " + DAgger", pol_runner(pol), combos(grid["prob" if m == "clf" else "cc"]), (0.0, 2), seed)
    add_ddqn(add, pol_runner, combos, grid)
    weak = {f"{mg:g} dB / {tt * 100} ms": [run(ep, V.a3, mg, tt) for ep in test_eps] for mg, tt in [(0.0, 1), (1.0, 1), (2.0, 1)]}
    with open(raw_path, "wb") as f:
        pickle.dump(dict(raw=raw, params=params, weak=weak, weights=WEIGHTS, cmd_fail=R.CMD_FAIL, obj=OBJ, label=LABEL,
                         test_seeds=[300 + i for i in range(n_test)]), f)
    print(f"[{SCEN}{TAG}] done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

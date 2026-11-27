"""
FedDiff-HO v2 protocol (fair comparison).

Changes from the pilot, applied identically to every method:
  1. Execution rule tuned per method on validation episodes:
     margin (dB for A3, score gap for the others) and time-to-trigger.
  2. Feasibility filter: a candidate whose current measured SINR is below
     Qout + 3 dB cannot be selected (serving cell always allowed). A3 is
     left as specified by 3GPP.
  3. Learned models trained with 5 seeds (initialization and batch order).
  4. Metrics computed per (seed, test episode); 95% confidence intervals.

Usage:
  python feddiff_ho_v2.py train <two|dfl|clf> <seed>
  python feddiff_ho_v2.py eval
"""
import os, sys, json, time, pickle
import numpy as onp
from autograd import grad
import feddiff_ho_pilot as P

OUT = os.path.join(P.OUT, "v2")
os.makedirs(OUT, exist_ok=True)
CFG = P.CFG
SEEDS = [1, 2, 3, 4, 5]
EPOCHS = 15
FEAS_DB = CFG["qout"] + 3.0
GRID_TTT = [1, 2, 4]
GRID_MARGIN = {
    "A3": [1.0, 2.0, 3.0, 4.0, 5.0],
    "cc": [0.02, 0.05, 0.10, 0.15, 0.20],
    "prob": [0.05, 0.10, 0.20, 0.30, 0.40],
}


# ---------------------------------------------------------------- training
def train(mode, seed):
    t0 = time.time()
    D = P.load_data()["train"]
    p = P.init_params(seed)
    m = {k: onp.zeros_like(v) for k, v in p.items()}
    s = {k: onp.zeros_like(v) for k, v in p.items()}
    g = grad(P.loss_fn)
    N, B, step = len(D["X"]), CFG["batch"], 0
    for e in range(EPOCHS):
        perm = onp.random.default_rng(seed * 1000 + e).permutation(N)
        for i in range(0, N - B + 1, B):
            j = perm[i:i + B]
            gr = g(p, D["X"][j], D["Y"][j], D["lab"][j], D["ho"][j], D["spd"][j], mode)
            step += 1
            for k in p:
                m[k] = 0.9 * m[k] + 0.1 * gr[k]
                s[k] = 0.999 * s[k] + 0.001 * gr[k] ** 2
                p[k] = p[k] - CFG["lr"] * (m[k] / (1 - 0.9 ** step)) / (onp.sqrt(s[k] / (1 - 0.999 ** step)) + 1e-8)
    with open(os.path.join(OUT, f"params_{mode}_s{seed}.pkl"), "wb") as f:
        pickle.dump(p, f)
    print(f"[{mode} s{seed}] trained {EPOCHS} epochs in {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- rollout with tunable rule
def rollout(ep, policy, margin, ttt, record=False):
    """policy(ep,t,serving,loads) -> (target, gap); HO when gap >= margin for ttt slots."""
    T, U = ep["sinr"].shape[:2]
    serving = onp.argmax(ep["rsrp"][0], 1)
    pend_tgt = -onp.ones(U, int)
    pend_cnt = onp.zeros(U, int)
    below = onp.zeros(U, int)
    outage = onp.zeros(U, int)
    last_ho = -onp.ones(U, int) * 1000
    prev_cell = -onp.ones(U, int)
    st = dict(ho=0, pp=0, rlf=0, hof=0)
    thr = onp.zeros((T, U))
    idx = onp.arange(U)
    serv_traj = onp.zeros((T, U), int)
    loads_traj = onp.zeros((T, P.NB))
    for t in range(T):
        loads = onp.bincount(serving, minlength=P.NB).astype(float)
        serv_traj[t] = serving
        loads_traj[t] = loads
        s_sinr = ep["sinr"][t, idx, serving]
        rate = CFG["bw_mhz"] * onp.log2(1 + 10 ** (s_sinr / 10)) / onp.maximum(loads[serving], 1)
        thr[t] = onp.where(outage > 0, 0.0, rate)
        outage = onp.maximum(outage - 1, 0)
        sm = ep["sinr"][max(0, t - 2):t + 1, idx, serving].mean(0)
        below = onp.where(sm < CFG["qout"], below + 1, 0)
        rlf = (below >= CFG["t310"]) & (outage == 0)
        if rlf.any():
            st["rlf"] += int(rlf.sum())
            serving = onp.where(rlf, onp.argmax(ep["rsrp"][t], 1), serving)
            outage = onp.where(rlf, CFG["rlf_outage"], outage)
            below[rlf] = 0
            pend_cnt[rlf] = 0
        if t < CFG["hist"] or t > T - CFG["Lmax"] - 2:
            continue
        tgt, gap = policy(ep, t, serving, loads)
        ok = (gap >= margin) & (tgt != serving)
        same = ok & (tgt == pend_tgt)
        pend_cnt = onp.where(same, pend_cnt + 1, onp.where(ok, 1, 0))
        pend_tgt = onp.where(ok, tgt, -1)
        do = (pend_cnt >= ttt) & (outage == 0)
        for u in onp.where(do)[0]:
            b = tgt[u]
            st["ho"] += 1
            if ep["sinr"][t, u, b] < CFG["qout"]:
                st["hof"] += 1
                outage[u] = CFG["rlf_outage"]
                b = onp.argmax(ep["rsrp"][t, u])
            elif b == prev_cell[u] and t - last_ho[u] <= CFG["pp_window"]:
                st["pp"] += 1
            prev_cell[u], last_ho[u] = serving[u], t
            serving[u] = b
            thr[t, u] *= (1 - CFG["ho_interrupt"])
            pend_cnt[u] = 0
            pend_tgt[u] = -1
    minutes = U * (T - CFG["Lmax"] - 2 - CFG["hist"]) * CFG["dt"] / 60
    th = thr[CFG["hist"]:T - CFG["Lmax"] - 2].mean(0)
    if record:
        return serv_traj, loads_traj
    return dict(ho=st["ho"] / minutes, pp=100 * st["pp"] / max(st["ho"], 1),
                rlf=st["rlf"] / minutes, hof=st["hof"] / minutes,
                hof_pct=100 * st["hof"] / max(st["ho"], 1),
                thr=float(th.mean()), thr5=float(onp.percentile(th, 5)))


def objective(r):
    """Validation objective used to tune every method (same for all)."""
    return r["thr"] - 0.2 * r["ho"] - 2.0 * (r["rlf"] + r["hof"])


# ---------------------------------------------------------------- policies
def a3(ep, t, serving, loads):
    U = len(serving)
    r = ep["rsrp"][t]
    best = onp.argmax(r, 1)
    return best, r[onp.arange(U), best] - r[onp.arange(U), serving]


def scored(score_fn):
    def pol(ep, t, serving, loads):
        cand = P.candidates(ep, t, serving)
        X = P.features(ep, t, serving, loads, cand)
        sc = onp.array(score_fn(ep, t, serving, loads, cand, X), dtype=float)
        U = len(serving)
        is_s = cand == serving[:, None]
        feas = (ep["sinr"][t][onp.arange(U)[:, None], cand] >= FEAS_DB) | is_s
        sc = onp.where(feas, sc, -1e9)
        k = onp.argmax(sc, 1)
        tgt = cand[onp.arange(U), k]
        gap = sc[onp.arange(U), k] - (sc * is_s).sum(1)
        return tgt, gap
    return pol


def entropy_score(ep, t, serving, loads, cand, X):
    U = len(serving)
    idx = onp.arange(U)[:, None]
    cap = onp.log2(1 + 10 ** (ep["sinr"][t][idx, cand] / 10)) + 0.05
    Xd = onp.stack([cap, onp.full(cap.shape, 0.5), loads[cand] / 10 + 0.1, P.hocost(cand, serving)], -1)
    w = P.entropy_weights(Xd)
    w[:, 1] = 0
    w = w / w.sum(1, keepdims=True)
    return P.topsis_cc(Xd, w)


def learned_score(mode, p, w_fixed=None, wlog=None):
    def sf(ep, t, serving, loads, cand, X):
        H, _ = P.encode(p, X)
        if mode == "clf":
            return P.softmax(onp.dot(H, p["Q"])[..., 0], 1)
        crit = P.predict_criteria(p, H)
        if mode == "dfl":
            w = P.predict_weights(p, H, onp.eye(4)[ep["spd_cls"]])
            if wlog is not None and t % 10 == 0:
                wlog.append((onp.array(w), ep["spd_cls"].copy()))
        else:
            w = onp.tile(w_fixed, (len(X), 1))
        return P.topsis_cc(P.decision_matrix(crit, P.hocost(cand, serving)), w)
    return sf


# ---------------------------------------------------------------- evaluation
def tune(pol, kind, val_eps):
    best, arg = -1e9, None
    for mg in GRID_MARGIN[kind]:
        for tt in GRID_TTT:
            J = onp.mean([objective(rollout(ep, pol, mg, tt)) for ep in val_eps])
            if J > best:
                best, arg = J, (mg, tt)
    return arg, best


def ci95(x):
    x = onp.asarray(x, float)
    n = len(x)
    tq = {5: 2.776, 25: 2.064}.get(n, 1.96)
    return float(x.mean()), float(tq * x.std(ddof=1) / onp.sqrt(n)) if n > 1 else 0.0


def stage_eval():
    t0 = time.time()
    data = P.load_data()
    val_eps = [P.episode(200 + i) for i in range(CFG["n_val"])]
    test_eps = [P.episode(300 + i) for i in range(CFG["n_test"])]
    rows, tuned, wlog = {}, {}, []

    def run(name, pol, kind, seed=None):
        arg, J = tune(pol, kind, val_eps)
        tuned[f"{name}" + (f" s{seed}" if seed else "")] = dict(margin=arg[0], ttt=arg[1], val_J=J)
        res = [rollout(ep, pol, *arg) for ep in test_eps]
        rows.setdefault(name, []).extend(res)
        print(f"{name} {'s' + str(seed) if seed else ''}: margin {arg[0]} ttt {arg[1]} ({time.time() - t0:.0f}s)", flush=True)

    run("A3", a3, "A3")
    run("Entropy-TOPSIS", scored(entropy_score), "cc")
    offline = {}
    for seed in SEEDS:
        par = {m: pickle.load(open(os.path.join(OUT, f"params_{m}_s{seed}.pkl"), "rb")) for m in ["two", "dfl", "clf"]}
        w_two, _ = P.grid_weights(par["two"], data["val"])
        for m in ["two", "dfl", "clf"]:
            sc, extra = P.offline_scores(m, par[m], data["val"], w_two)
            r, acc = P.regret(sc, data["val"])
            mse = None if extra is None else float(onp.mean((extra[0] - data["val"]["Y"]) ** 2))
            offline.setdefault(m, []).append(dict(regret=r, match=acc, mse=mse))
        run("Two-stage GAT+TOPSIS", scored(learned_score("two", par["two"], w_two)), "cc", seed)
        run("Black-box GAT classifier", scored(learned_score("clf", par["clf"])), "prob", seed)
        run("Decision-focused (ours)", scored(learned_score("dfl", par["dfl"], wlog=wlog)), "cc", seed)

    keys = ["ho", "pp", "rlf", "hof", "hof_pct", "thr", "thr5"]
    table = {n: {k: ci95([r[k] for r in rs]) for k in keys} | {"n": len(rs)} for n, rs in rows.items()}
    # paired comparison: ours vs two-stage on the same (seed, episode)
    a, b = rows["Decision-focused (ours)"], rows["Two-stage GAT+TOPSIS"]
    paired = {k: ci95([x[k] - y[k] for x, y in zip(a, b)]) for k in keys}
    W = onp.concatenate([w for w, _ in wlog])
    S = onp.concatenate([s for _, s in wlog])
    wsp = {f"{CFG['speeds_kmh'][c]} km/h": W[S == c].mean(0).tolist() for c in range(4)}
    off = {m: {k: ci95([d[k] for d in v]) for k in ["regret", "match"] + (["mse"] if m != "clf" else [])}
           for m, v in offline.items()}
    out = dict(table=table, paired_ours_minus_two=paired, tuned=tuned, offline=off, weights_by_speed=wsp,
               protocol=dict(seeds=SEEDS, epochs=EPOCHS, feas_db=FEAS_DB, grid_ttt=GRID_TTT,
                             grid_margin=GRID_MARGIN, objective="thr - 0.2*HO - 2*(RLF + HOF)"))
    with open(os.path.join(OUT, "results_v2.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"eval done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], int(sys.argv[3]))
    else:
        stage_eval()

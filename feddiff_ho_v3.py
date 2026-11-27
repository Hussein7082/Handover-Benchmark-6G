"""
FedDiff-HO v3: on-policy data aggregation (DAgger) for all learned methods.

The v2 models were trained only on states visited by the A3 policy. Online, a
learned policy visits other states (e.g. a fading serving cell kept longer).
Here each learned model is fine-tuned for 2 iterations on the union of the
original data and states collected by its own rollouts on the training
episodes, labelled with the same hindsight oracle. The same procedure and the
same budget are applied to the two-stage model, the classifier and ours.

Usage:
  python feddiff_ho_v3.py dagger <two|dfl|clf> <seed>
  python feddiff_ho_v3.py eval
"""
import os, sys, json, time, pickle
import numpy as onp
from autograd import grad
import feddiff_ho_pilot as P
import feddiff_ho_v2 as V

OUT = V.OUT
CFG = P.CFG
ITERS, FT_EPOCHS = 2, 5
COLLECT = {"two": ("cc", 0.10, 2), "dfl": ("cc", 0.10, 2), "clf": ("prob", 0.20, 2)}
GRID = {"A3": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "cc": [0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40],
        "prob": [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60]}


def build_samples(ep, serv_traj, loads_traj):
    out = {k: [] for k in ["X", "Y", "U", "lab", "ho", "spd"]}
    for t in range(CFG["hist"], CFG["T"] - CFG["Lmax"] - 2, 2):
        sv, loads = serv_traj[t], loads_traj[t]
        cand = P.candidates(ep, t, sv)
        out["X"].append(P.features(ep, t, sv, loads, cand))
        out["Y"].append(P.future_targets(ep, t, cand, loads_traj[t + CFG["H"]]))
        u = P.oracle_utility(ep, t, cand, sv, loads_traj)
        out["U"].append(u)
        out["lab"].append(onp.argmax(u, 1))
        out["ho"].append(P.hocost(cand, sv))
        out["spd"].append(onp.eye(4)[ep["spd_cls"]])
    return {k: onp.concatenate(v) for k, v in out.items()}


def policy_for(mode, p, w_two):
    return V.scored(V.learned_score(mode, p, w_two))


def finetune(p, D, mode, seed, it):
    m = {k: onp.zeros_like(v) for k, v in p.items()}
    s = {k: onp.zeros_like(v) for k, v in p.items()}
    g = grad(P.loss_fn)
    N, B, step = len(D["X"]), CFG["batch"], 0
    lr = CFG["lr"] / 3
    for e in range(FT_EPOCHS):
        perm = onp.random.default_rng(seed * 7919 + it * 101 + e).permutation(N)
        for i in range(0, N - B + 1, B):
            j = perm[i:i + B]
            gr = g(p, D["X"][j], D["Y"][j], D["lab"][j], D["ho"][j], D["spd"][j], mode)
            step += 1
            for k in p:
                m[k] = 0.9 * m[k] + 0.1 * gr[k]
                s[k] = 0.999 * s[k] + 0.001 * gr[k] ** 2
                p[k] = p[k] - lr * (m[k] / (1 - 0.9 ** step)) / (onp.sqrt(s[k] / (1 - 0.999 ** step)) + 1e-8)
    return p


def dagger(mode, seed):
    t0 = time.time()
    data = P.load_data()
    agg = {k: v.copy() for k, v in data["train"].items()}
    p = pickle.load(open(os.path.join(OUT, f"params_{mode}_s{seed}.pkl"), "rb"))
    train_eps = [P.episode(100 + i) for i in range(CFG["n_train"])]
    _, margin, ttt = COLLECT[mode]
    for it in range(ITERS):
        w_two = P.grid_weights(p, data["val"])[0] if mode == "two" else None
        pol = policy_for(mode, p, w_two)
        new = [build_samples(ep, *V.rollout(ep, pol, margin, ttt, record=True)) for ep in train_eps]
        for k in agg:
            agg[k] = onp.concatenate([agg[k]] + [n[k] for n in new])
        p = finetune(p, agg, mode, seed, it)
        print(f"[{mode} s{seed}] DAgger iter {it + 1}: {len(agg['X'])} samples ({time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(OUT, f"params_{mode}_dag_s{seed}.pkl"), "wb") as f:
        pickle.dump(p, f)


def tune(pol, kind, val_eps):
    best, arg = -1e9, None
    for mg in GRID[kind]:
        for tt in V.GRID_TTT:
            J = onp.mean([V.objective(V.rollout(ep, pol, mg, tt)) for ep in val_eps])
            if J > best:
                best, arg = J, (mg, tt)
    return arg, best


def stage_eval():
    t0 = time.time()
    data = P.load_data()
    val_eps = [P.episode(200 + i) for i in range(CFG["n_val"])]
    test_eps = [P.episode(300 + i) for i in range(CFG["n_test"])]
    rows, tuned, offline, wlog = {}, {}, {}, []

    def run(name, pol, kind, seed=None):
        arg, J = tune(pol, kind, val_eps)
        tuned[name + (f" s{seed}" if seed else "")] = dict(margin=arg[0], ttt=arg[1], val_J=J)
        rows.setdefault(name, []).extend(V.rollout(ep, pol, *arg) for ep in test_eps)
        print(f"{name} {seed or ''}: margin {arg[0]} ttt {arg[1]} ({time.time() - t0:.0f}s)", flush=True)

    run("A3", V.a3, "A3")
    run("Entropy-TOPSIS", V.scored(V.entropy_score), "cc")
    names = {"two": "Two-stage GAT+TOPSIS", "clf": "Black-box GAT classifier", "dfl": "Decision-focused (ours)"}
    for seed in V.SEEDS:
        for suffix in ["", "_dag"]:
            par = {m: pickle.load(open(os.path.join(OUT, f"params_{m}{suffix}_s{seed}.pkl"), "rb")) for m in names}
            w_two, _ = P.grid_weights(par["two"], data["val"])
            for m, nm in names.items():
                label = nm + (" + DAgger" if suffix else "")
                sc, extra = P.offline_scores(m, par[m], data["val"], w_two)
                r, acc = P.regret(sc, data["val"])
                offline.setdefault(label, []).append(dict(regret=r, match=acc))
                wl = wlog if (m == "dfl" and suffix) else None
                pol = V.scored(V.learned_score(m, par[m], w_two, wlog=wl))
                run(label, pol, "prob" if m == "clf" else "cc", seed)

    keys = ["ho", "pp", "rlf", "hof", "thr", "thr5"]
    table = {n: {k: V.ci95([r[k] for r in rs]) for k in keys} | {"n": len(rs)} for n, rs in rows.items()}

    def paired(a, b):
        return {k: V.ci95([x[k] - y[k] for x, y in zip(rows[a], rows[b])]) for k in keys}
    pairs = {
        "ours+DAgger minus two-stage+DAgger": paired("Decision-focused (ours) + DAgger", "Two-stage GAT+TOPSIS + DAgger"),
        "ours+DAgger minus ours": paired("Decision-focused (ours) + DAgger", "Decision-focused (ours)"),
        "ours minus two-stage": paired("Decision-focused (ours)", "Two-stage GAT+TOPSIS"),
    }
    W = onp.concatenate([w for w, _ in wlog])
    S = onp.concatenate([s for _, s in wlog])
    wsp = {f"{CFG['speeds_kmh'][c]} km/h": W[S == c].mean(0).tolist() for c in range(4)}
    off = {n: {k: V.ci95([d[k] for d in v]) for k in ["regret", "match"]} for n, v in offline.items()}
    out = dict(table=table, paired=pairs, tuned=tuned, offline=off, weights_by_speed=wsp,
               protocol=dict(iters=ITERS, ft_epochs=FT_EPOCHS, collect=COLLECT, grid=GRID,
                             objective="thr - 0.2*HO - 2*(RLF + HOF)"))
    with open(os.path.join(OUT, "results_v3.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"eval done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    if sys.argv[1] == "dagger":
        dagger(sys.argv[2], int(sys.argv[3]))
    else:
        stage_eval()

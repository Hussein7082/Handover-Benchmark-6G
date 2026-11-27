"""
Handover benchmark runner.

For every scheme (and every seed of the learned schemes):
  - default setting (A3: 3 dB / 200 ms; score-based schemes: margin 0 / 200 ms)
  - tuned setting, selected on the validation episodes for each of three
    objective weightings (same grid and same episodes for every scheme)
  - tested on 20 test episodes (seeds 300..319)
Extra metrics: interruption time (ms per user per minute) and decision time
(ms per user decision).

Usage: python bench.py s1|s2      (s1 terrestrial, s2 terrestrial + UAV + LEO)
"""
import os, sys, json, time, pickle
import numpy as onp

SCEN = sys.argv[1]
if SCEN == "s1":
    import feddiff_ho_v4 as M
    DIR = M.D4
    episode = M.P.episode
else:
    import feddiff_ho_v5 as M
    DIR = M.D5
    episode = M.episode5
P, V = M.P, M.V
CFG = P.CFG
QUICK = os.environ.get("QUICKB") == "1"

N_TEST = 2 if QUICK else 20
TEST_SEEDS = [300 + i for i in range(N_TEST)]
VAL_SEEDS = [200 + i for i in range(CFG["n_val"])]
SEEDS = [1] if QUICK else [1, 2, 3, 4, 5]
TTT = [1, 2, 4]
GRID = {"A3": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0],
        "cc": [0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60],
        "prob": [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]}
if QUICK:
    GRID = {k: v[:2] for k, v in GRID.items()}
DEFAULT = {"A3": (3.0, 2), "cc": (0.0, 2), "prob": (0.0, 2)}
WEIGHTS = {"base": (0.2, 2.0), "ho-averse": (0.5, 2.0), "rlf-averse": (0.2, 5.0)}


def J(r, w):
    a, b = WEIGHTS[w]
    return r["thr"] - a * r["ho"] - b * (r["rlf"] + r["hof"])


class Timed:
    def __init__(self, pol):
        self.pol, self.t, self.n = pol, 0.0, 0

    def __call__(self, ep, t, serving, loads):
        t0 = time.perf_counter()
        out = self.pol(ep, t, serving, loads)
        self.t += time.perf_counter() - t0
        self.n += len(serving)
        return out


def run(ep, pol, mg, tt):
    tp = Timed(pol)
    r = V.rollout(ep, tp, mg, tt)
    r["interrupt_ms"] = r["ho"] * CFG["ho_interrupt"] * CFG["dt"] * 1000 + (r["rlf"] + r["hof"]) * CFG["rlf_outage"] * CFG["dt"] * 1000
    r["decision_ms"] = 1000 * tp.t / max(tp.n, 1)
    return r


def evaluate(pol, kind, val_eps, test_eps):
    val = {(mg, tt): [run(ep, pol, mg, tt) for ep in val_eps] for mg in GRID[kind] for tt in TTT}
    chosen = {w: max(val, key=lambda k: onp.mean([J(r, w) for r in val[k]])) for w in WEIGHTS}
    settings = {"default": DEFAULT[kind]} | {f"tuned_{w}": chosen[w] for w in WEIGHTS}
    cache, out = {}, {}
    for name, key in settings.items():
        if key not in cache:
            cache[key] = [run(ep, pol, *key) for ep in test_eps]
        out[name] = cache[key]
    return out, {k: list(v) for k, v in settings.items()}


def main():
    t0 = time.time()
    val_eps = [episode(s) for s in VAL_SEEDS]
    test_eps = [episode(s) for s in TEST_SEEDS]
    data = P.load_data()
    raw, params = {}, {}

    def add(name, pol, kind, seed=0):
        res, st = evaluate(pol, kind, val_eps, test_eps)
        raw.setdefault(name, {})[seed] = res
        params.setdefault(name, {})[seed] = st
        print(f"[{SCEN}] {name} seed {seed}: {st} ({time.time() - t0:.0f}s)", flush=True)

    add("A3", V.a3, "A3")
    if SCEN == "s2":
        add("A3 + time condition", M.a3_time, "A3")
    add("Entropy-TOPSIS", V.scored(V.entropy_score), "cc")
    names = {"two": "Two-stage GAT+TOPSIS", "clf": "Black-box GAT classifier", "dfl": "GAT + differentiable TOPSIS"}
    for seed in SEEDS:
        for suf in ["", "_dag"]:
            par = {m: pickle.load(open(os.path.join(DIR, f"params_{m}{suf}_s{seed}.pkl"), "rb")) for m in names}
            w_two, _ = P.grid_weights(par["two"], data["val"])
            for m, nm in names.items():
                label = nm + (" + DAgger" if suf else "")
                add(label, V.scored(V.learned_score(m, par[m], w_two)), "prob" if m == "clf" else "cc", seed)
    with open(os.path.join(DIR, f"bench_raw_{SCEN}.pkl"), "wb") as f:
        pickle.dump(dict(raw=raw, params=params, weights=WEIGHTS, test_seeds=TEST_SEEDS), f)
    print(f"[{SCEN}] done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

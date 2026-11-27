"""
Grid-edge check of the tuning (v9 review).

For every scheme and seed, the tuned setting was chosen as the best of the grid on the
two validation episodes. This script adds the values just outside the grid edges:
  - TTT of 800 ms (8 slots) for every scheme (the grid is 100, 200, 400 ms; 100 ms is one
    slot, the shortest TTT that the slot duration allows),
  - TOPSIS margins 0.8 and 1.0,
  - A2 thresholds -35 and -30 dBm (wideband) for A2+A3,
  - CHO offset differences 16 and 20 dB (S2 and S3).
It recomputes the validation objective of the chosen setting and of every extended
setting. A tuned setting changes only if an extended setting is strictly better on the
validation episodes. For a changed setting, the new setting is also run on the 20 test
episodes, so that the results can be updated.

Usage: CMD_FAIL=1 LABEL=cmd python edge_check.py s1|s2|s3     (main results and J_tail)
       CMD_FAIL=0 python edge_check.py s1|s2|s3                 (no command loss)
Output: edge_check_<s><tag>.json and edge_check_<s><tag>.pkl (test runs of changed settings)
"""
import os, sys, json, pickle, time
import numpy as onp

SCEN = sys.argv[1]
sys.argv = [sys.argv[0], SCEN]
import bench6 as B6

B, V, P, CFG, R = B6.B, B6.V, B6.P, B6.CFG, B6.R
run, GRID, TTT = B6.run, B6.GRID, B6.TTT
TAG = "" if R.CMD_FAIL else "_nocmd"
WEIGHTS = B.WEIGHTS
QUICK = os.environ.get("QUICKE") == "1"


def j_mean(r, w):
    a, b = WEIGHTS[w]
    return r["thr"] - a * r["ho"] - b * (r["rlf"] + r["hof"])


def j_tail(r):
    a, b = WEIGHTS["base"]
    return 0.5 * (r["thr"] + r["thr5"]) - a * r["ho"] - b * (r["rlf"] + r["hof"])


def main():
    t0 = time.time()
    val_eps = [B.episode(200 + i) for i in range(CFG["n_val"])]
    test_eps = [B.episode(300 + i) for i in range(2 if QUICK else 20)]
    summ = json.load(open(f"bench6_summary_{SCEN}{TAG}.json"))
    tail = json.load(open(f"bench6_summary_{SCEN}_tail.json")) if R.CMD_FAIL else None
    data = P.load_data()
    T8 = TTT + [8]
    A2S = [-75.0, -70.0, -66.0, -62.0, -58.0, -54.0, -50.0, -45.0, -40.0]
    T1S = [-75.0, -70.0, -66.0, -62.0, -58.0, -54.0, -50.0, -46.0]
    T2S = [-80.0, -75.0, -70.0, -66.0, -62.0, -58.0, -54.0, -50.0]
    DCHO = [1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    pol_runner = lambda pol: (lambda ep, k: run(ep, pol, k[0], k[1]))

    schemes = []   # (name, seed, runner, extended keys)
    schemes.append(("A3", "0", pol_runner(V.a3), [(m, 8) for m in GRID["A3"]]))
    schemes.append(("A2+A3", "0", lambda ep, k: run(ep, B6.a2a3(k[0], k[1]), 0.0, k[2]),
                    [(a, o, 8) for a in A2S for o in GRID["A3"]]
                    + [(a, o, t) for a in [-35.0, -30.0] for o in GRID["A3"] for t in T8]))
    schemes.append(("A5", "0", lambda ep, k: run(ep, B6.a5(k[0], k[1]), 0.0, k[2]),
                    [(a, b, 8) for a in T1S for b in T2S]))
    if B6.MULTI:
        schemes.append(("A3 + time condition", "0", pol_runner(B6.M.a3_time), [(m, 8) for m in GRID["A3"]]))
    dext = [16.0, 20.0] if B6.MULTI else []
    schemes.append(("CHO", "0", lambda ep, k: run(ep, None, 0.0, k[2], cho=(k[0] - k[1], k[0])),
                    [(e, d, 8) for e in GRID["A3"] for d in DCHO]
                    + [(e, d, t) for e in GRID["A3"] for d in dext for t in T8]))
    cc_ext = [(m, 8) for m in GRID["cc"]] + [(m, t) for m in [0.8, 1.0] for t in T8]
    schemes.append(("Entropy-TOPSIS", "0", pol_runner(V.scored(V.entropy_score)), cc_ext))
    schemes.append(("Velocity-adaptive TOPSIS", "0", pol_runner(V.scored(B6.va_topsis_score)), cc_ext))
    names = {"two": "Two-stage GAT+TOPSIS", "clf": "Black-box GAT classifier", "dfl": "GAT + differentiable TOPSIS"}
    for seed in ([1] if QUICK else [1, 2, 3, 4, 5]):
        par = {m: pickle.load(open(os.path.join(B.DIR, f"params_{m}_dag_s{seed}.pkl"), "rb")) for m in names}
        w_two, _ = P.grid_weights(par["two"], data["val"])
        for m, nm in names.items():
            pol = V.scored(V.learned_score(m, par[m], w_two))
            ext = [(x, 8) for x in GRID["prob"]] if m == "clf" else cc_ext
            schemes.append((nm + " + DAgger", str(seed), pol_runner(pol), ext))
    if QUICK:
        schemes = [(n, s, r, e[:2]) for n, s, r, e in schemes]

    report, tests = [], {}
    for name, seed, runner, ext in schemes:
        st = summ["params"][name][seed]
        chosen = {w: tuple(st[f"tuned_{w}"]) for w in WEIGHTS}
        if tail is not None:
            chosen["tail"] = tuple(tail["params"][name][seed]["tuned_base"])
        keys = sorted(set(chosen.values()) | set(map(tuple, ext)))
        val = {k: [runner(ep, k) for ep in val_eps] for k in keys}
        for w, ck in chosen.items():
            f = (lambda r: j_tail(r)) if w == "tail" else (lambda r, w=w: j_mean(r, w))
            score = {k: float(onp.mean([f(r) for r in v])) for k, v in val.items()}
            best_ext = max(ext, key=lambda k: score[tuple(k)])
            changed = score[tuple(best_ext)] > score[ck] + 1e-9
            report.append(dict(scheme=name, seed=seed, weighting=w, chosen=list(ck), j_chosen=score[ck],
                               best_extended=list(best_ext), j_best_extended=score[tuple(best_ext)], changed=bool(changed)))
            if changed:
                bk = tuple(best_ext)
                tests.setdefault(name, {}).setdefault(seed, {})[w] = (bk, [runner(ep, bk) for ep in test_eps])
        n_ch = sum(r["changed"] for r in report if r["scheme"] == name and r["seed"] == seed)
        print(f"[{SCEN}{TAG}] {name} s{seed}: {len(keys)} keys, changed {n_ch} ({time.time() - t0:.0f}s)", flush=True)
    json.dump(report, open(f"edge_check_{SCEN}{TAG}.json", "w"), indent=1)
    pickle.dump(tests, open(f"edge_check_{SCEN}{TAG}.pkl", "wb"))
    print(f"[{SCEN}{TAG}] done, {sum(r['changed'] for r in report)} changed settings ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

"""
Grid-edge check, second round (v9 review).

The first round (edge_check.py) added the values just outside the grids. Some tuned
settings moved to the new edge (CHO offset difference of 20 dB in S3, TTT of 800 ms for a
few schemes in S3). This round completes the extended grids, which are then used for
every scheme and every scenario:
  - TTT: 100, 200, 400, 800, 1600 ms for every scheme (including the A3 event with a
    frequency offset and CHO tuned with J_sig),
  - CHO offset difference: 1, 2, 4, 6, 8, 10, 12, 16, 20, 30, 40 dB,
  - TOPSIS margins up to 1.0 and A2 thresholds up to -30 dBm (wideband), as in round one.
For each scheme, seed and objective, the final setting is the best one on the validation
episodes over the original grid and both extensions. Settings that differ from the
published v8 setting are run on the 20 test episodes.

Usage: CMD_FAIL=1 LABEL=cmd python edge_check2.py s1|s2|s3
       CMD_FAIL=0 python edge_check2.py s1|s2|s3
Output: edge_check2_<s><tag>.json (all decisions) and edge_check2_<s><tag>.pkl (test runs)
"""
import os, sys, json, pickle, time
import numpy as onp

SCEN = sys.argv[1]
sys.argv = [sys.argv[0], SCEN]
import bench6 as B6

B, V, P, CFG, R, M = B6.B, B6.V, B6.P, B6.CFG, B6.R, B6.M
run, GRID = B6.run, B6.GRID
TAG = "" if R.CMD_FAIL else "_nocmd"
WEIGHTS = B.WEIGHTS
T_ALL = [1, 2, 4, 8, 16]
OFF = GRID["A3"]
CC = GRID["cc"] + [0.8, 1.0]
PROB = GRID["prob"]
A2S = [-75.0, -70.0, -66.0, -62.0, -58.0, -54.0, -50.0, -45.0, -40.0, -35.0, -30.0]
T1S = [-75.0, -70.0, -66.0, -62.0, -58.0, -54.0, -50.0, -46.0]
T2S = [-80.0, -75.0, -70.0, -66.0, -62.0, -58.0, -54.0, -50.0]
D_OLD = [1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
D_ALL = D_OLD + [16.0, 20.0, 30.0, 40.0]
OFS = [-6.0, -3.0, 0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0, 30.0]


def j_mean(r, w):
    a, b = WEIGHTS[w]
    return r["thr"] - a * r["ho"] - b * (r["rlf"] + r["hof"])


def j_tail(r):
    a, b = WEIGHTS["base"]
    return 0.5 * (r["thr"] + r["thr5"]) - a * r["ho"] - b * (r["rlf"] + r["hof"])


def j_sig(r, w):
    a, _ = WEIGHTS[w]
    return j_mean(r, w) - 0.5 * a * max(r["prep"] - r["ho"], 0.0)


def a3_ofs(o):
    leo = (M.DOM == 3).astype(float)

    def pol(ep, t, serving, loads):
        U = len(serving)
        r = ep["rsrp"][t] + o * leo[None]
        best = onp.argmax(r, 1)
        return best, r[onp.arange(U), best] - r[onp.arange(U), serving]
    return pol


def main():
    t0 = time.time()
    val_eps = [B.episode(200 + i) for i in range(CFG["n_val"])]
    test_eps = [B.episode(300 + i) for i in range(20)]
    summ = json.load(open(f"bench6_summary_{SCEN}{TAG}.json"))
    tail = json.load(open(f"bench6_summary_{SCEN}_tail.json")) if R.CMD_FAIL else None
    r1 = {(x["scheme"], x["seed"], x["weighting"]): x for x in json.load(open(f"edge_check_{SCEN}{TAG}.json"))}
    data = P.load_data()
    pol_runner = lambda pol: (lambda ep, k: run(ep, pol, k[0], k[1]))
    objectives = {w: (lambda r, w=w: j_mean(r, w)) for w in WEIGHTS}
    if R.CMD_FAIL:
        objectives["tail"] = j_tail

    jobs = []   # (name, seed, runner, ext keys)
    jobs.append(("A3", "0", pol_runner(V.a3), [(m, 16) for m in OFF]))
    jobs.append(("A2+A3", "0", lambda ep, k: run(ep, B6.a2a3(k[0], k[1]), 0.0, k[2]), [(a, o, 16) for a in A2S for o in OFF]))
    jobs.append(("A5", "0", lambda ep, k: run(ep, B6.a5(k[0], k[1]), 0.0, k[2]), [(a, b, 16) for a in T1S for b in T2S]))
    if B6.MULTI:
        jobs.append(("A3 + time condition", "0", pol_runner(M.a3_time), [(m, 16) for m in OFF]))
    cho_ext = [(e, d, t) for e in OFF for d in D_ALL for t in T_ALL if not (d in D_OLD and t in (1, 2, 4))]
    cho_runner = lambda ep, k: run(ep, None, 0.0, k[2], cho=(k[0] - k[1], k[0]))
    jobs.append(("CHO", "0", cho_runner, cho_ext))
    jobs.append(("Entropy-TOPSIS", "0", pol_runner(V.scored(V.entropy_score)), [(m, 16) for m in CC]))
    jobs.append(("Velocity-adaptive TOPSIS", "0", pol_runner(V.scored(B6.va_topsis_score)), [(m, 16) for m in CC]))
    names = {"two": "Two-stage GAT+TOPSIS", "clf": "Black-box GAT classifier", "dfl": "GAT + differentiable TOPSIS"}
    for seed in [1, 2, 3, 4, 5]:
        par = {m: pickle.load(open(os.path.join(B.DIR, f"params_{m}_dag_s{seed}.pkl"), "rb")) for m in names}
        w_two, _ = P.grid_weights(par["two"], data["val"])
        for m, nm in names.items():
            pol = V.scored(V.learned_score(m, par[m], w_two))
            jobs.append((nm + " + DAgger", str(seed), pol_runner(pol), [(x, 16) for x in (PROB if m == "clf" else CC)]))

    report, tests = [], {}

    def decide(name, seed, runner, val, ext, prev, objs):
        """prev: {objective: (published key, current best key)}"""
        for o, f in objs.items():
            pub, cur = prev[o]
            score = {k: float(onp.mean([f(r) for r in v])) for k, v in val.items()}
            best = max(ext, key=lambda k: score[k])
            final = best if score[best] > score[cur] + 1e-9 else cur
            changed = tuple(final) != tuple(pub)
            report.append(dict(scheme=name, seed=seed, objective=o, published=list(pub), round1=list(cur),
                               final=list(final), j_published=score.get(tuple(pub)), j_final=score[final], changed=bool(changed)))
            if changed:
                tests[(name, seed, o)] = (tuple(final), [runner(ep, tuple(final)) for ep in test_eps])

    for name, seed, runner, ext in jobs:
        prev = {}
        for o in objectives:
            x = r1[(name, seed, o)]
            pub = tuple(x["chosen"])
            prev[o] = (pub, tuple(x["best_extended"]) if x["changed"] else pub)
        objs = dict(objectives)
        if name == "CHO" and os.path.exists(f"cho_signaling_{SCEN}{TAG}.json"):
            sig = json.load(open(f"cho_signaling_{SCEN}{TAG}.json"))
            for w in WEIGHTS:
                k = tuple(sig[w]["setting"])
                prev[f"sig_{w}"] = (k, k)
                objs[f"sig_{w}"] = (lambda r, w=w: j_sig(r, w))
        keys = set(map(tuple, ext)) | {k for pair in prev.values() for k in pair}
        val = {k: [runner(ep, k) for ep in val_eps] for k in keys}
        decide(name, seed, runner, val, [tuple(k) for k in ext], prev, objs)
        n_ch = sum(r["changed"] for r in report if r["scheme"] == name and r["seed"] == seed)
        print(f"[{SCEN}{TAG}] {name} s{seed}: {len(keys)} keys, changed {n_ch} ({time.time() - t0:.0f}s)", flush=True)

    if B6.MULTI:   # A3 event with a frequency offset for the LEO carrier
        afo = json.load(open(f"a3_freq_offset_{SCEN}{TAG}.json"))
        prev = {w: (tuple(afo[w]["setting"]),) * 2 for w in WEIGHTS}
        objs = {w: objectives[w] for w in WEIGHTS}
        if R.CMD_FAIL:
            k = tuple(json.load(open(f"a3_freq_offset_{SCEN}_tail.json"))["base"]["setting"])
            prev["tail"], objs["tail"] = (k, k), j_tail
        ext = [(o, m, t) for o in OFS for m in OFF for t in (8, 16)]
        runner = lambda ep, k: run(ep, a3_ofs(k[0]), k[1], k[2])
        keys = set(ext) | {k for pair in prev.values() for k in pair}
        val = {k: [runner(ep, k) for ep in val_eps] for k in keys}
        decide("A3 + frequency offset", "0", runner, val, ext, prev, objs)
        n_ch = sum(r["changed"] for r in report if r["scheme"] == "A3 + frequency offset")
        print(f"[{SCEN}{TAG}] A3 + frequency offset: {len(keys)} keys, changed {n_ch} ({time.time() - t0:.0f}s)", flush=True)

    json.dump(report, open(f"edge_check2_{SCEN}{TAG}.json", "w"), indent=1)
    pickle.dump(tests, open(f"edge_check2_{SCEN}{TAG}.pkl", "wb"))
    print(f"[{SCEN}{TAG}] done, {sum(r['changed'] for r in report)} changed settings ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

"""
CHO tuning on the extended grid with the 3GPP range of the A3 offset (v9 review).

CHO is tuned over the execution offset d_e (A3 offset grid), the difference d = d_e - d_p
(1 to 40 dB) and the TTT (100 to 1600 ms). The preparation is triggered by an A3 report, and
3GPP limits the A3 offset to [-15, 15] dB (TS 38.331, MeasTriggerQuantityOffset). The final
CHO setting therefore satisfies d_p = d_e - d >= -15 dB. The best setting without this limit
is also reported, with its test results, to show the effect of a lower preparation offset.
Objectives: J for the three weightings, J_tail (command loss only) and J_sig of cho_signaling.py.

Usage: CMD_FAIL=1 LABEL=cmd python cho_retune.py s1|s2|s3 ;  CMD_FAIL=0 python cho_retune.py s1|s2|s3
Output: cho_retune_<s><tag>.json and cho_retune_<s><tag>.pkl (test runs)
"""
import os, sys, json, pickle, time
import numpy as onp

SCEN = sys.argv[1]
sys.argv = [sys.argv[0], SCEN]
import bench6 as B6

B, CFG, R = B6.B, B6.CFG, B6.R
TAG = "" if R.CMD_FAIL else "_nocmd"
WEIGHTS = B.WEIGHTS
OFF = B6.GRID["A3"]
D_ALL = [1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 30.0, 40.0]
T_ALL = [1, 2, 4, 8, 16]
DP_MIN = -15.0


def j_mean(r, w):
    a, b = WEIGHTS[w]
    return r["thr"] - a * r["ho"] - b * (r["rlf"] + r["hof"])


def j_tail(r):
    a, b = WEIGHTS["base"]
    return 0.5 * (r["thr"] + r["thr5"]) - a * r["ho"] - b * (r["rlf"] + r["hof"])


def j_sig(r, w):
    a, _ = WEIGHTS[w]
    return j_mean(r, w) - 0.5 * a * max(r["prep"] - r["ho"], 0.0)


def main():
    t0 = time.time()
    val_eps = [B.episode(200 + i) for i in range(CFG["n_val"])]
    test_eps = [B.episode(300 + i) for i in range(20)]
    runner = lambda ep, k: B6.run(ep, None, 0.0, k[2], cho=(k[0] - k[1], k[0]))
    keys = [(e, d, t) for e in OFF for d in D_ALL for t in T_ALL]
    val = {}
    for i, k in enumerate(keys):
        val[k] = [runner(ep, k) for ep in val_eps]
        if i % 100 == 0:
            print(f"[{SCEN}{TAG}] {i}/{len(keys)} ({time.time() - t0:.0f}s)", flush=True)
    summ = json.load(open(f"bench6_summary_{SCEN}{TAG}.json"))["params"]["CHO"]["0"]
    fsig = f"cho_signaling_{SCEN}{TAG}.json"
    sig = json.load(open(fsig)) if os.path.exists(fsig) else None   # J_sig exists for the main failure model only
    objs = {w: (lambda r, w=w: j_mean(r, w)) for w in WEIGHTS}
    pub = {w: tuple(summ[f"tuned_{w}"]) for w in WEIGHTS}
    if R.CMD_FAIL:
        objs["tail"] = j_tail
        pub["tail"] = tuple(json.load(open(f"bench6_summary_{SCEN}_tail.json"))["params"]["CHO"]["0"]["tuned_base"])
    for w in (WEIGHTS if sig is not None else []):
        objs[f"sig_{w}"] = (lambda r, w=w: j_sig(r, w))
        pub[f"sig_{w}"] = tuple(sig[w]["setting"])
    report, tests = {}, {}
    for o, f in objs.items():
        score = {k: float(onp.mean([f(r) for r in v])) for k, v in val.items()}
        ok = [k for k in keys if k[0] - k[1] >= DP_MIN]
        best = max(ok, key=lambda k: score[k])
        free = max(keys, key=lambda k: score[k])
        p = pub[o]
        report[o] = dict(published=list(p), j_published=score.get(p), final=list(best), j_final=score[best],
                         unconstrained=list(free), j_unconstrained=score[free],
                         prep_val_final=float(onp.mean([r["prep"] for r in val[best]])),
                         prep_val_unconstrained=float(onp.mean([r["prep"] for r in val[free]])))
        for k in {best, free}:
            if k not in tests:
                tests[k] = [runner(ep, k) for ep in test_eps]
        print(f"[{SCEN}{TAG}] {o}: published {p} J {score.get(p)} | final {best} J {score[best]:.3f} | "
              f"unconstrained {free} J {score[free]:.3f} ({time.time() - t0:.0f}s)", flush=True)
    json.dump(report, open(f"cho_retune_{SCEN}{TAG}.json", "w"), indent=1)
    pickle.dump(tests, open(f"cho_retune_{SCEN}{TAG}.pkl", "wb"))
    print(f"[{SCEN}{TAG}] done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

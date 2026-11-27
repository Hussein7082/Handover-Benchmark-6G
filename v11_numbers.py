"""Numbers of the DDQN baseline quoted in the v11 paper: metrics of the tuned DDQN, paired differences
with the tuned A3 event, CHO and the two-stage GAT+TOPSIS, tuned settings per seed, default setting,
tail-aware objective, no command loss, decision time and spread over the five seeds.
Usage: python v11_numbers.py   (after bench6.py with ONLY=ddqn, or a full bench6.py run, and bench6_summary.py)"""
import os, json, pickle
import numpy as onp
from bench_summary import ci, per_episode

BASE = os.path.dirname(os.path.abspath(__file__))
RAWDIR = {"s1": "v4", "s2": "v5", "s3": "v7"}
W = {"base": (0.2, 2.0), "ho-averse": (0.5, 2.0), "rlf-averse": (0.2, 5.0)}
TWO, DQ = "Two-stage GAT+TOPSIS + DAgger", "DDQN"


def jm(r, w="base"):
    a, b = W[w]
    return r["thr"] - a * r["ho"] - b * (r["rlf"] + r["hof"])


def jt(r):
    a, b = W["base"]
    return 0.5 * (r["thr"] + r["thr5"]) - a * r["ho"] - b * (r["rlf"] + r["hof"])


def load(s, tag=""):
    return pickle.load(open(os.path.join(BASE, RAWDIR[s], f"bench6_raw_{s}{tag}.pkl"), "rb"))


def f2(t):
    return f"{t[0]:+.2f} ± {t[1]:.2f}" + (" *" if abs(t[0]) > t[1] else "")


for s in ["s1", "s2", "s3"]:
    print(f"===== {s}")
    d = load(s)
    r = d["raw"]
    print("  tuned settings per seed (margin, TTT slots):", {w: [tuple(d["params"][DQ][sd][f"tuned_{w}"]) for sd in sorted(r[DQ])] for w in W})
    for w in W:
        st = f"tuned_{w}"
        dq = per_episode(r[DQ], st, lambda x: jm(x, w))
        a3 = per_episode(r["A3"], st, lambda x: jm(x, w))
        two = per_episode(r[TWO], st, lambda x: jm(x, w))
        cho = per_episode(r["CHO"], st, lambda x: jm(x, w))
        print(f"  {w:10s}: DDQN - A3 {f2(ci(dq - a3))} | DDQN - two-stage {f2(ci(dq - two))} | DDQN - CHO {f2(ci(dq - cho))}")
    for st in ["tuned_base", "default"]:
        m = {k: ci(per_episode(r[DQ], st, lambda x, k=k: x[k])) for k in ["ho", "pp", "rlf", "hof", "hof_pct", "thr", "thr5", "decision_ms"]}
        fail = ci(per_episode(r[DQ], st, lambda x: x["rlf"] + x["hof"]))
        print(f"  {st:10s}: HO {m['ho'][0]:.2f} PP {m['pp'][0]:.1f}% RLF {m['rlf'][0]:.2f} HOF {m['hof'][0]:.2f} fail {fail[0]:.2f} "
              f"HOF% {m['hof_pct'][0]:.1f} thr {m['thr'][0]:.2f} thr5 {m['thr5'][0]:.2f} dec {m['decision_ms'][0]:.4f} ms")
    a3t = per_episode(r["A3"], "tuned_base", jm)
    a3d = per_episode(r["A3"], "default", jm)
    dqd = per_episode(r[DQ], "default", jm)
    dqt = per_episode(r[DQ], "tuned_base", jm)
    print(f"  default DDQN - tuned A3 {f2(ci(dqd - a3t))} | default DDQN - default A3 {f2(ci(dqd - a3d))} | tuning gain of DDQN {f2(ci(dqt - dqd))}")
    print(f"  tuned DDQN - default A3 {f2(ci(dqt - a3d))}")
    per_seed = [ci([jm(x) for x in r[DQ][sd]["tuned_base"]])[0] - onp.mean(a3t) for sd in sorted(r[DQ])]
    print("  DDQN - A3 per seed (tuned, base):", [round(v, 2) for v in per_seed])
    wk = d["weak"]
    for name, rs in wk.items():
        jw = onp.array([jm(x) for x in rs])
        print(f"  tuned DDQN - A3 {name}: {f2(ci(dqt - jw))}")
    for tag, f, nm in [("_tail", jt, "J_tail"), ("_nocmd", jm, "no command loss")]:
        rr = load(s, tag)["raw"]
        if DQ not in rr:
            print(f"  {nm}: DDQN not in the raw results")
            continue
        dq = per_episode(rr[DQ], "tuned_base", f)
        a3 = per_episode(rr["A3"], "tuned_base", f)
        two = per_episode(rr[TWO], "tuned_base", f)
        cho = per_episode(rr["CHO"], "tuned_base", f)
        print(f"  {nm}: DDQN - A3 {f2(ci(dq - a3))} | DDQN - two-stage {f2(ci(dq - two))} | DDQN - CHO {f2(ci(dq - cho))}")

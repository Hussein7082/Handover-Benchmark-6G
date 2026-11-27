"""Extra numbers quoted in the v9 paper: paired differences between two schemes, CHO preparations,
CHO without the 3GPP limit of the preparation offset, and the tail-aware results.
Usage: python v9_numbers.py   (after patch_v9.py and bench6_summary.py)"""
import os, json, pickle
import numpy as onp
from bench_summary import ci, per_episode

BASE = os.path.dirname(os.path.abspath(__file__))
RAWDIR = {"s1": "v4", "s2": "v5", "s3": "v7"}
W = {"base": (0.2, 2.0), "ho-averse": (0.5, 2.0), "rlf-averse": (0.2, 5.0)}
TWO = "Two-stage GAT+TOPSIS + DAgger"


def jm(r, w="base"):
    a, b = W[w]
    return r["thr"] - a * r["ho"] - b * (r["rlf"] + r["hof"])


def jt(r):
    a, b = W["base"]
    return 0.5 * (r["thr"] + r["thr5"]) - a * r["ho"] - b * (r["rlf"] + r["hof"])


def raw(s, tag=""):
    return pickle.load(open(os.path.join(BASE, RAWDIR[s], f"bench6_raw_{s}{tag}.pkl"), "rb"))["raw"]


def f2(t):
    return f"{t[0]:+.2f} ± {t[1]:.2f}" + (" *" if abs(t[0]) > t[1] else "")


for s in ["s1", "s2", "s3"]:
    print(f"===== {s}")
    for tag, f, name in [("", jm, "J base"), ("_tail", jt, "J_tail")]:
        r = raw(s, tag)
        st = "tuned_base"
        two = per_episode(r[TWO], st, f)
        cho = per_episode(r["CHO"], st, f)
        a3 = per_episode(r["A3"], st, f)
        print(f"  {name}: two-stage - CHO {f2(ci(two - cho))} | CHO - A3 {f2(ci(cho - a3))} | two - A3 {f2(ci(two - a3))}")
    o = json.load(open(os.path.join(BASE, f"bench6_summary_{s}.json")))
    m = o["metrics"]["CHO"]["tuned_base"]
    print(f"  CHO tuned {o['params']['CHO']['0']['tuned_base']}: prep {m['prep'][0]:.1f} HO {m['ho'][0]:.2f} HOF {m['hof'][0]:.2f} RLF {m['rlf'][0]:.2f}")
    for w in W:
        print(f"  ranking {w}: {o['ranking'][w][:4]}")
    t = json.load(open(os.path.join(BASE, f"bench6_summary_{s}_tail.json")))
    print(f"  tail ranking: {t['ranking']['base'][:4]}")
    n = json.load(open(os.path.join(BASE, f"bench6_summary_{s}_nocmd.json")))
    print(f"  nocmd: two {f2(n['vs_a3']['base'][TWO]['tuned_minus_A3tuned'])} CHO {f2(n['vs_a3']['base']['CHO']['tuned_minus_A3tuned'])}"
          f" ranking {n['ranking']['base'][:3]}")
    rep = json.load(open(os.path.join(BASE, f"cho_retune_{s}.json")))
    tst = pickle.load(open(os.path.join(BASE, f"cho_retune_{s}.pkl"), "rb"))
    b = rep["base"]
    if b["unconstrained"] != b["final"]:
        k = tuple(b["unconstrained"])
        res = tst[k]
        a3 = per_episode(raw(s)["A3"], "tuned_base", jm)
        j = onp.array([jm(x) for x in res])
        cho = per_episode(raw(s)["CHO"], "tuned_base", jm)
        print(f"  CHO without the limit {k}: J - A3 {f2(ci(j - a3))}, minus tuned CHO {f2(ci(j - cho))}, "
              f"prep {onp.mean([x['prep'] for x in res]):.1f} HO {onp.mean([x['ho'] for x in res]):.2f}")

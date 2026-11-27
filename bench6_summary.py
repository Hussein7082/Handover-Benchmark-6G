"""Summary of bench6_raw_<s>[_nocmd].pkl: per-episode values (mean over seeds), 95% CI over
the 20 test episodes, paired differences against the tuned A3 event on the same episodes.
Usage: python bench6_summary.py s1 s2 [--nocmd]"""
import os, sys, json, pickle
import numpy as onp
from bench_summary import ci, per_episode

BASE = os.path.dirname(os.path.abspath(__file__))
TAG = ("_nocmd" if "--nocmd" in sys.argv else "") + ("_tail" if "--tail" in sys.argv else "") + ("_lv4" if "--lv4" in sys.argv else "")
TAIL = "--tail" in sys.argv


def J(r, w, W):
    a, b = W[w]
    thr = 0.5 * (r["thr"] + r["thr5"]) if TAIL else r["thr"]
    return thr - a * r["ho"] - b * (r["rlf"] + r["hof"])


def summarize(scen):
    d = pickle.load(open(os.path.join(BASE, {"s1": "v4", "s2": "v5", "s3": "v7"}[scen], f"bench6_raw_{scen}{TAG}.pkl"), "rb"))
    raw, W, weak = d["raw"], d["weights"], d["weak"]
    keys = ["ho", "pp", "rlf", "hof", "hof_pct", "hof_cmd", "prep", "interrupt_ms", "thr", "thr5", "decision_ms"] + \
           (["share_leo", "share_uav"] if scen != "s1" else [])
    out = {"metrics": {}, "vs_a3": {}, "ranking": {}, "params": d["params"], "weak": {}, "cmd_fail": d["cmd_fail"]}
    for name, rs in raw.items():
        out["metrics"][name] = {}
        for st in ["default", "tuned_base"]:
            m = {k: ci(per_episode(rs, st, lambda r, k=k: r[k])) for k in keys}
            m["J_base"] = ci(per_episode(rs, st, lambda r: J(r, "base", W)))
            out["metrics"][name][st] = m
    for w in W:
        a3t = per_episode(raw["A3"], f"tuned_{w}", lambda r: J(r, w, W))
        a3d = per_episode(raw["A3"], "default", lambda r: J(r, w, W))
        rows = {}
        for name, rs in raw.items():
            jt = per_episode(rs, f"tuned_{w}", lambda r: J(r, w, W))
            jd = per_episode(rs, "default", lambda r: J(r, w, W))
            rows[name] = dict(J_tuned=ci(jt), J_default=ci(jd), tuned_minus_A3tuned=ci(jt - a3t),
                              tuned_minus_A3default=ci(jt - a3d), default_minus_A3default=ci(jd - a3d))
        order = sorted(rows, key=lambda n: -rows[n]["J_tuned"][0])
        for i, n in enumerate(order):
            rows[n]["rank"] = i + 1
        out["vs_a3"][w] = rows
        out["ranking"][w] = order
    a3d = per_episode(raw["A3"], "default", lambda r: J(r, "base", W))
    for name, rs in weak.items():
        jw = onp.array([J(r, "base", W) for r in rs])
        out["weak"][name] = {k: ci([r[k] for r in rs]) for k in ["ho", "pp", "rlf", "hof_pct", "thr"]} | {
            "J": ci(jw), "A3_default_minus_weak": ci(a3d - jw),
            "gain_of_tuned": {n: ci(per_episode(r2, "tuned_base", lambda r: J(r, "base", W)) - jw) for n, r2 in raw.items()}}
    with open(os.path.join(BASE, f"bench6_summary_{scen}{TAG}.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


def show(scen, out):
    print(f"\n===== {scen}{TAG} (command failure {'on' if out['cmd_fail'] else 'off'}) =====")
    for w, rows in out["vs_a3"].items():
        print(f"\n-- {w} --  J tuned | J default | tuned - A3 tuned | default - A3 default")
        for n in out["ranking"][w]:
            r = rows[n]
            f = lambda t: f"{t[0]:+6.2f}±{t[1]:4.2f}"
            print(f"{r['rank']:2d}. {n:36s} {r['J_tuned'][0]:6.2f}±{r['J_tuned'][1]:4.2f} | {r['J_default'][0]:6.2f} | "
                  f"{f(r['tuned_minus_A3tuned'])} | {f(r['default_minus_A3default'])}")
    print("\n-- metrics (tuned_base / default) --")
    for n, m in out["metrics"].items():
        for st in ["tuned_base", "default"]:
            x = m[st]
            print(f"{n:36s} {st:10s} HO {x['ho'][0]:5.2f} PP {x['pp'][0]:5.1f} RLF {x['rlf'][0]:4.2f} HOF {x['hof'][0]:4.2f} "
                  f"HOF% {x['hof_pct'][0]:5.1f} PREP {x['prep'][0]:5.2f} INT {x['interrupt_ms'][0]:6.0f} THR {x['thr'][0]:5.2f} "
                  f"T5 {x['thr5'][0]:4.2f} DEC {x['decision_ms'][0]:.3f}" + (f" LEO {x['share_leo'][0]:.3f}" if 'share_leo' in x else ""))
    print("\n-- weak A3 --")
    for n, x in out["weak"].items():
        print(f"{n:16s} HO {x['ho'][0]:5.2f} PP {x['pp'][0]:4.1f} RLF {x['rlf'][0]:4.2f} HOF% {x['hof_pct'][0]:4.1f} J {x['J'][0]:6.2f} "
              f"| A3 default - weak {x['A3_default_minus_weak'][0]:+.2f}±{x['A3_default_minus_weak'][1]:.2f}")


if __name__ == "__main__":
    for s in [a for a in sys.argv[1:] if not a.startswith("--")]:
        show(s, summarize(s))

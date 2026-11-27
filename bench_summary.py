"""Summarize bench_raw_<s>.pkl: per-episode values averaged over seeds, 95% CI over episodes,
paired differences against the tuned A3 on the same episodes."""
import os, sys, json, pickle
import numpy as onp

BASE = os.path.dirname(os.path.abspath(__file__))
TQ = {20: 2.093, 19: 2.101, 5: 2.776, 2: 12.706}


def J(r, w, W):
    a, b = W[w]
    return r["thr"] - a * r["ho"] - b * (r["rlf"] + r["hof"])


def per_episode(raw_s, setting, fn):
    """raw_s: {seed: {setting: [r per episode]}} -> array over episodes, mean over seeds."""
    seeds = sorted(raw_s)
    return onp.mean([[fn(r) for r in raw_s[s][setting]] for s in seeds], axis=0)


def ci(x):
    x = onp.asarray(x, float)
    n = len(x)
    return float(x.mean()), float(TQ.get(n, 1.96) * x.std(ddof=1) / onp.sqrt(n))


def summarize(scen):
    d = pickle.load(open(os.path.join(BASE, "v4" if scen == "s1" else "v5", f"bench_raw_{scen}.pkl"), "rb"))
    raw, W = d["raw"], d["weights"]
    keys = ["ho", "pp", "rlf", "hof_pct", "interrupt_ms", "thr", "thr5", "decision_ms"] + (["share_leo", "share_uav"] if scen == "s2" else [])
    out = {"metrics": {}, "vs_a3": {}, "ranking": {}, "params": d["params"]}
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
            rows[name] = dict(J_tuned=ci(jt), J_default=ci(jd),
                              tuned_minus_A3tuned=ci(jt - a3t), tuned_minus_A3default=ci(jt - a3d),
                              default_minus_A3default=ci(jd - a3d))
        order = sorted(rows, key=lambda n: -rows[n]["J_tuned"][0])
        for i, n in enumerate(order):
            rows[n]["rank"] = i + 1
        out["vs_a3"][w] = rows
        out["ranking"][w] = order
    with open(os.path.join(BASE, f"bench_summary_{scen}.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


def show(scen, out):
    print(f"\n===== {scen} =====")
    for w, rows in out["vs_a3"].items():
        print(f"\n-- weighting {w} --  (J tuned | J default | tuned-A3tuned | tuned-A3default)")
        for n in out["ranking"][w]:
            r = rows[n]
            f = lambda t: f"{t[0]:+6.2f}±{t[1]:4.2f}"
            print(f"{r['rank']}. {n:38s} {r['J_tuned'][0]:6.2f}±{r['J_tuned'][1]:4.2f} | {r['J_default'][0]:6.2f} | {f(r['tuned_minus_A3tuned'])} | {f(r['tuned_minus_A3default'])}")
    print("\n-- metrics (tuned_base / default) --")
    for n, m in out["metrics"].items():
        for st in ["tuned_base", "default"]:
            x = m[st]
            print(f"{n:38s} {st:10s} HO {x['ho'][0]:5.2f} PP {x['pp'][0]:5.1f} RLF {x['rlf'][0]:4.2f} HOF% {x['hof_pct'][0]:4.1f} "
                  f"INT {x['interrupt_ms'][0]:6.0f} THR {x['thr'][0]:5.2f} T5 {x['thr5'][0]:4.2f} DEC {x['decision_ms'][0]:.3f}"
                  + (f" LEO {x['share_leo'][0]:.3f}" if 'share_leo' in x else ""))


if __name__ == "__main__":
    for s in sys.argv[1:]:
        show(s, summarize(s))

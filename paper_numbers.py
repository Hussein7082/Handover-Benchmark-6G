"""Print every number quoted in the Results, Abstract and Conclusion, from the v6.1 result files."""
import json
L = lambda f: json.load(open(f))
S = ["s1", "s2", "s3"]
o = {s: L(f"bench6_summary_{s}.json") for s in S}
n = {s: L(f"bench6_summary_{s}_nocmd.json") for s in S}
cho = {s: L(f"cho_signaling_{s}.json") for s in S}
afo = {s: L(f"a3_freq_offset_{s}.json") for s in ["s2", "s3"]}
afon = {s: L(f"a3_freq_offset_{s}_nocmd.json") for s in ["s2", "s3"]}
TWO, CLF, DFL = "Two-stage GAT+TOPSIS + DAgger", "Black-box GAT classifier + DAgger", "GAT + differentiable TOPSIS + DAgger"
f = lambda t: f"{t[0]:+.2f} ± {t[1]:.2f}{' *' if abs(t[0]) > t[1] else ''}"
d = lambda x, s, k, w="base": x[s]["vs_a3"][w][k]["tuned_minus_A3tuned"]
m = lambda x, s, k, st="tuned_base": x[s]["metrics"][k][st]

print("== ranking (loss) ==")
for s in S:
    for w in ["base", "ho-averse", "rlf-averse"]:
        print(s, w, "top3:", o[s]["ranking"][w][:3])
    for k in [TWO, CLF, DFL, "Entropy-TOPSIS", "Velocity-adaptive TOPSIS", "CHO", "A2+A3", "A5", "A3 + time condition"]:
        if k in o[s]["vs_a3"]["base"]:
            print(f"  {s} {k:36s} base {f(d(o, s, k))} | ho {f(d(o, s, k, 'ho-averse'))} | rlf {f(d(o, s, k, 'rlf-averse'))}")
print("A3 params", {s: o[s]["params"]["A3"]["0"]["tuned_base"] for s in S}, "nocmd", {s: n[s]["params"]["A3"]["0"]["tuned_base"] for s in S})
print("A2 params", {s: o[s]["params"]["A2+A3"]["0"]["tuned_base"] for s in S})
for s in ["s2", "s3"]:
    print(s, "HOF/min A3 vs A3+time", round(m(o, s, "A3")["hof"][0], 2), round(m(o, s, "A3 + time condition")["hof"][0], 2))
print("== weak / default ==")
for s in S:
    print(s, {k: (round(v["ho"][0], 1), round(v["pp"][0], 1)) for k, v in o[s]["weak"].items()},
          "default HOF%", round(m(o, s, "A3", "default")["hof_pct"][0], 1), "tuned HOF%", round(m(o, s, "A3")["hof_pct"][0], 1))
print("== table reference (two-stage gain) ==")
vals = []
for s in S:
    for x, tag in [(o, "loss"), (n, "noloss")]:
        row = {k: round(v["gain_of_tuned"][TWO][0], 2) for k, v in x[s]["weak"].items()}
        row["default"] = round(x[s]["vs_a3"]["base"][TWO]["tuned_minus_A3default"][0], 2)
        row["tuned"] = round(x[s]["vs_a3"]["base"][TWO]["tuned_minus_A3tuned"][0], 2)
        vals += list(row.values())
        print(s, tag, row)
print("range", min(vals), max(vals))
print("== trade-off ==")
for s in S:
    a, ad = m(o, s, "A3"), m(o, s, "A3", "default")
    c = m(o, s, "CHO")
    print(s, "A3 HO tuned/default", round(a["ho"][0], 2), round(ad["ho"][0], 2), "fail tuned/default",
          round(a["rlf"][0] + a["hof"][0], 2), round(ad["rlf"][0] + ad["hof"][0], 2),
          "| CHO prep", round(c["prep"][0], 1), "HO", round(c["ho"][0], 2), "| CHO sig", f(cho[s]["base"]["Jsig_minus_A3"]), cho[s]["base"]["setting"])
print("== multi-carrier ==")
for s in ["s2", "s3"]:
    a, t = m(o, s, "A3"), m(o, s, TWO)
    print(s, "LEO share two/A3", round(t["share_leo"][0], 3), round(a["share_leo"][0], 3), "thr", round(t["thr"][0], 2), round(a["thr"][0], 2),
          "thr5", round(t["thr5"][0], 2), round(a["thr5"][0], 2))
    print("  afo minus_A3", f(afo[s]["base"]["minus_A3"]), "two minus afo", f(afo[s]["base"]["two_stage_minus"]), "thr5", round(afo[s]["base"]["thr5"][0], 2),
          "thr", round(afo[s]["base"]["thr"][0], 2), "LEO", round(afo[s]["base"]["share_leo"][0], 2), "setting", afo[s]["base"]["setting"],
          {w: afo[s][w]["setting"] for w in afo[s]})
    print("  nocmd afo minus_A3", f(afon[s]["base"]["minus_A3"]), "two minus afo", f(afon[s]["base"]["two_stage_minus"]))
print("== sensitivity (no loss) ==")
for s in S:
    print(s, {w: n[s]["ranking"][w][0] for w in ["base", "ho-averse", "rlf-averse"]}, "two", f(d(n, s, TWO)), "CHO", f(d(n, s, "CHO")))
print("== complexity ==")
for s in S:
    print(s, {k: round(m(o, s, k)["decision_ms"][0], 4) for k in ["Entropy-TOPSIS", "Velocity-adaptive TOPSIS", TWO, CLF, DFL]})

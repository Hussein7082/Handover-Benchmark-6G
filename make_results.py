"""Figures and LaTeX tables of the results section, from bench6_summary_<s>[_nocmd|_tail].json,
a3_freq_offset_<s>[_tail].json and cho_signaling_<s>.json. Writes into ../paper (PAPER_DIR).

v11: the DDQN baseline is added to every figure and table (learning-based family).
v9: simpler figures (base weighting only in Fig. 3, tuned settings and the A3 default in Fig. 4,
one color and one marker per family of schemes, larger fonts), no dash in the tables, full
scheme names, a new table for the two other weightings, and all schemes in the J_tail table.

Usage: python make_results.py s1 s2 s3
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.environ.get("PAPER_DIR", os.path.join(BASE, "..", "paper"))
FIG = os.path.join(PAPER, "figures")
SCEN = [a for a in sys.argv[1:]]

INK, INK2, GRIDC, AXC = "#191919", "#666666", "#e7e7e7", "#9a9a9a"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.linewidth": 0.6, "axes.edgecolor": AXC, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 0, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "mathtext.default": "regular"})

ORDER = ["A3", "A2+A3", "A5", "A3 + time condition", "CHO", "Entropy-TOPSIS", "Velocity-adaptive TOPSIS",
         "Two-stage GAT+TOPSIS + DAgger", "Black-box GAT classifier + DAgger", "GAT + differentiable TOPSIS + DAgger", "DDQN"]
SHORT = {"A3": "A3", "A2+A3": "A2+A3", "A5": "A5", "A3 + time condition": "A3 + time condition", "CHO": "CHO",
         "Entropy-TOPSIS": "Entropy-TOPSIS", "Velocity-adaptive TOPSIS": "Velocity-adaptive TOPSIS",
         "Two-stage GAT+TOPSIS + DAgger": "Two-stage GAT+TOPSIS", "Black-box GAT classifier + DAgger": "GAT classifier",
         "GAT + differentiable TOPSIS + DAgger": "GAT + differentiable TOPSIS", "DDQN": "DDQN"}
NAMES = {"s1": "S1", "s2": "S2", "s3": "S3"}
# one color (validated categorical slots 1 to 3) and one marker per family
FAM = {n: "3gpp" for n in ORDER[:5]} | {n: "mcdm" for n in ORDER[5:7]} | {n: "learn" for n in ORDER[7:]}
COL = {"3gpp": "#257de0", "mcdm": "#f47230", "learn": "#00b894"}
MK = {"3gpp": "o", "mcdm": "D", "learn": "s"}
FAMLAB = {"3gpp": "3GPP schemes", "mcdm": "MCDM schemes", "learn": "Learning-based schemes"}


def load(s, tag=""):
    return json.load(open(os.path.join(BASE, f"bench6_summary_{s}{tag}.json")))


def sig(t):
    return abs(t[0]) > t[1]


def family_legend(fig, y=-0.02):
    h = [plt.Line2D([], [], marker=MK[f], ls="", mfc=COL[f], mec="white", mew=0.8, ms=6.5) for f in COL]
    fig.legend(h, [FAMLAB[f] for f in COL], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.55, y),
               handletextpad=0.3, columnspacing=1.8)


# ---------------------------------------------------------------- Fig. 3: paired difference vs tuned A3 (base weighting)
def fig_paired():
    fig, axes = plt.subplots(1, len(SCEN), figsize=(7.16, 2.95), sharey=True)
    axes = np.atleast_1d(axes)
    names = [n for n in ORDER if n != "A3"]
    ypos = {n: len(names) - 1 - i for i, n in enumerate(names)}
    for ax, s in zip(axes, SCEN):
        r = load(s)["vs_a3"]["base"]
        for n in names:
            if n not in r:
                continue
            m, c = r[n]["tuned_minus_A3tuned"]
            f = FAM[n]
            ax.plot([m - c, m + c], [ypos[n]] * 2, color=COL[f], lw=1.6, solid_capstyle="round", zorder=3)
            ax.plot(m, ypos[n], marker=MK[f], ms=6.5, color=COL[f], mec="white", mew=0.8, ls="", zorder=4)
        ax.axvline(0, color=INK, lw=0.8, zorder=2)
        for sep in ["CHO", "Velocity-adaptive TOPSIS"]:
            ax.axhline(ypos[sep] - 0.5, color=GRIDC, lw=0.8, zorder=1)
        ax.set_xlim(-6, 3)
        ax.set_xticks([-6, -4, -2, 0, 2])
        ax.grid(axis="x", color=GRIDC, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_ylim(-0.6, len(names) - 0.4)
        ax.set_title(NAMES[s], color=INK, pad=4)
        ax.set_xlabel(r"Paired difference $\Delta J$")
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(list(ypos.values()))
    axes[0].set_yticklabels([SHORT[n] for n in ypos], color=INK)
    family_legend(fig, y=-0.03)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.2)
    fig.savefig(os.path.join(FIG, "fig_paired.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "fig_paired.png"), dpi=200, bbox_inches="tight")


# ---------------------------------------------------------------- Fig. 4: HO rate vs failures (tuned schemes, A3 default)
LABELS = {  # selective direct labels: (text, offset in points, horizontal alignment) per scenario
    "s1": {"A3": ("A3 tuned", (7, -4), "left"), "A3 default": ("A3 default", (7, 5), "left"), "CHO": ("CHO", (-7, 0), "right"),
           "A5": ("A5", (7, 0), "left"), "Two-stage GAT+TOPSIS + DAgger": ("Two-stage", (0, -10), "center"),
           "DDQN": ("DDQN", (-7, 0), "right")},
    "s2": {"A3": ("A3 tuned", (0, -11), "center"), "A3 default": ("A3 default", (7, 0), "left"), "CHO": ("CHO", (7, 0), "left"),
           "A5": ("A5", (7, 0), "left"), "Two-stage GAT+TOPSIS + DAgger": ("Two-stage", (-7, 1), "right"),
           "DDQN": ("DDQN", (-7, -3), "right")},
    "s3": {"A3": ("A3 tuned", (7, -3), "left"), "A3 default": ("A3 default", (7, 6), "left"), "CHO": ("CHO", (7, 3), "left"),
           "A5": ("A5", (7, 0), "left"), "Two-stage GAT+TOPSIS + DAgger": ("Two-stage", (-7, -2), "right"),
           "DDQN": ("DDQN", (-7, 3), "right")},
}


def fig_tradeoff():
    fig, axes = plt.subplots(1, len(SCEN), figsize=(7.16, 2.55))
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, SCEN):
        out = load(s)
        pt = {}
        for n in ORDER:
            if n not in out["metrics"]:
                continue
            x = out["metrics"][n]["tuned_base"]
            pt[n] = (x["ho"][0], x["rlf"][0] + x["hof"][0])
        for n in ORDER[::-1]:
            if n in pt:
                f = FAM[n]
                ax.plot(*pt[n], marker=MK[f], ms=6.5, color=COL[f], mec="white", mew=0.8, ls="", zorder=4)
        d = out["metrics"]["A3"]["default"]
        pt["A3 default"] = (d["ho"][0], d["rlf"][0] + d["hof"][0])
        ax.plot(*pt["A3 default"], marker="o", ms=6.5, mfc="white", mec=COL["3gpp"], mew=1.3, ls="", zorder=4)
        ax.annotate("", xy=pt["A3"], xytext=pt["A3 default"], zorder=3,
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8, shrinkA=5, shrinkB=5, mutation_scale=8))
        for key, (lab, off, ha) in LABELS[s].items():
            ax.annotate(lab, pt[key], xytext=off, textcoords="offset points", fontsize=7.5, color=INK, va="center", ha=ha, linespacing=1.0)
        ax.set_xlim(0, 12.5)
        ax.set_xticks([0, 3, 6, 9, 12])
        ax.set_ylim(0, 3.6)
        ax.grid(color=GRIDC, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(NAMES[s], color=INK, pad=4)
        ax.set_xlabel("HOs per UE per minute")
    axes[0].set_ylabel("Failures per UE per minute")
    h = [plt.Line2D([], [], marker=MK[f], ls="", mfc=COL[f], mec="white", mew=0.8, ms=6.5) for f in COL] + \
        [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=COL["3gpp"], mew=1.3, ms=6.5)]
    fig.legend(h, [FAMLAB[f] + " (tuned)" for f in COL] + ["A3 event (default)"], loc="lower center", ncol=4,
               frameon=False, bbox_to_anchor=(0.5, -0.03), handletextpad=0.3, columnspacing=1.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.5)
    fig.savefig(os.path.join(FIG, "fig_tradeoff.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "fig_tradeoff.png"), dpi=200, bbox_inches="tight")


# ---------------------------------------------------------------- Table: tuned metrics per scenario
def tab_main():
    head = " & ".join([f"\\multicolumn{{4}}{{c}}{{{NAMES[s]}}}" for s in SCEN])
    cm = " ".join([f"\\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}" for i in range(len(SCEN))])
    sub = " & ".join(["HO & Fail. & Thr. & $\\Delta J$"] * len(SCEN))
    lines = ["\\begin{table*}[!t]", "\\centering",
             "\\caption{Performance of the Tuned Schemes (Base Weighting, Loss of the HO Command Included)}", "\\label{tab:main}",
             "\\footnotesize", "\\setlength{\\tabcolsep}{3.2pt}",
             "\\begin{tabular}{@{}l" + "rrrr" * len(SCEN) + "@{}}", "\\toprule",
             f"Scheme & {head} \\\\", cm, f" & {sub} \\\\", "\\midrule"]
    outs = {s: load(s) for s in SCEN}
    for n in ORDER:
        row = [SHORT[n]]
        for s in SCEN:
            o = outs[s]
            if n not in o["metrics"]:
                row += ["n/a"] * 4
                continue
            x = o["metrics"][n]["tuned_base"]
            d = o["vs_a3"]["base"][n]["tuned_minus_A3tuned"]
            if n == "A3":
                ds = "Ref."
            else:
                ds = (f"$\\mathbf{{{d[0]:+.2f}}}$" if sig(d) and d[0] > 0 else f"${d[0]:+.2f}$") + ("$^{*}$" if sig(d) else "")
            row += [f"{x['ho'][0]:.1f}", f"{x['rlf'][0] + x['hof'][0]:.2f}", f"{x['thr'][0]:.2f}", ds]
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule",
              f"\\multicolumn{{{1 + 4 * len(SCEN)}}}{{@{{}}p{{0.97\\textwidth}}}}{{\\scriptsize HO: HOs per UE per minute. Fail.: RLFs and HOFs per UE per minute. Thr.: mean UE throughput (Mbps). "
              "$\\Delta J$: mean paired difference of $J$ with the tuned A3 event over the 20 test episodes. Ref.: reference of $\\Delta J$. n/a: not applicable. "
              "$^*$: the 95\\% CI does not contain zero. Bold: significant gain.}",
              "\\end{tabular}", "\\end{table*}"]
    open(os.path.join(PAPER, "tab_main.tex"), "w").write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- Table: the two other weightings
def tab_weights():
    ws = [("ho-averse", "(0.5, 2)"), ("rlf-averse", "(0.2, 5)")]
    head = " & ".join([f"\\multicolumn{{2}}{{c}}{{{NAMES[s]}}}" for s in SCEN])
    cm = " ".join([f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(SCEN))])
    sub = " & ".join([" & ".join(w[1] for w in ws)] * len(SCEN))
    lines = ["\\begin{table*}[!t]", "\\centering",
             "\\caption{Paired Difference $\\Delta J$ With the Tuned A3 Event Under the Two Other Weightings $(w_{\\mathrm{HO}}, w_{\\mathrm{F}})$}",
             "\\label{tab:weights}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{@{}l" + "rr" * len(SCEN) + "@{}}", "\\toprule",
             f"Scheme & {head} \\\\", cm, f" & {sub} \\\\", "\\midrule"]
    outs = {s: load(s) for s in SCEN}
    for n in ORDER[1:]:
        row = [SHORT[n]]
        for s in SCEN:
            for w, _ in ws:
                r = outs[s]["vs_a3"][w]
                if n not in r:
                    row.append("n/a")
                    continue
                d = r[n]["tuned_minus_A3tuned"]
                v = f"{d[0]:+.2f} \\pm {d[1]:.2f}"
                row.append((f"$\\mathbf{{{v}}}$" if sig(d) and d[0] > 0 else f"${v}$") + ("$^{*}$" if sig(d) else ""))
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule",
              f"\\multicolumn{{{1 + 2 * len(SCEN)}}}{{@{{}}p{{0.97\\textwidth}}}}{{\\scriptsize Mean and 95\\% CI over the 20 test episodes. "
              "Each scheme and the A3 event are tuned for the weighting of the column. n/a: not applicable. $^*$: the CI does not contain zero. Bold: significant gain.}",
              "\\end{tabular}", "\\end{table*}"]
    open(os.path.join(PAPER, "tab_weights.tex"), "w").write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- Table: effect of the A3 reference
def tab_reference():
    lines = ["\\begin{table}[!t]", "\\centering", "\\caption{Gain of the Tuned Two-Stage GAT+TOPSIS Against Different A3 References ($\\Delta J$, Base Weighting)}",
             "\\label{tab:reference}", "\\scriptsize", "\\setlength{\\tabcolsep}{1.6pt}",
             "\\begin{tabular}{@{}l" + "rr" * len(SCEN) + "@{}}", "\\toprule",
             "A3 reference & " + " & ".join([f"\\multicolumn{{2}}{{c}}{{{NAMES[s]}}}" for s in SCEN]) + " \\\\",
             " ".join([f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(SCEN))]),
             " & " + " & ".join(["Loss & No loss"] * len(SCEN)) + " \\\\", "\\midrule"]
    best = "Two-stage GAT+TOPSIS + DAgger"
    rows = [("0 dB / 100 ms", "weak", "0 dB / 100 ms"), ("1 dB / 100 ms", "weak", "1 dB / 100 ms"), ("2 dB / 100 ms", "weak", "2 dB / 100 ms"),
            ("3 dB / 200 ms (default)", "default", None), ("Tuned", "tuned", None)]
    for label, kind, key in rows:
        row = [label]
        for s in SCEN:
            for tag in ["", "_nocmd"]:
                o = load(s, tag)
                if kind == "weak":
                    d = o["weak"][key]["gain_of_tuned"][best]
                elif kind == "default":
                    d = o["vs_a3"]["base"][best]["tuned_minus_A3default"]
                else:
                    d = o["vs_a3"]["base"][best]["tuned_minus_A3tuned"]
                row.append(f"${d[0]:+.2f}$" + ("" if d[1] is None else ("$^*$" if sig(d) else "")))
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule",
              f"\\multicolumn{{{1 + 2 * len(SCEN)}}}{{@{{}}p{{0.95\\columnwidth}}}}{{\\scriptsize Tuned two-stage GAT+TOPSIS minus the A3 reference (offset / TTT). "
              "Loss and no loss: with and without the loss of the HO command. $^*$: the 95\\% CI does not contain zero.}",
              "\\end{tabular}", "\\end{table}"]
    open(os.path.join(PAPER, "tab_reference.tex"), "w").write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- Table: multi-carrier scenarios
def tab_multicarrier():
    rows = [("A3", "A3"), ("A3 + frequency offset", None), ("CHO", "CHO"), ("Two-stage GAT+TOPSIS", "Two-stage GAT+TOPSIS + DAgger"),
            ("DDQN", "DDQN"), ("Velocity-adaptive TOPSIS", "Velocity-adaptive TOPSIS")]
    sc = [s for s in SCEN if s != "s1"]
    lines = ["\\begin{table}[!t]", "\\centering", "\\caption{Effect of the Frequency Offset of the A3 Event in S2 and S3 (Tuned Schemes, Base Weighting)}",
             "\\label{tab:multicarrier}", "\\footnotesize", "\\setlength{\\tabcolsep}{2.5pt}",
             "\\begin{tabular}{@{}ll" + "rrrr" + "@{}}", "\\toprule",
             "& Scheme & $\\Delta J$ & $\\bar{R}$ & $R_5$ & LEO \\\\", "\\midrule"]
    for s in sc:
        o = load(s)
        afo = json.load(open(os.path.join(BASE, f"a3_freq_offset_{s}.json")))["base"]
        for i, (label, key) in enumerate(rows):
            if key is None:
                d, thr, t5, leo = afo["minus_A3"], afo["thr"][0], afo["thr5"][0], afo["share_leo"][0]
            else:
                x = o["metrics"][key]["tuned_base"]
                d = o["vs_a3"]["base"][key]["tuned_minus_A3tuned"]
                thr, t5, leo = x["thr"][0], x["thr5"][0], x["share_leo"][0]
            ds = "Ref." if key == "A3" else f"${d[0]:+.2f}$" + ("$^*$" if sig(d) else "")
            first = f"\\multirow{{{len(rows)}}}{{*}}{{{NAMES[s]}}}" if i == 0 else ""
            lines.append(f"{first} & {label} & {ds} & {thr:.2f} & {t5:.2f} & {100 * leo:.0f}\\% \\\\")
        if s != sc[-1]:
            lines.append("\\midrule")
    lines += ["\\bottomrule",
              "\\multicolumn{6}{@{}p{0.95\\columnwidth}}{\\scriptsize $\\Delta J$: paired difference with the tuned A3 event. Ref.: reference of $\\Delta J$. "
              "$\\bar{R}$ and $R_5$: mean and 5th-percentile UE throughput (Mbps). LEO: share of time served by LEO cells. $^*$: the 95\\% CI does not contain zero.}",
              "\\end{tabular}", "\\end{table}"]
    open(os.path.join(PAPER, "tab_multicarrier.tex"), "w").write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- Table: tail-aware objective
def tab_tail():
    rows = [(SHORT[n], n) for n in ORDER[1:5]] + [("A3 + frequency offset", None)] + [(SHORT[n], n) for n in ORDER[5:]]
    lines = ["\\begin{table}[!t]", "\\centering", "\\caption{Paired Difference $\\Delta J_{\\mathrm{tail}}$ With the Tuned A3 Event Under the Tail-Aware Objective}",
             "\\label{tab:tail}", "\\scriptsize", "\\setlength{\\tabcolsep}{1.5pt}", "\\begin{tabular}{@{}lrrr@{}}", "\\toprule",
             "Scheme & " + " & ".join(NAMES[s] for s in SCEN) + " \\\\", "\\midrule"]
    outs = {s: load(s, "_tail") for s in SCEN}
    for label, key in rows:
        row = [label]
        for s in SCEN:
            if key is None:
                if s == "s1":
                    row.append("n/a")
                    continue
                d = json.load(open(os.path.join(BASE, f"a3_freq_offset_{s}_tail.json")))["base"]["minus_A3"]
            else:
                if key not in outs[s]["vs_a3"]["base"]:
                    row.append("n/a")
                    continue
                d = outs[s]["vs_a3"]["base"][key]["tuned_minus_A3tuned"]
            v = f"{d[0]:+.2f} \\pm {d[1]:.2f}"
            row.append((f"$\\mathbf{{{v}}}$" if sig(d) and d[0] > 0 else f"${v}$") + ("$^*$" if sig(d) else ""))
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\multicolumn{4}{@{}p{0.95\\columnwidth}}{\\scriptsize Mean and 95\\% CI over the 20 test episodes. All schemes are tuned with $J_{\\mathrm{tail}}$. "
              "n/a: not applicable. $^*$: the CI does not contain zero. Bold: significant gain.}",
              "\\end{tabular}", "\\end{table}"]
    open(os.path.join(PAPER, "tab_tail.tex"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    fig_paired()
    fig_tradeoff()
    tab_main()
    tab_weights()
    tab_reference()
    if len(SCEN) > 1:
        tab_multicarrier()
        tab_tail()
    print("written to", PAPER)

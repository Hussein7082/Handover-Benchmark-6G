"""Figures for the system model section, produced from the benchmark simulator.
Fig. 1: network layout of S1, S2 and S3 (episode seed 300) with two sample UE trajectories.
Fig. 2: filtered RSRP of one UE around an A3 handover (S1, default A3: 3 dB, 200 ms).
v9: simpler figures, one color and one marker per cell type, larger fonts.

Usage: python make_figures.py [layout|trace|all]   (FIG_DIR sets the output folder)"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
CODE = os.environ.get("CODE_DIR", os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
OUT = os.environ.get("FIG_DIR", os.path.join(CODE, "outputs", "figures"))
os.makedirs(OUT, exist_ok=True)
INK, INK2, GRIDC, AXC = "#191919", "#666666", "#e7e7e7", "#9a9a9a"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.linewidth": 0.6, "axes.edgecolor": AXC, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "mathtext.default": "regular"})


def fig_layout():
    sys.argv = ["x", "s2"]
    import feddiff_ho_v5 as M
    P = M.P
    rng = np.random.default_rng(300)
    pos, spd_cls, v = P.mobility(rng)
    M.ter_rx(rng, pos)                       # same random draws as episode5(300)
    upos = rng.uniform(150, P.CFG["area"] - 150, (4, 2))
    bs = M.TER_POS
    fig, ax = plt.subplots(figsize=(3.4, 3.55))
    ax.axvspan(450, 1000, facecolor="#f4f4f4", edgecolor="#c8c8c8", hatch="////", lw=0, zorder=0)
    ax.text(725, 1035, "No terrestrial cell in S3", ha="center", va="bottom", fontsize=8, color=INK2)
    for c, ls in [(2, "-"), (3, "-")]:
        u = int(np.where(spd_cls == c)[0][0])
        ax.plot(pos[:, u, 0], pos[:, u, 1], ls, color=INK2, lw=1.0, zorder=2)
    ax.plot([], [], "-", color=INK2, lw=1.0, label="UE trajectory")
    ax.plot(bs[:7, 0], bs[:7, 1], "^", ms=8, color=BLUE, mec="white", mew=0.8, ls="", label="Macro cell", zorder=3)
    ax.plot(bs[7:, 0], bs[7:, 1], "s", ms=5.5, color=ORANGE, mec="white", mew=0.8, ls="", label="Small cell", zorder=3)
    ax.plot(upos[:1, 0], upos[:1, 1], "D", ms=7, color=AQUA, mec="white", mew=0.8, ls="", label="UAV BS (S2 and S3)", zorder=4)
    ax.plot(upos[1:, 0], upos[1:, 1], "D", ms=6.5, mfc="white", mec=AQUA, mew=1.4, ls="", label="UAV BS (S2 only)", zorder=4)
    ax.set_xlim(0, 1000); ax.set_ylim(0, 1000); ax.set_aspect("equal")
    ax.set_xticks([0, 250, 500, 750, 1000]); ax.set_yticks([0, 250, 500, 750, 1000])
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=2, frameon=False, handletextpad=0.4,
              columnspacing=1.2, handlelength=1.6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_layout.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "fig_layout.png"), dpi=200, bbox_inches="tight")


def fig_a3_trace():
    sys.argv = ["x", "s1"]
    import feddiff_ho_v4 as M4
    P, V = M4.P, M4.V
    ep = P.episode(300)
    serv, _ = V.rollout(ep, V.a3, 3.0, 2, record=True)
    dt = P.CFG["dt"]
    best = None
    for u in range(serv.shape[1]):
        ch = np.where(np.diff(serv[:, u]) != 0)[0]
        if len(ch) == 1 and 60 <= ch[0] <= 330:
            best = (u, ch[0] + 1); break
    u, th = best
    s_old, s_new = serv[th - 1, u], serv[th, u]
    t0, t1 = th - 25, th + 16
    t = np.arange(t0, t1) * dt
    r = ep["rsrp"][t0:t1, u]
    cond = r[:, s_new] - r[:, s_old] >= 3.0
    k = th - t0                                  # index of the HO slot in the window
    j = k
    while j - 1 >= 0 and cond[j - 1]:            # start of the run of slots that satisfy the A3 condition
        j -= 1
    fig, ax = plt.subplots(figsize=(3.4, 2.45))
    ax.axvspan(t[j], t[k], color="#e2e2e2", lw=0, zorder=0)
    ax.plot(t, r[:, s_old], "-", color=BLUE, lw=1.5, label="Serving cell", zorder=3)
    ax.plot(t, r[:, s_old] + 3.0, "--", color=BLUE, lw=0.9, label="Serving cell + 3 dB offset", zorder=2)
    ax.plot(t, r[:, s_new], "-", color=ORANGE, lw=1.5, label="Target cell", zorder=3)
    ax.axvline(t[k], color=INK, lw=0.8, zorder=1)
    ytop = max(r[:, s_old].max() + 3.0, r[:, s_new].max()) + 1.0
    ax.set_ylim(min(r[:, s_old].min(), r[:, s_new].min()) - 1.0, ytop + 1.2)
    ax.text(t[k] + 0.06, ytop + 0.6, "HO executed", fontsize=8, va="center", ha="left", color=INK)
    ax.text((t[j] + t[k]) / 2, ytop + 0.6, "TTT", fontsize=8, va="center", ha="right", color=INK2)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Filtered RSRP (dBm)")
    ax.grid(color=GRIDC, lw=0.6); ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.24), ncol=2, frameon=False, handlelength=1.8,
              columnspacing=1.2, handletextpad=0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_a3_trace.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "fig_a3_trace.png"), dpi=200, bbox_inches="tight")
    print("A3 trace: UE", u, "handover at t =", th * dt, "s, from cell", s_old, "to", s_new,
          "condition slots", j + t0, "to", k + t0 - 1, "TTT slots", k - j)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("layout", "all"):
        fig_layout()
    if which in ("trace", "all"):
        fig_a3_trace()

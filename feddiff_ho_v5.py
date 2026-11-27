"""
FedDiff-HO v5: multi-domain scenario (terrestrial + UAV + LEO).

Cells (25):
  7 macro + 12 small cells   TR 38.901 UMa/UMi NLOS, 3.5 GHz (as before)
  4 UAV base stations        altitude 100 m, 30 dBm, Al-Hourani air-to-ground
                             model (urban a=9.61, b=0.16, eta_LoS=1 dB,
                             eta_NLoS=20 dB); on/off service cycles
                             (on 10-25 s, off 5-10 s): battery / repositioning
  2 LEO satellite cells      600 km, S-band 2 GHz, EIRP 34 dBW/MHz x 20 MHz,
                             separate carrier; one satellite sets and one rises
                             during the episode (min elevation 15 deg); the
                             beam is shared with 20 users outside the area
Terrestrial and UAV cells share one carrier; LEO cells use another.

The operator knows the remaining service time of each cell (UAV schedule,
satellite ephemeris); it is an input feature for the learned methods and the
trigger of the strong 3GPP baseline "A3 + time condition" (Rel-17 NTN style).

Same label (v4), same training (5 seeds + DAgger), same tuning as before.

Usage: python feddiff_ho_v5.py data | train <m> <s> | dagger <m> <s> | eval
"""
import os, sys, json, time, pickle
import numpy as onp
import feddiff_ho_pilot as P

D5 = os.path.join(P.OUT, "v5")
os.makedirs(D5, exist_ok=True)
P.OUT = D5
import feddiff_ho_v2 as V
V.OUT = D5
import feddiff_ho_v3 as V3
V3.OUT = D5
V3.GRID = {"A3": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0],
           "cc": [0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60],
           "prob": [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]}
import feddiff_ho_v4 as V4  # aligned label (patches P.oracle_utility); re-point its outputs
P.OUT = D5
V.OUT = D5
V3.OUT = D5

CFG = P.CFG
CFG.update(K=5, Lmax=50)
N_TER = 19
DOM = onp.r_[onp.zeros(7), onp.ones(12), 2 * onp.ones(4), 3 * onp.ones(2)].astype(int)  # macro, small, UAV, LEO
NB = len(DOM)
EXTRA = onp.where(DOM == 3, 20.0, 0.0)
P.NB = NB
P.IS_SMALL = (DOM == 1).astype(float)
P.F = 13
TER_POS = P.BS_POS[:N_TER].copy()
OFF = -200.0
REM_CAP = 10.0


def ter_rx(rng, pos):
    n = int(CFG["area"] / CFG["res"])
    fx, fy = onp.fft.fftfreq(n)[:, None], onp.fft.fftfreq(n)[None, :]
    gi = onp.clip((pos / CFG["res"]).astype(int), 0, n - 1)
    d2 = onp.linalg.norm(pos[:, :, None, :] - TER_POS[None, None], axis=-1)
    rx = onp.zeros(d2.shape)
    for b in range(N_TER):
        small = DOM[b] == 1
        s = (CFG["dcorr_small"] if small else CFG["dcorr_macro"]) / CFG["res"]
        m = onp.real(onp.fft.ifft2(onp.fft.fft2(rng.standard_normal((n, n))) *
                                   onp.exp(-2 * (onp.pi * s) ** 2 * (fx ** 2 + fy ** 2))))
        m = (m - m.mean()) / m.std() * (CFG["sf_small"] if small else CFG["sf_macro"])
        hb = CFG["h_small"] if small else CFG["h_macro"]
        d3 = onp.sqrt(onp.maximum(d2[:, :, b], 10.0) ** 2 + (hb - CFG["h_ue"]) ** 2)
        pl = (35.3 * onp.log10(d3) + 22.4 + 21.3 * onp.log10(CFG["fc"]) if small
              else 13.54 + 39.08 * onp.log10(d3) + 20 * onp.log10(CFG["fc"]))
        rx[:, :, b] = (CFG["p_small"] if small else CFG["p_macro"]) - pl - m[gi[:, :, 0], gi[:, :, 1]]
    return rx, d2


def onoff(rng, T):
    on = onp.zeros(T, bool)
    t, state = 0, rng.random() < 0.7
    while t < T:
        dur = int(rng.uniform(10, 25) / CFG["dt"]) if state else int(rng.uniform(5, 10) / CFG["dt"])
        on[t:t + dur] = state
        t += dur
        state = not state
    return on


def remaining(on):
    T = len(on)
    rem = onp.zeros(T)
    nxt = T + int(REM_CAP / CFG["dt"])
    for t in range(T - 1, -1, -1):
        if not on[t]:
            nxt = t
        rem[t] = min((nxt - t) * CFG["dt"], REM_CAP) if on[t] else 0.0
    return rem


def episode5(seed):
    rng = onp.random.default_rng(seed)
    pos, spd_cls, v = P.mobility(rng)
    T, U = pos.shape[:2]
    rx_t, d2_t = ter_rx(rng, pos)
    # UAV base stations
    upos = rng.uniform(150, CFG["area"] - 150, (4, 2))
    d2_u = onp.linalg.norm(pos[:, :, None, :] - upos[None, None], axis=-1)
    d3 = onp.sqrt(d2_u ** 2 + (100.0 - CFG["h_ue"]) ** 2)
    th = onp.degrees(onp.arctan2(100.0 - CFG["h_ue"], onp.maximum(d2_u, 1.0)))
    plos = 1 / (1 + 9.61 * onp.exp(-0.16 * (th - 9.61)))
    fspl = 20 * onp.log10(d3) + 20 * onp.log10(CFG["fc"] * 1e9) - 147.55
    rx_u = 30.0 - (fspl + plos * 1.0 + (1 - plos) * 20.0) - 2.0 * rng.standard_normal((1, U, 4))
    on_u = onp.stack([onoff(rng, T) for _ in range(4)], 1)  # T,4
    rx_u = onp.where(on_u[:, None, :], rx_u, OFF)
    # LEO satellites (separate carrier)
    tt = onp.arange(T) * CFG["dt"]
    th0a, tsa = rng.uniform(25, 40), rng.uniform(10, 35)
    th0b, tsb = rng.uniform(5, 12), rng.uniform(5, 30)
    elev = onp.stack([th0a - (th0a - 15) / tsa * tt, th0b + (15 - th0b) / tsb * tt], 1)  # T,2
    R, h = 6371e3, 600e3
    sn = onp.sin(onp.radians(elev))
    slant = onp.sqrt((R * sn) ** 2 + h ** 2 + 2 * R * h) - R * sn
    fspl_s = 20 * onp.log10(slant) + 20 * onp.log10(2e9) - 147.55
    rx_s = 47.0 + 30.0 - fspl_s[:, None, :] - 1.0 - 3.0 * rng.standard_normal((1, U, 2))
    on_s = elev >= 15.0
    rx_s = onp.where(on_s[:, None, :], rx_s, OFF)
    rx = onp.concatenate([rx_t, rx_u, onp.broadcast_to(rx_s, (T, U, 2))], -1)
    rx = rx + CFG["fading_db"] * rng.standard_normal(rx.shape) * (rx > OFF + 1)
    lin = 10 ** (rx / 10)
    band1, band2 = DOM < 3, DOM == 3
    n1 = 10 ** (CFG["noise_dbm"] / 10)
    n2 = 10 ** ((-174 + 10 * onp.log10(20e6) + 7) / 10)
    tot1 = lin[:, :, band1].sum(-1, keepdims=True)
    tot2 = lin[:, :, band2].sum(-1, keepdims=True)
    sinr = onp.where(band1[None, None], lin / (tot1 - lin + n1), lin / (tot2 - lin + n2))
    sinr = 10 * onp.log10(onp.maximum(sinr, 1e-12))
    sinr = onp.where(rx > OFF + 1, sinr, -30.0)
    rsrp = onp.zeros_like(rx)
    rsrp[0] = rx[0]
    for t in range(1, T):
        rsrp[t] = (1 - CFG["l3_alpha"]) * rsrp[t - 1] + CFG["l3_alpha"] * rx[t]
    rsrp = onp.where(rx > OFF + 1, rsrp, OFF)
    rem = onp.concatenate([onp.full((T, N_TER), REM_CAP),
                           onp.stack([remaining(on_u[:, k]) for k in range(4)], 1),
                           onp.stack([remaining(on_s[:, k]) for k in range(2)], 1)], 1)
    d2 = onp.concatenate([d2_t, d2_u, onp.zeros((T, U, 2))], -1)
    return dict(sinr=sinr, rsrp=rsrp, d2=d2, rem=rem, spd_cls=spd_cls, v=v, seed=seed)


def features5(ep, t, serving, loads, cand):
    U, K = cand.shape
    idx = onp.arange(U)[:, None]
    h = CFG["hist"]
    r_now, r_old = ep["rsrp"][t][idx, cand], ep["rsrp"][t - h][idx, cand]
    s_now = ep["sinr"][t][idx, cand]
    s_hist = ep["sinr"][t - h + 1:t + 1][:, idx, cand].mean(0)
    d_now, d_old = ep["d2"][t][idx, cand], ep["d2"][t - 1][idx, cand]
    dom = DOM[cand]
    return onp.stack([
        onp.clip((r_now + 90) / 20, -3, 3), onp.clip((r_now - r_old) / (h * CFG["dt"]) / 10, -3, 3),
        s_now / 10, s_hist / 10, (dom == 1).astype(float), (dom == 2).astype(float), (dom == 3).astype(float),
        (cand == serving[:, None]).astype(float), loads[cand] / 10,
        onp.repeat(ep["v"][:, None] / 33.3, K, 1), d_now / 500, -(d_now - d_old) / CFG["dt"] / 33.3,
        ep["rem"][t][cand] / REM_CAP,
    ], -1)


def rollout5(ep, policy, margin, ttt, record=False):
    T, U = ep["sinr"].shape[:2]
    serving = onp.argmax(ep["rsrp"][0], 1)
    pend_tgt, pend_cnt = -onp.ones(U, int), onp.zeros(U, int)
    below, outage = onp.zeros(U, int), onp.zeros(U, int)
    last_ho, prev_cell = -onp.ones(U, int) * 1000, -onp.ones(U, int)
    st = dict(ho=0, pp=0, rlf=0, hof=0)
    thr = onp.zeros((T, U))
    idx = onp.arange(U)
    serv_traj, loads_traj = onp.zeros((T, U), int), onp.zeros((T, NB))
    for t in range(T):
        loads = onp.bincount(serving, minlength=NB).astype(float) + EXTRA
        serv_traj[t], loads_traj[t] = serving, loads
        s_sinr = ep["sinr"][t, idx, serving]
        rate = CFG["bw_mhz"] * onp.log2(1 + 10 ** (s_sinr / 10)) / onp.maximum(loads[serving], 1)
        thr[t] = onp.where(outage > 0, 0.0, rate)
        outage = onp.maximum(outage - 1, 0)
        sm = ep["sinr"][max(0, t - 2):t + 1, idx, serving].mean(0)
        below = onp.where(sm < CFG["qout"], below + 1, 0)
        rlf = (below >= CFG["t310"]) & (outage == 0)
        if rlf.any():
            st["rlf"] += int(rlf.sum())
            serving = onp.where(rlf, onp.argmax(ep["rsrp"][t], 1), serving)
            outage = onp.where(rlf, CFG["rlf_outage"], outage)
            below[rlf] = 0
            pend_cnt[rlf] = 0
        if t < CFG["hist"] or t > T - CFG["Lmax"] - 2:
            continue
        tgt, gap = policy(ep, t, serving, loads)
        ok = (gap >= margin) & (tgt != serving)
        pend_cnt = onp.where(ok & (tgt == pend_tgt), pend_cnt + 1, onp.where(ok, 1, 0))
        pend_tgt = onp.where(ok, tgt, -1)
        do = (pend_cnt >= ttt) & (outage == 0)
        for u in onp.where(do)[0]:
            b = tgt[u]
            st["ho"] += 1
            if ep["sinr"][t, u, b] < CFG["qout"]:
                st["hof"] += 1
                outage[u] = CFG["rlf_outage"]
                b = onp.argmax(ep["rsrp"][t, u])
            elif b == prev_cell[u] and t - last_ho[u] <= CFG["pp_window"]:
                st["pp"] += 1
            prev_cell[u], last_ho[u] = serving[u], t
            serving[u] = b
            thr[t, u] *= (1 - CFG["ho_interrupt"])
            pend_cnt[u], pend_tgt[u] = 0, -1
    if record:
        return serv_traj, loads_traj
    minutes = U * (T - CFG["Lmax"] - 2 - CFG["hist"]) * CFG["dt"] / 60
    th = thr[CFG["hist"]:T - CFG["Lmax"] - 2].mean(0)
    dom_share = onp.bincount(DOM[serv_traj[CFG["hist"]:T - CFG["Lmax"] - 2].ravel()], minlength=4) / th.size / (T - CFG["Lmax"] - 2 - CFG["hist"])
    return dict(ho=st["ho"] / minutes, pp=100 * st["pp"] / max(st["ho"], 1), rlf=st["rlf"] / minutes,
                hof=st["hof"] / minutes, hof_pct=100 * st["hof"] / max(st["ho"], 1),
                thr=float(th.mean()), thr5=float(onp.percentile(th, 5)),
                share_uav=float(dom_share[2]), share_leo=float(dom_share[3]))


def a3_time(ep, t, serving, loads):
    """A3 with a Rel-17-style time condition: no target with < 2 s of service left;
    leave a serving cell 1 s before it disappears."""
    U = len(serving)
    r, rem = ep["rsrp"][t], ep["rem"][t]
    rr = onp.where((rem >= 2.0)[None], r, -1e9)
    best = onp.argmax(rr, 1)
    gap = rr[onp.arange(U), best] - r[onp.arange(U), serving]
    urgent = rem[serving] < 1.0
    return best, onp.where(urgent & (best != serving), 1e6, gap)


P.episode = episode5
P.features = features5
V.rollout = rollout5


def stage_data():
    t0 = time.time()
    sets = {}
    for name, n, base in [("train", CFG["n_train"], 100), ("val", CFG["n_val"], 200)]:
        parts = []
        for i in range(n):
            ep = episode5(base + i)
            parts.append(V3.build_samples(ep, *rollout5(ep, V.a3, CFG["a3_offset"], CFG["ttt"], record=True)))
        sets[name] = {k: onp.concatenate([p[k] for p in parts]) for k in parts[0]}
        print(f"{name}: {len(sets[name]['X'])} samples ({time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(D5, "data.pkl"), "wb") as f:
        pickle.dump(sets, f)


def stage_eval():
    t0 = time.time()
    data = P.load_data()
    val_eps = [episode5(200 + i) for i in range(CFG["n_val"])]
    test_eps = [episode5(300 + i) for i in range(CFG["n_test"])]
    rows, tuned, offline, wlog = {}, {}, {}, []

    def run(name, pol, kind, seed=None):
        arg, J = V3.tune(pol, kind, val_eps)
        tuned[name + (f" s{seed}" if seed else "")] = dict(margin=arg[0], ttt=arg[1], val_J=J)
        rows.setdefault(name, []).extend(rollout5(ep, pol, *arg) for ep in test_eps)
        print(f"{name} {seed or ''}: margin {arg[0]} ttt {arg[1]} J {J:.3f} ({time.time() - t0:.0f}s)", flush=True)

    run("A3", V.a3, "A3")
    run("A3 + time condition", a3_time, "A3")
    run("Entropy-TOPSIS", V.scored(V.entropy_score), "cc")
    names = {"two": "Two-stage GAT+TOPSIS", "clf": "Black-box GAT classifier", "dfl": "Decision-focused (ours)"}
    for seed in V.SEEDS:
        for suffix in ["", "_dag"]:
            par = {m: pickle.load(open(os.path.join(D5, f"params_{m}{suffix}_s{seed}.pkl"), "rb")) for m in names}
            w_two, _ = P.grid_weights(par["two"], data["val"])
            for m, nm in names.items():
                label = nm + (" + DAgger" if suffix else "")
                sc, _ = P.offline_scores(m, par[m], data["val"], w_two)
                r, acc = P.regret(sc, data["val"])
                offline.setdefault(label, []).append(dict(regret=r, match=acc))
                wl = wlog if (m == "dfl" and suffix) else None
                run(label, V.scored(V.learned_score(m, par[m], w_two, wlog=wl)), "prob" if m == "clf" else "cc", seed)
    keys = ["ho", "pp", "rlf", "hof", "thr", "thr5", "share_uav", "share_leo"]
    table = {n: {k: V.ci95([r[k] for r in rs]) for k in keys} | {"n": len(rs)} for n, rs in rows.items()}
    for n, rs in rows.items():
        table[n]["J"] = V.ci95([V.objective(r) for r in rs])

    def paired(a, b):
        return {k: V.ci95([x[k] - y[k] for x, y in zip(rows[a], rows[b])]) for k in keys} | \
               {"J": V.ci95([V.objective(x) - V.objective(y) for x, y in zip(rows[a], rows[b])])}
    pairs = {"ours+DAgger minus two-stage+DAgger": paired("Decision-focused (ours) + DAgger", "Two-stage GAT+TOPSIS + DAgger"),
             "ours minus two-stage": paired("Decision-focused (ours)", "Two-stage GAT+TOPSIS")}
    W = onp.concatenate([w for w, _ in wlog])
    S = onp.concatenate([s for _, s in wlog])
    wsp = {f"{CFG['speeds_kmh'][c]} km/h": W[S == c].mean(0).tolist() for c in range(4)}
    off = {n: {k: V.ci95([d[k] for d in v]) for k in ["regret", "match"]} for n, v in offline.items()}
    with open(os.path.join(D5, "results_v5.json"), "w") as f:
        json.dump(dict(table=table, paired=pairs, tuned=tuned, offline=off, weights_by_speed=wsp), f, indent=1)
    print(f"eval done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "data":
        stage_data()
    elif cmd == "train":
        V.train(sys.argv[2], int(sys.argv[3]))
    elif cmd == "dagger":
        V3.dagger(sys.argv[2], int(sys.argv[3]))
    elif cmd == "eval":
        stage_eval()
    elif cmd == "check":
        ep = episode5(300)
        for nm, pol, mg in [("A3", V.a3, 3.0), ("A3+time", a3_time, 3.0)]:
            print(nm, rollout5(ep, pol, mg, 2))
        print("LEO sinr range", onp.percentile(ep["sinr"][:, :, -2:][ep["sinr"][:, :, -2:] > -29], [5, 50, 95]))
        print("UAV sinr range", onp.percentile(ep["sinr"][:, :, 19:23][ep["sinr"][:, :, 19:23] > -29], [5, 50, 95]))
        print("rem LEO first/last", ep["rem"][0, -2:], ep["rem"][-1, -2:])

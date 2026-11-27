"""
FedDiff-HO v7: scenario S3, edge of the terrestrial network.

Same cells, channel models and training pipeline as S2 (feddiff_ho_v5), except:
  - only the terrestrial cells in the west part of the area (x <= 450 m) are in
    service: 2 macro cells and 3 small cells; the 14 others are absent, so the
    east part of the area is at the edge of the terrestrial coverage;
  - one UAV base station (the first one of S2, same position and on/off cycle);
  - the 2 LEO cells and their load are unchanged.
In S2 the LEO cells serve less than 1% of the time; in S3 they serve a large part
of the UEs that cross the east part of the area.
The random draws of episode5 are kept, so S3 is S2 with cells removed.

Usage: python feddiff_ho_v7.py data | train <m> <s> | dagger <m> <s> | check
"""
import os, sys, time, pickle
import numpy as onp
import feddiff_ho_v5 as M5

P, V, V3, CFG = M5.P, M5.V, M5.V3, M5.CFG
D7 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "v7")
os.makedirs(D7, exist_ok=True)
P.OUT = V.OUT = V3.OUT = D7
DOM, NB, OFF, N_TER, EXTRA = M5.DOM, M5.NB, M5.OFF, M5.N_TER, M5.EXTRA
X_EDGE = 450.0
ABSENT = onp.r_[onp.where(M5.TER_POS[:, 0] > X_EDGE)[0], N_TER + onp.arange(1, 4)]  # 14 terrestrial + 3 UAV


def episode7(seed):
    ep = M5.episode5(seed)
    rx = _rx_from_ep(ep)
    rx[:, :, ABSENT] = OFF
    sinr, rsrp = _measure(rx)
    rem = ep["rem"].copy()
    rem[:, ABSENT] = 0.0
    return dict(sinr=sinr, rsrp=rsrp, d2=ep["d2"], rem=rem, spd_cls=ep["spd_cls"], v=ep["v"], seed=seed)


def _rx_from_ep(ep):
    """Received power before L3 filtering, recovered exactly from the filtered RSRP
    (rsrp[t] = (1-a) rsrp[t-1] + a rx[t]; an off cell has rx = OFF and its filtered
    value reaches OFF before it is masked, so the inversion holds at every slot)."""
    a = CFG["l3_alpha"]
    r = ep["rsrp"]
    rx = r.copy()
    rx[1:] = (r[1:] - (1 - a) * r[:-1]) / a
    return onp.where(rx > OFF + 1, rx, OFF)


def _measure(rx):
    lin = onp.where(rx > OFF + 1, 10 ** (rx / 10), 0.0)
    band1, band2 = DOM < 3, DOM == 3
    n1 = 10 ** (CFG["noise_dbm"] / 10)
    n2 = 10 ** ((-174 + 10 * onp.log10(20e6) + 7) / 10)
    tot1 = (lin * band1).sum(-1, keepdims=True)
    tot2 = (lin * band2).sum(-1, keepdims=True)
    sinr = onp.where(band1[None, None], lin / (tot1 - lin + n1), lin / (tot2 - lin + n2))
    sinr = 10 * onp.log10(onp.maximum(sinr, 1e-12))
    sinr = onp.where(rx > OFF + 1, sinr, -30.0)
    rsrp = onp.zeros_like(rx)
    rsrp[0] = rx[0]
    for t in range(1, len(rx)):
        rsrp[t] = (1 - CFG["l3_alpha"]) * rsrp[t - 1] + CFG["l3_alpha"] * rx[t]
    rsrp = onp.where(rx > OFF + 1, rsrp, OFF)
    return sinr, rsrp


P.episode = episode7


def stage_data():
    t0 = time.time()
    sets = {}
    for name, n, base in [("train", CFG["n_train"], 100), ("val", CFG["n_val"], 200)]:
        parts = []
        for i in range(n):
            ep = episode7(base + i)
            parts.append(V3.build_samples(ep, *M5.rollout5(ep, V.a3, CFG["a3_offset"], CFG["ttt"], record=True)))
        sets[name] = {k: onp.concatenate([p[k] for p in parts]) for k in parts[0]}
        print(f"{name}: {len(sets[name]['X'])} samples ({time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(D7, "data.pkl"), "wb") as f:
        pickle.dump(sets, f)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "data":
        stage_data()
    elif cmd == "train":
        V.train(sys.argv[2], int(sys.argv[3]))
    elif cmd == "dagger":
        V3.dagger(sys.argv[2], int(sys.argv[3]))
    elif cmd == "check":
        e5 = M5.episode5(300)
        rx = _rx_from_ep(e5)
        s5, r5 = _measure(rx)
        print("reconstruction error SINR/RSRP:", float(onp.abs(s5 - e5["sinr"]).max()), float(onp.abs(r5 - e5["rsrp"]).max()))
        for sd in [300, 301]:
          ep = episode7(sd)
          for nm, pol in [("A3", V.a3), ("A3+time", M5.a3_time)]:
            r = M5.rollout5(ep, pol, 3.0, 2)
            print(sd, nm, {k: round(v, 3) for k, v in r.items()})
        r = M5.rollout5(e5, V.a3, 3.0, 2)
        print("S2 A3", {k: round(v, 3) for k, v in r.items()})

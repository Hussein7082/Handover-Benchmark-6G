"""Large-scale calibration of the radio model against 3GPP TR 38.901, clause 7.8.1.

The benchmark uses the UMa and UMi-street-canyon NLoS path loss and the log-normal shadowing of
TR 38.901 (feddiff_ho_pilot.pathloss).  This script runs these functions in the calibration drop of
TR 38.901 Table 7.8-1 at 6 GHz and compares the CDFs of the coupling gain and of the geometry with the
results of the 21 companies in the 3GPP contribution R1-165974 (mean and range at every percentile,
file validation/r1_165974_uma_umi_6ghz.json).

The calibration drop needs parts that the benchmark scenarios do not use, all written here from
TR 38.901: 19 sites with 3 sectors and wrap-around, the sector antenna of Table 7.3-1 with a vertical
array of 10 elements tilted to 102 deg, 80% indoor users with the O2I loss of clause 7.4.3 (50% low
loss, 50% high loss), the LoS probability of Table 7.4.2-1, the LoS path loss, and the effective
environment height of UMa.  The NLoS branch PL' is the function of the simulator itself.
Fast fading is not modelled (clause 7.8.1).

Run: python3 validation.py   (a few seconds)  ->  validation/calibration_results.json
"""
import json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import feddiff_ho_pilot as P  # the simulator: its pathloss() is the NLoS branch tested here

C0 = 3.0e8
FC = 6.0                       # GHz, Table 7.8-1
BW = 20e6                      # Hz
NF = 9.0                       # dB, UE noise figure
NOISE_DBM = -174.0 + 10 * math.log10(BW) + NF
SC = {  # Table 7.8-1 and Table 7.2-1
    "UMa": dict(isd=500.0, hbs=25.0, ptx=49.0, dmin=35.0, sf_los=4.0, sf_nlos=6.0),
    "UMi": dict(isd=200.0, hbs=10.0, ptx=44.0, dmin=10.0, sf_los=4.0, sf_nlos=7.82),
}
TILT = 102.0                   # zenith angle of the electrical tilt [deg]
M_ELEM = 10                    # vertical array (M, N, P) = (10, 1, 1), d_V = lambda/2
BEARINGS = (30.0, 150.0, 270.0)


# ----------------------------------------------------------------------------- NLoS branch of the simulator
def nlos_prime_sim(name, d2, hbs, hut):
    """PL' of the simulator (feddiff_ho_pilot.pathloss) at frequency FC, extended to a per-link UE height
    by the height term -0.6(h_UT-1.5) (UMa) or -0.3(h_UT-1.5) (UMi) of Table 7.4.1-1."""
    small = name == "UMi"
    saved = dict(P.CFG), P.IS_SMALL.copy()
    P.CFG.update(fc=FC, h_ue=1.5, h_small=hbs, h_macro=hbs)
    P.IS_SMALL[0] = 1.0 if small else 0.0
    try:
        pl15 = P.pathloss(d2, 0)                      # simulator value at h_UT = 1.5 m
        # the simulator takes the 3D distance with h_UT = 1.5 m; correct the distance term for h_UT
        d3_15 = np.sqrt(np.maximum(d2, 10.0) ** 2 + (hbs - 1.5) ** 2)
        d3 = np.sqrt(np.maximum(d2, 10.0) ** 2 + (hbs - hut) ** 2)
        slope = 35.3 if small else 39.08
        return pl15 + slope * np.log10(d3 / d3_15) - (0.3 if small else 0.6) * (hut - 1.5)
    finally:
        P.CFG.clear(); P.CFG.update(saved[0]); P.IS_SMALL[:] = saved[1]


def check_nlos_formula():
    """The simulator function equals PL' of TR 38.901 Table 7.4.1-1 (h_UT = 1.5 m)."""
    d = np.array([20.0, 100.0, 400.0, 1000.0])
    for name, hbs in (("UMa", 25.0), ("UMi", 10.0)):
        d3 = np.sqrt(d ** 2 + (hbs - 1.5) ** 2)
        ref = (13.54 + 39.08 * np.log10(d3) + 20 * math.log10(FC)) if name == "UMa" else \
              (35.3 * np.log10(d3) + 22.4 + 21.3 * math.log10(FC))
        assert np.allclose(nlos_prime_sim(name, d, hbs, 1.5), ref, atol=1e-9), name


# ----------------------------------------------------------------------------- parts used only by the drop
def los_pathloss(name, d2, d3, hbs, hut, he):
    """LoS path loss of Table 7.4.1-1 (breakpoint with the effective heights)."""
    dbp = 4.0 * (hbs - he) * (hut - he) * FC * 1e9 / C0
    if name == "UMa":
        p1 = 28.0 + 22.0 * np.log10(d3) + 20 * math.log10(FC)
        p2 = 28.0 + 40.0 * np.log10(d3) + 20 * math.log10(FC) - 9.0 * np.log10(dbp ** 2 + (hbs - hut) ** 2)
    else:
        p1 = 32.4 + 21.0 * np.log10(d3) + 20 * math.log10(FC)
        p2 = 32.4 + 40.0 * np.log10(d3) + 20 * math.log10(FC) - 9.5 * np.log10(dbp ** 2 + (hbs - hut) ** 2)
    return np.where(d2 <= dbp, p1, p2)


def los_probability(name, d2out, hut):
    """Table 7.4.2-1, with the outdoor 2D distance."""
    d = np.maximum(d2out, 1e-6)
    if name == "UMi":
        p = 18.0 / d + np.exp(-d / 36.0) * (1 - 18.0 / d)
    else:
        c = np.where(hut <= 13.0, 0.0, ((np.maximum(hut, 13.0) - 13.0) / 10.0) ** 1.5)
        p = (18.0 / d + np.exp(-d / 63.0) * (1 - 18.0 / d)) * (1 + c * 1.25 * (d / 100.0) ** 3 * np.exp(-d / 150.0))
    return np.where(d <= 18.0, 1.0, np.clip(p, 0.0, 1.0))


def uma_effective_height(rng, d2, hut):
    """Note 1 of Table 7.4.1-1: h_E = 1 m with probability 1/(1+C), else uniform on {12, 15, ..., h_UT-1.5}."""
    g = np.where(d2 <= 18.0, 0.0, 1.25e-6 * d2 ** 3 * np.exp(-d2 / 150.0))
    c = np.where(hut < 13.0, 0.0, g * ((np.minimum(hut, 23.0) - 13.0) / 10.0) ** 1.5)
    he = np.ones_like(d2)
    other = rng.random(d2.shape) > 1.0 / (1.0 + c)
    top = np.maximum(np.floor((hut - 1.5 - 12.0) / 3.0), 0)          # number of steps above 12 m
    pick = 12.0 + 3.0 * np.floor(rng.random(d2.shape) * (top + 1))
    return np.where(other & (hut - 1.5 >= 12.0), pick, he)


def o2i_loss(rng, n):
    """Clause 7.4.3.1 (TR 38.901 V14-V17 values): 50% low loss, 50% high loss, PL_in = 0.5 d2D-in."""
    lg, lc, lirr = 2 + 0.2 * FC, 5 + 4 * FC, 23 + 0.3 * FC
    low = 5 - 10 * np.log10(0.3 * 10 ** (-lg / 10) + 0.7 * 10 ** (-lc / 10))
    high = 5 - 10 * np.log10(0.7 * 10 ** (-lirr / 10) + 0.3 * 10 ** (-lc / 10))
    is_low = rng.random(n) < 0.5
    d_in = np.minimum(rng.uniform(0, 25, n), rng.uniform(0, 25, n))
    sd = np.where(is_low, 4.4, 6.5)
    return np.where(is_low, low, high) + 0.5 * d_in + sd * rng.standard_normal(n), d_in


def element_gain(theta, phi):
    """Table 7.3-1: 65 deg beamwidths, 30 dB limits, 8 dBi maximum gain."""
    av = -np.minimum(12 * ((theta - 90.0) / 65.0) ** 2, 30.0)
    ah = -np.minimum(12 * (phi / 65.0) ** 2, 30.0)
    return 8.0 - np.minimum(-(av + ah), 30.0)


def array_gain(theta):
    """Vertical array with the tilt weights of Eq. 7.3-1, relative to one element."""
    psi = np.pi * (np.cos(np.radians(theta)) - math.cos(math.radians(TILT)))
    af = np.abs(np.exp(1j * np.multiply.outer(psi, np.arange(M_ELEM))).sum(-1)) ** 2 / M_ELEM
    return 10 * np.log10(np.maximum(af, 1e-30))


def hex_sites(isd):
    """19 sites (centre, 6, 12) on a hexagonal grid, and the 7 copies used for wrap-around."""
    a1, a2 = np.array([isd, 0.0]), np.array([isd / 2, isd * math.sqrt(3) / 2])
    pts = [i * a1 + j * a2 for i in range(-2, 3) for j in range(-2, 3) if abs(i + j) <= 2]
    sites = np.array(pts)
    shift = 3 * a1 + 2 * a2                                            # 19-cell cluster: i=3, j=2
    rot = lambda v, k: np.array([v[0] * math.cos(k * math.pi / 3) - v[1] * math.sin(k * math.pi / 3),
                                 v[0] * math.sin(k * math.pi / 3) + v[1] * math.cos(k * math.pi / 3)])
    shifts = [np.zeros(2)] + [rot(shift, k) for k in range(6)]
    return sites, np.array(shifts)


def drop(name, rng, n_users):
    s = SC[name]
    sites, shifts = hex_sites(s["isd"])
    # users uniform in the union of the 19 hexagonal cells (inside the cluster, outside the minimum distance)
    r = s["isd"] * 2.6
    u = rng.uniform(-r, r, (n_users * 4, 2))
    dd = np.linalg.norm(u[:, None] - sites[None], axis=-1)
    inside = (dd.min(1) <= s["isd"] / math.sqrt(3)) & (dd.min(1) >= s["dmin"])
    u = u[inside][:n_users]
    n = len(u)
    indoor = rng.random(n) < 0.8
    nfl = rng.integers(4, 9, n)                                         # N_fl ~ U{4..8}
    floor = np.floor(rng.random(n) * nfl) + 1
    hut = np.where(indoor, 3.0 * (floor - 1) + 1.5, 1.5)
    pen = np.zeros(n); d_in = np.zeros(n)
    pen[indoor], d_in[indoor] = o2i_loss(rng, int(indoor.sum()))
    # every site image; for each (user, site) keep the closest image (wrap-around)
    img = sites[None, :, :] + shifts[:, None, :]                       # 7 x 19 x 2
    vec = u[:, None, None, :] - img[None]                              # n x 7 x 19 x 2
    dist = np.linalg.norm(vec, axis=-1)
    k = dist.argmin(1)
    vec = np.take_along_axis(vec, k[:, None, :, None], 1)[:, 0]        # n x 19 x 2
    d2 = np.maximum(np.linalg.norm(vec, axis=-1), s["dmin"])
    hutm = np.broadcast_to(hut[:, None], d2.shape)
    d3 = np.sqrt(d2 ** 2 + (s["hbs"] - hutm) ** 2)
    d2out = np.maximum(d2 - d_in[:, None], 0.0)
    he = uma_effective_height(rng, d2, hutm) if name == "UMa" else np.ones_like(d2)
    pl_los = los_pathloss(name, d2, d3, s["hbs"], hutm, he)
    pl_nlos = np.maximum(pl_los, nlos_prime_sim(name, d2, s["hbs"], hutm))
    los = rng.random(d2.shape) < los_probability(name, d2out, hutm)
    sf = rng.standard_normal(d2.shape) * np.where(los, s["sf_los"], s["sf_nlos"])
    loss = np.where(los, pl_los, pl_nlos) + sf + pen[:, None]          # n x 19
    # sector antenna gain (3 sectors per site)
    phi = np.degrees(np.arctan2(vec[..., 1], vec[..., 0]))             # azimuth from site to user
    theta = 90.0 + np.degrees(np.arctan2(s["hbs"] - hutm, d2))         # zenith angle at the site
    gains = []
    for b in BEARINGS:
        rel = (phi - b + 180.0) % 360.0 - 180.0
        gains.append(element_gain(theta, rel) + array_gain(theta))
    g = np.stack(gains, -1)                                            # n x 19 x 3
    cg = (g - loss[..., None]).reshape(n, -1)                          # coupling gain to every sector
    best = cg.argmax(1)
    serve = cg[np.arange(n), best]
    rx = 10 ** ((s["ptx"] + cg) / 10)
    sig = rx[np.arange(n), best]
    interf = rx.sum(1) - sig
    noise = 10 ** (NOISE_DBM / 10)
    return serve, 10 * np.log10(sig / (interf + noise)), 10 * np.log10(sig / interf)


def main():
    check_nlos_formula()
    ref = json.load(open(os.path.join(HERE, "validation", "r1_165974_uma_umi_6ghz.json")))
    rng = np.random.default_rng(2026)
    out, samples = {}, {}
    for name in ("UMa", "UMi"):
        cg, sinr, sir = [], [], []
        for _ in range(60):
            a, b, c = drop(name, rng, 570)                             # 10 users per sector, 57 sectors
            cg.append(a); sinr.append(b); sir.append(c)
        cg, sinr, sir = map(np.concatenate, (cg, sinr, sir))
        samples.update({f"{name}_cg": cg, f"{name}_sinr": sinr, f"{name}_sir": sir})
        r = {int(round(x["cdf_percent"])): x for x in ref[f"{name}-6GHz"]}
        res = {"n_users": int(len(cg)), "percentiles": {}}
        inside = {"coupling_gain_db": 0, "sinr_db": 0, "sir_db": 0}
        for pct in range(5, 100, 5):
            row = {}
            for key, v in (("coupling_gain_db", cg), ("sinr_db", sinr), ("sir_db", sir)):
                val = float(np.percentile(v, pct))
                lo, hi, mean = r[pct][key + "_min"], r[pct][key + "_max"], r[pct][key + "_mean"]
                row[key] = dict(sim=round(val, 2), ref_mean=mean, ref_min=lo, ref_max=hi)
                inside[key] += int(lo <= val <= hi)
            res["percentiles"][pct] = row
        res["inside_company_range"] = {k: f"{v}/19" for k, v in inside.items()}
        res["max_abs_dev_from_mean_db"] = {k: round(max(abs(res["percentiles"][p][k]["sim"] - res["percentiles"][p][k]["ref_mean"])
                                                       for p in range(5, 100, 5)), 2) for k in inside}
        out[name] = res
        print(name, res["n_users"], "inside range:", res["inside_company_range"],
              "max |sim - mean|:", res["max_abs_dev_from_mean_db"])
        for pct in (5, 50, 95):
            print("  ", pct, {k: (v["sim"], round(v["ref_mean"], 2)) for k, v in res["percentiles"][pct].items()})
    json.dump(out, open(os.path.join(HERE, "validation", "calibration_results.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(HERE, "validation", "calibration_samples.npz"), **samples)


if __name__ == "__main__":
    main()

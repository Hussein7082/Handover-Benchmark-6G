"""
FedDiff-HO pilot experiment: decision-focused vs two-stage TOPSIS handover.

Question tested: does training the criteria predictor THROUGH a differentiable
TOPSIS layer (decision-focused) give better handovers than training it for
prediction accuracy and ranking afterwards (two-stage)?

Scenario (pilot): terrestrial HetNet, 7 macro sites + 12 small cells,
3GPP TR 38.901 UMa/UMi NLOS path loss, spatially correlated shadowing,
per-slot fading on measurements. Centralized training (federation comes later).

Stages (each fits in one short run):
  python feddiff_ho_pilot.py data
  python feddiff_ho_pilot.py train two|dfl|clf
  python feddiff_ho_pilot.py eval
  python feddiff_ho_pilot.py plot
"""
import os, sys, json, time, pickle
import numpy as onp
import autograd.numpy as np
from autograd import grad

OUT = os.path.dirname(os.path.abspath(__file__))
QUICK = os.environ.get("QUICK", "0") == "1"

# ---------------------------------------------------------------- config
CFG = dict(
    area=1000.0, res=5.0, fc=3.5, bw_mhz=20.0, noise_dbm=-174 + 10 * onp.log10(20e6) + 9,
    p_macro=46.0, p_small=30.0, h_macro=25.0, h_small=10.0, h_ue=1.5,
    sf_macro=6.0, sf_small=7.82, dcorr_macro=50.0, dcorr_small=13.0, fading_db=2.0,
    n_ue=40, T=400, dt=0.1, speeds_kmh=[3, 30, 60, 120],
    K=4, hist=5, H=10, W=30, ho_pen=0.15, Lmax=30, gamma_life=-4.0, qout=-8.0, t310=5,
    rlf_outage=10, ho_interrupt=0.5, pp_window=10,
    a3_offset=3.0, ttt=2, margin=0.05, l3_alpha=0.5,
    n_train=10, n_val=2, n_test=5,
    epochs=20, batch=256, lr=3e-3, hid=32, beta=20.0, temp=0.05, lam_dec=1.0,
)
if QUICK:
    CFG.update(n_ue=20, T=200, n_train=3, n_val=1, n_test=2, epochs=3)
M = 4  # criteria: capacity(benefit), lifetime(benefit), load(cost), handover cost(cost)
BENEFIT = onp.array([1.0, 1.0, 0.0, 0.0])
F = 10  # per-candidate input features


# ---------------------------------------------------------------- network layout
def layout():
    rng = onp.random.default_rng(0)
    c, isd = CFG["area"] / 2, 350.0
    macro = [(c, c)] + [(c + isd * onp.cos(a), c + isd * onp.sin(a)) for a in onp.arange(6) * onp.pi / 3 + onp.pi / 6]
    small = rng.uniform(100, CFG["area"] - 100, size=(12, 2))
    pos = onp.vstack([onp.array(macro), small])
    is_small = onp.r_[onp.zeros(7), onp.ones(12)]
    return pos, is_small


BS_POS, IS_SMALL = layout()
NB = len(BS_POS)


def shadow_maps(rng):
    n = int(CFG["area"] / CFG["res"])
    fx = onp.fft.fftfreq(n)[:, None]
    fy = onp.fft.fftfreq(n)[None, :]
    maps = onp.zeros((NB, n, n))
    for b in range(NB):
        d = CFG["dcorr_small"] if IS_SMALL[b] else CFG["dcorr_macro"]
        s = d / CFG["res"]
        kern = onp.exp(-2 * (onp.pi * s) ** 2 * (fx ** 2 + fy ** 2))
        m = onp.real(onp.fft.ifft2(onp.fft.fft2(rng.standard_normal((n, n))) * kern))
        m = (m - m.mean()) / m.std()
        maps[b] = m * (CFG["sf_small"] if IS_SMALL[b] else CFG["sf_macro"])
    return maps


def pathloss(d2, b):
    hb = CFG["h_small"] if IS_SMALL[b] else CFG["h_macro"]
    d3 = onp.sqrt(onp.maximum(d2, 10.0) ** 2 + (hb - CFG["h_ue"]) ** 2)
    fc = CFG["fc"]
    if IS_SMALL[b]:  # TR 38.901 UMi street canyon NLOS
        return 35.3 * onp.log10(d3) + 22.4 + 21.3 * onp.log10(fc) - 0.3 * (CFG["h_ue"] - 1.5)
    return 13.54 + 39.08 * onp.log10(d3) + 20 * onp.log10(fc) - 0.6 * (CFG["h_ue"] - 1.5)  # UMa NLOS


def mobility(rng):
    U, T, A = CFG["n_ue"], CFG["T"], CFG["area"]
    spd_cls = onp.arange(U) % 4
    v = onp.array(CFG["speeds_kmh"])[spd_cls] / 3.6
    pos = onp.zeros((T, U, 2))
    p = rng.uniform(0, A, (U, 2))
    wp = rng.uniform(0, A, (U, 2))
    for t in range(T):
        pos[t] = p
        d = wp - p
        dist = onp.linalg.norm(d, axis=1)
        step = v * CFG["dt"]
        arrive = dist <= step
        p = onp.where(arrive[:, None], wp, p + d / onp.maximum(dist, 1e-9)[:, None] * step[:, None])
        wp[arrive] = rng.uniform(0, A, (arrive.sum(), 2))
    return pos, spd_cls, v


def episode(seed):
    """Channel trajectories: independent of handover decisions, so precomputed."""
    rng = onp.random.default_rng(seed)
    smap = shadow_maps(rng)
    pos, spd_cls, v = mobility(rng)
    T, U = pos.shape[:2]
    n = smap.shape[1]
    gi = onp.clip((pos / CFG["res"]).astype(int), 0, n - 1)
    d2 = onp.linalg.norm(pos[:, :, None, :] - BS_POS[None, None], axis=-1)  # T,U,B
    rx = onp.zeros((T, U, NB))
    for b in range(NB):
        ptx = CFG["p_small"] if IS_SMALL[b] else CFG["p_macro"]
        rx[:, :, b] = ptx - pathloss(d2[:, :, b], b) - smap[b][gi[:, :, 0], gi[:, :, 1]]
    rx = rx + CFG["fading_db"] * rng.standard_normal(rx.shape)
    lin = 10 ** (rx / 10)
    noise = 10 ** (CFG["noise_dbm"] / 10)
    sinr = 10 * onp.log10(lin / (lin.sum(-1, keepdims=True) - lin + noise))
    rsrp = onp.zeros_like(rx)  # L3-filtered measurement
    rsrp[0] = rx[0]
    for t in range(1, T):
        rsrp[t] = (1 - CFG["l3_alpha"]) * rsrp[t - 1] + CFG["l3_alpha"] * rx[t]
    return dict(sinr=sinr, rsrp=rsrp, d2=d2, spd_cls=spd_cls, v=v, seed=seed)


# ---------------------------------------------------------------- features / criteria
def candidates(ep, t, serving):
    order = onp.argsort(-ep["rsrp"][t], axis=1)[:, :CFG["K"]]
    U = order.shape[0]
    for u in range(U):
        if serving[u] not in order[u]:
            order[u, -1] = serving[u]
    return order


def features(ep, t, serving, loads, cand):
    U, K = cand.shape
    idx = onp.arange(U)[:, None]
    h = CFG["hist"]
    r_now = ep["rsrp"][t][idx, cand]
    r_old = ep["rsrp"][t - h][idx, cand]
    s_now = ep["sinr"][t][idx, cand]
    s_hist = ep["sinr"][t - h + 1:t + 1][:, idx, cand].mean(0)
    d_now = ep["d2"][t][idx, cand]
    d_old = ep["d2"][t - 1][idx, cand]
    X = onp.stack([
        (r_now + 90) / 20, (r_now - r_old) / (h * CFG["dt"]) / 10, s_now / 10, s_hist / 10,
        IS_SMALL[cand], (cand == serving[:, None]).astype(float), loads[cand] / 10,
        onp.repeat(ep["v"][:, None] / 33.3, K, 1), d_now / 500, -(d_now - d_old) / CFG["dt"] / 33.3,
    ], -1)
    return X


def future_targets(ep, t, cand, loads_future):
    """Realized forward-looking criteria (training targets) for each candidate."""
    U, K = cand.shape
    idx = onp.arange(U)[:, None]
    fut = ep["sinr"][t + 1:t + 1 + CFG["Lmax"]][:, idx, cand]  # L,U,K
    cap = onp.log2(1 + 10 ** (fut[:CFG["H"]] / 10)).mean(0)
    sm = onp.stack([fut[max(0, i - 2):i + 1].mean(0) for i in range(CFG["Lmax"])])
    below = sm < CFG["gamma_life"]
    life = onp.where(below.any(0), below.argmax(0), CFG["Lmax"]) / CFG["Lmax"]
    load = loads_future[cand]
    return onp.stack([cap / 4, life, load / 10], -1)


def oracle_utility(ep, t, cand, serving, loads_traj):
    U, K = cand.shape
    idx = onp.arange(U)[:, None]
    W = CFG["W"]
    fut = ep["sinr"][t + 1:t + 1 + W][:, idx, cand]
    n = loads_traj[t + 1:t + 1 + W][:, cand] + (cand != serving[:, None])[None]
    rate = onp.log2(1 + 10 ** (fut / 10)) / onp.maximum(n, 1)
    ho = (cand != serving[:, None])
    # per-handover cost (signalling + interruption + failure risk), same for every method
    # handover-failure risk: target SINR below Qout while the handover executes (TTT window)
    hof_risk = (fut[:CFG["ttt"] + 1] < CFG["qout"]).any(0)
    util = (rate.mean(0) * (1 - ho * CFG["ho_interrupt"] / W) - CFG["ho_pen"] * ho
            - 1.0 * ho * hof_risk - 2.0 * (fut < CFG["qout"]).mean(0))
    return util


def hocost(cand, serving):
    return onp.where(cand == serving[:, None], 0.1, 1.0)


# ---------------------------------------------------------------- differentiable TOPSIS
def smax(z, beta, axis):
    m = np.max(z, axis=axis, keepdims=True)
    return m + np.log(np.sum(np.exp(beta * (z - m)), axis=axis, keepdims=True)) / beta


def topsis_cc(X, w, beta=None):
    """X: (B,K,M) positive decision matrix, w: (B,M). beta=None -> classical TOPSIS."""
    r = X / np.sqrt(np.sum(X ** 2, axis=1, keepdims=True) + 1e-9)
    v = r * w[:, None, :]
    if beta is None:
        vmax, vmin = np.max(v, 1, keepdims=True), np.min(v, 1, keepdims=True)
    else:
        vmax, vmin = smax(v, beta, 1), -smax(-v, beta, 1)
    Ap = BENEFIT * vmax + (1 - BENEFIT) * vmin
    Am = BENEFIT * vmin + (1 - BENEFIT) * vmax
    Dp = np.sqrt(np.sum((v - Ap) ** 2, -1) + 1e-9)
    Dm = np.sqrt(np.sum((v - Am) ** 2, -1) + 1e-9)
    return Dm / (Dp + Dm + 1e-9)


def entropy_weights(X):
    p = X / X.sum(1, keepdims=True)
    E = -(p * onp.log(p + 1e-12)).sum(1) / onp.log(X.shape[1])
    d = onp.maximum(1 - E, 1e-6)
    return d / d.sum(1, keepdims=True)


# ---------------------------------------------------------------- model (GATv2 + heads)
def init_params(seed):
    rng = onp.random.default_rng(seed)
    h = CFG["hid"]
    g = lambda *s: rng.standard_normal(s) * onp.sqrt(2.0 / s[0])
    return {
        "Wl1": g(F, h), "Wr1": g(F, h), "a1": g(h), "b1": onp.zeros(h),
        "Wl2": g(h, h), "Wr2": g(h, h), "a2": g(h), "b2": onp.zeros(h),
        "C1": g(h, h), "c1": onp.zeros(h), "C2": g(h, 3) * 0.1, "c2": onp.zeros(3),
        "P1": g(h + 4, h), "p1": onp.zeros(h), "P2": g(h, M) * 0.1, "p2": onp.zeros(M),
        "Q": g(h, 1) * 0.1,
    }


def lrelu(x):
    return np.where(x > 0, x, 0.2 * x)


def elu(x):
    return np.where(x > 0, x, np.exp(np.minimum(x, 0)) - 1)


def softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)


def softmax(z, axis=-1):
    z = z - np.max(z, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def gatv2(H, Wl, Wr, a, b):
    L, R = np.dot(H, Wl), np.dot(H, Wr)
    e = np.dot(lrelu(R[:, :, None, :] + L[:, None, :, :]), a)  # (B,K,K): target i, source j
    alpha = softmax(e, 2)
    return elu(np.einsum("bij,bjh->bih", alpha, L) + b), alpha


def encode(p, X):
    H1, _ = gatv2(X, p["Wl1"], p["Wr1"], p["a1"], p["b1"])
    H2, alpha = gatv2(H1, p["Wl2"], p["Wr2"], p["a2"], p["b2"])
    return H2 + H1, alpha


def predict_criteria(p, H):
    z = np.dot(np.maximum(np.dot(H, p["C1"]) + p["c1"], 0), p["C2"]) + p["c2"]
    cap = softplus(z[..., 0:1])
    life = 1 / (1 + np.exp(-z[..., 1:2]))
    load = softplus(z[..., 2:3])
    return np.concatenate([cap, life, load], -1)


def predict_weights(p, H, spd_onehot):
    g = np.concatenate([np.mean(H, 1), spd_onehot], -1)
    return softmax(np.dot(np.maximum(np.dot(g, p["P1"]) + p["p1"], 0), p["P2"]) + p["p2"], -1)


def decision_matrix(crit, ho):
    return np.concatenate([crit[..., 0:1] + 0.05, crit[..., 1:2] + 0.05, crit[..., 2:3] + 0.1, ho[..., None]], -1)


# ---------------------------------------------------------------- rollout engine
def rollout(ep, policy):
    T, U = ep["sinr"].shape[:2]
    serving = onp.argmax(ep["rsrp"][0], 1)
    loads_traj = onp.zeros((T, NB))
    pend_tgt = -onp.ones(U, int)
    pend_cnt = onp.zeros(U, int)
    below = onp.zeros(U, int)
    outage = onp.zeros(U, int)
    last_ho = -onp.ones(U, int) * 1000
    prev_cell = -onp.ones(U, int)
    st = dict(ho=0, pp=0, rlf=0, hof=0)
    thr = onp.zeros((T, U))
    serv_traj = onp.zeros((T, U), int)
    log = []
    for t in range(T):
        loads = onp.bincount(serving, minlength=NB).astype(float)
        loads_traj[t] = loads
        serv_traj[t] = serving
        idx = onp.arange(U)
        s_sinr = ep["sinr"][t, idx, serving]
        rate = CFG["bw_mhz"] * onp.log2(1 + 10 ** (s_sinr / 10)) / onp.maximum(loads[serving], 1)
        thr[t] = onp.where(outage > 0, 0.0, rate)
        outage = onp.maximum(outage - 1, 0)
        # radio link monitoring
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
        tgt, ok = policy(ep, t, serving, loads, log)
        same = (tgt == pend_tgt) & ok & (tgt != serving)
        pend_cnt = onp.where(same, pend_cnt + 1, onp.where(ok & (tgt != serving), 1, 0))
        pend_tgt = onp.where(ok & (tgt != serving), tgt, -1)
        do = (pend_cnt >= CFG["ttt"]) & (outage == 0)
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
            pend_cnt[u] = 0
            pend_tgt[u] = -1
    return st, thr, loads_traj, log, serv_traj


def a3_policy(ep, t, serving, loads, log):
    U = len(serving)
    r = ep["rsrp"][t]
    best = onp.argmax(r, 1)
    ok = r[onp.arange(U), best] > r[onp.arange(U), serving] + CFG["a3_offset"]
    return best, ok


def make_topsis_policy(score_fn, record=None):
    def pol(ep, t, serving, loads, log):
        cand = candidates(ep, t, serving)
        X = features(ep, t, serving, loads, cand)
        score, extra = score_fn(ep, t, serving, loads, cand, X)
        U = len(serving)
        k = onp.argmax(score, 1)
        tgt = cand[onp.arange(U), k]
        s_serv = (score * (cand == serving[:, None])).sum(1)
        ok = (score[onp.arange(U), k] - s_serv) >= CFG["margin"]
        if record is not None and extra is not None:
            log.append(extra)
        return tgt, ok
    return pol


# ---------------------------------------------------------------- stages
def stage_data():
    t0 = time.time()
    sets = {}
    for name, n, base in [("train", CFG["n_train"], 100), ("val", CFG["n_val"], 200)]:
        Xs, Ys, Us, Hs, Ss, Labs = [], [], [], [], [], []
        for i in range(n):
            ep = episode(base + i)
            _, _, loads_traj, _, serv_traj = rollout(ep, a3_policy)  # behaviour policy (A3)
            T = CFG["T"]
            for t in range(CFG["hist"], T - CFG["Lmax"] - 2, 2):
                sv = serv_traj[t]
                loads = loads_traj[t]
                cand = candidates(ep, t, sv)
                Xs.append(features(ep, t, sv, loads, cand))
                Ys.append(future_targets(ep, t, cand, loads_traj[t + CFG["H"]]))
                u = oracle_utility(ep, t, cand, sv, loads_traj)
                Us.append(u)
                Labs.append(onp.argmax(u, 1))
                Hs.append(hocost(cand, sv))
                Ss.append(onp.eye(4)[ep["spd_cls"]])
        sets[name] = {k: onp.concatenate(v) for k, v in
                      dict(X=Xs, Y=Ys, U=Us, lab=Labs, ho=Hs, spd=Ss).items()}
        print(f"{name}: {sets[name]['X'].shape[0]} samples", flush=True)
    with open(os.path.join(OUT, "data.pkl"), "wb") as f:
        pickle.dump(sets, f)
    print(f"data stage {time.time() - t0:.1f}s")


def load_data():
    with open(os.path.join(OUT, "data.pkl"), "rb") as f:
        return pickle.load(f)


def loss_fn(p, X, Y, lab, ho, spd, mode):
    H, _ = encode(p, X)
    if mode == "clf":
        logits = np.dot(H, p["Q"])[..., 0]
        lp = logits - smax(logits, 1.0, 1)
        return -np.mean(np.sum(lp * onp.eye(CFG["K"])[lab], 1))
    crit = predict_criteria(p, H)
    mse = np.mean((crit - Y) ** 2)
    if mode == "two":
        return mse
    w = predict_weights(p, H, spd)
    cc = topsis_cc(decision_matrix(crit, ho), w, CFG["beta"])
    z = cc / CFG["temp"]
    lp = z - smax(z, 1.0, 1)
    ce = -np.mean(np.sum(lp * onp.eye(CFG["K"])[lab], 1))
    return mse + CFG["lam_dec"] * ce


def stage_train(mode, budget=float(os.environ.get("BUDGET", "1e9"))):
    """Resumable: saves a checkpoint after every epoch; rerun to continue."""
    t0 = time.time()
    D = load_data()["train"]
    ck = os.path.join(OUT, f"ckpt_{mode}.pkl")
    if os.path.exists(ck):
        with open(ck, "rb") as f:
            S = pickle.load(f)
    else:
        p = init_params(1)
        S = dict(p=p, m={k: onp.zeros_like(v) for k, v in p.items()},
                 s={k: onp.zeros_like(v) for k, v in p.items()}, step=0, epoch=0, hist=[])
    p, m, s = S["p"], S["m"], S["s"]
    g = grad(loss_fn)
    N, B = len(D["X"]), CFG["batch"]
    while S["epoch"] < CFG["epochs"]:
        if time.time() - t0 > budget:
            print(f"[{mode}] paused at epoch {S['epoch']}; rerun to continue", flush=True)
            return
        perm = onp.random.default_rng(1000 + S["epoch"]).permutation(N)
        tot = 0.0
        for i in range(0, N - B + 1, B):
            j = perm[i:i + B]
            args = (D["X"][j], D["Y"][j], D["lab"][j], D["ho"][j], D["spd"][j], mode)
            gr = g(p, *args)
            S["step"] += 1
            st = S["step"]
            for k in p:
                m[k] = 0.9 * m[k] + 0.1 * gr[k]
                s[k] = 0.999 * s[k] + 0.001 * gr[k] ** 2
                p[k] = p[k] - CFG["lr"] * (m[k] / (1 - 0.9 ** st)) / (onp.sqrt(s[k] / (1 - 0.999 ** st)) + 1e-8)
            if i % (B * 40) == 0:
                tot = float(loss_fn(p, *args))
        S["epoch"] += 1
        S["hist"].append(tot)
        with open(ck, "wb") as f:
            pickle.dump(S, f)
        print(f"[{mode}] epoch {S['epoch']}/{CFG['epochs']} loss {tot:.4f} ({time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(OUT, f"params_{mode}.pkl"), "wb") as f:
        pickle.dump(dict(p=p, hist=S["hist"]), f)
    print(f"[{mode}] done")


def load_params(mode):
    with open(os.path.join(OUT, f"params_{mode}.pkl"), "rb") as f:
        return pickle.load(f)["p"]


def offline_scores(mode, p, D, w_fixed=None):
    H, _ = encode(p, D["X"])
    if mode == "clf":
        return np.dot(H, p["Q"])[..., 0], None
    crit = predict_criteria(p, H)
    w = predict_weights(p, H, D["spd"]) if mode == "dfl" else onp.tile(w_fixed, (len(D["X"]), 1))
    return topsis_cc(decision_matrix(crit, D["ho"]), w), (crit, w)


def regret(score, D):
    k = onp.argmax(score, 1)
    r = onp.arange(len(k))
    return float(onp.mean(D["U"].max(1) - D["U"][r, k])), float(onp.mean(k == D["lab"]))


def grid_weights(p, D):
    """Best fixed TOPSIS weights for the two-stage model, chosen on validation regret."""
    H, _ = encode(p, D["X"])
    crit = predict_criteria(p, H)
    Xd = decision_matrix(crit, D["ho"])
    best, bw = 1e9, None
    vals = onp.arange(0, 11) / 10
    for a in vals:
        for b in vals:
            for c in vals:
                d = 1 - a - b - c
                if d < -1e-9:
                    continue
                w = onp.array([a, b, c, max(d, 0)])
                if w.max() == 0:
                    continue
                sc = topsis_cc(Xd, onp.tile(w, (len(Xd), 1)))
                r, _ = regret(sc, D)
                if r < best:
                    best, bw = r, w
    return bw, best


def stage_eval():
    t0 = time.time()
    data = load_data()
    V = data["val"]
    P = {m: load_params(m) for m in ["two", "dfl", "clf"]}
    w_two, r_two = grid_weights(P["two"], V)
    print(f"two-stage best fixed weights {w_two} (val regret {r_two:.4f})", flush=True)
    offline = {}
    for m in ["two", "dfl", "clf"]:
        sc, extra = offline_scores(m, P[m], V, w_two)
        r, acc = regret(sc, V)
        mse = None if extra is None else float(onp.mean((extra[0] - V["Y"]) ** 2))
        offline[m] = dict(regret=r, oracle_match=acc, pred_mse=mse)
        print(f"offline {m}: regret {r:.4f} match {acc:.3f} mse {mse}", flush=True)

    def learned(mode):
        p = P[mode]

        def sf(ep, t, serving, loads, cand, X):
            spd = onp.eye(4)[ep["spd_cls"]]
            H, _ = encode(p, X)
            if mode == "clf":
                return softmax(onp.dot(H, p["Q"])[..., 0], 1), None
            crit = predict_criteria(p, H)
            w = predict_weights(p, H, spd) if mode == "dfl" else onp.tile(w_two, (len(X), 1))
            cc = topsis_cc(decision_matrix(crit, hocost(cand, serving)), w)
            return cc, (w, ep["spd_cls"].copy()) if mode == "dfl" else None
        return make_topsis_policy(sf, record=(mode == "dfl"))

    def entropy_sf(ep, t, serving, loads, cand, X):
        U = len(serving)
        idx = onp.arange(U)[:, None]
        cap = onp.log2(1 + 10 ** (ep["sinr"][t][idx, cand] / 10)) + 0.05
        Xd = onp.stack([cap, onp.full(cap.shape, 0.5), loads[cand] / 10 + 0.1, hocost(cand, serving)], -1)
        w = entropy_weights(Xd)
        w[:, 1] = 0
        w = w / w.sum(1, keepdims=True)
        return topsis_cc(Xd, w), None

    policies = {
        "A3": a3_policy,
        "Entropy-TOPSIS": make_topsis_policy(entropy_sf),
        "Two-stage GAT+TOPSIS": learned("two"),
        "Black-box GAT classifier": learned("clf"),
        "Decision-focused (ours)": learned("dfl"),
    }
    res = {k: dict(ho=0, pp=0, rlf=0, hof=0, thr=[]) for k in policies}
    wlog = []
    for i in range(CFG["n_test"]):
        ep = episode(300 + i)
        for name, pol in policies.items():
            st, thr, _, log, _ = rollout(ep, pol)
            for k in ["ho", "pp", "rlf", "hof"]:
                res[name][k] += st[k]
            res[name]["thr"].append(thr[CFG["hist"]:CFG["T"] - CFG["Lmax"] - 2].mean(0))
            if name.startswith("Decision") and log:
                wlog += log[::5]
        print(f"test episode {i + 1}/{CFG['n_test']} done ({time.time() - t0:.0f}s)", flush=True)
    minutes = CFG["n_test"] * CFG["n_ue"] * (CFG["T"] - CFG["Lmax"] - 2 - CFG["hist"]) * CFG["dt"] / 60
    table = {}
    for name, r in res.items():
        thr = onp.concatenate(r["thr"])
        table[name] = dict(
            ho_per_ue_min=r["ho"] / minutes, pingpong_pct=100 * r["pp"] / max(r["ho"], 1),
            rlf_per_ue_min=r["rlf"] / minutes, hof_pct=100 * r["hof"] / max(r["ho"], 1),
            thr_mean_mbps=float(thr.mean()), thr_p5_mbps=float(onp.percentile(thr, 5)),
        )
    wsum = {}
    if wlog:
        W = onp.concatenate([w for w, _ in wlog])
        S = onp.concatenate([s for _, s in wlog])
        for c in range(4):
            wsum[f"{CFG['speeds_kmh'][c]} km/h"] = W[S == c].mean(0).tolist()
    out = dict(cfg={k: (v if not isinstance(v, onp.ndarray) else v.tolist()) for k, v in CFG.items()},
               two_stage_weights=w_two.tolist(), offline=offline, online=table, dfl_weights_by_speed=wsum)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(json.dumps(table, indent=1, default=float))
    print(f"eval stage {time.time() - t0:.1f}s")


def stage_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with open(os.path.join(OUT, "results.json")) as f:
        R = json.load(f)
    names = list(R["online"])
    kpis = [("ho_per_ue_min", "Handovers / UE / min"), ("pingpong_pct", "Ping-pong (%)"),
            ("rlf_per_ue_min", "RLF / UE / min"), ("thr_mean_mbps", "Mean throughput (Mbps)"),
            ("thr_p5_mbps", "5th-pct throughput (Mbps)")]
    fig, axs = plt.subplots(1, 5, figsize=(16, 3.4))
    cols = ["#9e9e9e", "#bdbdbd", "#6baed6", "#fd8d3c", "#2171b5"]
    for ax, (k, lab) in zip(axs, kpis):
        ax.bar(range(len(names)), [R["online"][n][k] for n in names], color=cols)
        ax.set_title(lab, fontsize=9)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(["A3", "Ent-T", "2-stage", "Clf", "DFL"], fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_kpis.png"), dpi=150)
    fig.savefig(os.path.join(OUT, "fig_kpis.pdf"))
    if R["dfl_weights_by_speed"]:
        fig, ax = plt.subplots(figsize=(6, 3.4))
        sp = list(R["dfl_weights_by_speed"])
        Wm = onp.array([R["dfl_weights_by_speed"][s] for s in sp])
        crit = ["Capacity", "Lifetime", "Load", "HO cost"]
        x = onp.arange(len(sp))
        for c in range(M):
            ax.bar(x + (c - 1.5) * 0.2, Wm[:, c], 0.2, label=crit[c])
        ax.set_xticks(x)
        ax.set_xticklabels(sp)
        ax.set_ylabel("Learned TOPSIS weight")
        ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18))
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "fig_weights.png"), dpi=150)
        fig.savefig(os.path.join(OUT, "fig_weights.pdf"))
    print("figures saved")


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "data":
        stage_data()
    elif st == "train":
        stage_train(sys.argv[2])
    elif st == "eval":
        stage_eval()
    elif st == "plot":
        stage_plot()

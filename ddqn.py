"""
DDQN baseline (v11): double deep Q-network for target-cell selection, after
K. Tan et al., "Intelligent handover algorithm for vehicle-to-network communications
with double-deep Q-learning," IEEE Trans. Veh. Technol., vol. 71, no. 7, 2022.

Kept from Tan et al.: one decision per UE and per slot, an action that selects one
cell (the serving cell means no HO), a fully connected Q-network with three hidden
layers and GELU activations, double Q-learning with a target network that is copied
periodically, a replay buffer of 100,000 transitions, mini-batches of 1,024, AdamW
with a learning rate of 1e-3 and an exponential decay, epsilon-greedy exploration
during training and epsilon = 0 at execution.

Changed to fit the benchmark protocol (same inputs and objective for all schemes):
  - state: features of the K candidates (the same features as the GAT-based schemes),
    flattened in the order of the candidate set; action: one of the K candidates;
    the feasibility filter of the other learned schemes applies to every action;
  - reward: per-slot form of the objective J with the base weighting, scaled by 0.01,
        r_u(t) = c_r R_u(t+1) - (60 c_r / dt) (w_HO o_HO(t) + w_F o_F(t)),   c_r = 0.01,
    with o_HO(t) = 1 if an HO is executed at slot t and o_F(t) = 1 if an HOF occurs
    at slot t or an RLF at slot t+1 (Section IV-D of the paper). Over the evaluation window, the mean of r_u(t)/c_r
    equals J except for the first and the last slots;
  - the environment is the benchmark simulator (rollout6) with the same failure model
    as the evaluation (CMD_FAIL=1, or 0 for the sensitivity study);
  - during training the action is executed at once (margin 0, TTT of one slot);
    transitions at slots without connection (outage) are not stored.
Parameters not given by Tan et al.: discount 0.97, hidden width 64, target copy every
500 updates, weight decay 0.01, mean squared error loss, 120 training rollouts (12 passes
over the 10 training episodes) with 150 updates after each, learning rate 1e-3 * 0.99^i and
epsilon = max(0.01, 0.95^i) in rollout i.
Pilot on the validation episodes of S1 (seed 1, logs in ddqn_pilot/): the Huber loss gave
J = 10.67 (it fits the median of the target and underweights the rare failures), the
mean squared error gave J = 12.53 with 60 rollouts of 100 updates and J = 12.67 with the
budget above; the tuned A3 event gives J = 12.65 on the same episodes.

Models: v4c/, v5c/, v7c/ (command loss) or v4/, v5/, v7/ (no command loss),
params_ddqn_s<seed>.pkl.
Usage: python ddqn.py s1|s2|s3 train <seed>      (CMD_FAIL=1 by default)
       python ddqn.py s1|s2|s3 check <seed>      (validation J, direct execution)
"""
import os, sys, time, pickle
import numpy as onp
import autograd.numpy as np
from autograd import grad
from ddqn_net import qnet, q_score, N_HID

SCEN = sys.argv[1]
if SCEN == "s1":
    import feddiff_ho_v4 as M
    DIR, EXTRA, DOM = M.D4, None, None
else:
    M = __import__("feddiff_ho_v5" if SCEN == "s2" else "feddiff_ho_v7")
    DIR, EXTRA, DOM = (M.D5 if SCEN == "s2" else M.D7), M.EXTRA, M.DOM
P, V = M.P, M.V
CFG = P.CFG
import rollout6 as R
R.CMD_FAIL = os.environ.get("CMD_FAIL", "1") == "1"
OUT = DIR.rstrip("/") + "c" if R.CMD_FAIL else DIR
os.makedirs(OUT, exist_ok=True)
ROLL = R.make_rollout(P, CFG, extra=EXTRA, dom=DOM)

K = CFG["K"]
NIN = K * P.F
HID = [64] * N_HID
GAMMA = 0.97
W_HO, W_F = 0.2, 2.0                      # base weighting of J
SCALE = 0.01                              # reward unit: 100 Mbps
CAP, BATCH, WARM = 100_000, 1024, 10_000
LR, WD = 1e-3, 0.01
LR_DECAY = float(os.environ.get("DDQN_DECAY", "0.99"))   # per training rollout
N_ITER = int(os.environ.get("DDQN_ITER", "120"))  # training rollouts (12 passes over the 10 training episodes)
N_UPD = int(os.environ.get("DDQN_UPD", "150"))    # updates after each rollout
N_F = 500                                 # target network copy period (updates)
EPS0, EPS_MIN = 1.0, 0.01
EPS_RHO = float(os.environ.get("DDQN_EPS_RHO", "0.95"))
VAR = os.environ.get("DDQN_VAR", "")      # suffix of the model file (pilot variants)


def init(seed):
    rng = onp.random.default_rng(seed)
    sizes = [NIN] + HID + [K]
    p = {}
    for i in range(len(sizes) - 1):
        p[f"W{i}"] = rng.standard_normal((sizes[i], sizes[i + 1])) * onp.sqrt(2.0 / sizes[i]) * (0.1 if i == len(HID) else 1.0)
        p[f"b{i}"] = onp.zeros(sizes[i + 1])
    return p


LOSS = os.environ.get("DDQN_LOSS", "mse")


def loss(p, x, a1h, y):
    d = np.sum(qnet(p, x) * a1h, 1) - y
    if LOSS == "huber":
        ad = np.abs(d)
        return np.mean(np.where(ad <= 1.0, 0.5 * d * d, ad - 0.5))
    return np.mean(d * d)


GRAD = grad(loss)


def feasible(ep, t, serving, cand):
    U = len(serving)
    return (ep["sinr"][t][onp.arange(U)[:, None], cand] >= V.FEAS_DB) | (cand == serving[:, None])


def agent(p, eps, rng, rec):
    def pol(ep, t, serving, loads):
        U = len(serving)
        cand = P.candidates(ep, t, serving)
        X = P.features(ep, t, serving, loads, cand).reshape(U, -1)
        feas = feasible(ep, t, serving, cand)
        q = onp.where(feas, qnet(p, X), -1e9)
        a = onp.argmax(q, 1)
        rnd = onp.argmax(onp.where(feas, rng.random((U, K)), -1.0), 1)
        a = onp.where(rng.random(U) < eps, rnd, a)
        sidx = onp.argmax(cand == serving[:, None], 1)
        rec.append((t, X.astype(onp.float32), feas, a, sidx))
        tgt = cand[onp.arange(U), a]
        return tgt, onp.where(a != sidx, 1.0, -1e9)
    return pol


def transitions(rec, tr):
    """(x, a, r, x', feas') of each UE and decision slot, except the last slot and the outage slots."""
    out = []
    for (t, X, feas, a, sidx), (t2, X2, feas2, _, _) in zip(rec[:-1], rec[1:]):
        assert t2 == t + 1
        ho = tr["ho"][t]
        a_ex = onp.where(ho, a, sidx)
        r = SCALE * (tr["thr"][t + 1] - (60 / CFG["dt"]) * (W_HO * ho + W_F * (tr["hof"][t] | tr["rlf"][t + 1])))
        keep = ~tr["outage"][t]
        out.append((X[keep], a_ex[keep], r[keep], X2[keep], feas2[keep]))
    return [onp.concatenate([o[i] for o in out]) for i in range(5)]


def J(r):
    return r["thr"] - W_HO * r["ho"] - W_F * (r["rlf"] + r["hof"])


def train(seed):
    t0 = time.time()
    rng = onp.random.default_rng(10_000 + seed)
    eps_train = [P.episode(100 + i) for i in range(CFG["n_train"])]
    p = init(seed)
    tg = {k: v.copy() for k, v in p.items()}
    m = {k: onp.zeros_like(v) for k, v in p.items()}
    s = {k: onp.zeros_like(v) for k, v in p.items()}
    buf = [onp.zeros((CAP, NIN), onp.float32), onp.zeros(CAP, int), onp.zeros(CAP), onp.zeros((CAP, NIN), onp.float32),
           onp.zeros((CAP, K), bool)]
    ptr, size, step = 0, 0, 0
    log = []
    for it in range(N_ITER):
        ep = eps_train[it % len(eps_train)]
        eps = max(EPS_MIN, EPS0 * EPS_RHO ** it)
        rec, tr = [], {}
        res = ROLL(ep, agent(p, eps, rng, rec), 0.0, 1, trace=tr)
        new = transitions(rec, tr)
        n = len(new[0])
        ii = (ptr + onp.arange(n)) % CAP
        for b, x in zip(buf, new):
            b[ii] = x
        ptr, size = (ptr + n) % CAP, min(size + n, CAP)
        lr = LR * LR_DECAY ** it
        ls = []
        for _ in range(N_UPD if size >= WARM else 0):
            j = rng.integers(0, size, BATCH)
            x, a, r, x2, f2 = (b[j] for b in buf)
            a2 = onp.argmax(onp.where(f2, qnet(p, x2), -1e9), 1)              # double Q: online network selects
            y = r + GAMMA * qnet(tg, x2)[onp.arange(BATCH), a2]                # target network evaluates
            a1h = onp.eye(K)[a]
            g = GRAD(p, x, a1h, y)
            step += 1
            for k in p:
                m[k] = 0.9 * m[k] + 0.1 * g[k]
                s[k] = 0.999 * s[k] + 0.001 * g[k] ** 2
                p[k] = p[k] - lr * ((m[k] / (1 - 0.9 ** step)) / (onp.sqrt(s[k] / (1 - 0.999 ** step)) + 1e-8) + WD * p[k])
            if step % N_F == 0:
                tg = {k: v.copy() for k, v in p.items()}
            if len(ls) < 5:
                ls.append(float(loss(p, x, a1h, y)))
        log.append(dict(it=it, eps=eps, J=J(res), ho=res["ho"], fail=res["rlf"] + res["hof"], thr=res["thr"], n=n))
        print(f"[{SCEN}{'' if R.CMD_FAIL else ' nocmd'} ddqn s{seed}] it {it:2d} eps {eps:.3f} J {J(res):6.2f} HO {res['ho']:5.1f} "
              f"fail {res['rlf'] + res['hof']:4.2f} thr {res['thr']:5.2f} loss {onp.mean(ls) if ls else 0:.3f} "
              f"buf {size} ({time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(OUT, f"params_ddqn{VAR}_s{seed}.pkl"), "wb") as f:
        pickle.dump(p, f)
    with open(os.path.join(OUT, f"log_ddqn{VAR}_s{seed}.pkl"), "wb") as f:
        pickle.dump(log, f)


def check(seed):
    p = pickle.load(open(os.path.join(OUT, f"params_ddqn{VAR}_s{seed}.pkl"), "rb"))
    val = [P.episode(200 + i) for i in range(CFG["n_val"])]
    pol = V.scored(q_score(p))
    for mg, tt in [(0.0, 1), (0.0, 2), (0.2, 1), (0.5, 1)]:
        rs = [ROLL(ep, pol, mg, tt) for ep in val]
        print(f"DDQN margin {mg} TTT {tt}: J {onp.mean([J(r) for r in rs]):.2f} HO {onp.mean([r['ho'] for r in rs]):.1f} "
              f"fail {onp.mean([r['rlf'] + r['hof'] for r in rs]):.2f} thr {onp.mean([r['thr'] for r in rs]):.2f}")
    for mg, tt in [(3.0, 2), (2.0, 1), (1.0, 1)]:
        rs = [ROLL(ep, V.a3, mg, tt) for ep in val]
        print(f"A3 {mg} dB TTT {tt}: J {onp.mean([J(r) for r in rs]):.2f} HO {onp.mean([r['ho'] for r in rs]):.1f} "
              f"fail {onp.mean([r['rlf'] + r['hof'] for r in rs]):.2f}")


if __name__ == "__main__":
    cmd, seed = sys.argv[2], int(sys.argv[3])
    if cmd == "train":
        train(seed)
    elif cmd == "check":
        check(seed)

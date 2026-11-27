"""
Unified rollout for the benchmark (v6).

Same model as rollout (S1, feddiff_ho_v2) and rollout5 (S2, feddiff_ho_v5), with two additions:

1. HO command failure (CMD_FAIL = True). In a legacy HO, the measurement report and
   the HO command are sent on the serving link. If the serving SINR is below Qout
   when the HO is executed, the command is lost: the HO fails (HOF), the UE has an
   outage and re-establishes on the strongest cell. Applied to every legacy scheme.
2. Conditional handover (Rel-16 CHO), selected with cho=(prep_off, exec_off):
   - preparation: neighbour RSRP > serving RSRP + prep_off during TTT slots and
     serving SINR >= Qout (report and CHO command received); the cell is prepared
     for PREP_LIFE slots, at most N_PREP cells per UE;
   - execution: a prepared cell has RSRP > serving RSRP + exec_off during TTT slots;
     the serving link is not needed (the command was received before);
   - a target SINR below Qout at execution is a HOF, as for the other schemes;
   - all prepared cells are released after a HO or an RLF.

All counters (HO, RLF, HOF, ping-pong, preparations) and the throughput use the same
evaluation window, slots hist .. T-Lmax-2. (The earlier rollout/rollout5 counted the RLFs
over the whole episode; v6.1 fixes this. With RLF counting in the whole episode, CMD_FAIL =
False and cho=None, the function returns the same numbers as rollout/rollout5.)
"""
import numpy as onp

CMD_FAIL = True
PREP_LIFE = 50  # 5 s
N_PREP = 3


def make_rollout(P, CFG, extra=None, dom=None):
    def rollout(ep, policy, margin, ttt, record=False, cho=None, trace=None):
        NB = P.NB
        EX = onp.zeros(NB) if extra is None else extra
        T, U = ep["sinr"].shape[:2]
        idx = onp.arange(U)
        serving = onp.argmax(ep["rsrp"][0], 1)
        pend_tgt, pend_cnt = -onp.ones(U, int), onp.zeros(U, int)
        below, outage = onp.zeros(U, int), onp.zeros(U, int)
        last_ho, prev_cell = -onp.ones(U, int) * 1000, -onp.ones(U, int)
        ex_tgt, ex_cnt = -onp.ones(U, int), onp.zeros(U, int)
        prep = onp.full((U, NB), -1)  # expiry slot of each prepared cell, -1 = not prepared
        st = dict(ho=0, pp=0, rlf=0, hof=0, hof_cmd=0, prep=0)
        thr = onp.zeros((T, U))
        serv_traj, loads_traj = onp.zeros((T, U), int), onp.zeros((T, NB))
        ho_ev, hof_ev, rlf_ev = onp.zeros((T, U), bool), onp.zeros((T, U), bool), onp.zeros((T, U), bool)  # per-slot events (trace)
        out_ev = onp.zeros((T, U), bool)  # UE without connection at the decision of slot t (trace)
        for t in range(T):
            loads = onp.bincount(serving, minlength=NB).astype(float) + EX
            serv_traj[t], loads_traj[t] = serving, loads
            s_sinr = ep["sinr"][t, idx, serving]
            rate = CFG["bw_mhz"] * onp.log2(1 + 10 ** (s_sinr / 10)) / onp.maximum(loads[serving], 1)
            thr[t] = onp.where(outage > 0, 0.0, rate)
            outage = onp.maximum(outage - 1, 0)
            sm = ep["sinr"][max(0, t - 2):t + 1, idx, serving].mean(0)
            below = onp.where(sm < CFG["qout"], below + 1, 0)
            rlf = (below >= CFG["t310"]) & (outage == 0)
            rlf_ev[t] = rlf
            if rlf.any():
                if CFG["hist"] <= t <= T - CFG["Lmax"] - 2:  # count only in the evaluation window, as HOs and throughput
                    st["rlf"] += int(rlf.sum())
                serving = onp.where(rlf, onp.argmax(ep["rsrp"][t], 1), serving)
                outage = onp.where(rlf, CFG["rlf_outage"], outage)
                below[rlf] = 0
                pend_cnt[rlf] = 0
                ex_cnt[rlf] = 0
                prep[rlf] = -1
            if t < CFG["hist"] or t > T - CFG["Lmax"] - 2:
                continue
            out_ev[t] = outage > 0
            if cho is None:
                tgt, gap = policy(ep, t, serving, loads)
            else:
                # ---- CHO preparation (A3 with the preparation offset, same TTT)
                prep_off, exec_off = cho
                r = ep["rsrp"][t]
                rs = r[idx, serving]
                rn = r.copy()
                rn[idx, serving] = -1e9
                rn = onp.where(prep > t, -1e9, rn)  # already prepared cells are not reported again
                best = onp.argmax(rn, 1)
                okp = (rn[idx, best] - rs >= prep_off)
                same = okp & (best == pend_tgt)
                pend_cnt = onp.where(same, pend_cnt + 1, onp.where(okp, 1, 0))
                pend_tgt = onp.where(okp, best, -1)
                rep = (pend_cnt >= ttt) & (outage == 0) & (s_sinr >= CFG["qout"])
                for u in onp.where(rep)[0]:
                    live = onp.where(prep[u] > t)[0]
                    if len(live) >= N_PREP:
                        prep[u, live[onp.argmin(r[u, live])]] = -1
                    prep[u, best[u]] = t + PREP_LIFE
                    st["prep"] += 1
                    pend_cnt[u], pend_tgt[u] = 0, -1
                # ---- CHO execution condition on prepared cells only
                rp = onp.where(prep > t, r, -1e9)
                tgt = onp.argmax(rp, 1)
                gap = rp[idx, tgt] - rs - exec_off
                gap = onp.where(rp[idx, tgt] > -1e8, gap, -1e9)
            if cho is None:
                ok = (gap >= margin) & (tgt != serving)
                pend_cnt = onp.where(ok & (tgt == pend_tgt), pend_cnt + 1, onp.where(ok, 1, 0))
                pend_tgt = onp.where(ok, tgt, -1)
                do = (pend_cnt >= ttt) & (outage == 0)
            else:
                ok = (gap >= 0.0) & (tgt != serving)
                ex_cnt = onp.where(ok & (tgt == ex_tgt), ex_cnt + 1, onp.where(ok, 1, 0))
                ex_tgt = onp.where(ok, tgt, -1)
                do = (ex_cnt >= ttt) & (outage == 0)
            for u in onp.where(do)[0]:
                b = tgt[u]
                st["ho"] += 1
                ho_ev[t, u] = True
                if CMD_FAIL and cho is None and sm[u] < CFG["qout"]:
                    st["hof"] += 1
                    hof_ev[t, u] = True
                    st["hof_cmd"] += 1
                    outage[u] = CFG["rlf_outage"]
                    b = onp.argmax(ep["rsrp"][t, u])
                elif ep["sinr"][t, u, b] < CFG["qout"]:
                    st["hof"] += 1
                    hof_ev[t, u] = True
                    outage[u] = CFG["rlf_outage"]
                    b = onp.argmax(ep["rsrp"][t, u])
                elif b == prev_cell[u] and t - last_ho[u] <= CFG["pp_window"]:
                    st["pp"] += 1
                prev_cell[u], last_ho[u] = serving[u], t
                serving[u] = b
                thr[t, u] *= (1 - CFG["ho_interrupt"])
                if cho is None:
                    pend_cnt[u], pend_tgt[u] = 0, -1
                else:
                    ex_cnt[u], ex_tgt[u] = 0, -1
                    prep[u] = -1
        if trace is not None:  # per-slot throughput and events, used to train the DDQN baseline (ddqn.py)
            trace.update(thr=thr, ho=ho_ev, hof=hof_ev, rlf=rlf_ev, outage=out_ev, serving=serv_traj)
        if record:
            return serv_traj, loads_traj
        n_slots = T - CFG["Lmax"] - 2 - CFG["hist"]
        minutes = U * n_slots * CFG["dt"] / 60
        th = thr[CFG["hist"]:T - CFG["Lmax"] - 2].mean(0)
        out = dict(ho=st["ho"] / minutes, pp=100 * st["pp"] / max(st["ho"], 1), rlf=st["rlf"] / minutes,
                   hof=st["hof"] / minutes, hof_pct=100 * st["hof"] / max(st["ho"], 1),
                   hof_cmd=st["hof_cmd"] / minutes, prep=st["prep"] / minutes,
                   thr=float(th.mean()), thr5=float(onp.percentile(th, 5)))
        if dom is not None:
            share = onp.bincount(dom[serv_traj[CFG["hist"]:T - CFG["Lmax"] - 2].ravel()], minlength=4) / th.size / n_slots
            out.update(share_uav=float(share[2]), share_leo=float(share[3]))
        return out
    return rollout

#!/usr/bin/env python3
"""
WBAN MAC simulator: IEEE 802.15.6, TA-MAC, ADT-MAC, DMTM-MAC, McMAC
and QL-MAC (Q-learning MAC).

Usage:   python wban_sim.py          -> run experiments, write CSVs + graphs
         python wban_sim.py plot     -> only redraw graphs from existing CSVs
         python wban_sim.py quick     -> fast test (1 seed)

NOTE: all baselines are SIMPLIFIED models of each protocol's key mechanism
(not full re-implementations of the published standards/papers).
"""
import sys, os, csv, time
from collections import deque
import numpy as np

# ------------------------- parameters (assumed) -------------------------
SLOTS = 32            # slots per superframe
SLOT_MS = 2.5         # slot duration (ms)
PKT_BITS = 800        # payload bits per packet
QCAP = 8              # buffer size (packets)
RETRY = 3             # max retransmissions
PER = 0.02            # random channel error probability per transmission
SF_TOTAL, WARM = 1500, 750   # superframes simulated / discarded as warm-up
CRIT = 3              # nodes 0..2 are critical (ECG, EEG, BP)
P_TX, P_RX, P_IDLE, P_SLEEP = 36.0, 33.0, 1.0, 0.01   # mW
E_TX, E_RX, E_IDLE, E_SLEEP = (p * SLOT_MS for p in (P_TX, P_RX, P_IDLE, P_SLEEP))  # uJ/slot
E_BEACON = 0.2 * E_RX     # uJ per node per superframe (beacon reception)
E_SWITCH = 5.0            # uJ per channel switch (McMAC)
LOADS = {"low": 0.5, "medium": 1.5, "high": 3.0}   # packets / node / superframe
PROTOS = ["IEEE 802.15.6", "TA-MAC", "ADT-MAC", "DMTM-MAC", "McMAC", "QL-MAC"]
SEEDS = 5
QL_ALPHA, QL_GAMMA, QL_EPS = 0.05, 0.9, 0.1   # QL-MAC hyper-parameters (alpha chosen from sensitivity study)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


# ------------------------------ engine ----------------------------------
class Sim:
    def __init__(s, n, lam, seed):
        s.n = n
        s.rng = np.random.default_rng(seed + 12345)
        s.arr = np.random.default_rng(seed).poisson(lam, (SF_TOTAL, n))  # same traffic for all protocols
        s.q = [deque() for _ in range(n)]
        s.crit = np.arange(n) < CRIT
        s.meas = False
        s.gen = s.drop_over = s.drop_retry = s.deliv = 0
        s.att = s.coll = 0
        s.dsum = s.cdsum = 0.0
        s.cdeliv = 0
        s.ntx = s.nrx = s.nidle = s.nsw = 0.0
        s.t_ok = s.t_att = s.t_coll = 0   # cumulative (for convergence curve)

    def arrivals(s, sf):
        s.meas = sf >= WARM
        for i in range(s.n):
            for _ in range(s.arr[sf, i]):
                if s.meas:
                    s.gen += 1
                if len(s.q[i]) >= QCAP:
                    if s.meas:
                        s.drop_over += 1
                else:
                    s.q[i].append([sf * SLOTS, 0, s.meas])   # [arrival slot, retries, measured?]

    def acct(s, tx=0.0, rx=0.0, idle=0.0):
        if s.meas:
            s.ntx += tx; s.nrx += rx; s.nidle += idle

    def resolve(s, txs, t):
        """txs: nodes transmitting on one channel in one slot. Returns {node: code}
        code 1 = success, 2 = collision, 3 = channel error."""
        out = {}
        if not txs:
            return out
        s.t_att += len(txs)
        if s.meas:
            s.att += len(txs)
        if len(txs) == 1:
            i = txs[0]
            if s.rng.random() < PER:
                out[i] = 3; s._fail(i)
            else:
                out[i] = 1; s._ok(i, t)
        else:
            s.t_coll += len(txs)
            if s.meas:
                s.coll += len(txs)
            for i in txs:
                out[i] = 2; s._fail(i)
        return out

    def _ok(s, i, t):
        arr, _, tag = s.q[i].popleft()
        s.t_ok += 1
        if tag:
            d = (t - arr + 1) * SLOT_MS
            s.deliv += 1; s.dsum += d
            if s.crit[i]:
                s.cdeliv += 1; s.cdsum += d

    def _fail(s, i):
        p = s.q[i][0]; p[1] += 1
        if p[1] > RETRY:
            s.q[i].popleft()
            if p[2]:
                s.drop_retry += 1

    def metrics(s):
        sfs = SF_TOTAL - WARM
        tms = sfs * SLOTS * SLOT_MS
        node_slots = s.n * SLOTS * sfs
        busy = s.ntx + s.nrx + s.nidle
        e = (s.ntx * E_TX + s.nrx * E_RX + s.nidle * E_IDLE + max(0, node_slots - busy) * E_SLEEP
             + s.n * sfs * E_BEACON + s.nsw * E_SWITCH)          # uJ
        g = max(1, s.gen)
        return dict(
            throughput_kbps=s.deliv * PKT_BITS / tms,
            pdr=min(1.0, s.deliv / g),
            delay_ms=s.dsum / s.deliv if s.deliv else float("nan"),
            crit_delay_ms=s.cdsum / s.cdeliv if s.cdeliv else float("nan"),
            energy_mJ=e / 1000.0,
            avg_power_mW=e / 1000.0 / (tms / 1000.0) / s.n,
            energy_per_pkt_uJ=e / s.deliv if s.deliv else float("nan"),
            loss=(s.drop_over + s.drop_retry) / g,
            collision_rate=s.coll / s.att if s.att else 0.0,
        )


# --------------------------- helper allocators ---------------------------
def dhondt(w, k):
    """Proportional slot allocation: next slot goes to max w/(alloc+1)."""
    a = [0] * len(w)
    for _ in range(k):
        b, bv = -1, 0.0
        for i, x in enumerate(w):
            v = x / (a[i] + 1)
            if x > 0 and v > bv:
                b, bv = i, v
        if b < 0:
            break
        a[b] += 1
    return a


def waterfill(q, crit, k, cap):
    """DMTM-style: give each slot to the node with the largest unmet demand (critical x2)."""
    a = [0] * len(q)
    for _ in range(k):
        b, bv = -1, 0.0
        for i in range(len(q)):
            need = min(q[i], cap) - a[i]
            v = need * (2 if crit[i] else 1)
            if need > 0 and v > bv:
                b, bv = i, v
        if b < 0:
            break
        a[b] += 1
    return a


# ------------------------------ protocols --------------------------------
class CSMA:
    """IEEE 802.15.6 contention access (CSMA/CA with binary exponential backoff,
    smaller CWmin for high-priority user priorities). 8 backoff mini-slots per data slot."""
    MINI = 8

    def __init__(s, sim):
        s.cwmin = [4 if c else 8 for c in sim.crit]
        s.cw = list(s.cwmin)
        s.bk = [int(sim.rng.integers(0, c + 1)) for c in s.cw]

    def run(s, sim, sf):
        clock, total = 0, SLOTS * s.MINI
        while clock < total:
            back = [i for i in range(sim.n) if sim.q[i]]
            if not back:
                break
            txs = [i for i in back if s.bk[i] == 0]
            if not txs:
                sim.acct(rx=len(back) / s.MINI)
                for i in back:
                    s.bk[i] -= 1
                clock += 1
                continue
            if clock + s.MINI > total:
                break
            sim.acct(tx=len(txs), rx=len(back) - len(txs))
            out = sim.resolve(txs, sf * SLOTS + clock / s.MINI)
            for i, c in out.items():
                s.cw[i] = s.cwmin[i] if c == 1 else min(2 * s.cw[i], 64)
                s.bk[i] = int(sim.rng.integers(0, s.cw[i] + 1))
            clock += s.MINI


class TDMA:
    """kind = 'TA' | 'ADT' | 'DMTM'  (hub-allocated slots + simplified mechanism of each)"""

    def __init__(s, sim, kind):
        s.kind = kind
        s.rep = [0] * sim.n          # TA: last reported backlog
        s.ew = [0.0] * sim.n         # ADT: EWMA of arrivals
        s.left = [0] * sim.n         # ADT: leftover queue
        s.ncont = 0 if kind == "DMTM" else 4

    def run(s, sim, sf):
        n = sim.n
        q0 = [len(x) for x in sim.q]
        data = SLOTS - s.ncont - (2 if s.kind == "DMTM" else 0)
        if s.kind == "TA":
            alloc = dhondt([r * (2 if sim.crit[i] else 1) for i, r in enumerate(s.rep)], data)
        elif s.kind == "ADT":
            alloc = dhondt([(s.ew[i] + 0.5 * s.left[i]) * (2 if sim.crit[i] else 1) for i in range(n)], data)
        else:
            alloc = waterfill(q0, sim.crit, data, 4)
            sim.acct(tx=0.1 * sum(1 for x in q0 if x), rx=0.1 * n)   # request + grant mini-slots
        owners = [i for i in range(n) for _ in range(alloc[i])]
        base = 2 if s.kind == "DMTM" else 0
        for k, i in enumerate(owners):
            t = sf * SLOTS + base + k
            if sim.q[i]:
                sim.acct(tx=1)
                sim.resolve([i], t)
            elif s.kind != "ADT":        # ADT adaptive duty cycle: sleeps if queue empty
                sim.acct(idle=1)
        if s.ncont:                       # contention slots (slotted ALOHA) for unallocated nodes
            pick = {}
            for i in range(n):
                if alloc[i] == 0 and sim.q[i]:
                    pick.setdefault(int(sim.rng.integers(0, s.ncont)), []).append(i)
            for c in sorted(pick):
                txs = [i for i in pick[c] if sim.q[i]]
                sim.acct(tx=len(txs))
                sim.resolve(txs, sf * SLOTS + SLOTS - s.ncont + c)
        s.rep = q0
        s.ew = [0.7 * s.ew[i] + 0.3 * sim.arr[sf, i] for i in range(n)]
        s.left = [len(x) for x in sim.q]


class McMAC:
    """Multi-channel: 3 channels; nodes pick random (slot, channel) cells; collisions only in same cell."""
    CH = 3

    def __init__(s, sim):
        pass

    def run(s, sim, sf):
        cells = {}
        for i in range(sim.n):
            m = min(len(sim.q[i]), 3)
            if m:
                for sl in sim.rng.choice(SLOTS, m, replace=False):
                    ch = int(sim.rng.integers(0, s.CH))
                    cells.setdefault(int(sl), {}).setdefault(ch, []).append(i)
        for sl in sorted(cells):
            for ch, nodes in cells[sl].items():
                txs = [i for i in nodes if sim.q[i]]
                if txs:
                    sim.acct(tx=len(txs))
                    if sim.meas:
                        sim.nsw += len(txs)
                    sim.resolve(txs, sf * SLOTS + sl)


class QL:
    """Q-learning MAC (QL-MAC). Per node: state = (slot index, buffer level, channel status of this
    slot in the last superframe: 0 idle, 1 busy (other node OK), 2 collision, 3 own success).
    Actions: 0 = Transmit now, 1 = Delay (wait in standby), 2 = Sleep. Policy: epsilon-greedy."""
    L = 3   # buffer levels: 1 packet, 2-3 packets, >=4 packets

    def __init__(s, sim):
        s.Q = np.zeros((sim.n, SLOTS * s.L * 4, 3))        # Q-table initialised to 0
        s.last = np.zeros((sim.n, SLOTS), dtype=int)       # channel status per node and slot
        s.gamma = QL_GAMMA
        s.ecost = np.array([1.0, 0.03, 0.0])               # normalised energy cost of each action

    def level(s, q):
        return np.digitize(q, [2, 4])

    def run(s, sim, sf):
        rng = sim.rng
        eps, alpha = QL_EPS, QL_ALPHA
        qlen = np.array([len(x) for x in sim.q])
        for slot in range(SLOTS):
            t = sf * SLOTS + slot
            an = np.flatnonzero(qlen > 0)                  # nodes with data take a decision
            oc = 0; own = -1
            if an.size:
                m = an.size
                st = (slot * s.L + s.level(qlen[an])) * 4 + s.last[an, slot]      # state index
                qv = s.Q[an, st]
                greedy = np.argmax(qv + 1e-6 * rng.random(qv.shape), axis=1)     # exploit (ties random)
                expl = rng.random(m) < eps                                        # explore
                act = np.where(expl, rng.integers(0, 3, m), greedy)
                head = np.array([sim.q[i][0][0] for i in an])
                dn = np.minimum(1.0, (t - head) / (4.0 * SLOTS))                  # normalised packet age
                txs = [int(i) for i in an[act == 0]]
                out = sim.resolve(txs, t)
                sim.acct(tx=len(txs), idle=int((act == 1).sum()))
                r = -2.0 * dn / SLOTS - s.ecost[act]       # delay and energy terms of the reward
                pos = {int(i): k for k, i in enumerate(an)}
                for i, c in out.items():
                    k = pos[i]
                    if c == 1:
                        r[k] += 10.0                       # success reward
                    elif c == 2:
                        r[k] -= 10.0                       # collision penalty
                    qlen[i] = len(sim.q[i])
                nx = (slot + 1) % SLOTS
                st2 = (nx * s.L + s.level(qlen[an])) * 4 + s.last[an, nx]
                mq = s.Q[an, st2].max(axis=1)
                mq[qlen[an] == 0] = 0.0
                s.Q[an, st, act] += alpha * (r + s.gamma * mq - s.Q[an, st, act])  # Q-learning update
                if len(txs) == 1 and out[txs[0]] == 1:
                    oc = 1; own = txs[0]
                elif txs:
                    oc = 2
            s.last[:, slot] = oc
            if own >= 0:
                s.last[own, slot] = 3


# ------------------------------- runner ----------------------------------
def make(proto, sim):
    return {"IEEE 802.15.6": lambda: CSMA(sim), "TA-MAC": lambda: TDMA(sim, "TA"),
            "ADT-MAC": lambda: TDMA(sim, "ADT"), "DMTM-MAC": lambda: TDMA(sim, "DMTM"),
            "McMAC": lambda: McMAC(sim), "QL-MAC": lambda: QL(sim)}[proto]()


def run_one(args):
    proto, n, load, seed, curve = args
    sim = Sim(n, LOADS[load], seed)
    p = make(proto, sim)
    cur = []
    prev = (0, 0, 0)
    for sf in range(SF_TOTAL):
        sim.arrivals(sf)
        p.run(sim, sf)
        if curve and (sf + 1) % 25 == 0:
            now = (sim.t_ok, sim.t_att, sim.t_coll)
            d = [now[k] - prev[k] for k in range(3)]
            cur.append((sf + 1, d[0] / (25 * SLOTS), d[2] / d[1] if d[1] else 0.0))
            prev = now
    row = dict(protocol=proto, nodes=n, load=load, seed=seed)
    row.update(sim.metrics())
    return row, cur


def run_all(quick=False):
    os.makedirs(OUT, exist_ok=True)
    configs = [(3, "medium"), (5, "medium"), (7, "medium"), (9, "medium"), (11, "medium"),
               (11, "low"), (11, "high")]
    seeds = 1 if quick else SEEDS
    jobs = [(p, n, l, sd, (n, l) == (11, "high") and p.startswith("QL"))
            for (n, l) in configs for p in PROTOS for sd in range(seeds)]
    rows, curves, t0 = [], [], time.time()
    for k, j in enumerate(jobs):
        row, cur = run_one(j)
        rows.append(row)
        for c in cur:
            curves.append(dict(protocol=j[0], seed=j[3], superframe=c[0], utilisation=c[1], collision_rate=c[2]))
        print(f"[{k+1}/{len(jobs)}] {j[0]:14s} n={j[1]:2d} {j[2]:6s} seed={j[3]} "
              f"PDR={row['pdr']:.3f} ({time.time()-t0:.0f}s)", flush=True)
    write_csv(os.path.join(OUT, "results_raw.csv"), rows)
    write_csv(os.path.join(OUT, "convergence.csv"), curves)
    summarise(rows)


def write_csv(path, rows):
    if rows:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)


METRICS = ["throughput_kbps", "pdr", "delay_ms", "crit_delay_ms", "energy_mJ", "avg_power_mW",
           "energy_per_pkt_uJ", "loss", "collision_rate"]


def summarise(rows):
    keys = sorted({(r["protocol"], r["nodes"], r["load"]) for r in rows},
                  key=lambda k: (k[1], k[2], PROTOS.index(k[0])))
    out = []
    for (p, n, l) in keys:
        sel = [r for r in rows if (r["protocol"], r["nodes"], r["load"]) == (p, n, l)]
        d = dict(protocol=p, nodes=n, load=l)
        for m in METRICS:
            v = np.array([r[m] for r in sel], dtype=float)
            d[m + "_mean"] = float(np.nanmean(v)); d[m + "_std"] = float(np.nanstd(v))
        out.append(d)
    write_csv(os.path.join(OUT, "results_summary.csv"), out)


# ------------------------------- plotting --------------------------------
def plot():
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.read_csv(os.path.join(OUT, "results_summary.csv"))
    titles = {"throughput_kbps": "Throughput (kbps)", "pdr": "Packet delivery ratio",
              "delay_ms": "Average delay (ms)", "crit_delay_ms": "Critical-node delay (ms)",
              "avg_power_mW": "Avg power per node (mW)", "energy_per_pkt_uJ": "Energy per delivered packet (uJ)",
              "loss": "Packet loss ratio", "collision_rate": "Collision rate"}
    cols = dict(zip(PROTOS, ["#7f7f7f", "#1f77b4", "#2ca02c", "#9467bd", "#8c564b", "#ff7f0e", "#d62728"]))
    mk = dict(zip(PROTOS, "osD^vPX"))
    for m, title in titles.items():
        fig, ax = plt.subplots(2, 1, figsize=(7.2, 7.4))
        for p in PROTOS:
            a = df[(df.protocol == p) & (df.load == "medium")].sort_values("nodes")
            ax[0].errorbar(a.nodes, a[m + "_mean"], a[m + "_std"], label=p, color=cols[p], marker=mk[p], capsize=2,
                           lw=2.2 if p.startswith("QL") else 1.2)
            b = df[(df.protocol == p) & (df.nodes == 11)].set_index("load").reindex(["low", "medium", "high"])
            ax[1].errorbar(range(3), b[m + "_mean"], b[m + "_std"], label=p, color=cols[p], marker=mk[p], capsize=2,
                           lw=2.2 if p.startswith("QL") else 1.2)
        ax[0].set_xlabel("Number of sensor nodes (medium load)"); ax[0].set_ylabel(title)
        ax[1].set_xticks(range(3)); ax[1].set_xticklabels(["low", "medium", "high"])
        ax[1].set_xlabel("Traffic load (11 nodes)")
        for a_ in ax: a_.grid(alpha=.3)
        ax[1].legend(fontsize=8, ncol=2)
        fig.suptitle(title); fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"graph_{m}.png"), dpi=150); plt.close(fig)
    cv = pd.read_csv(os.path.join(OUT, "convergence.csv"))
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 6.2))
    for p in ["QL-MAC"]:
        g = cv[cv.protocol == p].groupby("superframe").mean(numeric_only=True)
        ax[0].plot(g.index, g.utilisation, label=p, color=cols[p]); ax[1].plot(g.index, g.collision_rate, label=p, color=cols[p])
    ax[0].set_ylabel("Slot utilisation (successful tx / slot)"); ax[1].set_ylabel("Collision rate")
    for a_ in ax: a_.set_xlabel("Superframe"); a_.grid(alpha=.3); a_.legend()
    fig.suptitle("Learning convergence (11 nodes, high load)"); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "graph_convergence.png"), dpi=150)


if __name__ == "__main__":
    if "plot" in sys.argv:
        plot()
    else:
        run_all(quick="quick" in sys.argv)
        plot()

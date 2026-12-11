"""Synthetic session stream for a toy illustration (synthetic data only).

Inspired by Kerdabadi et al., Dual-Scale Relational Graph Transformers for
Ecosystem-Aware Fraud Detection (arXiv:2610.04138). Nothing here reproduces
that paper. Every number below is a choice made for this toy.

Toy world:
- 120 days, 120 sessions per day, each with a random time stamp.
- Calm days: 1.5 percent fraud. Fraud logs in from a fresh device.
- Attack waves: 8 percent fraud. Most wave fraud reuses a small ring of
  devices, and the ring changes from wave to wave.
- Benign sessions mostly use the customer's own device. 10 percent use one of
  a few shared public devices. So on calm days heavy device reuse is mostly
  benign, while during waves it is often fraud.
The local relational feature counts earlier sessions (within 3 days) on the
same device. It only looks backward in time.
"""
import math
import random
from collections import deque

N_DAYS = 120
PER_DAY = 120
ATTACK_WAVES = [(45, 57), (70, 77), (90, 101), (110, 116)]  # inclusive days
P_FRAUD_CALM = 0.015
P_FRAUD_ATTACK = 0.08
P_RING = 0.8        # share of wave fraud that goes through the ring devices
RING_SIZE = 8       # ring devices per wave
N_USERS = 3000      # benign customers, one own device each
N_SHARED = 30       # shared public devices
P_SHARED = 0.10     # share of benign sessions on a shared device
TAB_SHIFT = 1.0     # fraud mean shift of the session-level tabular feature
REUSE_DAYS = 3.0    # look-back for the device reuse count


def wave_index(day):
    """Return the attack wave index for a day, or -1 on calm days."""
    for i, (a, b) in enumerate(ATTACK_WAVES):
        if a <= day <= b:
            return i
    return -1


def add_device_reuse(sessions):
    """Add 'reuse' (earlier sessions on the same device in the last 3 days)
    and 'g' = log(1 + reuse). Sessions must be sorted by time."""
    seen = {}
    for s in sessions:
        q = seen.setdefault(s["dev"], deque())
        while q and q[0] <= s["t"] - REUSE_DAYS:
            q.popleft()
        s["reuse"] = len(q)
        s["g"] = math.log1p(len(q))
        q.append(s["t"])


def generate(seed):
    """Generate one synthetic session stream, sorted by time."""
    rng = random.Random(seed)
    sessions = []
    fresh = 0
    for day in range(N_DAYS):
        wave = wave_index(day)
        p = P_FRAUD_ATTACK if wave >= 0 else P_FRAUD_CALM
        for _ in range(PER_DAY):
            y = 1 if rng.random() < p else 0
            if y:
                x = rng.gauss(TAB_SHIFT, 1.0)
                if wave >= 0 and rng.random() < P_RING:
                    dev = ("ring", wave, rng.randrange(RING_SIZE))
                else:
                    fresh += 1
                    dev = ("fresh", fresh)
            else:
                x = rng.gauss(0.0, 1.0)
                if rng.random() < P_SHARED:
                    dev = ("shared", rng.randrange(N_SHARED))
                else:
                    dev = ("user", rng.randrange(N_USERS))
            sessions.append({"t": day + rng.random(), "day": day,
                             "y": y, "x": x, "dev": dev})
    sessions.sort(key=lambda s: s["t"])
    add_device_reuse(sessions)
    return sessions


def daily_stats(sessions):
    """Per-day session counts, fraud counts and summed log reuse."""
    n = [0] * N_DAYS
    f = [0] * N_DAYS
    g = [0.0] * N_DAYS
    for s in sessions:
        d = s["day"]
        n[d] += 1
        f[d] += s["y"]
        g[d] += s["g"]
    return n, f, g


def climate_series(stats, kind, window, lag):
    """Per-day ecosystem summary, non-anticipative by construction.

    For scoring day t it uses only days t-lag-window+1 .. t-lag.
    kind 'fraud_rate': share of fraud among those days (labels must be known,
    so lag is the toy's label delay in days).
    kind 'reuse': mean log(1 + device reuse) over those days. Needs no labels.
    """
    n, f, g = stats
    out = []
    for day in range(N_DAYS):
        hi = max(0, day - lag + 1)
        lo = max(0, hi - window)
        tot = sum(n[lo:hi])
        if tot == 0:
            out.append(0.0)
        elif kind == "fraud_rate":
            out.append(sum(f[lo:hi]) / tot)
        else:
            out.append(sum(g[lo:hi]) / tot)
    return out

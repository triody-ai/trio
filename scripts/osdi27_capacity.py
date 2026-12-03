"""A beat's GPU time predicted from each stepper's measured step time and k (bench/results/osdi27/GAINS.md, \qFourErr).

    python scripts/osdi27_capacity.py

Each stepper's step time by rows is the median of what the journals of five runs measured (a Mimi pass runs a
graph of a rung, so it is no line); past the rows seen, the line fitted above 96 rows, never falling.  A beat
of N calls whose steppers each run k times costs sum k * t(N / k)."""
import collections
import pickle
import subprocess

import numpy as np

RAW = "/scratch/Projects/CFP-05/CFP05-SF-183/kyriecai/osdi27-raw/a"
runs = ["ablate/arrival-greedy/n32-r2", "ablate/arrival-hold/n112-r1", "real-cost/cesium/n160-r1", "nodoor-cut/cesium-greedy-p0/n224-r1", "real-cost/cesium-greedy/n184-r1"]
pts = collections.defaultdict(list)
for run in runs:
    p = subprocess.Popen(["zstd", "-dc", f"{RAW}/{run}/run.journal.zst"], stdout=subprocess.PIPE); j = pickle.load(p.stdout); p.wait()
    names = dict(enumerate(a[0].name if hasattr(a[0], "name") else a[0] for n, a, kw in j["setup"] if n == "register"))
    t0 = max(x[0] for x in j["inputs"] if x[1] == "open")
    for s in j["steps"]:
        if s[3] > t0 + 2e9 and s[2] in (0, len(s[1])): pts[names[s[0]]].append((len(s[1]), (s[4] - s[3]) / 1e6))
T = {}
for name, P in pts.items():
    r, t = np.array(P).T
    big = r >= 96; b, a = np.linalg.lstsq(np.c_[r[big], np.ones(big.sum())], t[big], rcond=None)[0]
    med = {int(x): float(np.median(t[r == x])) for x in np.unique(r) if (r == x).sum() >= 5}
    T[name] = (med, a, b); print(f"{name}: rows seen up to {int(r.max())}; above 96 rows t = {a:.2f} + {b*1e3:.1f} us/row")
def t(name, B):
    med, a, b = T[name]; B = max(1, int(round(B)))
    near = [x for x in med if abs(x - B) <= max(2, B // 20)]
    if near and B <= 160: return float(np.mean([med[x] for x in near]))
    top = max(med); return med[top] + max(b, 0.0) * (B - top)
def busy(N, k): return sum(k[s] * t(s, N / k[s]) for s in T)
K = {"per-request (arrival-greedy)": dict(moshi=4.7, mimi_enc=4.7, mimi_dec=4.7), "scheduler-aligned (arrival-hold)": dict(moshi=2.49, mimi_enc=2.57, mimi_dec=2.5), "beat (k=1)": dict(moshi=1, mimi_enc=1, mimi_dec=1)}
for v, k in K.items():
    for budget in (70, 75):
        cap = max([N for N in range(1, 400) if busy(N, k) <= budget], default=0)
        print(f"{v:34s} budget {budget} ms: capacity {cap}; busy at 160 = {busy(160, k):.1f} ms")
print("per-request busy at 8/16/24/32:", [round(busy(n, K["per-request (arrival-greedy)"]),1) for n in (8,16,24,32)])
print("check vs anatomy: beat busy at 153 rows =", round(busy(153, K['beat (k=1)']), 1), "measured 50.9; arrival-hold at 96.5 rows =", round(busy(96.5, K['scheduler-aligned (arrival-hold)']), 1), "measured 74.9")

#!/usr/bin/env python3
"""time_assign.py -- round-2 revision: computation time of the RCU assignment rule (one interval).

Times rcu_assign.assign() on synthetic positions shaped like the archived scenario (a platoon on a
straight road, gaps of 60-140 m, the first half safety vehicles), single process, plain NumPy, as the
timing of one actor decision in Section 7.11 was measured. Prints median and 99th percentile in ms.

  OMP_NUM_THREADS=1 python3 r2/time_assign.py
"""
import os, sys, time, pathlib
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
from rcu_assign import assign


def platoon(N, rng):
    gaps = rng.uniform(60.0, 140.0, size=N)          # metres between consecutive vehicles
    x = np.cumsum(gaps); y = rng.choice([0.0, 3.5], size=N)
    return np.stack([x, y], axis=1)


def main(reps=2000):
    rng = np.random.default_rng(0)
    for N, M in ((4, 5), (10, 5), (10, 7), (20, 5)):
        vc = np.array([0] * (N // 2) + [1] * (N - N // 2))
        prev = None; t = []
        for _ in range(reps):
            P = platoon(N, rng)
            t0 = time.perf_counter(); prev = assign(P, vc, M, prev=prev); t.append(time.perf_counter() - t0)
        t = np.array(t) * 1e3
        print(f"N = {N:2d}, M = {M}: median {np.median(t):.2f} ms   99th percentile {np.percentile(t, 99):.2f} ms   "
              f"({np.median(t) / 100 * 100:.1f}% / {np.percentile(t, 99) / 100 * 100:.1f}% of the 100 ms interval)")


if __name__ == "__main__":
    main()

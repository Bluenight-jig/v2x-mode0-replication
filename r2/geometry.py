"""geometry.py -- round-2 revision: the platoon geometry of each traffic kind (Section 7.10) and how often
the RCU's assignment changes (Section 7.9).

Mobility does not depend on the policy, so one N = 10 run per traffic kind gives the
geometry of all 100 realizations of that kind. Positions are projected onto the road axis
(the principal axis of all positions); intervals 40 onward (the common window).

  span        distance between the first and the last agent, per interval
  centroid    |mean position of the safety agents - mean position of the M1 agents|, per interval
  sd          standard deviation over all intervals of all episodes

Assignment changes: the share of intervals (40 onward) in which the RCU rule with fresh positions
gives at least one vehicle a different subchannel from the previous interval, at N = 10, M = 5,
over all five seeds -- the reason stale positions and lost advisories can matter more under
random arrivals than on the archived traffic (Section 7.9).

Usage:  python3 r2/geometry.py            (reads results/r2/*.npz written by r2_eval.py)
Record: { echo "# python3 r2/geometry.py -- <machine>, <date>"; python3 r2/geometry.py; } > results/r2/GEOMETRY.txt
"""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R2 = ROOT / "results" / "r2"
W0 = 40
RUNS = [("archived", "SB_fresh_default_N10_M5_seed1"),
        ("seeded", "SA_seeded_SBSPS_rsrp80w40_N10_seed1"),
        ("random arrivals", "SA_poisson_SBSPS_rsrp80w40_N10_seed1")]
CHANGES = [("archived", "SB_fresh_default_N10_M5_seed{k}"),
           ("random arrivals", "SB_fresh_poisson_N10_M5_seed{k}")]


def geometry(f):
    d = np.load(f)
    P, c, L = d["pos"].astype(float), d["classes"], d["lengths"]
    q = np.concatenate([P[e, W0:L[e]].reshape(-1, 2) for e in range(len(L))])
    u = np.linalg.svd(q - q.mean(0), full_matrices=False)[2][0]          # road axis
    span, gap = [], []
    for e in range(len(L)):
        x = P[e, W0:L[e]] @ u                                              # (T, N)
        span.append(x.max(1) - x.min(1))
        gap.append(np.abs(x[:, c == 0].mean(1) - x[:, c == 1].mean(1)))
    span, gap = np.concatenate(span), np.concatenate(gap)
    return len(L), span.mean(), span.std(ddof=1), gap.mean(), gap.std(ddof=1)


def change_rate(files):
    """Share of consecutive interval pairs (both >= W0) in which any vehicle's subchannel changes."""
    changed = total = 0
    for f in files:
        d = np.load(f)
        S, L = d["subch"], d["lengths"]
        for e in range(len(L)):
            s = S[e, W0:L[e]]
            diff = (s[1:] != s[:-1]).any(axis=1)
            changed += int(diff.sum()); total += diff.size
    return changed, total


def main():
    print(f"Platoon geometry, N = 10, intervals >= {W0}\n")
    print(f"{'traffic':16s} {'episodes':>8s} {'span (m)':>9s} {'sd':>6s} {'centroid gap (m)':>17s} {'sd':>6s}")
    for name, label in RUNS:
        f = R2 / f"{label}.npz"
        if not f.exists():
            print(f"{name:16s} missing: {f}")
            continue
        n, s, ssd, g, gsd = geometry(f)
        print(f"{name:16s} {n:8d} {s:9.0f} {ssd:6.0f} {g:17.0f} {gsd:6.0f}")

    print(f"\nRCU assignment changes, fresh positions, N = 10, M = 5, seeds 1-5, intervals >= {W0}\n")
    print(f"{'traffic':16s} {'changed':>8s} {'of':>7s} {'share':>7s}")
    for name, pattern in CHANGES:
        files = [R2 / (pattern.format(k=k) + ".npz") for k in range(1, 6)]
        missing = [f for f in files if not f.exists()]
        if missing:
            print(f"{name:16s} missing: {', '.join(str(f) for f in missing)}")
            continue
        c, t = change_rate(files)
        print(f"{name:16s} {c:8d} {t:7d} {100.0 * c / t:6.1f}%")


if __name__ == "__main__":
    main()

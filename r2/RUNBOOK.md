# Round-2 revision — evaluation-only experiments S-A and S-B (record)

**Manuscript:** VEHCOM-D-26-00991, second revision (December 2026). Sections 7.9 and 7.10, Tables VII and VIII, Fig. 8.
**Scope:** evaluation only. Nothing was trained. No archived file was changed; everything new is in `r2/`, one new route file, and the outputs listed in `r2/EVAL_REGISTER.csv`.
**Written** 26 Nov 2026 as the working plan; **turned into this record** for release v2.1.0. Sections 3–6 were fixed before the formal runs; Section 7 (pilot) and Section 9 (follow-up) say when they were added.

---

## 1. What the two experiments answer

| Experiment | Question | Reviewer items |
|---|---|---|
| **S-A** Unseen traffic realizations | Do the archived Mode 0c policies, and SB-SPS, keep their delivery when the traffic differs from the single realization every archived episode replayed? | R2-2b (same realization in training and evaluation); within-zone generalization (R1-c1 in round 1) |
| **S-B** Online RCU assignment | What does an RCU that assigns subchannels **at run time** from vehicle positions deliver — with no learning at all — and how do stale positions, lost advisories, non-compliant vehicles and an RCU outage change that? | R5-2c, R5-2d (online assistance isolated from training-time information), R5-6d (a deterministic allocation baseline), R5-7c (failure and recovery), R2-1a (sub-zone allocation, within one zone) |

## 2. Files

| File | What it is |
|---|---|
| `r2/envs_r2.py` | `V2XEnvR2`: the archived `V2XEnv` plus one change — SUMO is started with a per-episode seed (and, for `poisson`, a random-arrival route file). Everything else is inherited |
| `r2/rcu_assign.py` | The RCU's assignment rule and the imperfection variants (Section 3) |
| `r2/r2_eval.py` | `sa`, `sb` and `report`. Uses the archived `stage4b_eval.compute_metrics` unchanged; writes only to `results/r2/` |
| `r2/run_grid.sh`, `r2/run_extra.sh` | The formal grid (120 jobs) and the follow-up (15 jobs); resumable |
| `r2/make_r2_figures.py` | Fig. 8, Tables VII and VIII, and the caption of Fig. 8 |
| `r2/geometry.py` | Platoon geometry per traffic kind (Section 7.10) and how often the RCU's assignment changes (Section 7.9) |
| `r2/time_assign.py` | Computation time of the assignment rule (Section 7.9) |
| `r2/EVAL_REGISTER.csv` | One row per evaluation (137): role, settings, result files, log, where it is reported |
| `scenarios/highway/highway_poisson.rou.xml` | Same vehicle type and mean rate as the archived route file (1200 veh/h), random departures (probability 1/3 per second) |

No new Python package is needed.

## 3. Definitions

### S-A traffic

- `default` — SUMO's built-in seed: the archived realization. **Control.** Checked: SUMO's default run is identical to `--seed 23423`.
- `seeded` — archived route file; SUMO seed = 10000 + episode. SUMO's random driver behaviour differs per episode: the speed fluctuations of the Krauss model (σ stays 0.5) and, with them, the lane changes. Departures stay at the fixed 3 s headway.
- `poisson` — random departures at the same mean rate; SUMO seed = 10000 + episode. Gaps and driving both differ per episode.

Every policy sees the **same 100 unseen realizations** (seeds 10000–10099), so schemes are compared on paired traffic.

### S-B rule (frozen before the formal runs)

Each interval, the RCU predicts every vehicle's delivery from the positions it holds and the channel **statistics** of Section 6.4:
- nearest-vehicle receivers;
- TR 37.885 LOS path loss at 23 dBm, without shadowing;
- noise −114 dBm;
- Rayleigh fading, decoded at the link curve's 50% point (1.5 dB).

It cannot know the realized fading. It places vehicles greedily, safety first, then improves single placements until nothing changes. Candidate subchannels are compared lexicographically:

1. the worst predicted safety delivery;
2. the total predicted safety delivery;
3. the total predicted M1 delivery.

Differences below 0.005 in (1) and (2) count as ties, the minimum meaningful difference of the Section 6.7 rule. Power is fixed at 23 dBm (Arm S showed learned power adds nothing). No partition is configured: where spectrum is spare, the rule keeps safety subchannels clear by itself.

### S-B imperfections (critical load, N = 10, M = 5)

- `--stale K`: positions K intervals old (K = 1, 5, 10, i.e. 0.1–1 s), on top of the one interval by which every RCU decision already lags the PHY.
- `--loss p`: each vehicle misses the advisory with probability p per interval and keeps its last subchannel (p = 0.1, 0.3).
- `--noncomp q`: round(qN) vehicles, drawn per episode, run SB-SPS and ignore the RCU. The RCU hears their reservations and treats them as fixed (q = 0.2, 0.5).
- `--outage 100`: the RCU fails at interval 100. Every vehicle falls back to SB-SPS from the subchannel it holds; the result is reported before and after the failure.

**History, disclosed in Section 6.7.** The rule was fixed after a single-seed, 20-episode pilot on default traffic (Section 7 below), which removed two defects of earlier drafts:
- a weighted cost did not keep safety subchannels clear where spectrum was spare;
- ranking by total safety alone piled every M1 vehicle onto one safety vehicle's subchannel.

The frozen rule is the one above. Every reported number comes from the formal runs (Sections 5 and 9), none from the pilot.

## 4. How the runs were made (archive machine)

```bash
bash r2/run_grid.sh list            # 120 jobs
# control, 2 jobs, run by hand: must match Stage 4b within sampling noise
python3 r2/r2_eval.py sa --label A_mode0c_N10_seed1_gaefix_g05_ent01 --traffic default --port 9406
python3 r2/r2_eval.py sa --sbsps --N 10 --seed 1 --traffic default --port 9416
# smoke test of the whole grid (2 episodes each), then the formal run
bash r2/run_grid.sh run 5 9500 2
bash r2/run_grid.sh run 5 9500 100   # resumable: finished jobs are skipped
bash r2/run_extra.sh run 5 9800      # the follow-up of Section 9, after the grid was read
```

The smoke-test outputs were removed before the formal run (the runner skips a job only when its episode count is 100). The two control runs printed to the terminal; their console output is `results/r2/CONTROL_console.txt`. Every other job has its log in `logs/r2/<label>.log`.

Actual time on the archive machine (AMD Ryzen 5 5600X, five jobs in parallel): about 3.5 h for the 120-job grid, and about 9 min per follow-up job. Ports: job i uses BASE + 10i. On WSL2, choose a base outside Windows' excluded ranges (`netsh interface ipv4 show excludedportrange protocol=tcp`). After a crash, stop any orphaned bridge by PID.

## 5. Grid

| Block | Jobs |
|---|---|
| S-A: Mode 0c (N = 4, N = 10) and SB-SPS (N = 4, N = 10), seeds 1–5, traffic `seeded` and `poisson` | 40 |
| S-B fresh: (N, M) = (4, 5), (10, 5), (10, 7), (20, 5); seeds 1–5 | 20 |
| S-B fresh, `poisson` traffic: (10, 5), (10, 7) | 10 |
| New SB-SPS comparators where none is archived: (10, 7) and (20, 5) | 10 |
| S-B imperfections at (10, 5): stale ×3, loss ×2, non-compliance ×2, outage ×1 | 40 |
| Optional S-A: Mode 0b, M = 7 shared pool, M = 7 partition, `poisson` (commented out in the script) | not run |

With the 2 control runs and the 15 follow-up jobs of Section 9, the release holds 137 evaluations (`r2/EVAL_REGISTER.csv`).

## 6. How results were read (fixed before the formal runs)

- All comparisons use the **common window** (intervals ≥ 40), means with two-sided 95% t-intervals over seeds. They use the rule of Section 6.7: safety delivery first (non-overlapping intervals and a difference ≥ 0.005); M1 only on a safety tie (floor 0.01).
- Requirement verdicts (PDR ≥ 0.95, mean and WIRC) are judged on the interval: meets, straddles or short.
- **S-A.** For each scheme, the unseen-traffic interval is compared with the same seeds' archived interval. Mode 0c is compared with SB-SPS on the same unseen traffic.
- **S-B.** The RCU rule is compared with the archived Mode 0c and SB-SPS, or the new SB-SPS comparators, at each operating point. Each imperfection is compared with `fresh`, and the outage before and after the failure.
- Everything is reported, whichever way it falls: what the manuscript does not tabulate is in `results/r2/REPORT.txt`.

## 7. Pilot in a separate environment — not reported; kept because the rule was fixed after it

These runs used the archived bridge source of v2.0.1 (SHA-256 e12711e7…; later edits to it change comments only), SUMO 1.27.1, CPU PyTorch 2.9.1, Python 3.13. Each is one seed and 20 episodes, common window. Re-evaluating the archived Mode 0c and SB-SPS headline seeds there reproduced Stage 4b within sampling noise:
- Mode 0c: 0.9400 against 0.9405;
- SB-SPS: 0.890 against 0.892.

| Cell | Safety | WIRC | M1 |
|---|---|---|---|
| S-B fresh, N = 10, M = 5 | 0.993 | 0.968 | 0.663 |
| S-B fresh, N = 10, M = 7 | 0.998 | 1.000 | 0.928 |
| S-B fresh, N = 20, M = 5 | 0.918 | 0.782 | 0.305 |
| SB-SPS, N = 20, M = 5 | 0.824 | 0.649 | 0.890 |
| S-B fresh, poisson, N = 10, M = 5 | 0.981 | 0.904 | 0.619 |
| S-B stale 10, N = 10, M = 5 | 0.994 | 0.975 | 0.662 |
| S-A seeded: Mode 0c / SB-SPS, N = 10 | 0.934 / 0.909 | 0.752 / 0.681 | 0.935 / 0.915 |
| S-A poisson: Mode 0c / SB-SPS, N = 10 | 0.899 / 0.870 | 0.719 / 0.662 | 0.946 / 0.933 |

What the pilot suggested before the formal runs, which then confirmed or refuted it:
1. The safety-first RCU rule may meet the requirement at the critical load, which no first-revision scheme did, at a large M1 cost. The learned policies, under a weighted reward, chose the opposite trade.
2. With spare spectrum it may keep safety near 1 without the partition's M1 cost.
3. Mode 0c's margin over SB-SPS may shrink on unseen traffic. Separation of the safety vehicles carries over (within-class 0.000), but pairing quality degrades.

## 8. Idealizations of S-B (listed in Section 7.11)

- Exact positions at the RCU (the stale variants test age, not sensing error).
- Known channel statistics.
- No signaling cost, and advisories delivered unless `--loss`.
- Compliance unless `--noncomp`; with `--noncomp`, the RCU knows each non-compliant vehicle's current reservation, including at the moment it reselects.
- Delivery scored at the nearest agent, as everywhere in the paper.

## 9. Follow-up after the formal grid (added 27 Nov 2026; post hoc)

**Why.** In the formal grid, stale positions and lost advisories changed nothing measurable on the archived traffic. A diagnostic from the pilot showed why: there the assignment rarely changes, so the test could not show an effect, while under random arrivals it changes much more often. The formal runs measure 1.3% of intervals on the archived traffic against 20.6% under random arrivals (`r2/geometry.py`). This follow-up was decided after seeing the grid results, and it is reported as such (Section 6.7).

**Jobs.** `bash r2/run_extra.sh` ran 15 jobs at N = 10, M = 5 under random arrivals, five seeds each: stale 5, stale 10, and loss 0.3. They were read with the rule of Section 6.7, against fresh positions on the same traffic and against the S-A runs on the same realizations. `python3 r2/r2_eval.py report` prints those same-traffic comparators.

**Results** (common window; 95% t-intervals over 5 seeds):

| Variant | Safety | WIRC | M1 | Verdict vs fresh |
|---|---|---|---|---|
| fresh | 0.9863 [0.9858, 0.9868] | 0.9218 [0.9200, 0.9236] | 0.6518 | — |
| stale 5 | 0.9860 [0.9857, 0.9864] | 0.9195 [0.9162, 0.9229] | 0.6517 | tie |
| stale 10 | 0.9858 [0.9853, 0.9862] | 0.9204 [0.9177, 0.9232] | 0.6511 | tie |
| loss 0.3 | 0.9772 [0.9766, 0.9777] | 0.8746 [0.8708, 0.8784] | 0.6542 | loses (−0.009; WIRC −0.047) |

Loss 0.3 still meets 0.95 on the mean. It wins on safety against Mode 0c (0.8861) and SB-SPS (0.8885) on the same traffic.

**Timing.** `OMP_NUM_THREADS=1 python3 r2/time_assign.py` on the archive machine (AMD Ryzen 5 5600X, one thread). Output: `results/r2/TIMING.txt`.

| N, M | Median | 99th percentile |
|---|---|---|
| 4, 5 | 0.72 ms | 1.11 ms |
| 10, 5 | 2.61 ms | 4.36 ms |
| 10, 7 | 2.46 ms | 3.95 ms |
| 20, 5 | 5.70 ms | 20.46 ms |

**Geometry and assignment changes.** `python3 r2/geometry.py` reads the formal runs from `results/r2/*.npz` and prints the platoon span and the safety–M1 centroid gap per traffic kind (Section 7.10), and the share of intervals in which the RCU's assignment changes (Section 7.9). Output: `results/r2/GEOMETRY.txt`. The values in the manuscript come from this script; the pilot values of Section 7 above do not.

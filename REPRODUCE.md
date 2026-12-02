# Reproducing the manuscript's results

Figure and table numbers are those of the second revision (release v2.1.0). The file names keep their internal labels.

## Figures, tables and reports (seconds, no simulation)

| Paper item (file) | Command | Reads |
|---|---|---|
| Every interval and requirement verdict of Sections 7.2–7.8 | `python3 stage4a_v2.py` | `results/_*.json`, `logs/*.log`, `results/stage4b/_*.json` |
| Fig. 4 — the capability ladder (`fig7B_ladder`) | `python3 make_figures.py` | `results/_ci_summary_v2.json` |
| Fig. 5 — separation against class-group size (`fig7A_separation`) | `python3 make_figures.py` | `results/_ci_summary_v2.json` |
| Fig. 6 — the safety-priority partition (`fig7C_partition`) | `python3 make_figures.py` | `results/_ci_summary_v2.json` |
| Fig. 7 — information age (`fig7D_aoi`) | `python3 make_figures.py` | `results/_ci_summary_v2.json` |
| Table IV — requirement verdicts (`T_requirement`) | `python3 make_figures.py` | `results/_ci_summary_v2.json` |
| Table V — critic-input ablation and reward weight (`T1_critic`) | `python3 make_figures.py` | `results/_ci_summary_v2.json` |
| Table VI — Mode 0b by vehicle type (`T_mode0b`) | `python3 make_figures.py` | `results/_ci_summary_v2.json`, `results/stage4b/_A_mode0b_*.json` |
| Sections 7.9 and 7.10 — every round-2 configuration with its comparators, and the two control runs (`results/r2/REPORT.txt`) | `python3 r2/r2_eval.py report > results/r2/REPORT.txt` | `results/r2/_*.json`, `results/stage4b/_*.json` |
| Fig. 8 — run-time RCU assignment (`fig7E_rcu`) | `python3 r2/make_r2_figures.py` | `results/r2/_*.json`, `results/stage4b/_*.json` |
| Table VII — run-time RCU assignment (`T_rcu`) | `python3 r2/make_r2_figures.py` | as Fig. 8 |
| Table VIII — unseen traffic realizations (`T_unseen`) | `python3 r2/make_r2_figures.py` | as Fig. 8 |
| Section 7.10 platoon geometry and Section 7.9 assignment changes (`results/r2/GEOMETRY.txt`) | `python3 r2/geometry.py` | `results/r2/*.npz` |
| Section 7.9 computation time (`results/r2/TIMING.txt`) | `OMP_NUM_THREADS=1 python3 r2/time_assign.py` | nothing (machine-dependent) |

`make_figures.py` and `r2/make_r2_figures.py` also write the captions, as in the manuscript, to `figures/captions.md`
and `figures/captions_r2.md`. With the environment of the README, they regenerate the committed figures and tables
byte for byte. `REPORT.txt` and `GEOMETRY.txt` are regenerated exactly; `GEOMETRY.txt` and `TIMING.txt` carry a header
line naming the machine and date:

```bash
{ echo "# python3 r2/geometry.py -- <machine>, <date>"; python3 r2/geometry.py; } > results/r2/GEOMETRY.txt
```

## Per-vehicle evaluation (minutes per policy; needs SUMO and the ns-3 bridge)

`python3 stage4b_eval.py eval --label <label> --port <free port>` re-evaluates a saved policy (or SB-SPS) for 100
episodes, keeping every vehicle's delivery, subchannel and position at every interval, and checks the result against the
run's own logged evaluation. `python3 stage4b_eval.py report` summarises all evaluations.

## Round-2 evaluations (minutes per job; needs SUMO and the ns-3 bridge; nothing is trained)

`r2/EVAL_REGISTER.csv` lists every evaluation with its command line. One job, for example:

```bash
python3 r2/r2_eval.py sb --N 10 --M 5 --seed 1 --port 9426                     # RCU rule, archived traffic
python3 r2/r2_eval.py sa --label A_mode0c_N10_seed1_gaefix_g05_ent01 --traffic poisson --port 9406
```

The whole grid and the follow-up: `bash r2/run_grid.sh run 5 9500` (120 jobs, about 3.5 h with five in parallel) and
`bash r2/run_extra.sh run 5 9800` (15 jobs, about 9 min each). Both are resumable and rewrite `results/r2/REPORT.txt`
at the end. The unseen realizations are SUMO seeds 10000–10099, one per episode, the same for every scheme and seed
(`r2/envs_r2.py`); `default` traffic is SUMO's built-in seed, the archived realization. Job i uses port BASE + 10i.
`r2/RUNBOOK.md` records how the runs were made and read.

## Retraining any run (hours per run)

Each run's runner is listed in `RUN_REGISTER.csv`: `OMP_NUM_THREADS=1 python -u <runner>`. It writes
`results/_<label>.json` and, for per-vehicle architectures, `checkpoints/<label>_actors.pt`. Build the ns-3 bridge
from `ns3_bridge/` first. The 88 runs whose `role` is `reported` are the ones behind every result in Sections 7.2–7.8;
the round-2 evaluations of Sections 7.9 and 7.10 re-use their checkpoints and train nothing.

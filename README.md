# Mode 0 V2X — Reproducibility Package (v2.1.1)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20338167.svg)](https://doi.org/10.5281/zenodo.20338167)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Code, simulation environment, results and figures for:

> **Mode 0: Architecture, Risk Taxonomy, and Standardization Pathway for RCU-Assisted V2X Safety Communication**
> Dewei Jiang
> Preprint, 2026. Manuscript under review.

**v2.1.1 accompanies the second revision of the manuscript.** It adds the round-2 evaluations of Sections 7.9 and
7.10 (run-time assignment by the RCU, and traffic realizations not seen in training), which train nothing; every result
of Sections 7.2–7.8 is unchanged from v2.0.1 (see *What v2.1.0 adds*). v2.1.1 differs from v2.1.0 in one file only:
`results/r2/CONTROL_console.txt` now holds the console record of the two control runs (in v2.1.0 it was, by mistake,
a transcript of the steps that prepared the release). v2.0.0 and v2.0.1 accompanied the first revision.
Releases v1.0, v1.0.1 and v1.1 accompanied the original submission; they remain tagged for traceability, but **their
results are superseded** (see *Corrections*).

## What v2.1.0 adds

- **`r2/`** — the round-2 code: `envs_r2.py` (the archived environment with a per-episode SUMO seed, and a
  random-arrival route file, `scenarios/highway/highway_poisson.rou.xml`), `rcu_assign.py` (the RCU's assignment rule,
  with stale positions, lost advisories, non-compliant vehicles and an outage), `r2_eval.py` (evaluation and report),
  `run_grid.sh` and `run_extra.sh` (the 120-job grid and the 15-job follow-up), `make_r2_figures.py` (Fig. 8, Tables VII
  and VIII), `geometry.py` and `time_assign.py`. `r2/RUNBOOK.md` records how the runs were planned, made and read, and
  `r2/EVAL_REGISTER.csv` lists all 137 evaluations.
- **`results/r2/`** — for every evaluation, a summary (`_<label>.json`) and the per-interval arrays (`<label>.npz`:
  every vehicle's delivery probability, subchannel and position in every interval of 100 episodes; 73.6 MB in all);
  `REPORT.txt` (every configuration with its comparators, including the two control runs), `GEOMETRY.txt`,
  `TIMING.txt`, and `CONTROL_console.txt` (the console output of the two control runs, which were run by hand).
- **`logs/r2/`** — the log of every grid and follow-up job.
- **Corrected comments.** The comments in `ns3_bridge/v2x_bridge.cc` and the `stage4b_eval.py` docstring that
  misdescribed the delivery curve and the noise floor now match Section 6.4 (changed after v2.0.1; the computation is
  unchanged). Captions in `figures/` and `tables/` match the manuscript's.

## Corrections since v1.x

Two implementation defects were found during the revision. Every learning-based result has been regenerated.

1. **Incomplete fleet at episode start.** The environment's reset used a fixed warm-up of 60 steps; at the configured
   traffic flow not every vehicle had entered the road by then, so episodes could start with fewer vehicles than
   configured. The warm-up now runs until all N vehicles are present. This affected the results of the original
   submission.
2. **Advantages computed across vehicles.** The original trainers (`agents/mappo.py`, `agents/mappo_mode0c.py`)
   store each step's transitions interleaved by vehicle and computed GAE over that buffer as one time sequence, so a
   vehicle's advantages mixed in other vehicles' rewards and values. The fix is `agents/mappo_gaefix.py`: per-agent
   GAE, in subclasses that override only the advantage computation. The original files are deliberately unchanged,
   so that every earlier run stays reproducible from the code that produced it.

All 200 training runs are listed in `RUN_REGISTER.csv`, whose `role` column gives each run's place in the revised
manuscript: **88 reported** (every result in Section 7, all at the final settings and 5,000 episodes); 11 supplementary
(the same settings, not cited: five 3,000-episode runs of Mode 0c at N = 4, two extra seeds of Mode 0a with the
team-value critic at N = 4, and four runs of Mode 0a with a safety partition); 15 diagnostic (per-agent GAE at other
settings, used to choose the final ones); 85 superseded (defect 2); and 1 excluded (defect 1).

## What is in this release

| Path | Contents |
|---|---|
| `agents/`, `envs/` | Trainers and environments. Rebuild: `mappo_gaefix.py` (per-agent GAE), `mappo_critic_ablation.py` (local and agent-specific critics), `mappo_mode0b.py` (hybrid fleet), `envs/v2x_env_arms.py` (capability ablations) |
| `train_*.py` | The exact runner behind every run (see `RUN_REGISTER.csv`); `d*_generator.py` derived each rebuild batch's runners from earlier ones, changing only stated lines |
| `results/_*.json` | Every run's evaluation (100 episodes), and the SB-SPS baseline evaluations |
| `results/_ci_summary_v2.{csv,json}` | **Every interval the paper reports** (Stage 4a v2: two-sided 95% t-intervals across seeds) |
| `results/stage4b/` | Per-vehicle evaluation: information age, per-vehicle delivery, spatial reuse, Mode 0b by vehicle type |
| `logs/` | Training logs (coordination times are computed from them) |
| `checkpoints/` | Trained actors for every policy that Stage 4b re-evaluates |
| `figures/`, `tables/` | The manuscript's Section 7 figures (PDF, PNG) and tables (LaTeX): Figs. 4–8, Tables IV–VIII |
| `r2/`, `results/r2/`, `logs/r2/` | The round-2 evaluations (see *What v2.1.0 adds*) |

Not included: Stage 4b's per-interval arrays (about 190 MB), which `stage4b_eval.py` regenerates from the included checkpoints.
The round-2 per-interval arrays are included, because the geometry and assignment-change figures of Sections 7.9 and
7.10 are computed from them.

### SB-SPS result files

The SB-SPS baseline needs no training (`sbsps_eval.py`). Each evaluation writes a summary of 100 episodes,
`results/_SBSPS_<settings>_N<N>_seed<k>.json`, and a console log, `logs/SBSPS_<tag>_N<N>_seed<k>.log`. The settings are in the
file name: `rsrp<T>` is the starting RSRP threshold of −T dBm; `w<W>` is a warm-up of W intervals (no `w` means warm-up 0);
`c<C>` means the reselection counter was fixed at C instead of drawn from 5–15. Each JSON also records its own settings.

| Result files (`results/_SBSPS_…`) | Log tag (`logs/SBSPS_…`) | Seeds | Used for |
|---|---|---|---|
| `rsrp80w40_N{4,10}` | `w40` | 1–5 | The SB-SPS results of the paper (threshold −80 dBm, warm-up 40) |
| `rsrp80_N{4,10}` | `rsrp80` | 1–5 | Warm-up 0. Seed 1 is the warm-up sweep; seeds 1–2 are the −80 dBm point of the threshold sweep |
| `rsrp80w20_N{4,10}` | `w20` | 1–5 | Warm-up 20. Seed 1 is part of the warm-up sweep |
| `rsrp80w60_N{4,10}` | `w60` | 1 | Warm-up 60, part of the warm-up sweep |
| `rsrp75_N{4,10}`, `rsrp85_N{4,10}` | `th75`, `th85` | 1–2 | Threshold sweep (−75 and −85 dBm, warm-up 0) |
| `rsrp85w20_N{4,10}` | `th85w20` | 1 | Check at warm-up 20, compared with `rsrp80w20` seed 1 |
| `rsrp80w40c1_N{4,10}` | `c1` | 1–3 | Reselection counter fixed at 1, warm-up 40 |
| `rsrp80w40c5_N{4,10}` | `c5` | 1 | **Invalid. Do not use.** Reselection counter fixed at 5: every counter starts at zero, so a fixed counter makes all vehicles reselect on the same interval. Not used in the paper |

The `rsrp80` runs (warm-up 0) were made with an earlier version of `sbsps_eval.py` that had no `--warmup` option, so their
JSON files have no `warmup` field. The policy logic is the same, and the released script with its default settings
reproduces them.

## Reproducing the paper's numbers and figures

```bash
python3 stage4a_v2.py           # every interval of Sections 7.2-7.8 -> results/_ci_summary_v2.{csv,json}  (seconds)
python3 make_figures.py         # Figs. 4-7, Tables IV-VI -> figures/, tables/                           (seconds)
python3 r2/r2_eval.py report > results/r2/REPORT.txt   # Sections 7.9 and 7.10, from results/r2/_*.json (seconds)
python3 r2/make_r2_figures.py   # Fig. 8, Tables VII and VIII -> figures/, tables/                       (seconds)
python3 r2/geometry.py          # platoon geometry and assignment changes, from results/r2/*.npz         (seconds)
```

`REPRODUCE.md` maps each figure and table to its inputs, and explains how to re-evaluate a checkpoint or retrain any run.

## Method in brief

Standard MAPPO with per-agent GAE (λ = 0.95), discount γ = 0.5, entropy coefficient annealed 0.01 → 0.001, 5,000
training episodes, then 100 evaluation episodes. Actors: two hidden layers of 128 units; critics: two hidden layers of
256 units with LayerNorm after the first. Five seeds on the headline cells, three elsewhere; intervals are two-sided
95% t-intervals on the sample standard deviation; comparisons use a lexicographic rule (safety delivery first) fixed
before each batch.

## Environment used

| Component | Version |
|---|---|
| OS | Linux-6.18.33.2-microsoft-standard-WSL2-x86_64-with-glibc2.35 |
| Python | 3.10.21 |
| torch | 2.14.0+cu130 |
| numpy | 2.2.6 |
| matplotlib | 3.10.9 |
| zmq | 27.2.0 |
| GPU | NVIDIA GeForce RTX 3060 |
| SUMO | Eclipse SUMO sumo 1.27.1 |

Hardware: AMD Ryzen 5 5600X, NVIDIA RTX 3060 (12 GB), Ubuntu 22.04 under WSL2; five runs in parallel. Wall time per
5,000-episode run with five in parallel: about 13–14.5 h (Mode 0c, N = 10), 8.3 h (Mode 0a, N = 10), 7 h (Mode 0c, N = 4).
The round-2 evaluations ran on the same machine and environment, on the CPU (`r2_eval.py` hides the GPU), five in
parallel: about 3.5 h for the 120-job grid and about 9 min per follow-up job.

## Citation

Please cite the paper (manuscript under review) and this software through its concept DOI,
[10.5281/zenodo.20338167](https://doi.org/10.5281/zenodo.20338167), which always resolves to the latest version. See `CITATION.cff`.

## License

MIT — see `LICENSE`.

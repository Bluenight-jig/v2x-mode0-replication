Release v2.1.1 corrects one file of v2.1.0. `results/r2/CONTROL_console.txt`, which `r2/EVAL_REGISTER.csv` and
`r2/RUNBOOK.md` give as the log of the two control runs, now holds their console record; in v2.1.0 it was, by
mistake, a transcript of the steps that prepared the release. The README, `CITATION.cff` and `.zenodo.json` are
updated to 2.1.1. Nothing else changed: no code, result, figure or table, and no other log.

Release v2.1.0 accompanies the second revision of the manuscript. It adds the round-2 evaluations of Sections 7.9 and
7.10, which train nothing; the code that produced the results of Sections 7.2–7.8, and every one of those results, is
unchanged from v2.0.1.

- **New: `r2/`.** `envs_r2.py` (the archived environment with a per-episode SUMO seed; SUMO seeds 10000–10099 give the
  100 unseen realizations), `rcu_assign.py` (the RCU's run-time assignment rule and its imperfection variants),
  `r2_eval.py` (evaluation with the archived `stage4b_eval.compute_metrics`, and the report), `run_grid.sh` (120 jobs)
  and `run_extra.sh` (15 follow-up jobs, decided after the grid was read), `make_r2_figures.py` (Fig. 8, Tables VII and
  VIII), `geometry.py` (platoon geometry and how often the assignment changes), `time_assign.py` (computation time),
  `RUNBOOK.md` (the record of how the runs were planned, made and read) and `EVAL_REGISTER.csv` (all 137 evaluations:
  120 grid, 15 follow-up, 2 controls).
- **New: `scenarios/highway/highway_poisson.rou.xml`**, random arrivals at the archived mean rate. No archived file is
  used differently.
- **New: `results/r2/`.** A summary JSON and the per-interval arrays (`.npz`) of every evaluation; `REPORT.txt`, which
  also prints each control run next to the archived evaluation of the same policy and seed (Mode 0c 0.9422 against
  0.9409; SB-SPS 0.8907 against 0.8925); `GEOMETRY.txt`; `TIMING.txt`; `CONTROL_console.txt`. **New: `logs/r2/`**,
  one log per grid and follow-up job.
- **Captions.** `make_figures.py` writes the captions of Figs. 4–7 and Tables IV–VI as in the second revision (the
  figures and table values are unchanged; Table IV's last row is labelled "partition, pool 5").
- `README.md`, `REPRODUCE.md` (manuscript numbering for every figure and table), `docs/SCHEMA.md` (round-2 files),
  `CITATION.cff` and `.zenodo.json` updated to 2.1.0.
- `ns3_bridge/v2x_bridge.cc`: two header comments corrected (shadowing applies to the intended link only, as in
  Section 6.4; the compile instruction no longer names an old directory). The computation is unchanged.

Also in v2.1.0, committed after v2.0.1 (documentation and comments only; the code logic and every result unchanged):

- `README.md`: new section *SB-SPS result files* that maps the `_SBSPS_*` file names to the sweeps they belong to, and marks the two fixed-counter-5 runs (`rsrp80w40c5`) as invalid.
- Three comments corrected to match Section 6.4 of the revised manuscript: the `stage4b_eval.py` docstring (delivery probability is logistic in SINR, not piecewise linear); the noise-floor and BLER comments in `ns3_bridge/v2x_bridge.cc` and the channel-model line in `docs/ARCHITECTURE.md` (N0 = -114 dBm is thermal noise over 1 MHz without a receiver noise figure; the SINR-to-delivery curve is an assumed logistic approximation, not calibrated from TR 38.901 or TS 38.214).
- `ns3_bridge/v2x_bridge.cc`: the path-loss comments now cite TR 37.885 Table 6.2.1-1, as Section 6.4 does (the formula is unchanged).
- `docs/REPRODUCIBILITY.md`: a note at the top says it describes releases 1.x and their environment.
- `requirements.txt`: every pin now matches the environment that produced the release 2.x results (the README table): torch 2.14.0, numpy 2.2.6, gymnasium 1.3.0, traci and sumolib 1.27.1, pyzmq 27.2.0, tensorboard 2.21.0, matplotlib 3.10.9. The old pins were left over from releases 1.x. `torchvision`, which no script imports, is removed. With Python 3.10 and matplotlib 3.10.9, `python3 stage4a_v2.py` and `python3 make_figures.py` regenerate every committed interval, figure and table byte for byte.

Release v2.0.1 corrects documentation and one figure; the code and every result are unchanged from v2.0.

- `RUN_REGISTER.csv` gains a `role` column: 88 reported (every result in Section 7 of the revised manuscript), 11 supplementary,
  15 diagnostic, 85 superseded, 1 excluded. v2.0's era column wrongly implied that runs 111-200 were the reported set.
- `README.md` and `REPRODUCE.md`: the run-range sentences now point to the roles.
- `make_figures.py`: Fig. 4 (`fig7A_separation`) no longer labels the M = 3 point "capacity" (the cap there comes from the
  learner's placement, not from capacity); "within-pool" is now "within-class"; Table IV (`T_mode0b`) adds the fleet-level
  rows; captions match the manuscript; PDFs no longer embed a creation date.
- Version metadata updated to 2.0.1.

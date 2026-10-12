After v2.0.1 (documentation and comments only; no new release, and the code logic and every result are unchanged from v2.0.1)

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

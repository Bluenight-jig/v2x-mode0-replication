#!/usr/bin/env bash
# run_extra.sh -- round-2 follow-up to the S-B grid (added 27 Nov 2026, AFTER the grid was read).
#
# Why: in the default traffic the RCU's assignment changes in only about 1% of intervals, so the
# grid's stale-position and lost-advisory variants could not show an effect. Under random arrivals
# the assignment changes far more often (about 13% of vehicle-intervals in the pilot, which prompted
# these jobs; 20.6% of intervals in the formal runs, against 1.3% on the archived traffic -- see
# r2/geometry.py). These 15 jobs repeat the 5- and 10-interval staleness and the 0.3 loss under random
# arrivals, at the critical load, paired with the 'SB_fresh_poisson_N10_M5' runs (same 100
# realizations). They are reported as a post-hoc check (Sections 6.7 and 7.9).
#
#   bash r2/run_extra.sh list
#   bash r2/run_extra.sh run [PAR] [BASE_PORT]      # default 5 9800
#   OMP_NUM_THREADS=1 python3 r2/time_assign.py      # timing of the assignment rule, 1 minute
#
# Same rules as run_grid.sh: resumable, results in results/r2/, logs in logs/r2/.
set -u
cd "$(dirname "$0")/.."
mkdir -p logs/r2 results/r2

jobs() {
  for k in 1 2 3 4 5; do
    for s in 5 10; do echo "SB_stale${s}_poisson_N10_M5_seed${k}|sb --N 10 --M 5 --seed ${k} --stale ${s} --traffic poisson"; done
    echo "SB_loss0.3_poisson_N10_M5_seed${k}|sb --N 10 --M 5 --seed ${k} --loss 0.3 --traffic poisson"
  done
}

one() {
  local i=$1 line=$2 base=$3
  local label=${line%%|*} args=${line#*|}
  if [ -f "results/r2/_${label}.json" ]; then echo "skip  $label (done)"; return 0; fi
  local port=$(( base + 10 * i ))
  echo "start $label  port $port"
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -u r2/r2_eval.py $args --port $port --episodes 100 > "logs/r2/${label}.log" 2>&1 \
    && echo "done  $label" || echo "FAIL  $label  (see logs/r2/${label}.log)"
}
export -f one

case "${1:-list}" in
  list) jobs | nl -v0 | sed 's/|/   /'; echo "$(jobs | wc -l) jobs" ;;
  run)
    PAR=${2:-5}; BASE=${3:-9800}
    jobs | nl -v0 -w1 -s'	' | \
      xargs -P "$PAR" -d '\n' -I{} bash -c 'i=$(echo "{}" | cut -f1); l=$(echo "{}" | cut -f2-); one "$i" "$l" '"$BASE"
    python3 r2/r2_eval.py report > results/r2/REPORT.txt && echo "report: results/r2/REPORT.txt" ;;
  *) echo "usage: bash r2/run_extra.sh list | run [PAR] [BASE_PORT]" ;;
esac

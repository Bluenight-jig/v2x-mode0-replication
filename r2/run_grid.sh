#!/usr/bin/env bash
# run_grid.sh -- the round-2 evaluation grid (S-A and S-B). Evaluation only: nothing is trained.
#
#   bash r2/run_grid.sh list            # print the jobs, run nothing
#   bash r2/run_grid.sh run [PAR] [BASE_PORT] [EPISODES]
#        PAR        parallel evaluations (default 5)
#        BASE_PORT  first port; job i uses BASE_PORT + 10*i (default 9500)
#        EPISODES   per evaluation (default 100; use 2 for a smoke test)
#   bash r2/run_grid.sh only <regex> [PAR] [BASE_PORT] [EPISODES]   # run the matching jobs only
#
# Run from the repository root. Each job writes results/r2/<label>.npz, results/r2/_<label>.json and
# logs/r2/<label>.log; the jobs are listed in r2/EVAL_REGISTER.csv.
# A job whose result file already exists is skipped, so the grid can be resumed after a stop.
# After a crash, check for an orphaned bridge on the job's port and stop it by PID.
set -u
cd "$(dirname "$0")/.."
mkdir -p logs/r2 results/r2

jobs() {
  # ---- S-A: archived policies and SB-SPS on unseen traffic (primary: 40 jobs)
  for tr in seeded poisson; do
    for k in 1 2 3 4 5; do
      echo "SA_${tr}_A_mode0c_seed${k}_5000ep_gaefix_g05_ent01|sa --label A_mode0c_seed${k}_5000ep_gaefix_g05_ent01 --traffic ${tr}"
      echo "SA_${tr}_A_mode0c_N10_seed${k}_gaefix_g05_ent01|sa --label A_mode0c_N10_seed${k}_gaefix_g05_ent01 --traffic ${tr}"
      echo "SA_${tr}_SBSPS_rsrp80w40_N4_seed${k}|sa --sbsps --N 4 --seed ${k} --traffic ${tr}"
      echo "SA_${tr}_SBSPS_rsrp80w40_N10_seed${k}|sa --sbsps --N 10 --seed ${k} --traffic ${tr}"
    done
  done
  # ---- S-B: online RCU assignment, fresh, four operating points (20 jobs)
  for nm in "4 5" "10 5" "10 7" "20 5"; do
    set -- $nm
    for k in 1 2 3 4 5; do
      echo "SB_fresh_default_N$1_M$2_seed${k}|sb --N $1 --M $2 --seed ${k}"
    done
  done
  # ---- S-B under random arrivals (10 jobs)
  for nm in "10 5" "10 7"; do
    set -- $nm
    for k in 1 2 3 4 5; do
      echo "SB_fresh_poisson_N$1_M$2_seed${k}|sb --N $1 --M $2 --seed ${k} --traffic poisson"
    done
  done
  # ---- new SB-SPS comparators where none is archived (10 jobs)
  for k in 1 2 3 4 5; do
    echo "SA_default_SBSPS_rsrp80w40_N10_M7_seed${k}|sa --sbsps --N 10 --M 7 --seed ${k} --traffic default"
    echo "SA_default_SBSPS_rsrp80w40_N20_seed${k}|sa --sbsps --N 20 --seed ${k} --traffic default"
  done
  # ---- S-B imperfections at the critical load, N = 10, M = 5 (40 jobs)
  for k in 1 2 3 4 5; do
    for s in 1 5 10; do echo "SB_stale${s}_default_N10_M5_seed${k}|sb --N 10 --M 5 --seed ${k} --stale ${s}"; done
    for p in 0.1 0.3; do echo "SB_loss${p}_default_N10_M5_seed${k}|sb --N 10 --M 5 --seed ${k} --loss ${p}"; done
    for q in 0.2 0.5; do echo "SB_noncomp${q}_default_N10_M5_seed${k}|sb --N 10 --M 5 --seed ${k} --noncomp ${q}"; done
    echo "SB_outage100_default_N10_M5_seed${k}|sb --N 10 --M 5 --seed ${k} --outage 100"
  done
  # ---- optional, secondary S-A (9 jobs): not run for the manuscript; uncomment to include
  # for k in 1 2 3; do
  #   echo "SA_poisson_A_mode0b_N10_seed${k}_gaefix_g05_ent01|sa --label A_mode0b_N10_seed${k}_gaefix_g05_ent01 --traffic poisson"
  #   echo "SA_poisson_A_mode0c_N10_M7_seed${k}_gaefix_g05_ent01|sa --label A_mode0c_N10_M7_seed${k}_gaefix_g05_ent01 --traffic poisson"
  #   echo "SA_poisson_D_N10_M7_pool5_seed${k}_gaefix_g05_ent01|sa --label D_N10_M7_pool5_seed${k}_gaefix_g05_ent01 --traffic poisson"
  # done
}

one() {   # one <index> <label|args> <base_port> <episodes>
  local i=$1 line=$2 base=$3 eps=$4
  local label=${line%%|*} args=${line#*|}
  if [ -f "results/r2/_${label}.json" ] && [ "$eps" = "100" ]; then echo "skip  $label (done)"; return 0; fi
  local port=$(( base + 10 * i ))
  echo "start $label  port $port"
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -u r2/r2_eval.py $args --port $port --episodes $eps > "logs/r2/${label}.log" 2>&1 \
    && echo "done  $label" || echo "FAIL  $label  (see logs/r2/${label}.log)"
}
export -f one

case "${1:-list}" in
  list) jobs | nl -v0 | sed 's/|/   /'; echo "$(jobs | wc -l) jobs" ;;
  run|only)
    if [ "$1" = "only" ]; then FILTER=${2:?regex}; shift; else FILTER='.'; fi
    PAR=${2:-5}; BASE=${3:-9500}; EPS=${4:-100}
    jobs | grep -E "$FILTER" | nl -v0 -w1 -s'	' | \
      xargs -P "$PAR" -d '\n' -I{} bash -c 'i=$(echo "{}" | cut -f1); l=$(echo "{}" | cut -f2-); one "$i" "$l" '"$BASE"' '"$EPS"
    python3 r2/r2_eval.py report > results/r2/REPORT.txt && echo "report: results/r2/REPORT.txt" ;;
  *) echo "usage: bash r2/run_grid.sh list | run [PAR] [BASE_PORT] [EPISODES] | only <regex> [PAR] [BASE_PORT] [EPISODES]" ;;
esac

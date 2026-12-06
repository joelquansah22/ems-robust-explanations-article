#!/usr/bin/env bash
# Stage 6 driver: runs each step as consecutive jobs (exit 3 = job time used, rerun to resume).
# Stops the chain at the first step that fails or hits the hard stop (exit 4).
cd "$(dirname "$0")/.." || exit 1
PY=.venv/Scripts/python.exe
LOG=outputs/stage6/run_jobs.log
run_step () {
  local name="$1"; shift
  for j in 1 2 3; do
    echo "=== $name job $j start $(date +%H:%M:%S)" >> "$LOG"
    "$PY" -u "$@" > "outputs/stage6/run_${name}_job$j.log" 2>&1
    rc=$?
    echo "=== $name job $j exit $rc at $(date +%H:%M:%S)" >> "$LOG"
    [ $rc -eq 3 ] || return $rc
  done
  return 3
}
run_step md scripts/stage6_mean_demand.py || exit $?
run_step scen_peak scripts/stage6_scenarios.py --period weekday_peak || exit $?
run_step scen_night scripts/stage6_scenarios.py --period weekday_night || exit $?
run_step robust_peak scripts/stage6_robust.py --period weekday_peak || exit $?
run_step robust_night scripts/stage6_robust.py --period weekday_night || exit $?
run_step report scripts/stage6_report.py || exit $?
echo "=== ALL DONE $(date +%H:%M:%S)" >> "$LOG"

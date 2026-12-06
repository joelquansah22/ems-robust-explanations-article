#!/usr/bin/env bash
# Stage 6: add weekend_peak as the second main period (decision 2026-12-05).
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
run_step md2 scripts/stage6_mean_demand.py || exit $?
run_step scen_wkend_peak scripts/stage6_scenarios.py --period weekend_peak || exit $?
run_step robust_wkend_peak scripts/stage6_robust.py --period weekend_peak || exit $?
run_step report2 scripts/stage6_report.py || exit $?
echo "=== WEEKEND_PEAK CHAIN DONE $(date +%H:%M:%S)" >> "$LOG"

#!/usr/bin/env bash
# Stage 6 driver without the weekday_night scenario and robust steps (weekday_night main setting
# is saturated at rho 0.75: no marginal bases; decision pending, 2026-12-05).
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
run_step robust_peak scripts/stage6_robust.py --period weekday_peak || exit $?
run_step report scripts/stage6_report.py || exit $?
echo "=== PEAK CHAIN DONE $(date +%H:%M:%S)" >> "$LOG"

#!/usr/bin/env bash
# Local 30-minute watchdog for the period-retrain label/performance audit.
#
# This intentionally does not run VirusTotal refreshes or uploads. It reruns the
# offline audit, records whether any VT jobs are active, and exits quickly if a
# prior watchdog invocation is still running.
set -euo pipefail

LONG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-python3}"
LOG="$LONG_ROOT/data/period_retrain_overnight_watchdog.log"
LOCK="/tmp/period_retrain_overnight_watchdog.lock"
RUN_ID="${RUN_ID:-vtaug20260526T083000Z}"
PRIOR_RUN_ID="${PRIOR_RUN_ID:-vtaug20260522T120000Z}"
STALE_LOG_MINUTES="${STALE_LOG_MINUTES:-45}"

mkdir -p "$(dirname "$LOG")"

{
  if ! flock -n 9; then
    echo "SKIP $(date -u --iso-8601=seconds) prior watchdog still running"
    exit 0
  fi

  echo "START $(date -u --iso-8601=seconds) period_retrain_overnight_watchdog"
  echo "NO_VT_API=1"
  echo "RUN_ID=${RUN_ID} PRIOR_RUN_ID=${PRIOR_RUN_ID}"

  echo "active_vt_jobs:"
  ps -eo pid,ppid,stat,etime,cmd \
    | rg 'refresh_vt_jsonl|upload_missing_manifest|upload_readme_vt|run_fix_p23|run_fix_period' \
    || true

  echo "active_period_jobs:"
  ps -eo pid,ppid,stat,etime,cmd \
    | rg 'period_retrain|baseline_retrain|full_eval|main.py --evals|main.py --full-eval' \
    || true

  echo "current_rerun_status:"
  rg -n "FULL_EVAL_START|FULL_EVAL_DONE|PLOT_START|PLOT_DONE|AUDIT_START|END|FAILED" \
    "$LONG_ROOT/data/current_p12_to_p3_rerun_${RUN_ID}.log" 2>/dev/null | tail -40 || true

  full_eval_log="$LONG_ROOT/data/period_baseline_retrain_feval.log"
  if [[ -f "$full_eval_log" ]]; then
    now_s=$(date -u +%s)
    log_s=$(stat -c %Y "$full_eval_log")
    age_s=$((now_s - log_s))
    echo "full_eval_log_age_seconds=${age_s}"
    if (( age_s > STALE_LOG_MINUTES * 60 )); then
      echo "STALE_FULL_EVAL_LOG age_seconds=${age_s} threshold_minutes=${STALE_LOG_MINUTES}"
    fi
  fi

  if ps -eo pid,ppid,stat,etime,cmd \
    | rg 'run_period_baseline_retrain_feval\.sh|main\.py --full-eval' \
    | rg -v 'run_period_retrain_overnight_watchdog|rg run_period_baseline_retrain_feval|ps -eo' >/dev/null; then
    echo "SKIP_AUDIT_ACTIVE_FULL_EVAL $(date -u --iso-8601=seconds)"
    echo "END $(date -u --iso-8601=seconds) period_retrain_overnight_watchdog"
    exit 0
  fi

  timeout 25m "$PY" "$LONG_ROOT/audit_period_retrain_labels.py" \
    --run-id "$RUN_ID" \
    --prior-run-id "$PRIOR_RUN_ID"
  echo "END $(date -u --iso-8601=seconds) period_retrain_overnight_watchdog"
} 9>"$LOCK" >> "$LOG" 2>&1

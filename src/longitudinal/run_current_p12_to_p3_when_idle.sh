#!/usr/bin/env bash
# Queue a fresh p12_to_p3 retrain/eval using current P1+P2 local VT labels.
#
# This script performs no VirusTotal work. It exits if an existing system main.py
# eval/full-eval job is active; cron can retry it every 30 minutes.
set -euo pipefail

RUN_ID="${RUN_ID:-vtaug20260526T083000Z}"
PRIOR_RUN_ID="${PRIOR_RUN_ID:-vtaug20260522T120000Z}"
LONG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SYS_ROOT="$(cd "$LONG_ROOT/../system" && pwd)"
PY="${PY:-python3}"
LOG="$LONG_ROOT/data/current_p12_to_p3_rerun_${RUN_ID}.log"
LOCK="/tmp/current_p12_to_p3_rerun_${RUN_ID}.lock"
DONE="$LONG_ROOT/data/current_p12_to_p3_rerun_${RUN_ID}.done"
PLOT_PLAN="$LONG_ROOT/data/current_p12_to_p3_plot_plan_${RUN_ID}.json"

mkdir -p "$(dirname "$LOG")"

log() { echo "$*" | tee -a "$LOG"; }

on_error() {
  local line="$1"
  local code="$2"
  log "FAILED $(date -u --iso-8601=seconds) line=${line} exit=${code} RUN_ID=${RUN_ID}"
}

trap 'on_error "$LINENO" "$?"' ERR

has_active_main_job() {
  ps -eo pid,ppid,stat,etime,cmd \
    | rg 'main\.py --(evals|full-eval)' \
    | rg -v 'run_current_p12_to_p3_when_idle|rg main\.py|ps -eo' >/dev/null
}

{
  if ! flock -n 9; then
    echo "SKIP $(date -u --iso-8601=seconds) existing rerun lock for ${RUN_ID}"
    exit 0
  fi

  if [[ -f "$DONE" ]]; then
    log "SKIP_DONE $(date -u --iso-8601=seconds) current p12_to_p3 rerun already completed RUN_ID=${RUN_ID}"
    exit 0
  fi

  log "START $(date -u --iso-8601=seconds) current p12_to_p3 rerun RUN_ID=${RUN_ID}"
  log "NO_VT_API=1 train=P1+P2 eval=P3 prior_run=${PRIOR_RUN_ID}"

  if has_active_main_job; then
    log "BUSY $(date -u --iso-8601=seconds) active main.py eval/full-eval job detected; cron will retry"
    exit 0
  fi

  cd "$LONG_ROOT"
  log "BUILD_DATASET $(date -u --iso-8601=seconds) p12 current labels"
  "$PY" build_period_retrain_datasets.py \
    --run-id "$RUN_ID" \
    --train-key p12 \
    --prior-run-id "$PRIOR_RUN_ID" 2>&1 | tee -a "$LOG"

  log "PATCH_CONFIG $(date -u --iso-8601=seconds) p12"
  "$PY" patch_period_retrain_config.py \
    --run-id "$RUN_ID" \
    --train-keys p12 \
    --no-backup 2>&1 | tee -a "$LOG"

  cd "$SYS_ROOT"
  export WANDB_MODE=disabled
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
  log "TRAIN_START $(date -u --iso-8601=seconds) tag=period-retrain-run-${RUN_ID}-p3"
  "$PY" main.py --evals --embeddings --tags "period-retrain-run-${RUN_ID}-p3" >> "$LOG" 2>&1
  log "TRAIN_DONE $(date -u --iso-8601=seconds) tag=period-retrain-run-${RUN_ID}-p3"

  cd "$LONG_ROOT"
  log "FULL_EVAL_START $(date -u --iso-8601=seconds) P3"
  RUN_ID="$RUN_ID" TARGET_PERIODS=p3 FEAT_PHASE=all MAX_JOBS=1 FORCE_REGEN=0 \
    bash run_period_baseline_retrain_feval.sh 2>&1 | tee -a "$LOG"
  log "FULL_EVAL_DONE $(date -u --iso-8601=seconds) P3"

  log "PLOT_START $(date -u --iso-8601=seconds) P3 current retrain"
  RUN_ID="$RUN_ID" PRIOR_RUN_ID="$PRIOR_RUN_ID" PLOT_PLAN="$PLOT_PLAN" LONG_ROOT="$LONG_ROOT" "$PY" - <<'PY' 2>&1 | tee -a "$LOG"
import json
import os
from datetime import datetime, timezone
from pathlib import Path

long_root = Path(os.environ["LONG_ROOT"])
run_id = os.environ["RUN_ID"]
prior_run_id = os.environ["PRIOR_RUN_ID"]
plot_plan = Path(os.environ["PLOT_PLAN"])
base_plan = json.loads((long_root / "data" / "period_retrain_two_day_eval_plan.json").read_text())
base_plan["run_id"] = None
base_plan["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
base_plan["current_p12_to_p3_run_id"] = run_id
base_plan["prior_run_id_for_other_periods"] = prior_run_id
for item in base_plan.get("evals", []):
    if item.get("target_period") == "p3":
        item["train_periods"] = ["p1", "p2"]
        item["train_key"] = "p12"
        item["eval_name"] = f"CustomGitHubPhishingHA-ContentRepoStat-periodtrain-{run_id}-p12_to_p3"
        item["unique_tag"] = f"period-retrain-run-{run_id}-p3"
plot_plan.write_text(json.dumps(base_plan, indent=2, sort_keys=True) + "\n")
print(f"WROTE {plot_plan}")
PY
  PERIOD_RETRAIN_PLAN="$PLOT_PLAN" "$PY" plot_period_retrain_baseline_vs_retrain.py 2>&1 | tee -a "$LOG"
  log "PLOT_DONE $(date -u --iso-8601=seconds) P3 current retrain"

  log "AUDIT_START $(date -u --iso-8601=seconds)"
  "$PY" audit_period_retrain_labels.py --run-id "$RUN_ID" --prior-run-id "$PRIOR_RUN_ID" 2>&1 | tee -a "$LOG"
  touch "$DONE"
  log "END $(date -u --iso-8601=seconds) current p12_to_p3 rerun RUN_ID=${RUN_ID}"
} 9>"$LOCK"

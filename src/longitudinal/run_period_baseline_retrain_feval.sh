#!/usr/bin/env bash
# Baseline + period-retrain full-eval for p2/p3 on stride-14 days, then stride-7 fill days.
set -euo pipefail

LONG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SYS_ROOT="$(cd "$LONG_ROOT/../system" && pwd)"
PY="${PY:-python3}"
RUN_ID="${RUN_ID:-vtaug20260522T120000Z}"
TARGET_PERIODS="${TARGET_PERIODS:-p2,p3}"
FEAT_PHASE="${FEAT_PHASE:-all}"   # stride14 | fill7 | all
MAX_JOBS="${MAX_JOBS:-1}"
FORCE_REGEN="${FORCE_REGEN:-0}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
FULL_EVAL_JOB_TIMEOUT="${FULL_EVAL_JOB_TIMEOUT:-3h}"
LOG="${LONG_ROOT}/data/period_baseline_retrain_feval.log"

BASELINE_EVAL="CustomGitHubPhishingHA-ContentRepoStat1month"
BASELINE_TAG="1month-contentrepostat"

mkdir -p "$(dirname "$LOG")"
cd "$SYS_ROOT"
export WANDB_MODE=disabled
export CUDA_VISIBLE_DEVICES
export PERIOD_RETRAIN_RUN_ID="$RUN_ID"
export TARGET_PERIODS FEAT_PHASE FORCE_REGEN SYS_ROOT

log() { echo "$*" | tee -a "$LOG"; }

mapfile -t JOBS < <("$PY" - <<'PY'
import json
import os
from pathlib import Path

import pandas as pd

run_id = os.environ["PERIOD_RETRAIN_RUN_ID"]
target_periods = [p.strip() for p in os.environ["TARGET_PERIODS"].split(",") if p.strip()]
feat_phase = os.environ.get("FEAT_PHASE", "all")
force_regen = os.environ.get("FORCE_REGEN", "0") == "1"
sys_root = Path(os.environ["SYS_ROOT"])

periods = {
    "p2": {"start": "2025-10-25", "end": "2025-12-08"},
    "p3": {"start": "2025-12-09", "end": "2026-01-22"},
}
retrain = {
    "p2": {
        "eval_name": f"CustomGitHubPhishingHA-ContentRepoStat-periodtrain-{run_id}-p1_to_p2",
        "tag": f"period-retrain-run-{run_id}-p2",
    },
    "p3": {
        "eval_name": f"CustomGitHubPhishingHA-ContentRepoStat-periodtrain-{run_id}-p12_to_p3",
        "tag": f"period-retrain-run-{run_id}-p3",
    },
}
baseline = {
    "eval_name": "CustomGitHubPhishingHA-ContentRepoStat1month",
    "tag": "1month-contentrepostat",
}


def stride_days(start: str, end: str, stride: int) -> list[str]:
    start_ts = pd.Timestamp(start)
    return [
        d.strftime("%Y-%m-%d")
        for d in pd.date_range(start, end, freq="D")
        if (d - start_ts).days % stride == 0
    ]


def phase_days(start: str, end: str, phase: str) -> list[str]:
    d14 = stride_days(start, end, 14)
    if phase == "stride14":
        return d14
    if phase == "fill7":
        d7 = set(stride_days(start, end, 7))
        return sorted(d7 - set(d14))
    raise ValueError(f"unknown phase: {phase}")


phases: list[str]
if feat_phase == "all":
    phases = ["stride14", "fill7"]
elif feat_phase in {"stride14", "fill7"}:
    phases = [feat_phase]
else:
    raise SystemExit(f"invalid FEAT_PHASE={feat_phase}")

jobs: list[dict] = []
for period in target_periods:
    if period not in periods:
        raise SystemExit(f"unknown period: {period}")
    spec = periods[period]
    for phase in phases:
        for day in phase_days(spec["start"], spec["end"], phase):
            for model_type, cfg in (
                ("baseline", baseline),
                ("retrain", retrain[period]),
            ):
                eval_name = cfg["eval_name"]
                pred = sys_root / "output" / f"full_eval_{day}_{eval_name}_predictions.parquet"
                if pred.exists() and not force_regen:
                    continue
                jobs.append(
                    {
                        "phase": phase,
                        "period": period,
                        "model_type": model_type,
                        "day": day,
                        "eval_name": eval_name,
                        "tag": cfg["tag"],
                    }
                )

for job in jobs:
    print(json.dumps(job, sort_keys=True))
PY
)

log "START period baseline+retrain full-eval run_id=${RUN_ID} feat_phase=${FEAT_PHASE} periods=${TARGET_PERIODS} timeout=${FULL_EVAL_JOB_TIMEOUT} ts=$(date -u --iso-8601=seconds)"

if [ "${#JOBS[@]}" -eq 0 ]; then
  log "All requested full-eval days already exist."
  exit 0
fi

log "Jobs to run (${#JOBS[@]}):"
for job in "${JOBS[@]}"; do
  log "$job"
done

run_job() {
  local job="$1"
  local phase period model_type day eval_name tag
  phase=$("$PY" -c 'import json,sys; print(json.loads(sys.argv[1])["phase"])' "$job")
  period=$("$PY" -c 'import json,sys; print(json.loads(sys.argv[1])["period"])' "$job")
  model_type=$("$PY" -c 'import json,sys; print(json.loads(sys.argv[1])["model_type"])' "$job")
  day=$("$PY" -c 'import json,sys; print(json.loads(sys.argv[1])["day"])' "$job")
  eval_name=$("$PY" -c 'import json,sys; print(json.loads(sys.argv[1])["eval_name"])' "$job")
  tag=$("$PY" -c 'import json,sys; print(json.loads(sys.argv[1])["tag"])' "$job")
  local pred="${SYS_ROOT}/output/full_eval_${day}_${eval_name}_predictions.parquet"
  if [[ "$FORCE_REGEN" == "1" && -f "$pred" ]]; then
    rm -f "$pred"
  fi
  log "FULL_EVAL_START phase=${phase} period=${period} model=${model_type} date=${day} tag=${tag}"
  if timeout "$FULL_EVAL_JOB_TIMEOUT" "$PY" main.py --full-eval --start-date "$day" --end-date "$day" --tags "$tag" >> "$LOG" 2>&1; then
    log "FULL_EVAL_DONE phase=${phase} period=${period} model=${model_type} date=${day}"
  else
    log "FULL_EVAL_FAIL phase=${phase} period=${period} model=${model_type} date=${day}"
    return 1
  fi
}

export -f run_job log
export SYS_ROOT PY LOG FORCE_REGEN

active=0
fail=0
for job in "${JOBS[@]}"; do
  while [ "$active" -ge "$MAX_JOBS" ]; do
    if wait -n; then :; else fail=$((fail + 1)); fi
    active=$((active - 1))
  done
  run_job "$job" &
  active=$((active + 1))
done

while [ "$active" -gt 0 ]; do
  if wait -n; then :; else fail=$((fail + 1)); fi
  active=$((active - 1))
done

if [ "$fail" -gt 0 ]; then
  log "DONE with ${fail} failed job(s) ts=$(date -u --iso-8601=seconds)"
  exit 1
fi

log "DONE period baseline+retrain full-eval ts=$(date -u --iso-8601=seconds)"

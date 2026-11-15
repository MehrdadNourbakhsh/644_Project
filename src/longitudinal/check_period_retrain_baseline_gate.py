#!/usr/bin/env python3
"""Fail if period-retrain full-eval PR drops materially vs ContentRepoStat1month baseline."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

LONG_ROOT = Path(__file__).resolve().parent
SYS_ROOT = LONG_ROOT.parent / "system"
OUT_ROOT = SYS_ROOT / "output"
BASELINE_EVAL = "CustomGitHubPhishingHA-ContentRepoStat1month"
THRESHOLD = 5
VT_KINDS = ["readme_vt", "release_manifest_vt", "release_ch_vt"]
BENIGN_EVIDENCE_KINDS = {"release_manifest_vt", "release_ch_vt"}
MAX_RECALL_DROP = 0.10
MAX_PRECISION_DROP = 0.10

PERIODS = {
    "p2": {"suffix": "1025_1208", "start": "2025-10-25", "end": "2025-12-08"},
    "p3": {"suffix": "1209_0122", "start": "2025-12-09", "end": "2026-01-22"},
    "p4": {"suffix": "0123_0228", "start": "2026-01-23", "end": "2026-02-28"},
}


def _label_frame(period: str) -> pd.DataFrame:
    suffix = PERIODS[period]["suffix"]
    scores: dict[str, int] = {}
    evidence_kinds: dict[str, set[str]] = {}
    for kind in VT_KINDS:
        path = LONG_ROOT / "data" / f"stratified_5000_zip_{period}_{suffix}_{kind}.jsonl"
        with path.open() as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                score = row.get("vt_malicious", row.get("malicious"))
                try:
                    score = int(score)
                except (TypeError, ValueError):
                    continue
                if score < 0:
                    continue
                repos = [row["repo_name"]] if row.get("repo_name") else row.get("repo_names")
                if not isinstance(repos, list):
                    repos = []
                for repo in repos:
                    scores[repo] = max(scores.get(repo, 0), score)
                    evidence_kinds.setdefault(repo, set()).add(kind)
    cache = LONG_ROOT / "data" / "octowatch_pr_first_seen_cache" / f"{period}_5000_github_first_seen.parquet"
    fs = pd.read_parquet(cache)
    first_seen = pd.to_datetime(fs.get("ch_github_first_seen_at"), errors="coerce", utc=True).fillna(
        pd.to_datetime(fs.get("first_seen"), errors="coerce", utc=True)
    )
    spec = PERIODS[period]
    rows = []
    for repo, score in scores.items():
        actual_positive = score >= THRESHOLD
        if not actual_positive and not (evidence_kinds.get(repo, set()) & BENIGN_EVIDENCE_KINDS):
            continue
        ts = dict(zip(fs["repo_name"], first_seen)).get(repo)
        if ts is None or pd.isna(ts):
            continue
        day = ts.date().isoformat()
        if day < spec["start"] or day > spec["end"]:
            continue
        rows.append({"repo_name": repo, "actual_positive": actual_positive})
    return pd.DataFrame(rows)


def day_metrics(period: str, day: str, eval_name: str) -> dict | None:
    pred_path = OUT_ROOT / f"full_eval_{day}_{eval_name}_predictions.parquet"
    if not pred_path.exists():
        return None
    pred = pd.read_parquet(pred_path)
    labels = _label_frame(period)
    merged = pred.merge(labels, on="repo_name", how="inner").drop_duplicates("repo_name")
    if merged.empty:
        return {"precision": math.nan, "recall": math.nan, "n": 0}
    model = merged["predicted_label"].astype(int) == 1
    actual = merged["actual_positive"].astype(bool)
    tp = int((model & actual).sum())
    pred_pos = int(model.sum())
    actual_pos = int(actual.sum())
    return {
        "precision": tp / pred_pos if pred_pos else math.nan,
        "recall": tp / actual_pos if actual_pos else math.nan,
        "n": int(len(merged)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    failures = []
    rows = []
    missing_days = []
    for item in plan["evals"]:
        period = item["target_period"]
        retrain_eval = item["eval_name"]
        for day_info in item["selected_days"]:
            day = day_info["date"]
            base = day_metrics(period, day, BASELINE_EVAL)
            retrain = day_metrics(period, day, retrain_eval)
            if base is None or retrain is None:
                missing_days.append(f"{period} {day}")
                continue
            row = {
                "period": period,
                "day": day,
                "baseline_precision": base["precision"],
                "baseline_recall": base["recall"],
                "retrain_precision": retrain["precision"],
                "retrain_recall": retrain["recall"],
                "n": retrain["n"],
            }
            rows.append(row)
            for metric, max_drop in [("recall", MAX_RECALL_DROP), ("precision", MAX_PRECISION_DROP)]:
                b = base[metric]
                r = retrain[metric]
                if pd.isna(b) or pd.isna(r):
                    continue
                if b > 0 and (b - r) / b > max_drop:
                    failures.append(
                        f"{period} {day} {metric}: baseline={b:.3f} retrain={r:.3f} drop={(b-r)/b:.1%}"
                    )
    if missing_days:
        failures.append("missing retrain/full-eval days: " + ", ".join(missing_days))
    out = LONG_ROOT / "data" / f"period_retrain_baseline_gate_{args.run_id}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("WROTE", out)
    if failures:
        print("BASELINE_GATE_FAILED")
        for f in failures:
            print(" ", f)
        sys.exit(1)
    print("BASELINE_GATE_OK")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Offline audit for period retrain labels and baseline/retrain metric shifts.

This script deliberately does not call VirusTotal. It only reads local VT JSONL,
backup JSONL, prediction parquet, and training report files.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

LONG_ROOT = Path(__file__).resolve().parent
SYS_ROOT = LONG_ROOT.parent / "system"
RELEASE_ROOT = LONG_ROOT.parent.parent
OUT_ROOT = SYS_ROOT / "output"
OVERLAY_ROOT = LONG_ROOT / "data" / "readme_repair_prediction_overlays"
DATASET_DIR = OUT_ROOT / "retraining" / "period_datasets"
BASE_MALICIOUS = RELEASE_ROOT / "data" / "retraining" / "readme-highactivity.csv"

RUN_ID = "vtaug20260522T120000Z"
BASELINE_EVAL = "CustomGitHubPhishingHA-ContentRepoStat1month"
THRESHOLD = 5
DAY_STRIDE = 7
VT_KINDS = ("readme_vt", "release_manifest_vt", "release_ch_vt")
BENIGN_EVIDENCE_KINDS = {"release_manifest_vt", "release_ch_vt"}

PERIODS = {
    "p1": {"suffix": "0910_1024", "start": "2025-09-10", "end": "2025-10-24"},
    "p2": {"suffix": "1025_1208", "start": "2025-10-25", "end": "2025-12-08"},
    "p3": {"suffix": "1209_0122", "start": "2025-12-09", "end": "2026-01-22"},
    "p4": {"suffix": "0123_0228", "start": "2026-01-23", "end": "2026-02-28"},
}


def prediction_path(eval_date: str, eval_name: str) -> Path:
    overlay = OVERLAY_ROOT / f"full_eval_{eval_date}_{eval_name}_predictions.parquet"
    if overlay.exists():
        return overlay
    return OUT_ROOT / f"full_eval_{eval_date}_{eval_name}_predictions.parquet"
TRAIN_KEYS = {
    "p1": ("p1",),
    "p12": ("p1", "p2"),
    "p123": ("p1", "p2", "p3"),
}
PRIOR_EVAL = {"p12": "p1_to_p2", "p123": "p12_to_p3"}


def read_repo_report(path: Path) -> set[str]:
    repos: set[str] = set()
    if not path.exists():
        return repos
    with path.open(encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if ":" in line:
                key, value = line.split(":", 1)
                if key.strip() != "repo_name":
                    continue
                line = value.strip()
            if line:
                repos.add(line)
    return repos


def score_or_none(value: object) -> int | None:
    try:
        score = int(value)
    except (TypeError, ValueError):
        return None
    return score if score >= 0 else None


def repos_for_row(row: dict) -> list[str]:
    if row.get("repo_name"):
        return [str(row["repo_name"])]
    repos = row.get("repo_names")
    return [str(r) for r in repos] if isinstance(repos, list) else []


def vt_path(period: str, kind: str, variant: str) -> Path:
    spec = PERIODS[period]
    path = LONG_ROOT / "data" / f"stratified_5000_zip_{period}_{spec['suffix']}_{kind}.jsonl"
    if variant == "backup":
        bak = path.with_suffix(path.suffix + ".bak")
        return bak if bak.exists() else path
    return path


def period_score_evidence(period: str, variant: str) -> tuple[dict[str, int], dict[str, set[str]]]:
    scores: dict[str, int] = {}
    evidence_kinds: dict[str, set[str]] = {}
    for kind in VT_KINDS:
        path = vt_path(period, kind, variant)
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as handle:
            for raw in handle:
                if not raw.strip():
                    continue
                row = json.loads(raw)
                score = score_or_none(row.get("vt_malicious", row.get("malicious")))
                if score is None:
                    continue
                for repo in repos_for_row(row):
                    scores[repo] = max(scores.get(repo, 0), score)
                    evidence_kinds.setdefault(repo, set()).add(kind)
    return scores, evidence_kinds


def period_scores(period: str, variant: str) -> dict[str, int]:
    scores, _ = period_score_evidence(period, variant)
    return scores


def first_seen_map(period: str) -> dict[str, pd.Timestamp]:
    cache = LONG_ROOT / "data" / "octowatch_pr_first_seen_cache" / f"{period}_5000_github_first_seen.parquet"
    frame = pd.read_parquet(cache)
    first_seen = pd.to_datetime(frame.get("ch_github_first_seen_at"), errors="coerce", utc=True).fillna(
        pd.to_datetime(frame.get("first_seen"), errors="coerce", utc=True)
    )
    return dict(zip(frame["repo_name"], first_seen))


def period_label_map(period: str, variant: str) -> dict[str, dict]:
    spec = PERIODS[period]
    fs_map = first_seen_map(period)
    labels: dict[str, dict] = {}
    scores, evidence_kinds = period_score_evidence(period, variant)
    for repo, score in scores.items():
        actual_positive = score >= THRESHOLD
        if not actual_positive and not (evidence_kinds.get(repo, set()) & BENIGN_EVIDENCE_KINDS):
            continue
        ts = fs_map.get(repo)
        if ts is None or pd.isna(ts):
            continue
        first_seen_day = ts.date().isoformat()
        if not (spec["start"] <= first_seen_day <= spec["end"]):
            continue
        labels[repo] = {
            "repo_name": repo,
            "vt_malicious": score,
            "actual_positive": actual_positive,
            "first_seen_day": first_seen_day,
        }
    return labels


def offline_period_sets(train_key: str, variant: str) -> tuple[set[str], set[str]]:
    malicious: set[str] = set()
    benign: set[str] = set()
    for period in TRAIN_KEYS[train_key]:
        for row in period_label_map(period, variant).values():
            if row["actual_positive"]:
                malicious.add(row["repo_name"])
            else:
                benign.add(row["repo_name"])
    return malicious, benign


def vt_positive_repos(train_key: str, variant: str) -> set[str]:
    repos: set[str] = set()
    for period in TRAIN_KEYS[train_key]:
        for row in period_label_map(period, variant).values():
            if row["actual_positive"]:
                repos.add(row["repo_name"])
    return repos


def model_augment_malicious(train_key: str, run_id: str, variant: str) -> set[str]:
    if train_key not in PRIOR_EVAL:
        return set()
    label = PRIOR_EVAL[train_key]
    eval_name = f"CustomGitHubPhishingHA-ContentRepoStat-periodtrain-{run_id}-{label}"
    pred_path = OUT_ROOT / f"{eval_name}_predictions.parquet"
    if not pred_path.exists():
        return set()
    pred = pd.read_parquet(pred_path, columns=["repo_name", "predicted_label"])
    model_positive = set(pred.loc[pred["predicted_label"].astype(int) == 1, "repo_name"])
    return model_positive & vt_positive_repos(train_key, variant)


def expected_train_reports(train_key: str, variant: str, prior_run_id: str) -> dict[str, set[str] | int]:
    base = read_repo_report(BASE_MALICIOUS)
    period_mal, period_ben = offline_period_sets(train_key, variant)
    model_mal = model_augment_malicious(train_key, prior_run_id, variant)
    malicious = base | period_mal | model_mal
    benign_period = period_ben - malicious
    return {
        "base_malicious": len(base),
        "period_malicious": len(period_mal),
        "period_benign": len(period_ben),
        "model_augment_malicious": len(model_mal),
        "malicious": malicious,
        "benign_period": benign_period,
    }


def train_report_audit(train_key: str, run_id: str, prior_run_id: str) -> dict:
    expected_current = expected_train_reports(train_key, "current", prior_run_id)
    expected_backup = expected_train_reports(train_key, "backup", prior_run_id)
    mal_path = DATASET_DIR / f"periodtrain_{run_id}_{train_key}_malicious.txt"
    ben_path = DATASET_DIR / f"periodtrain_{run_id}_{train_key}_benign_period.txt"
    actual_mal = read_repo_report(mal_path)
    actual_ben = read_repo_report(ben_path)
    exp_mal = expected_current["malicious"]
    exp_ben = expected_current["benign_period"]
    assert isinstance(exp_mal, set)
    assert isinstance(exp_ben, set)
    backup_mal = expected_backup["malicious"]
    backup_ben = expected_backup["benign_period"]
    assert isinstance(backup_mal, set)
    assert isinstance(backup_ben, set)
    return {
        "train_key": train_key,
        "run_id": run_id,
        "prior_run_id_for_model_augment": prior_run_id,
        "malicious_report": str(mal_path),
        "benign_period_report": str(ben_path),
        "malicious_report_mtime": datetime.fromtimestamp(mal_path.stat().st_mtime, timezone.utc).isoformat()
        if mal_path.exists()
        else None,
        "current_vt_input_latest_mtime": latest_vt_mtime(TRAIN_KEYS[train_key], "current"),
        "actual_malicious_total": len(actual_mal),
        "expected_current_malicious_total": len(exp_mal),
        "expected_backup_malicious_total": len(backup_mal),
        "actual_benign_period_total": len(actual_ben),
        "expected_current_benign_period_total": len(exp_ben),
        "expected_backup_benign_period_total": len(backup_ben),
        "current_period_malicious": expected_current["period_malicious"],
        "backup_period_malicious": expected_backup["period_malicious"],
        "current_period_benign": expected_current["period_benign"],
        "backup_period_benign": expected_backup["period_benign"],
        "current_model_augment_malicious": expected_current["model_augment_malicious"],
        "backup_model_augment_malicious": expected_backup["model_augment_malicious"],
        "missing_current_malicious_in_report": len(exp_mal - actual_mal),
        "extra_malicious_in_report_vs_current": len(actual_mal - exp_mal),
        "missing_current_benign_in_report": len(exp_ben - actual_ben),
        "extra_benign_in_report_vs_current": len(actual_ben - exp_ben),
        "current_vs_backup_malicious_added": len(exp_mal - backup_mal),
        "current_vs_backup_malicious_removed": len(backup_mal - exp_mal),
        "sample_missing_current_malicious": sorted(exp_mal - actual_mal)[:20],
        "sample_extra_malicious": sorted(actual_mal - exp_mal)[:20],
    }


def latest_vt_mtime(periods: tuple[str, ...], variant: str) -> str | None:
    mtimes: list[float] = []
    for period in periods:
        for kind in VT_KINDS:
            path = vt_path(period, kind, variant)
            if path.exists():
                mtimes.append(path.stat().st_mtime)
    if not mtimes:
        return None
    return datetime.fromtimestamp(max(mtimes), timezone.utc).isoformat()


def label_shift_summary(period: str) -> dict:
    current = period_label_map(period, "current")
    backup = period_label_map(period, "backup")
    current_skipped = skipped_readme_only_benign_count(period, "current")
    backup_skipped = skipped_readme_only_benign_count(period, "backup")
    cur_repos = set(current)
    bak_repos = set(backup)
    shared = cur_repos & bak_repos
    flips = Counter()
    score_delta = []
    for repo in shared:
        old_pos = bool(backup[repo]["actual_positive"])
        new_pos = bool(current[repo]["actual_positive"])
        if old_pos and not new_pos:
            flips["positive_to_benign"] += 1
        elif not old_pos and new_pos:
            flips["benign_to_positive"] += 1
        score_delta.append(current[repo]["vt_malicious"] - backup[repo]["vt_malicious"])
    return {
        "period": period,
        "backup_labeled": len(bak_repos),
        "current_labeled": len(cur_repos),
        "backup_positive": sum(1 for r in backup.values() if r["actual_positive"]),
        "current_positive": sum(1 for r in current.values() if r["actual_positive"]),
        "newly_labeled": len(cur_repos - bak_repos),
        "no_longer_labeled": len(bak_repos - cur_repos),
        "newly_labeled_positive": sum(1 for repo in cur_repos - bak_repos if current[repo]["actual_positive"]),
        "newly_labeled_benign": sum(1 for repo in cur_repos - bak_repos if not current[repo]["actual_positive"]),
        "current_skipped_readme_only_benign": current_skipped,
        "backup_skipped_readme_only_benign": backup_skipped,
        "positive_to_benign": flips["positive_to_benign"],
        "benign_to_positive": flips["benign_to_positive"],
        "score_delta_sum_shared": int(sum(score_delta)) if score_delta else 0,
    }


def skipped_readme_only_benign_count(period: str, variant: str) -> int:
    spec = PERIODS[period]
    fs_map = first_seen_map(period)
    scores, evidence_kinds = period_score_evidence(period, variant)
    skipped = 0
    for repo, score in scores.items():
        if score >= THRESHOLD or evidence_kinds.get(repo, set()) & BENIGN_EVIDENCE_KINDS:
            continue
        ts = fs_map.get(repo)
        if ts is None or pd.isna(ts):
            continue
        first_seen_day = ts.date().isoformat()
        if spec["start"] <= first_seen_day <= spec["end"]:
            skipped += 1
    return skipped


def first_seen_bin_day(period: str, first_seen_day: str) -> str:
    start = pd.Timestamp(PERIODS[period]["start"])
    day = pd.Timestamp(first_seen_day)
    offset = (day - start).days
    return (start + pd.Timedelta(days=(offset // DAY_STRIDE) * DAY_STRIDE)).date().isoformat()


def labels_for_bucket(period: str, bucket_day: str, variant: str) -> pd.DataFrame:
    rows = [
        row
        for row in period_label_map(period, variant).values()
        if first_seen_bin_day(period, row["first_seen_day"]) == bucket_day
    ]
    return pd.DataFrame(rows)


def f1_score(tp: int, pred_pos: int, actual_pos: int) -> float:
    denom = pred_pos + actual_pos
    return (2 * tp / denom) if denom else math.nan


def metric_for(row: pd.Series, variant: str, eval_name: str) -> dict:
    labels = labels_for_bucket(row["target_period"], row["first_seen_bucket"], variant)
    pred_path = prediction_path(row["eval_date"], eval_name)
    if labels.empty or not pred_path.exists():
        return {"f1": math.nan, "n": 0, "tp": 0, "pred_pos": 0, "actual_pos": 0}
    pred = pd.read_parquet(pred_path, columns=["repo_name", "predicted_label"])
    merged = pred.merge(labels, on="repo_name", how="inner").drop_duplicates("repo_name")
    if merged.empty:
        return {"f1": math.nan, "n": 0, "tp": 0, "pred_pos": 0, "actual_pos": 0}
    model = merged["predicted_label"].astype(int) == 1
    actual = merged["actual_positive"].astype(bool)
    tp = int((model & actual).sum())
    pred_pos = int(model.sum())
    actual_pos = int(actual.sum())
    return {
        "f1": f1_score(tp, pred_pos, actual_pos),
        "n": int(len(merged)),
        "tp": tp,
        "pred_pos": pred_pos,
        "actual_pos": actual_pos,
    }


def retrain_eval_name(period: str, run_id: str, prior_run_id: str | None = None) -> str:
    if period == "p2":
        p2_run_id = prior_run_id or run_id
        return f"CustomGitHubPhishingHA-ContentRepoStat-periodtrain-{p2_run_id}-p1_to_p2"
    if period == "p3":
        return f"CustomGitHubPhishingHA-ContentRepoStat-periodtrain-{run_id}-p12_to_p3"
    raise ValueError(period)


def metric_shift_rows(run_id: str, prior_run_id: str | None) -> pd.DataFrame:
    metrics_path = LONG_ROOT / "data" / "period_retrain_baseline_vs_retrain_metrics.csv"
    current_rows = pd.read_csv(metrics_path)
    out: list[dict] = []
    for _, row in current_rows.iterrows():
        eval_name = (
            BASELINE_EVAL
            if row["model_type"] == "baseline"
            else retrain_eval_name(row["target_period"], run_id, prior_run_id)
        )
        old = metric_for(row, "backup", eval_name)
        new = metric_for(row, "current", eval_name)
        out.append(
            {
                "target_period": row["target_period"],
                "first_seen_bucket": row["first_seen_bucket"],
                "eval_date": row["eval_date"],
                "model_type": row["model_type"],
                "eval_name": eval_name,
                "old_backup_f1": old["f1"],
                "current_f1": new["f1"],
                "f1_delta_current_minus_backup": new["f1"] - old["f1"]
                if not (math.isnan(new["f1"]) or math.isnan(old["f1"]))
                else math.nan,
                "old_n": old["n"],
                "current_n": new["n"],
                "old_actual_pos": old["actual_pos"],
                "current_actual_pos": new["actual_pos"],
                "old_pred_pos": old["pred_pos"],
                "current_pred_pos": new["pred_pos"],
                "old_tp": old["tp"],
                "current_tp": new["tp"],
            }
        )
    return pd.DataFrame(out)


def new_vs_shared_performance(run_id: str, prior_run_id: str | None) -> list[dict]:
    metrics_path = LONG_ROOT / "data" / "period_retrain_baseline_vs_retrain_metrics.csv"
    metric_rows = pd.read_csv(metrics_path)
    out: list[dict] = []
    for period in ("p2", "p3"):
        current = period_label_map(period, "current")
        backup = period_label_map(period, "backup")
        backup_repos = set(backup)
        for model_type in ("baseline", "retrain"):
            eval_name = (
                BASELINE_EVAL
                if model_type == "baseline"
                else retrain_eval_name(period, run_id, prior_run_id)
            )
            counters = {
                "old_shared": Counter(),
                "newly_labeled": Counter(),
            }
            rows = metric_rows[(metric_rows["target_period"] == period) & (metric_rows["model_type"] == model_type)]
            for _, row in rows.iterrows():
                labels = labels_for_bucket(period, row["first_seen_bucket"], "current")
                pred_path = prediction_path(row["eval_date"], eval_name)
                if labels.empty or not pred_path.exists():
                    continue
                pred = pd.read_parquet(pred_path, columns=["repo_name", "predicted_label"])
                pred_map = dict(zip(pred["repo_name"], pred["predicted_label"].astype(int)))
                for label_row in labels.to_dict(orient="records"):
                    repo = label_row["repo_name"]
                    if repo not in pred_map:
                        continue
                    group = "old_shared" if repo in backup_repos else "newly_labeled"
                    actual = bool(label_row["actual_positive"])
                    model = int(pred_map[repo]) == 1
                    counters[group]["n"] += 1
                    counters[group]["actual_pos"] += int(actual)
                    counters[group]["pred_pos"] += int(model)
                    counters[group]["tp"] += int(model and actual)
            for group, c in counters.items():
                precision = c["tp"] / c["pred_pos"] if c["pred_pos"] else math.nan
                recall = c["tp"] / c["actual_pos"] if c["actual_pos"] else math.nan
                out.append(
                    {
                        "target_period": period,
                        "model_type": model_type,
                        "label_group": group,
                        "n": int(c["n"]),
                        "actual_pos": int(c["actual_pos"]),
                        "pred_pos": int(c["pred_pos"]),
                        "true_pos": int(c["tp"]),
                        "precision": precision,
                        "recall": recall,
                        "f1": f1_score(int(c["tp"]), int(c["pred_pos"]), int(c["actual_pos"])),
                    }
                )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=RUN_ID)
    parser.add_argument("--prior-run-id", default=None)
    parser.add_argument("--out-dir", type=Path, default=LONG_ROOT / "data")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prior_run_id = args.prior_run_id or args.run_id
    p12_audit = train_report_audit("p12", args.run_id, prior_run_id)
    p3_train_note = {
        "p3_eval_retrain_model": f"CustomGitHubPhishingHA-ContentRepoStat-periodtrain-{args.run_id}-p12_to_p3",
        "intended_training_periods": ["p1", "p2"],
        "intended_eval_period": "p3",
    }
    label_shifts = [label_shift_summary(p) for p in ("p1", "p2", "p3")]
    shifts = metric_shift_rows(args.run_id, prior_run_id)

    csv_path = args.out_dir / "period_retrain_label_audit_metric_shifts.csv"
    json_path = args.out_dir / "period_retrain_label_audit_summary.json"
    shifts.to_csv(csv_path, index=False)

    by_model = (
        shifts.groupby(["target_period", "model_type"], dropna=False)
        .agg(
            mean_old_backup_f1=("old_backup_f1", "mean"),
            mean_current_f1=("current_f1", "mean"),
            mean_f1_delta=("f1_delta_current_minus_backup", "mean"),
            total_old_n=("old_n", "sum"),
            total_current_n=("current_n", "sum"),
        )
        .reset_index()
        .to_dict(orient="records")
    )
    summary = {
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "no_vt_api_calls": True,
        "label_policy": {
            "positive": f"max VT malicious score across {list(VT_KINDS)} >= {THRESHOLD}",
            "benign": f"score < {THRESHOLD} and evidence from one of {sorted(BENIGN_EVIDENCE_KINDS)}",
            "excluded": "readme_vt-only clean/low-score artifacts are not treated as repo-level benign labels",
        },
        "p3_training_scope": p3_train_note,
        "p12_train_report_audit": p12_audit,
        "label_shift_summary": label_shifts,
        "metric_shift_summary": by_model,
        "new_vs_shared_performance": new_vs_shared_performance(args.run_id, prior_run_id),
        "metric_shift_csv": str(csv_path),
    }
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    print("WROTE", json_path)
    print("WROTE", csv_path)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Monitor rolling VT period retrain job and regenerate PR plots."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LONG_ROOT = Path(__file__).resolve().parent
SYS_ROOT = LONG_ROOT.parent / "system"
RUN_ID = os.environ.get("PERIOD_RETRAIN_RUN_ID", "vtaug20260522T120000Z")
THESIS_DIR = Path(
    os.environ.get(
        "THESIS_DIR",
        "/Users/tillson/Documents/Thesis"
        if Path("/Users/tillson/Documents/Thesis").exists()
        else str(LONG_ROOT / "data" / "thesis_mirror"),
    )
)

LOG = LONG_ROOT / "data" / "period_retrain_two_day_eval.log"
STATE = LONG_ROOT / "data" / "period_retrain_two_day_eval_state.json"
PLAN = LONG_ROOT / "data" / "period_retrain_two_day_eval_plan.json"
HOLDOUT_PLOT = LONG_ROOT / "period_retrain_holdout_pr.png"
HOLDOUT_METRICS = LONG_ROOT / "data" / "period_retrain_holdout_pr_metrics.csv"
HOLDOUT_SUMMARY = LONG_ROOT / "data" / "period_retrain_holdout_pr_summary.json"
FINAL_PLOT = LONG_ROOT / "period_retrain_pr_two_days.png"
DATASET_DIR = SYS_ROOT / "output" / "retraining" / "period_datasets"

TRAIN_EVALS = {
    "p2": {
        "train_key": "p1",
        "train_periods": "p1",
        "eval_name": f"CustomGitHubPhishingHA-ContentRepoStat-periodtrain-{RUN_ID}-p1_to_p2",
    },
    "p3": {
        "train_key": "p12",
        "train_periods": "p1+p2",
        "eval_name": f"CustomGitHubPhishingHA-ContentRepoStat-periodtrain-{RUN_ID}-p12_to_p3",
    },
    "p4": {
        "train_key": "p123",
        "train_periods": "p1+p2+p3",
        "eval_name": f"CustomGitHubPhishingHA-ContentRepoStat-periodtrain-{RUN_ID}-p123_to_p4",
    },
}

PERIODS = {
    "p1": {"suffix": "0910_1024", "start": "2025-09-10", "end": "2025-10-24"},
    "p2": {"suffix": "1025_1208", "start": "2025-10-25", "end": "2025-12-08"},
    "p3": {"suffix": "1209_0122", "start": "2025-12-09", "end": "2026-01-22"},
    "p4": {"suffix": "0123_0228", "start": "2026-01-23", "end": "2026-02-28"},
}
VT_KINDS = ["readme_vt", "release_manifest_vt", "release_ch_vt"]
THRESHOLD = 5
FOCUSED_LOG_MARKERS = (
    "START",
    "PLAN",
    "TRAIN",
    "FULL_EVAL",
    "PLOT",
    "DONE",
    "END",
    "Traceback",
    "Error",
    "Exception",
    "Saved predictions",
    "CONFIG",
    "TRAIN_DATASET",
    "TRAIN_SKIPPED",
)


def _read_dataset_repos(path: Path) -> set[str]:
    repos = set()
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("repo_name:"):
            repos.add(line.split(":", 1)[1].strip())
        else:
            repos.add(line)
    return repos


def _load_labels(train_key: str) -> pd.DataFrame:
    mal_path = DATASET_DIR / f"periodtrain_{RUN_ID}_{train_key}_malicious.txt"
    ben_path = DATASET_DIR / f"periodtrain_{RUN_ID}_{train_key}_benign.txt"
    if not mal_path.exists() or not ben_path.exists():
        raise FileNotFoundError(f"missing dataset files for {train_key}: {mal_path} {ben_path}")
    rows = []
    for repo in sorted(_read_dataset_repos(mal_path)):
        rows.append({"repo_name": repo, "actual_positive": True})
    for repo in sorted(_read_dataset_repos(ben_path)):
        rows.append({"repo_name": repo, "actual_positive": False})
    return pd.DataFrame(rows)


def _holdout_metrics_for_target(target_period: str) -> dict:
    spec = TRAIN_EVALS[target_period]
    eval_name = spec["eval_name"]
    split_path = (
        SYS_ROOT
        / "output"
        / "transformer_model_cache"
        / "repo"
        / eval_name
        / "train_test_split.parquet"
    )
    pred_path = SYS_ROOT / "output" / f"{eval_name}_predictions.parquet"
    if not split_path.exists():
        raise FileNotFoundError(f"missing split parquet: {split_path}")
    if not pred_path.exists():
        raise FileNotFoundError(f"missing predictions parquet: {pred_path}")

    split = pd.read_parquet(split_path)
    pred = pd.read_parquet(pred_path)
    labels = _load_labels(spec["train_key"])
    holdout = split.loc[split["set"] == "test", ["repo_name"]].copy()
    merged = holdout.merge(labels, on="repo_name", how="left").merge(
        pred[["repo_name", "predicted_label"]], on="repo_name", how="left"
    )
    missing_labels = int(merged["actual_positive"].isna().sum())
    missing_predictions = int(merged["predicted_label"].isna().sum())
    merged = merged.dropna(subset=["actual_positive", "predicted_label"]).copy()
    merged["model_positive"] = merged["predicted_label"].astype(int) == 1
    actual = merged["actual_positive"].astype(bool)
    model = merged["model_positive"].astype(bool)
    tp = int((model & actual).sum())
    fp = int((model & ~actual).sum())
    fn = int((~model & actual).sum())
    tn = int((~model & ~actual).sum())
    pred_pos = int(model.sum())
    actual_pos = int(actual.sum())
    precision = tp / pred_pos if pred_pos else math.nan
    recall = tp / actual_pos if actual_pos else math.nan
    return {
        "target_period": target_period,
        "train_periods": spec["train_periods"],
        "train_key": spec["train_key"],
        "eval_name": eval_name,
        "split_path": str(split_path),
        "prediction_path": str(pred_path),
        "n_split_total": int(len(split)),
        "n_split_train": int((split["set"] == "train").sum()),
        "n_split_test": int((split["set"] == "test").sum()),
        "n_prediction_rows": int(len(pred)),
        "n_holdout_with_predictions": int(len(merged)),
        "missing_labels_in_split": missing_labels,
        "missing_predictions_in_split": missing_predictions,
        "holdout_positive_repos": actual_pos,
        "holdout_benign_repos": int((~actual).sum()),
        "model_positive_repos": pred_pos,
        "true_positive_repos": tp,
        "false_positive_repos": fp,
        "false_negative_repos": fn,
        "true_negative_repos": tn,
        "precision": precision,
        "recall": recall,
    }


def regenerate_holdout_plot() -> dict:
    rows = [_holdout_metrics_for_target(p) for p in ("p2", "p3", "p4")]
    metrics = pd.DataFrame(rows)
    metrics.to_csv(HOLDOUT_METRICS, index=False)

    x = np.arange(len(metrics))
    labels_x = [f"{p.upper()}\n{tp}" for p, tp in zip(metrics["target_period"], metrics["train_periods"])]
    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    ax.plot(x, metrics["precision"], marker="o", linewidth=2.4, color="#0072B2", label="Precision")
    ax.plot(x, metrics["recall"], marker="o", linewidth=2.4, color="#D55E00", label="Recall")
    ax.set_ylim(0, 1.04)
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_x)
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.8)
    ax.set_title("Rolling period retrain: 20% holdout precision/recall (apples-to-apples)")
    for idx, row in metrics.reset_index(drop=True).iterrows():
        for col, dy, color in [("precision", 0.02, "#0072B2"), ("recall", -0.055, "#D55E00")]:
            value = row[col]
            if pd.notna(value):
                ax.text(
                    idx,
                    min(1.0, max(0.0, value + dy)),
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color=color,
                )
    ax2 = ax.twinx()
    ax2.bar(
        x,
        metrics["n_holdout_with_predictions"],
        width=0.45,
        color="#8c8c8c",
        alpha=0.18,
        label="Holdout n",
    )
    ax2.set_ylabel("Holdout repos")
    for idx, n in enumerate(metrics["n_holdout_with_predictions"]):
        ax2.text(idx, n, f"n={int(n)}", ha="center", va="bottom", fontsize=8, color="#555555")
    handles, labels_ = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles + handles2, labels_ + labels2, loc="lower left", frameon=False)
    fig.tight_layout()
    fig.savefig(HOLDOUT_PLOT, dpi=180)
    plt.close(fig)

    summary = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "run_id": RUN_ID,
        "basis": "Saved main.py --evals 20% train_test_split.parquet holdout; malicious and benign split separately with random_seed=42.",
        "plot": str(HOLDOUT_PLOT),
        "metrics_csv": str(HOLDOUT_METRICS),
        "metrics": json.loads(metrics.replace({np.nan: None}).to_json(orient="records")),
    }
    HOLDOUT_SUMMARY.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def _score_or_none(value):
    try:
        score = int(value)
    except Exception:
        return None
    return score if score >= 0 else None


def _repos_for_row(row: dict) -> list[str]:
    if row.get("repo_name"):
        return [row["repo_name"]]
    repos = row.get("repo_names")
    return repos if isinstance(repos, list) else []


def _label_frame(period: str) -> pd.DataFrame:
    suffix = PERIODS[period]["suffix"]
    scores: dict[str, int] = {}
    for kind in VT_KINDS:
        path = LONG_ROOT / "data" / f"stratified_5000_zip_{period}_{suffix}_{kind}.jsonl"
        if not path.exists():
            continue
        with path.open() as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                score = _score_or_none(row.get("vt_malicious", row.get("malicious")))
                if score is None:
                    continue
                for repo in _repos_for_row(row):
                    scores[repo] = max(scores.get(repo, 0), score)
    cache = LONG_ROOT / "data" / "octowatch_pr_first_seen_cache" / f"{period}_5000_github_first_seen.parquet"
    fs = pd.read_parquet(cache)
    first_seen = pd.to_datetime(fs.get("ch_github_first_seen_at"), errors="coerce", utc=True).fillna(
        pd.to_datetime(fs.get("first_seen"), errors="coerce", utc=True)
    )
    fs_map = dict(zip(fs["repo_name"], first_seen))
    rows = []
    for repo, score in scores.items():
        ts = fs_map.get(repo)
        if ts is None or pd.isna(ts):
            continue
        rows.append(
            {
                "repo_name": repo,
                "vt_malicious": score,
                "actual_positive": score >= THRESHOLD,
                "first_seen_day": ts.date().isoformat(),
                "first_seen_at": ts.isoformat(),
            }
        )
    return pd.DataFrame(rows)


def _full_eval_metrics(plan: dict, completed_targets: list[str] | None = None) -> pd.DataFrame:
    labels = {period: _label_frame(period) for period in ["p2", "p3", "p4"]}
    metric_rows = []
    for item in plan["evals"]:
        target_period = item["target_period"]
        if completed_targets is not None and target_period not in completed_targets:
            continue
        eval_name = item["eval_name"]
        period_labels = labels[target_period]
        spec_p = PERIODS[target_period]
        period_labels = period_labels[
            period_labels["first_seen_day"].between(
                spec_p["start"], spec_p["end"], inclusive="both"
            )
        ]
        for day_info in item["selected_days"]:
            day = day_info["date"]
            pred_path = SYS_ROOT / "output" / f"full_eval_{day}_{eval_name}_predictions.parquet"
            if not pred_path.exists():
                continue
            pred = pd.read_parquet(pred_path)
            merged = pred.merge(period_labels, on="repo_name", how="inner")
            if merged.empty:
                pred_pos = actual_pos = tp = fp = fn = 0
                precision = recall = math.nan
            else:
                merged["model_positive"] = merged["predicted_label"].astype(int) == 1
                actual = merged["actual_positive"].astype(bool)
                model = merged["model_positive"].astype(bool)
                tp = int((model & actual).sum())
                fp = int((model & ~actual).sum())
                fn = int((~model & actual).sum())
                pred_pos = int(model.sum())
                actual_pos = int(actual.sum())
                precision = tp / pred_pos if pred_pos else math.nan
                recall = tp / actual_pos if actual_pos else math.nan
            metric_rows.append(
                {
                    "target_period": target_period,
                    "eval_date": day,
                    "train_periods": "+".join(item["train_periods"]),
                    "eval_name": eval_name,
                    "n_vt_labeled_overlap": int(len(merged)),
                    "precision": precision,
                    "recall": recall,
                    "prediction_path": str(pred_path),
                }
            )
    metrics = pd.DataFrame(metric_rows)
    if metrics.empty:
        return metrics
    metrics["sort_period"] = metrics["target_period"].map({"p2": 2, "p3": 3, "p4": 4})
    return metrics.sort_values(["sort_period", "eval_date"]).drop(columns=["sort_period"])


def _plot_full_eval_metrics(metrics: pd.DataFrame, plot_path: Path, title: str) -> None:
    if metrics.empty:
        raise ValueError("no metrics rows to plot")
    x = np.arange(len(metrics))
    labels_x = [f"{p.upper()}\n{d}" for p, d in zip(metrics["target_period"], metrics["eval_date"])]
    fig, ax = plt.subplots(figsize=(11.5, 6.5))
    ax.plot(x, metrics["precision"], marker="o", linewidth=2.4, color="#0072B2", label="Precision")
    ax.plot(x, metrics["recall"], marker="o", linewidth=2.4, color="#D55E00", label="Recall")
    ax.set_ylim(0, 1.04)
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_x)
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.8)
    ax.set_title(title)
    for idx, row in metrics.reset_index(drop=True).iterrows():
        for col, dy, color in [("precision", 0.02, "#0072B2"), ("recall", -0.055, "#D55E00")]:
            value = row[col]
            if pd.notna(value):
                ax.text(
                    idx,
                    min(1.0, max(0.0, value + dy)),
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color=color,
                )
    ax2 = ax.twinx()
    ax2.bar(x, metrics["n_vt_labeled_overlap"], width=0.45, color="#8c8c8c", alpha=0.18, label="VT-labeled overlap")
    ax2.set_ylabel("VT-labeled overlap")
    for idx, n in enumerate(metrics["n_vt_labeled_overlap"]):
        ax2.text(idx, n, f"n={int(n)}", ha="center", va="bottom", fontsize=8, color="#555555")
    splits = []
    periods = metrics["target_period"].tolist()
    for i in range(1, len(periods)):
        if periods[i] != periods[i - 1]:
            splits.append(i - 0.5)
    for split in splits:
        ax.axvline(split, color="#bdbdbd", linewidth=1.0, linestyle="--")
    handles, labels_ = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles + handles2, labels_ + labels2, loc="lower left", frameon=False)
    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)


def period_completion_status(plan: dict) -> dict[str, dict]:
    status = {}
    for item in plan["evals"]:
        target = item["target_period"]
        eval_name = item["eval_name"]
        days = []
        for day_info in item["selected_days"]:
            day = day_info["date"]
            pred_path = SYS_ROOT / "output" / f"full_eval_{day}_{eval_name}_predictions.parquet"
            days.append({"date": day, "exists": pred_path.exists(), "path": str(pred_path)})
        status[target] = {
            "complete": all(d["exists"] for d in days),
            "days": days,
            "eval_name": eval_name,
        }
    return status


def regenerate_completed_period_plot(target_period: str, plan: dict) -> dict | None:
    order = ["p2", "p3", "p4"]
    if target_period not in order:
        raise ValueError(f"unknown target period {target_period}")
    completed = order[: order.index(target_period) + 1]
    completion = period_completion_status(plan)
    if not completion[target_period]["complete"]:
        return None
    metrics = _full_eval_metrics(plan, completed_targets=completed)
    if metrics.empty or metrics["target_period"].nunique() != len(completed):
        return None
    plot_path = LONG_ROOT / f"period_retrain_completed_through_{target_period}.png"
    title = (
        "Rolling period retrain: precision/recall on completed full-eval days "
        f"(through {target_period.upper()})"
    )
    _plot_full_eval_metrics(metrics, plot_path, title)
    THESIS_DIR.mkdir(parents=True, exist_ok=True)
    local_copy = THESIS_DIR / plot_path.name
    local_copy.write_bytes(plot_path.read_bytes())
    return {
        "target_period": target_period,
        "remote_plot": str(plot_path),
        "local_plot": str(local_copy),
        "metrics": json.loads(metrics.replace({np.nan: None}).to_json(orient="records")),
    }


def _pgrep(pattern: str) -> list[str]:
    proc = subprocess.run(
        ["pgrep", "-af", pattern],
        capture_output=True,
        text=True,
        check=False,
    )
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    return lines


def _file_stat(path: Path) -> dict | None:
    if not path.exists():
        return None
    st = path.stat()
    return {
        "path": str(path),
        "exists": True,
        "size": st.st_size,
        "mtime_utc": dt.datetime.fromtimestamp(st.st_mtime, tz=dt.timezone.utc).isoformat(),
    }


def _focused_log_tail(n: int = 80) -> list[str]:
    if not LOG.exists():
        return []
    lines = LOG.read_text(errors="replace").splitlines()
    focused = [line for line in lines if any(marker in line for marker in FOCUSED_LOG_MARKERS)]
    return focused[-n:]


def _disk_status() -> dict:
    proc = subprocess.run(["df", "-h", "/data/tillson/tmp", "/data"], capture_output=True, text=True)
    return {"df": proc.stdout.strip()}


def build_status_report() -> dict:
    plan = json.loads(PLAN.read_text()) if PLAN.exists() else None
    state = json.loads(STATE.read_text()) if STATE.exists() else None
    processes = {
        "run_period_retrain_two_day_eval.sh": _pgrep("run_period_retrain_two_day_eval.sh"),
        f"period-retrain-run-{RUN_ID}": _pgrep(f"period-retrain-run-{RUN_ID}"),
        "main.py --evals": _pgrep("main.py --evals"),
        "main.py --full-eval": _pgrep("main.py --full-eval"),
        "tillson - github project": _pgrep("tillson - github project"),
    }
    artifacts = {
        "log": _file_stat(LOG),
        "state": _file_stat(STATE),
        "plan": _file_stat(PLAN),
        "holdout_plot": _file_stat(HOLDOUT_PLOT),
        "holdout_metrics": _file_stat(HOLDOUT_METRICS),
        "holdout_summary": _file_stat(HOLDOUT_SUMMARY),
        "final_plot": _file_stat(FINAL_PLOT),
    }
    train_preds = {
        target: _file_stat(SYS_ROOT / "output" / f"{spec['eval_name']}_predictions.parquet")
        for target, spec in TRAIN_EVALS.items()
    }
    full_eval_preds = {}
    period_status = period_completion_status(plan) if plan else {}
    if plan:
        for target, info in period_status.items():
            for day in info["days"]:
                full_eval_preds[f"{target}:{day['date']}"] = _file_stat(Path(day["path"]))
    report = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "run_id": RUN_ID,
        "state": state,
        "processes": processes,
        "artifacts": artifacts,
        "train_predictions": train_preds,
        "full_eval_predictions": full_eval_preds,
        "period_completion": period_status,
        "disk": _disk_status(),
        "focused_log_tail": _focused_log_tail(),
        "thesis_dir": str(THESIS_DIR),
    }
    if state and state.get("status") == "failed":
        report["recommended_action"] = (
            "Job failed. Inspect focused_log_tail. If errno 28/no space left on device, "
            "free /data/tillson/tmp and /data before restart with "
            "RESUME_FULL_EVAL_ONLY=1 RUN_ID=vtgt20260520T223900Z nohup bash run_period_retrain_two_day_eval.sh"
        )
    return report


def _marker_path(target_period: str) -> Path:
    return THESIS_DIR / f"period_retrain_period_update_reported_{RUN_ID}_{target_period}.txt"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true", help="Emit JSON report on stdout")
    parser.add_argument("--regen-holdout", action="store_true")
    parser.add_argument("--regen-completed", choices=["p2", "p3", "p4"])
    parser.add_argument("--check-period-updates", action="store_true")
    args = parser.parse_args()

    actions: dict = {}
    if args.regen_holdout:
        actions["holdout"] = regenerate_holdout_plot()
    if args.regen_completed:
        plan = json.loads(PLAN.read_text())
        actions["completed"] = regenerate_completed_period_plot(args.regen_completed, plan)

    report = build_status_report()
    if args.check_period_updates and PLAN.exists():
        plan = json.loads(PLAN.read_text())
        updates = []
        for target in ("p2", "p3", "p4"):
            marker = _marker_path(target)
            completion = report["period_completion"].get(target, {})
            if not completion.get("complete"):
                continue
            if marker.exists():
                continue
            plot_info = regenerate_completed_period_plot(target, plan)
            if plot_info:
                marker.write_text(
                    json.dumps(
                        {
                            "reported_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                            **plot_info,
                        },
                        indent=2,
                    )
                    + "\n"
                )
                updates.append(plot_info)
        report["new_period_updates"] = updates

    report["actions"] = actions
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

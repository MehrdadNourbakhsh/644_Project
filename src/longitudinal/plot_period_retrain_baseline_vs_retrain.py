#!/usr/bin/env python3
"""Baseline (no retrain) vs period-retrain full-eval F1 plot, octowatch styling.

X-axis: GitHub repo first_seen (creation) date, binned every N days from period start
(default: every 7th day). Each point is F1 on VT-labeled repos whose first_seen falls
in that bin. Baseline and retrain share the same eval snapshot date (intersection
of available full_eval days with max joint VT-labeled overlap). Prefer eval days
on/after the bin's last creation day so repos have had time to accumulate features;
bins with zero predicted positives are omitted.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

LONG_ROOT = Path(__file__).resolve().parent
SYS_ROOT = LONG_ROOT.parent / "system"
OUT_ROOT = SYS_ROOT / "output"
OVERLAY_ROOT = LONG_ROOT / "data" / "readme_repair_prediction_overlays"

PLAN = Path(
    os.environ.get(
        "PERIOD_RETRAIN_PLAN",
        str(LONG_ROOT / "data" / "period_retrain_two_day_eval_plan.json"),
    )
)
BASELINE_EVAL = "CustomGitHubPhishingHA-ContentRepoStat1month"
OUT_PNG = LONG_ROOT / "period_retrain_baseline_vs_retrain.png"
OUT_CSV = LONG_ROOT / "data" / "period_retrain_baseline_vs_retrain_metrics.csv"
THRESHOLD = 5
DAY_STRIDE = 7
BENIGN_EVIDENCE_KINDS = {"release_manifest_vt", "release_ch_vt"}

PERIOD_COLORS = {
    "p1": "#7FA8D1",
    "p2": "#79BE8B",
    "p3": "#E3B95C",
    "p4": "#D98B7B",
}
F1_COLOR = "#009E73"

PERIODS = {
    "p1": {"suffix": "0910_1024", "start": "2025-09-10", "end": "2025-10-24"},
    "p2": {"suffix": "1025_1208", "start": "2025-10-25", "end": "2025-12-08"},
    "p3": {"suffix": "1209_0122", "start": "2025-12-09", "end": "2026-01-22"},
    "p4": {"suffix": "0123_0228", "start": "2026-01-23", "end": "2026-02-28"},
}
PLOT_PERIODS = ("p2", "p3")
VT_KINDS = ["readme_vt", "release_manifest_vt", "release_ch_vt"]
_LABEL_CACHE: dict[str, pd.DataFrame] = {}
_PRED_CACHE: dict[tuple[str, str], pd.DataFrame] = {}
_PRED_REPOS_CACHE: dict[tuple[str, str], set[str]] = {}
_README_REPOS_CACHE: dict[str, set[str]] = {}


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
    if period in _LABEL_CACHE:
        return _LABEL_CACHE[period]
    suffix = PERIODS[period]["suffix"]
    scores: dict[str, int] = {}
    evidence_kinds: dict[str, set[str]] = {}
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
                    evidence_kinds.setdefault(repo, set()).add(kind)
    cache = LONG_ROOT / "data" / "octowatch_pr_first_seen_cache" / f"{period}_5000_github_first_seen.parquet"
    fs = pd.read_parquet(cache)
    first_seen = pd.to_datetime(fs.get("ch_github_first_seen_at"), errors="coerce", utc=True).fillna(
        pd.to_datetime(fs.get("first_seen"), errors="coerce", utc=True)
    )
    fs_map = dict(zip(fs["repo_name"], first_seen))
    spec = PERIODS[period]
    rows = []
    for repo, score in scores.items():
        actual_positive = score >= THRESHOLD
        if not actual_positive and not (evidence_kinds.get(repo, set()) & BENIGN_EVIDENCE_KINDS):
            continue
        ts = fs_map.get(repo)
        if ts is None or pd.isna(ts):
            continue
        first_seen_day = ts.date().isoformat()
        if first_seen_day < spec["start"] or first_seen_day > spec["end"]:
            continue
        rows.append(
            {
                "repo_name": repo,
                "actual_positive": actual_positive,
                "first_seen_day": first_seen_day,
            }
        )
    frame = pd.DataFrame(rows)
    _LABEL_CACHE[period] = frame
    return frame


def _prediction_days_in_period(period: str, eval_name: str) -> list[str]:
    spec = PERIODS[period]
    days: list[str] = []
    paths = list(OUT_ROOT.glob(f"full_eval_*_{eval_name}_predictions.parquet"))
    paths.extend(OVERLAY_ROOT.glob(f"full_eval_*_{eval_name}_predictions.parquet"))
    for path in paths:
        parts = path.name.split("_")
        if len(parts) < 3:
            continue
        day = parts[2]
        if len(day) != 10 or day[4] != "-" or day[7] != "-":
            continue
        if spec["start"] <= day <= spec["end"]:
            days.append(day)
    return sorted(set(days))


def _stride_bucket_days(period: str, stride: int = DAY_STRIDE) -> list[str]:
    spec = PERIODS[period]
    start = pd.Timestamp(spec["start"])
    end = pd.Timestamp(spec["end"])
    days: list[str] = []
    cur = start
    while cur <= end:
        days.append(cur.date().isoformat())
        cur += pd.Timedelta(days=stride)
    return days


def _bucket_end_day(bucket_day: str, stride: int = DAY_STRIDE) -> str:
    """Last calendar day of a first_seen bin (inclusive)."""
    return (pd.Timestamp(bucket_day) + pd.Timedelta(days=stride - 1)).date().isoformat()


def _first_seen_bin_day(period: str, first_seen_day: str, stride: int = DAY_STRIDE) -> str:
    start = pd.Timestamp(PERIODS[period]["start"])
    d = pd.Timestamp(first_seen_day)
    offset = (d - start).days
    bucket_offset = (offset // stride) * stride
    return (start + pd.Timedelta(days=bucket_offset)).date().isoformat()


def _labels_for_first_seen_bin(period: str, bucket_day: str) -> pd.DataFrame:
    label_df = _label_frame(period)
    bins = label_df["first_seen_day"].map(lambda d: _first_seen_bin_day(period, d))
    return label_df.loc[bins == bucket_day].copy()


def _load_prediction_repos(eval_day: str, eval_name: str) -> set[str]:
    key = (eval_day, eval_name)
    if key not in _PRED_REPOS_CACHE:
        pred_path = _prediction_path(eval_day, eval_name)
        _PRED_REPOS_CACHE[key] = set(pd.read_parquet(pred_path, columns=["repo_name"])["repo_name"])
    return _PRED_REPOS_CACHE[key]


def _load_readme_repos(eval_day: str) -> set[str]:
    if eval_day not in _README_REPOS_CACHE:
        content_path = OUT_ROOT / "datasets" / eval_day / "features_contents.parquet"
        if not content_path.exists():
            _README_REPOS_CACHE[eval_day] = set()
            return _README_REPOS_CACHE[eval_day]
        content = pd.read_parquet(content_path, columns=["repo_name", "status_code"])
        status_ok = pd.to_numeric(content["status_code"], errors="coerce").eq(200)
        _README_REPOS_CACHE[eval_day] = set(content.loc[status_ok, "repo_name"])
    return _README_REPOS_CACHE[eval_day]


def _load_predictions(eval_day: str, eval_name: str) -> pd.DataFrame:
    key = (eval_day, eval_name)
    if key not in _PRED_CACHE:
        pred_path = _prediction_path(eval_day, eval_name)
        _PRED_CACHE[key] = pd.read_parquet(pred_path)
    return _PRED_CACHE[key]


def _prediction_path(eval_day: str, eval_name: str) -> Path:
    overlay = OVERLAY_ROOT / f"full_eval_{eval_day}_{eval_name}_predictions.parquet"
    if overlay.exists():
        return overlay
    return OUT_ROOT / f"full_eval_{eval_day}_{eval_name}_predictions.parquet"


def _candidate_eval_days(
    period: str, bucket_day: str, eval_name: str, *, allow_latest_fallback: bool
) -> list[str]:
    in_period = _prediction_days_in_period(period, eval_name)
    on_or_after = [d for d in in_period if d >= bucket_day]
    if on_or_after:
        return on_or_after
    if allow_latest_fallback and in_period:
        return [max(in_period)]
    return []


def _joint_overlap(label_repos: set[str], eval_day: str, baseline_eval: str, retrain_eval: str) -> int:
    return len(
        label_repos
        & _load_prediction_repos(eval_day, baseline_eval)
        & _load_prediction_repos(eval_day, retrain_eval)
        & _load_readme_repos(eval_day)
    )


def _metrics_from_merge(
    period: str,
    bucket_day: str,
    eval_day: str,
    eval_name: str,
    merged: pd.DataFrame,
    *,
    n_vt_labeled_prediction_overlap: int,
    n_missing_readme_excluded: int,
) -> dict:
    if merged.empty:
        return {
            "target_period": period,
            "first_seen_bucket": bucket_day,
            "eval_date": eval_day,
            "eval_name": eval_name,
            "n_vt_labeled_overlap": 0,
            "n_vt_labeled_prediction_overlap": n_vt_labeled_prediction_overlap,
            "n_missing_readme_excluded": n_missing_readme_excluded,
            "true_positives": 0,
            "pred_positives": 0,
            "actual_positives": 0,
            "true_negatives": 0,
            "false_positives": 0,
            "false_negatives": 0,
            "precision": math.nan,
            "recall": math.nan,
            "f1": math.nan,
            "mcc": math.nan,
            "prediction_path": str(
                _prediction_path(eval_day, eval_name)
            ),
        }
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
    f1 = _f1_score(tp, pred_pos, actual_pos)
    mcc = _mcc_score(tp, tn, fp, fn)
    return {
        "target_period": period,
        "first_seen_bucket": bucket_day,
        "eval_date": eval_day,
        "eval_name": eval_name,
        "n_vt_labeled_overlap": int(len(merged)),
        "n_vt_labeled_prediction_overlap": n_vt_labeled_prediction_overlap,
        "n_missing_readme_excluded": n_missing_readme_excluded,
        "true_positives": tp,
        "pred_positives": pred_pos,
        "actual_positives": actual_pos,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mcc": mcc,
        "prediction_path": str(
            _prediction_path(eval_day, eval_name)
        ),
    }


def _f1_score(tp: int, pred_pos: int, actual_pos: int) -> float:
    denom = pred_pos + actual_pos
    return (2 * tp / denom) if denom else math.nan


def _mcc_score(tp: int, tn: int, fp: int, fn: int) -> float:
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return ((tp * tn - fp * fn) / denom) if denom else math.nan


def _eval_day_candidates(shared_or_single: list[str], bucket_day: str) -> list[str]:
    """Prefer eval snapshots after the bin closes so features exist for late-bin repos."""
    bucket_end = _bucket_end_day(bucket_day)
    after_bin = [d for d in shared_or_single if d >= bucket_end]
    if after_bin:
        return after_bin
    on_or_after = [d for d in shared_or_single if d >= bucket_day]
    return on_or_after if on_or_after else shared_or_single


def _pick_eval_day(
    period: str,
    bucket_day: str,
    eval_name: str,
    label_repos: set[str],
    *,
    allow_latest_fallback: bool,
) -> str | None:
    candidates = _candidate_eval_days(
        period, bucket_day, eval_name, allow_latest_fallback=allow_latest_fallback
    )
    if not candidates:
        return None
    candidate_pool = _eval_day_candidates(candidates, bucket_day)
    eval_day = candidate_pool[0]
    best_overlap = -1
    for day in candidate_pool:
        overlap = len(
            label_repos & _load_prediction_repos(day, eval_name) & _load_readme_repos(day)
        )
        if overlap > best_overlap:
            best_overlap = overlap
            eval_day = day
    return eval_day if best_overlap > 0 else None


def _pick_paired_eval_day(
    period: str,
    bucket_day: str,
    baseline_eval: str,
    retrain_eval: str,
    label_repos: set[str],
    *,
    allow_latest_fallback: bool,
) -> str | None:
    base_days = set(_prediction_days_in_period(period, baseline_eval))
    retrain_days = set(_prediction_days_in_period(period, retrain_eval))
    shared = sorted(base_days & retrain_days)
    if not shared:
        if allow_latest_fallback:
            return _pick_eval_day(
                period,
                bucket_day,
                baseline_eval,
                label_repos,
                allow_latest_fallback=allow_latest_fallback,
            )
        return None
    candidate_pool = _eval_day_candidates(shared, bucket_day)
    eval_day = candidate_pool[0]
    best_overlap = -1
    for day in candidate_pool:
        overlap = _joint_overlap(label_repos, day, baseline_eval, retrain_eval)
        if overlap > best_overlap:
            best_overlap = overlap
            eval_day = day
    if best_overlap <= 0:
        return None
    return eval_day


def _bucket_metrics_at_eval_day(
    period: str,
    bucket_day: str,
    eval_day: str,
    eval_name: str,
) -> dict | None:
    labels = _labels_for_first_seen_bin(period, bucket_day)
    if labels.empty:
        return None
    pred = _load_predictions(eval_day, eval_name)
    merged_all = pred.merge(labels, on="repo_name", how="inner").drop_duplicates("repo_name")
    readme_repos = _load_readme_repos(eval_day)
    has_readme = merged_all["repo_name"].isin(readme_repos)
    merged = merged_all.loc[has_readme].copy()
    metrics = _metrics_from_merge(
        period,
        bucket_day,
        eval_day,
        eval_name,
        merged,
        n_vt_labeled_prediction_overlap=int(len(merged_all)),
        n_missing_readme_excluded=int((~has_readme).sum()),
    )
    if metrics["n_vt_labeled_overlap"] <= 0:
        return None
    return metrics


def _bucket_is_plottable(model_metrics: list[tuple[str, dict]]) -> bool:
    """Skip bins where either model made no positive predictions."""
    return all(metrics["pred_positives"] > 0 for _, metrics in model_metrics)


def _retrain_eval_by_period(plan: dict) -> dict[str, str]:
    run_id = plan.get("run_id")
    out: dict[str, str] = {}
    for item in plan["evals"]:
        eval_name = item["eval_name"]
        if run_id and run_id not in eval_name:
            continue
        if "vtgt20260520" in eval_name or "20260520T215646Z" in eval_name:
            continue
        out[item["target_period"]] = eval_name
    return out


def build_plot_rows(plan: dict) -> pd.DataFrame:
    retrain_eval_by_period = _retrain_eval_by_period(plan)
    rows: list[dict] = []
    for period in PLOT_PERIODS:
        retrain_eval = retrain_eval_by_period.get(period)
        for bucket_day in _stride_bucket_days(period):
            labels = _labels_for_first_seen_bin(period, bucket_day)
            if labels.empty:
                continue
            label_repos = set(labels["repo_name"])
            if retrain_eval:
                eval_day = _pick_paired_eval_day(
                    period,
                    bucket_day,
                    BASELINE_EVAL,
                    retrain_eval,
                    label_repos,
                    allow_latest_fallback=True,
                )
            else:
                eval_day = _pick_eval_day(
                    period,
                    bucket_day,
                    BASELINE_EVAL,
                    label_repos,
                    allow_latest_fallback=True,
                )
            if eval_day is None:
                continue
            base = _bucket_metrics_at_eval_day(
                period, bucket_day, eval_day, BASELINE_EVAL
            )
            if not base:
                continue
            model_metrics = [("baseline", base)]
            if retrain_eval:
                retrain = _bucket_metrics_at_eval_day(
                    period, bucket_day, eval_day, retrain_eval
                )
                if retrain:
                    model_metrics.append(("retrain", retrain))
            if not _bucket_is_plottable(model_metrics):
                continue
            for model_type, metrics in model_metrics:
                for metric in ("f1",):
                    rows.append(
                        {
                            "target_period": period,
                            "first_seen_bucket": bucket_day,
                            "eval_date": metrics["eval_date"],
                            "x_label": bucket_day,
                            "model_type": model_type,
                            "metric": metric,
                            "value": metrics[metric],
                            "n_vt_labeled_overlap": metrics["n_vt_labeled_overlap"],
                            "n_vt_labeled_prediction_overlap": metrics[
                                "n_vt_labeled_prediction_overlap"
                            ],
                            "n_missing_readme_excluded": metrics[
                                "n_missing_readme_excluded"
                            ],
                            "true_positives": metrics["true_positives"],
                            "pred_positives": metrics["pred_positives"],
                            "actual_positives": metrics["actual_positives"],
                        }
                    )
    return pd.DataFrame(rows)


def _period_date_bounds() -> list[tuple[str, float, float]]:
    bounds: list[tuple[str, float, float]] = []
    for period in PLOT_PERIODS:
        spec = PERIODS[period]
        left = pd.Timestamp(spec["start"])
        right = pd.Timestamp(spec["end"]) + pd.Timedelta(days=1)
        bounds.append((period, mdates.date2num(left), mdates.date2num(right)))
    return bounds


def _draw_period_background(ax: plt.Axes, period_bounds: list[tuple[str, float, float]]) -> None:
    for period, left, right in period_bounds:
        ax.axvspan(left, right, color=PERIOD_COLORS[period], alpha=0.18, zorder=0)
    for i in range(len(period_bounds) - 1):
        split = (period_bounds[i][2] + period_bounds[i + 1][1]) / 2
        ax.axvline(split, color="#bdbdbd", linewidth=0.8, linestyle="--", zorder=1)


def _draw_period_labels(
    ax: plt.Axes,
    period_bounds: list[tuple[str, float, float]],
    *,
    label_y_axes: float,
) -> None:
    from matplotlib.transforms import blended_transform_factory

    trans = blended_transform_factory(ax.transData, ax.transAxes)
    for period, left, right in period_bounds:
        ax.text(
            (left + right) / 2,
            label_y_axes,
            period.upper(),
            transform=trans,
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color="#555555",
            zorder=10,
            clip_on=False,
        )


def _configure_month_axis(ax: plt.Axes) -> None:
    month_ticks = pd.date_range("2025-10-01", "2026-02-01", freq="MS")
    month_ticks = month_ticks[
        (month_ticks >= pd.Timestamp(PERIODS["p2"]["start"]))
        & (month_ticks <= pd.Timestamp(PERIODS["p3"]["end"]))
    ]
    ax.set_xticks(month_ticks)
    ax.set_xticklabels([t.strftime("%b") for t in month_ticks], fontsize=6)
    ax.tick_params(axis="x", which="major", length=3, pad=2)
    ax.tick_params(axis="y", labelsize=7)
    ax.set_xlabel("Repo creation date", fontsize=7)


def plot(df: pd.DataFrame) -> None:
    df = df.copy()
    df["x"] = pd.to_datetime(df["x_label"])

    period_bounds = _period_date_bounds()
    x_min = period_bounds[0][1]
    x_max = mdates.date2num(pd.Timestamp(PERIODS["p3"]["end"]) + pd.Timedelta(days=1))

    fig, ax = plt.subplots(figsize=(3.5, 2))
    _draw_period_background(ax, period_bounds)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0.85, 1.0)
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.6, zorder=0)

    line_styles = {
        ("baseline", "f1"): {
            "color": F1_COLOR,
            "linestyle": "-",
            "linewidth": 1.5,
            "zorder": 3,
            "label": "Baseline F1",
        },
        ("retrain", "f1"): {
            "color": F1_COLOR,
            "linestyle": "--",
            "linewidth": 1.3,
            "zorder": 4,
            "label": "Retrain F1",
        },
    }

    for (model_type, metric), style in line_styles.items():
        sub = df[(df["model_type"] == model_type) & (df["metric"] == metric)].sort_values("x")
        sub = sub.dropna(subset=["value"])
        if sub.empty:
            continue
        plot_style = {k: v for k, v in style.items() if k != "label"}
        ax.plot(sub["x"], sub["value"], label=style["label"], **plot_style)

    ax.set_ylabel("F1", fontsize=8)
    legend = ax.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        fontsize=5.5,
        ncol=1,
    )
    legend.set_zorder(5)
    fig.canvas.draw()
    legend_bbox = legend.get_window_extent().transformed(ax.transAxes.inverted())
    label_y_axes = legend_bbox.y1 + 0.02
    _draw_period_labels(ax, period_bounds, label_y_axes=label_y_axes)
    _configure_month_axis(ax)

    fig.subplots_adjust(bottom=0.18)
    fig.savefig(OUT_PNG, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    plan = json.loads(PLAN.read_text())
    df = build_plot_rows(plan)
    df.to_csv(OUT_CSV, index=False)
    plot(df)
    print("WROTE", OUT_PNG)
    print("WROTE", OUT_CSV)
    print(f"DAY_STRIDE={DAY_STRIDE}")
    for period in PLOT_PERIODS:
        buckets = _stride_bucket_days(period)
        print(f"  {period} first_seen buckets ({len(buckets)}):", ", ".join(buckets))
    print(df.pivot_table(index=["target_period", "x_label", "model_type"], columns="metric", values="value"))


if __name__ == "__main__":
    main()

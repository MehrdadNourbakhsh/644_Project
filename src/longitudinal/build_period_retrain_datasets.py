#!/usr/bin/env python3
"""Build period-retrain dataset reports: HA base + period VT labels + optional model aug."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

LONG_ROOT = Path(__file__).resolve().parent
SYS_ROOT = LONG_ROOT.parent / "system"
RELEASE_ROOT = LONG_ROOT.parent.parent
DATASET_DIR = SYS_ROOT / "output" / "retraining" / "period_datasets"
BASE_MALICIOUS = RELEASE_ROOT / "data" / "retraining" / "readme-highactivity.csv"
THRESHOLD = 5
VT_KINDS = ["readme_vt", "release_manifest_vt", "release_ch_vt"]
BENIGN_EVIDENCE_KINDS = {"release_manifest_vt", "release_ch_vt"}

PERIODS = {
    "p1": {"suffix": "0910_1024", "start": "2025-09-10", "end": "2025-10-24"},
    "p2": {"suffix": "1025_1208", "start": "2025-10-25", "end": "2025-12-08"},
    "p3": {"suffix": "1209_0122", "start": "2025-12-09", "end": "2026-01-22"},
    "p4": {"suffix": "0123_0228", "start": "2026-01-23", "end": "2026-02-28"},
}

TRAIN_KEYS = {
    "p1": ["p1"],
    "p12": ["p1", "p2"],
    "p123": ["p1", "p2", "p3"],
}

PRIOR_EVAL = {
    "p12": "p1_to_p2",
    "p123": "p12_to_p3",
}


def read_repo_report(path: Path) -> set[str]:
    repos: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            if ":" in line:
                key, value = line.split(":", 1)
                if key.strip() != "repo_name":
                    continue
                repo = value.strip()
            else:
                repo = line
            if not repo:
                raise ValueError(f"empty repo at {path}:{line_no}")
            repos.add(repo)
    return repos


def write_repo_report(path: Path, repos: set[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for repo in sorted(repos):
            handle.write(f"repo_name:{repo}\n")


def _score_or_none(value) -> int | None:
    try:
        score = int(value)
    except (TypeError, ValueError):
        return None
    return score if score >= 0 else None


def _repos_for_row(row: dict) -> list[str]:
    if row.get("repo_name"):
        return [row["repo_name"]]
    repos = row.get("repo_names")
    return repos if isinstance(repos, list) else []


def period_label_rows(period: str) -> list[dict]:
    spec = PERIODS[period]
    suffix = spec["suffix"]
    scores: dict[str, int] = {}
    evidence_kinds: dict[str, set[str]] = {}
    for kind in VT_KINDS:
        path = LONG_ROOT / "data" / f"stratified_5000_zip_{period}_{suffix}_{kind}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"missing VT labels: {path}")
        with path.open(encoding="utf-8") as fh:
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
    if not cache.exists():
        raise FileNotFoundError(f"missing first_seen cache: {cache}")
    fs = pd.read_parquet(cache)
    first_seen = pd.to_datetime(fs.get("ch_github_first_seen_at"), errors="coerce", utc=True).fillna(
        pd.to_datetime(fs.get("first_seen"), errors="coerce", utc=True)
    )
    fs_map = dict(zip(fs["repo_name"], first_seen))
    rows: list[dict] = []
    for repo, score in scores.items():
        is_positive = score >= THRESHOLD
        if not is_positive and not (evidence_kinds.get(repo, set()) & BENIGN_EVIDENCE_KINDS):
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
                "vt_malicious": score,
                "is_positive": is_positive,
                "first_seen_day": first_seen_day,
            }
        )
    return rows


def offline_period_repos(train_key: str) -> tuple[set[str], set[str]]:
    malicious: set[str] = set()
    benign: set[str] = set()
    for period in TRAIN_KEYS[train_key]:
        for row in period_label_rows(period):
            if row["is_positive"]:
                malicious.add(row["repo_name"])
            else:
                benign.add(row["repo_name"])
    return malicious, benign


def vt_positive_repos(train_key: str) -> set[str]:
    repos: set[str] = set()
    for period in TRAIN_KEYS[train_key]:
        for row in period_label_rows(period):
            if row["is_positive"]:
                repos.add(row["repo_name"])
    return repos


def model_augment_malicious(train_key: str, prior_run_id: str, skip: bool) -> set[str]:
    if skip or train_key not in PRIOR_EVAL:
        return set()
    label = PRIOR_EVAL[train_key]
    prior_eval = f"CustomGitHubPhishingHA-ContentRepoStat-periodtrain-{prior_run_id}-{label}"
    pred_path = SYS_ROOT / "output" / f"{prior_eval}_predictions.parquet"
    if not pred_path.exists():
        raise FileNotFoundError(
            f"prior model predictions required for {train_key} augmentation: {pred_path}"
        )
    pred = pd.read_parquet(pred_path)
    if "predicted_label" not in pred.columns:
        raise KeyError(f"missing predicted_label in {pred_path}")
    model_positive = set(pred.loc[pred["predicted_label"].astype(int) == 1, "repo_name"])
    return model_positive & vt_positive_repos(train_key)


def build_train_key(
    train_key: str,
    run_id: str,
    prior_run_id: str | None,
    base_malicious: set[str],
    skip_model_aug: bool,
) -> dict:
    period_mal, period_ben = offline_period_repos(train_key)
    model_mal = model_augment_malicious(
        train_key, prior_run_id or run_id, skip=skip_model_aug
    )
    malicious = set(base_malicious) | period_mal | model_mal
    benign_period = period_ben - malicious

    mal_path = DATASET_DIR / f"periodtrain_{run_id}_{train_key}_malicious.txt"
    ben_path = DATASET_DIR / f"periodtrain_{run_id}_{train_key}_benign_period.txt"
    write_repo_report(mal_path, malicious)
    write_repo_report(ben_path, benign_period)

    stats = {
        "train_key": train_key,
        "malicious_report": str(mal_path),
        "benign_period_report": str(ben_path),
        "base_malicious": len(base_malicious),
        "period_malicious": len(period_mal),
        "model_augment_malicious": len(model_mal),
        "malicious_total": len(malicious),
        "benign_period_total": len(benign_period),
        "period_malicious_new_vs_base": len(period_mal - base_malicious),
        "model_augment_new_vs_union": len(model_mal - (base_malicious | period_mal)),
    }
    print("TRAIN_DATASET", json.dumps(stats, sort_keys=True))
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--train-key",
        choices=["p1", "p12", "p123", "all"],
        default="all",
    )
    parser.add_argument(
        "--prior-run-id",
        default=None,
        help="Run id for prior periodtrain prediction parquets (defaults to --run-id)",
    )
    parser.add_argument(
        "--skip-model-aug",
        action="store_true",
        help="Omit model-predicted VT-positive augmentation (offline base + period VT only)",
    )
    parser.add_argument(
        "--base-malicious",
        type=Path,
        default=BASE_MALICIOUS,
    )
    args = parser.parse_args()

    if not args.base_malicious.exists():
        raise FileNotFoundError(f"base malicious report missing: {args.base_malicious}")
    base_malicious = read_repo_report(args.base_malicious)
    print(f"BASE_MALICIOUS repos={len(base_malicious)} path={args.base_malicious}")

    keys = ["p1", "p12", "p123"] if args.train_key == "all" else [args.train_key]
    summary = []
    for key in keys:
        summary.append(
            build_train_key(
                key,
                args.run_id,
                args.prior_run_id,
                base_malicious,
                skip_model_aug=args.skip_model_aug,
            )
        )

    out = DATASET_DIR / f"periodtrain_{args.run_id}_build_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print("WROTE", out)


if __name__ == "__main__":
    main()

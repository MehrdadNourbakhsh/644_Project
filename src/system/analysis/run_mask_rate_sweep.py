#!/usr/bin/env python3
"""Train a small content-mask-rate sweep on the offline phishing retrain split."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import confusion_matrix, matthews_corrcoef

from ground_truth.features.content import get_contents
from ground_truth.features.multimodal import (
    eval_multimodal_features_cached,
    train_multimodal_model_with_files,
)
from ground_truth.features.stat import get_df


BASE_EXP = "CustomGitHubPhishingHA-ContentRepoStat-retrain"
MALICIOUS_ID = "custom_highactivity_phish_retrain"
BENIGN_ID = "1month_retrain"


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if "output_dir" not in config:
        config["output_dir"] = str(path.parent / "output")
    return config


def base_eval_config(rate: float) -> dict[str, Any]:
    suffix = f"{int(round(rate * 1000)):03d}"
    return {
        "name": f"CustomGitHubPhishingHA-ContentRepoStat-retrain-mask-sweep-{suffix}",
        "malicious": MALICIOUS_ID,
        "benign": BENIGN_ID,
        "class_obj": "repo",
        "nlp": "multimodal",
        "multimodal": {
            "nlp": True,
            "graph": False,
            "statistical": True,
            "content": True,
        },
        "use_multimodal": True,
        "event_data": "2020_apr2025",
        "num_epochs": 1,
        "class_imbalance_sensitivity": "1:1",
        "content_mask_rate": float(rate),
        "content_mask_strategy": "mask",
        "content_mask_augmentation_mode": "auxiliary",
        "content_mask_loss_weight": 1.0,
        "content_mask_feature_mode": "zero",
        "random_seed": 42,
        "skip_model_cache_write": True,
    }


def build_dataset(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    event_data = "2020_apr2025"
    malicious_df = get_df(config, MALICIOUS_ID, "repo", event_data)
    if "creation_date" in malicious_df.columns:
        malicious_df = malicious_df.drop(columns=["creation_date"])
    malicious_df["malicious"] = True

    benign_df = get_df(config, BENIGN_ID, "repo", event_data)
    benign_df = benign_df.drop_duplicates(subset=["repo_name"])
    benign_df["malicious"] = False
    benign_df = benign_df[~benign_df["repo_name"].isin(malicious_df["repo_name"])]

    combined = pd.concat([benign_df, malicious_df], ignore_index=True).reset_index(drop=True)

    split_path = (
        Path(config["output_dir"])
        / "transformer_model_cache"
        / "repo"
        / BASE_EXP
        / "train_test_split.parquet"
    )
    split = pd.read_parquet(split_path)
    split_map = split.set_index("repo_name")["set"]
    before_filter = len(combined)
    combined = combined[combined["repo_name"].isin(split_map.index)].copy().reset_index(drop=True)
    if len(combined) != len(split):
        missing = sorted(set(split["repo_name"]) - set(combined["repo_name"]))
        raise ValueError(f"split rows missing from current datasets, examples: {missing[:5]}")
    if before_filter != len(combined):
        print(
            f"Filtered current dataset from {before_filter} to {len(combined)} rows "
            "to match the original cached baseline split.",
            flush=True,
        )

    content_mal = get_contents(
        list(combined[combined["malicious"]]["repo_name"]),
        config,
        dataset_id=MALICIOUS_ID,
        identifier_key="repo_name",
    )
    content_ben = get_contents(
        list(combined[~combined["malicious"]]["repo_name"]),
        config,
        dataset_id=BENIGN_ID,
        identifier_key="repo_name",
    )
    content = pd.concat([content_ben, content_mal], ignore_index=True)
    content = content.merge(combined[["repo_name", "malicious"]], on="repo_name", how="right")
    if len(content) != len(combined):
        raise ValueError(f"content length mismatch: {len(content)} vs {len(combined)}")

    split_series = combined["repo_name"].map(split_map)
    if split_series.isna().any():
        missing = combined.loc[split_series.isna(), "repo_name"].head().tolist()
        raise ValueError(f"combined rows missing from split, examples: {missing}")

    train_idx = combined.index[split_series == "train"].to_numpy()
    test_idx = combined.index[split_series == "test"].to_numpy()
    if len(train_idx) != 80545 or len(test_idx) != 20137:
        raise ValueError(f"unexpected split sizes: train={len(train_idx)} test={len(test_idx)}")
    return combined, content, train_idx, test_idx


def statistical_features(combined: pd.DataFrame) -> pd.DataFrame:
    columns_to_drop = [
        "repo_name",
        "actor_login",
        "actor_id",
        "repo_id",
        "malicious",
        "package_name",
        "creation_date",
    ]
    if "tags" in combined.columns:
        columns_to_drop.append("tags")
    if "y_prob" in combined.columns:
        columns_to_drop.append("y_prob")
    return combined.drop(columns=columns_to_drop, errors="ignore")


def metrics_for_test(
    predictions: pd.DataFrame,
    combined: pd.DataFrame,
    test_idx: np.ndarray,
) -> dict[str, Any]:
    label_map = combined.set_index("repo_name")["malicious"].astype(int)
    test_repos = set(combined.loc[test_idx, "repo_name"])
    df = predictions[predictions["repo_name"].isin(test_repos)].copy()
    df["y_true"] = df["repo_name"].map(label_map).astype(int)
    y = df["y_true"].to_numpy()
    pred = df["predicted_label"].astype(int).to_numpy()
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel()]
    return {
        "n": int(len(df)),
        "n_malicious": int(y.sum()),
        "mcc": float(matthews_corrcoef(y, pred)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yml"))
    parser.add_argument(
        "--rates",
        type=float,
        nargs="+",
        default=[0.0, 0.01, 0.02, 0.05],
        help="Content mask rates to train.",
    )
    parser.add_argument(
        "--analysis-dir",
        type=Path,
        default=Path("output/analysis/mask_token_rate_sweep"),
    )
    args = parser.parse_args()

    config = load_config(args.config)
    out_dir = args.analysis_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    combined, content, train_idx, test_idx = build_dataset(config)
    stats = statistical_features(combined)
    repo_names = combined["repo_name"].tolist()
    y = combined["malicious"].astype(int).to_numpy()

    rows: list[dict[str, Any]] = []
    for rate in args.rates:
        eval_config = base_eval_config(rate)
        exp_name = eval_config["name"]
        cache_dir = Path(config["output_dir"]) / "transformer_model_cache" / "repo" / exp_name
        cache_dir.mkdir(parents=True, exist_ok=True)
        split_df = pd.DataFrame(
            {
                "repo_name": combined["repo_name"],
                "set": np.where(combined.index.isin(test_idx), "test", "train"),
            }
        )
        split_path = cache_dir / "train_test_split.parquet"
        if not split_path.exists():
            split_df.to_parquet(split_path, index=False)

        metrics_file = (
            Path(config["output_dir"])
            / "training_metrics"
            / exp_name
            / "repo"
            / "epoch_metrics.jsonl"
        )
        if metrics_file.exists():
            metrics_file.unlink()

        print(
            f"=== Training/evaluating {exp_name} "
            f"(content_mask_rate={rate}, strategy=mask) ===",
            flush=True,
        )
        train_multimodal_model_with_files(
            None,
            repo_names,
            config,
            exp_name=exp_name,
            class_obj="repo",
            y=y,
            train_idx=train_idx,
            test_idx=test_idx,
            statistical_features=stats,
            file_contents=content.copy(),
            pred=True,
            nlp=True,
            eval_config=eval_config,
            identifier_key="repo_name",
        )

        if not metrics_file.exists():
            raise FileNotFoundError(metrics_file)
        epoch_rows = [json.loads(line) for line in metrics_file.read_text().splitlines() if line.strip()]
        if not epoch_rows:
            raise ValueError(f"No epoch metrics written to {metrics_file}")
        best_epoch = max(epoch_rows, key=lambda d: d["eval_metrics"].get("mcc", float("-inf")))
        eval_metrics = best_epoch["eval_metrics"]
        threshold_results = eval_metrics.get("threshold_search_results", {})
        fixed_05 = threshold_results.get("0.5", {})
        row = {
            "exp_name": exp_name,
            "content_mask_rate": rate,
            "content_mask_strategy": eval_config["content_mask_strategy"],
            "content_mask_augmentation_mode": eval_config["content_mask_augmentation_mode"],
            "content_mask_loss_weight": eval_config["content_mask_loss_weight"],
            "content_mask_feature_mode": eval_config["content_mask_feature_mode"],
            "best_epoch": int(best_epoch.get("epoch", -1)),
            "n": int(eval_metrics.get("num_samples", len(test_idx))),
            "n_malicious": int(eval_metrics.get("class_distribution", {}).get("class_1", y[test_idx].sum())),
            "mcc_fixed_0_5": float(fixed_05.get("mcc", float("nan"))),
            "mcc_optimized": float(eval_metrics.get("mcc", float("nan"))),
            "optimal_threshold": float(eval_metrics.get("optimal_threshold", float("nan"))),
            "f1_optimized": float(eval_metrics.get("f1", float("nan"))),
            "train_loss": float(best_epoch.get("train_loss", float("nan"))),
            "metrics_path": str(metrics_file),
        }
        rows.append(row)
        metrics = pd.DataFrame(rows)
        metrics.to_csv(out_dir / "mask_rate_sweep_full_content_metrics.csv", index=False)
        (out_dir / "mask_rate_sweep_full_content_metrics.json").write_text(
            json.dumps(rows, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(row, indent=2), flush=True)

        if cache_dir.exists():
            shutil.rmtree(cache_dir)
            print(f"Removed diagnostic cache to preserve disk space: {cache_dir}", flush=True)

    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

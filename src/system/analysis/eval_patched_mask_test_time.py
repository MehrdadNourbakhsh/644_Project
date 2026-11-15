#!/usr/bin/env python3
"""Evaluate content-mask models under test-time content masking.

This trains the requested small-rate diagnostic model in memory, then evaluates
the same held-out split under three content conditions: original README/content,
empty content, and literal tokenizer [MASK].
"""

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
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, matthews_corrcoef, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

from analysis.run_mask_rate_sweep import build_dataset, load_config, statistical_features
from ground_truth.features.multimodal import evaluate_multimodal_model, train_multimodal_model_with_files


def eval_config_for_rate(rate: float, mask_strategy: str) -> dict[str, Any]:
    suffix = f"{int(round(rate * 1000)):03d}"
    return {
        "name": f"CustomGitHubPhishingHA-ContentRepoStat-retrain-mask-testtime-{suffix}",
        "malicious": "custom_highactivity_phish_retrain",
        "benign": "1month_retrain",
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
        "class_imbalance_sensitivity": "1:1",
        "content_mask_rate": float(rate),
        "content_mask_strategy": mask_strategy,
        "content_mask_augmentation_mode": "auxiliary",
        "content_mask_loss_weight": 1.0,
        "content_mask_feature_mode": "zero",
        "random_seed": 42,
        "skip_model_cache_write": True,
    }


def normalize_stats(stats: pd.DataFrame, train_idx: np.ndarray) -> pd.DataFrame:
    scaler = StandardScaler()
    scaler.fit(stats.iloc[train_idx])
    return pd.DataFrame(scaler.transform(stats), columns=stats.columns, index=stats.index)


def make_file_inputs(
    tokenizer: Any,
    content: pd.DataFrame,
    repo_names: list[str],
    condition: str,
    max_length: int,
) -> dict[str, torch.Tensor]:
    aligned = content.set_index("repo_name").reindex(repo_names).reset_index()
    readmes = aligned["readme"].fillna("").replace({None: ""})

    if condition == "full_content":
        texts = readmes.tolist()
    elif condition == "empty_content":
        texts = [""] * len(repo_names)
    elif condition == "literal_mask_token":
        texts = [tokenizer.mask_token or "[MASK]"] * len(repo_names)
    else:
        raise ValueError(f"Unknown test condition: {condition}")

    return tokenizer(
        texts,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding=True,
    )


def metric_rows_from_probs(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    positive = probs[:, 1] if probs.ndim == 2 else probs
    thresholds = np.arange(0.0, 1.05, 0.05)

    def metrics_at(threshold: float) -> dict[str, Any]:
        pred = (positive >= threshold).astype(int)
        tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_true, pred, labels=[0, 1]).ravel()]
        return {
            "threshold": float(threshold),
            "mcc": float(matthews_corrcoef(y_true, pred)),
            "accuracy": float(accuracy_score(y_true, pred)),
            "precision": float(precision_score(y_true, pred, zero_division=0)),
            "recall": float(recall_score(y_true, pred, zero_division=0)),
            "f1": float(f1_score(y_true, pred, zero_division=0)),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        }

    fixed = metrics_at(0.5)
    best = max((metrics_at(float(t)) for t in thresholds), key=lambda row: row["mcc"])
    return {
        "mcc_fixed_0_5": fixed["mcc"],
        "tn_fixed_0_5": fixed["tn"],
        "fp_fixed_0_5": fixed["fp"],
        "fn_fixed_0_5": fixed["fn"],
        "tp_fixed_0_5": fixed["tp"],
        "mcc_optimized": best["mcc"],
        "optimal_threshold": best["threshold"],
        "tn_optimized": best["tn"],
        "fp_optimized": best["fp"],
        "fn_optimized": best["fn"],
        "tp_optimized": best["tp"],
        "f1_optimized": best["f1"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yml"))
    parser.add_argument("--rates", type=float, nargs="+", default=[0.01])
    parser.add_argument(
        "--train-mask-strategy",
        choices=["mask", "empty"],
        default="mask",
        help="Training replacement for masked-content samples.",
    )
    parser.add_argument(
        "--analysis-dir",
        type=Path,
        default=Path("output/analysis/mask_token_test_time_patched"),
    )
    args = parser.parse_args()

    config = load_config(args.config)
    out_dir = args.analysis_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    combined, content, train_idx, test_idx = build_dataset(config)
    stats = statistical_features(combined)
    normalized_stats = normalize_stats(stats, train_idx)
    repo_names = combined["repo_name"].tolist()
    y = combined["malicious"].astype(int).to_numpy()
    y_test = y[test_idx]

    rows: list[dict[str, Any]] = []
    file_max_length = int(config.get("file_contents", {}).get("max_length", 256))

    for rate in args.rates:
        eval_config = eval_config_for_rate(rate, args.train_mask_strategy)
        exp_name = eval_config["name"]
        cache_dir = Path(config["output_dir"]) / "transformer_model_cache" / "repo" / exp_name
        cache_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "repo_name": combined["repo_name"],
                "set": np.where(combined.index.isin(test_idx), "test", "train"),
            }
        ).to_parquet(cache_dir / "train_test_split.parquet", index=False)

        print(
            f"=== Training {exp_name} with content_mask_rate={rate}, "
            f"strategy={args.train_mask_strategy} ===",
            flush=True,
        )
        model, tokenizer, repo_to_idx = train_multimodal_model_with_files(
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

        for condition in ["full_content", "empty_content", "literal_mask_token"]:
            print(f"--- Evaluating {exp_name}: {condition} ---", flush=True)
            file_inputs = make_file_inputs(tokenizer, content.copy(), repo_names, condition, file_max_length)
            _, _, probs = evaluate_multimodal_model(
                model,
                tokenizer,
                repo_to_idx,
                None,
                repo_names,
                y,
                torch.tensor(test_idx, dtype=torch.long),
                config,
                statistical_features=normalized_stats,
                nlp=True,
                optimize_threshold=False,
                return_preds=True,
                extract_embeddings=False,
                file_inputs=file_inputs,
                eval_config=eval_config,
            )
            row = {
                "exp_name": exp_name,
                "content_mask_rate": float(rate),
                "train_mask_strategy": args.train_mask_strategy,
                "content_mask_augmentation_mode": eval_config["content_mask_augmentation_mode"],
                "content_mask_loss_weight": eval_config["content_mask_loss_weight"],
                "content_mask_feature_mode": eval_config["content_mask_feature_mode"],
                "test_condition": condition,
                "n": int(len(y_test)),
                "n_malicious": int(y_test.sum()),
            }
            row.update(metric_rows_from_probs(y_test, probs))
            rows.append(row)
            print(json.dumps(row, indent=2), flush=True)

        if cache_dir.exists():
            shutil.rmtree(cache_dir)
            print(f"Removed diagnostic cache to preserve disk space: {cache_dir}", flush=True)

        metrics = pd.DataFrame(rows)
        metrics.to_csv(out_dir / "patched_mask_test_time_metrics.csv", index=False)
        (out_dir / "patched_mask_test_time_metrics.json").write_text(
            json.dumps(rows, indent=2), encoding="utf-8"
        )

    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

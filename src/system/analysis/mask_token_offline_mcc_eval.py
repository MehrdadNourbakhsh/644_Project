#!/usr/bin/env python3
"""Offline MCC comparison for content mask-token training.

This script is intentionally offline: it reads cached model/evaluation
artifacts for the phishing content+repo+stat experiment (non-retrain),
reuses the cached train/test split, and runs local cached-model inference
for the test-time content-mask condition.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import confusion_matrix, matthews_corrcoef

from ground_truth.features.multimodal import evaluate_multimodal_model
from ground_truth.transformer_utils import get_tokenizer, load_cached_transformer_model


DEFAULT_RUNS = {
    "baseline": {
        "exp_name": "CustomGitHubPhishingHA-ContentRepoStat",
        "timestamp": "20251205_044448",
        "label": "Baseline training",
    },
    "masked": {
        "exp_name": "CustomGitHubPhishingHA-ContentRepoStat-Mask20",
        "timestamp": "20260519_054913",
        "label": "20% [MASK] training",
    },
}


def latest_embedding_timestamp(output_dir: Path, exp_name: str) -> str:
    emb_dir = output_dir / "evals" / exp_name / "embeddings"
    candidates = sorted(emb_dir.glob("metadata_*.json"))
    if not candidates:
        raise FileNotFoundError(f"No metadata_*.json found in {emb_dir}")
    # Keep timestamp ordering simple/transparent (YYYYMMDD_HHMMSS lexical sort).
    latest = candidates[-1].stem.removeprefix("metadata_")
    return latest


def resolve_timestamp(output_dir: Path, exp_name: str, requested: str | None) -> str:
    if requested:
        return requested
    return latest_embedding_timestamp(output_dir, exp_name)


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if "output_dir" not in config:
        config["output_dir"] = str(path.parent / "output")
    return config


def find_eval_config(config: dict[str, Any], exp_name: str) -> dict[str, Any]:
    for eval_config in config.get("evals", []):
        if eval_config.get("name") == exp_name:
            return eval_config
    raise KeyError(f"Could not find eval config for {exp_name!r}")


def load_run_frame(output_dir: Path, exp_name: str, timestamp: str) -> pd.DataFrame:
    emb_dir = output_dir / "evals" / exp_name / "embeddings"
    meta_path = emb_dir / f"metadata_{timestamp}.json"
    labels_path = emb_dir / f"true_labels_{timestamp}.npy"
    preds_path = emb_dir / f"predictions_{timestamp}.npy"
    probs_path = emb_dir / f"probabilities_{timestamp}.npy"

    for path in [meta_path, labels_path, preds_path, probs_path]:
        if not path.exists():
            raise FileNotFoundError(path)

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    labels = np.load(labels_path).astype(int)
    preds = np.load(preds_path).astype(int)
    probs = np.load(probs_path)
    repo_names = metadata["repo_names"]

    if not (len(repo_names) == len(labels) == len(preds) == len(probs)):
        raise ValueError(f"Artifact length mismatch for {exp_name} @ {timestamp}")

    return pd.DataFrame(
        {
            "repo_name": repo_names,
            "y_true": labels,
            "y_pred": preds,
            "prediction_prob_1": probs[:, 1],
        }
    )


def metric_row(
    *,
    model_key: str,
    model_label: str,
    test_condition: str,
    frame: pd.DataFrame,
    metric_mode: str,
) -> dict[str, Any]:
    y_true = frame["y_true"].astype(int).to_numpy()
    prob = frame["prediction_prob_1"].astype(float).to_numpy()

    def metrics_at_threshold(threshold: float) -> tuple[float, tuple[int, int, int, int]]:
        y_pred_local = (prob >= threshold).astype(int)
        cm_local = confusion_matrix(y_true, y_pred_local, labels=[0, 1])
        tn_local, fp_local, fn_local, tp_local = [int(x) for x in cm_local.ravel()]
        return float(matthews_corrcoef(y_true, y_pred_local)), (tn_local, fp_local, fn_local, tp_local)

    mcc_fixed, (tn_fixed, fp_fixed, fn_fixed, tp_fixed) = metrics_at_threshold(0.5)
    thresholds = np.arange(0.0, 1.001, 0.01)
    best_threshold = 0.5
    best_mcc = mcc_fixed
    best_conf = (tn_fixed, fp_fixed, fn_fixed, tp_fixed)
    for threshold in thresholds:
        mcc_t, conf_t = metrics_at_threshold(float(threshold))
        if mcc_t > best_mcc:
            best_mcc = mcc_t
            best_threshold = float(threshold)
            best_conf = conf_t

    if metric_mode == "optimized":
        chosen_mcc = best_mcc
        chosen_threshold = best_threshold
        tn, fp, fn, tp = best_conf
    elif metric_mode == "fixed_0_5":
        chosen_mcc = mcc_fixed
        chosen_threshold = 0.5
        tn, fp, fn, tp = tn_fixed, fp_fixed, fn_fixed, tp_fixed
    else:
        raise ValueError(f"Unsupported metric_mode: {metric_mode!r}")

    return {
        "model_key": model_key,
        "model_label": model_label,
        "test_condition": test_condition,
        "metric_mode": metric_mode,
        "threshold_used": float(chosen_threshold),
        "mcc_fixed_0_5": float(mcc_fixed),
        "mcc_optimized": float(best_mcc),
        "n": int(len(frame)),
        "n_malicious": int(y_true.sum()),
        "mcc": float(chosen_mcc),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def load_split(output_dir: Path, split_source_exp: str) -> pd.DataFrame:
    split_path = (
        output_dir
        / "transformer_model_cache"
        / "repo"
        / split_source_exp
        / "train_test_split.parquet"
    )
    if not split_path.exists():
        raise FileNotFoundError(split_path)
    split = pd.read_parquet(split_path)
    if set(split.columns) != {"repo_name", "set"}:
        raise ValueError(f"Unexpected split schema in {split_path}: {split.columns.tolist()}")
    if split["repo_name"].duplicated().any():
        raise ValueError(f"Duplicate repo_name entries in {split_path}")
    return split


def normalize_stats(raw_stats: pd.DataFrame, model_metadata: dict[str, Any]) -> pd.DataFrame:
    scaler_params = model_metadata.get("stat_scaler_params") or {}
    mean = np.asarray(scaler_params.get("mean"), dtype=np.float64)
    std = np.asarray(scaler_params.get("std"), dtype=np.float64)
    if len(mean) == 0 or len(std) == 0:
        raise ValueError("Cached model metadata does not contain stat_scaler_params")
    if raw_stats.shape[1] != len(mean):
        raise ValueError(
            f"Stat feature count mismatch: raw={raw_stats.shape[1]} metadata={len(mean)}"
        )
    safe_std = np.where(std == 0, 1.0, std)
    values = (raw_stats.fillna(0).to_numpy(dtype=np.float64) - mean) / safe_std
    return pd.DataFrame(values, columns=raw_stats.columns, index=raw_stats.index)


def run_content_mask_inference(
    *,
    config: dict[str, Any],
    output_dir: Path,
    exp_name: str,
    timestamp: str,
    repo_names: list[str],
    labels: np.ndarray,
    test_positions: np.ndarray,
    eval_config: dict[str, Any],
    content_condition: str,
) -> pd.DataFrame:
    model, model_metadata = load_cached_transformer_model(config, exp_name, "repo")
    if model is None:
        raise ValueError(f"No cached model for {exp_name}")

    model_name = model_metadata.get(
        "model_name",
        config.get("transformer", {}).get("model_name", "answerdotai/ModernBERT-base"),
    )
    tokenizer = get_tokenizer(model, model_name=model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    raw_stats_path = (
        output_dir
        / "evals"
        / exp_name
        / "embeddings"
        / f"raw_statistical_features_{timestamp}.parquet"
    )
    if not raw_stats_path.exists():
        raise FileNotFoundError(raw_stats_path)
    raw_stats = pd.read_parquet(raw_stats_path)
    stat_df = normalize_stats(raw_stats, model_metadata)

    mask_token = tokenizer.mask_token or "[MASK]"
    file_max_length = int(
        model_metadata.get(
            "file_max_length",
            config.get("file_contents", {}).get("max_length", 256),
        )
    )
    if content_condition == "literal_mask_token":
        texts = [mask_token] * len(repo_names)
    elif content_condition == "empty_content":
        texts = [""] * len(repo_names)
    else:
        raise ValueError(f"Unsupported content_condition: {content_condition!r}")
    file_inputs = tokenizer(
        texts,
        return_tensors="pt",
        truncation=True,
        max_length=file_max_length,
        padding=True,
    )

    indices = torch.tensor(test_positions, dtype=torch.long)
    _, preds, probs = evaluate_multimodal_model(
        model,
        tokenizer,
        None,
        None,
        repo_names,
        labels,
        indices,
        config,
        statistical_features=stat_df,
        nlp=bool(eval_config.get("multimodal", {}).get("nlp", False)),
        optimize_threshold=False,
        return_preds=True,
        extract_embeddings=False,
        file_inputs=file_inputs,
        eval_config=eval_config,
    )

    return pd.DataFrame(
        {
            "repo_name": np.asarray(repo_names)[test_positions],
            "y_true": labels[test_positions].astype(int),
            "y_pred": preds.astype(int),
            "prediction_prob_1": probs[:, 1],
        }
    )


def plot_mcc(metrics: pd.DataFrame, out_dir: Path) -> list[Path]:
    paths: list[Path] = []
    color_map = {
        "full_content": "#4C78A8",
        "test_time_content_mask": "#F58518",
    }

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    x = np.arange(metrics["model_label"].nunique())
    width = 0.36
    ordered_models = ["baseline", "masked"]
    labels = [
        metrics.loc[metrics["model_key"] == key, "model_label"].iloc[0]
        for key in ordered_models
    ]
    for offset, condition in [(-width / 2, "full_content"), (width / 2, "test_time_content_mask")]:
        vals = [
            metrics[
                (metrics["model_key"] == key)
                & (metrics["test_condition"] == condition)
            ]["mcc"].iloc[0]
            for key in ordered_models
        ]
        bars = ax.bar(
            x + offset,
            vals,
            width,
            label=condition.replace("_", " "),
            color=color_map[condition],
        )
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("MCC on held-out offline test split")
    ax.set_ylim(0, max(1.0, metrics["mcc"].max() + 0.08))
    ax.set_title("[MASK] training vs. test-time content masking")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = out_dir / "mask_token_offline_mcc_grouped.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    paths.append(path)

    pivot = metrics.pivot(index="model_key", columns="test_condition", values="mcc")
    delta = pivot["test_time_content_mask"] - pivot["full_content"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bars = ax.bar(
        [labels[ordered_models.index(k)] for k in delta.index],
        [delta[k] for k in delta.index],
        color=["#54A24B" if delta[k] >= 0 else "#E45756" for k in delta.index],
    )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.bar_label(bars, fmt="%+.3f", padding=3, fontsize=9)
    ax.set_ylabel("MCC change when content is [MASK] at test time")
    ax.set_title("Robustness to missing README/content")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = out_dir / "mask_token_offline_mcc_delta.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    paths.append(path)

    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yml"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--analysis-dir", type=Path, default=Path("output/analysis/mask_token_offline_mcc"))
    parser.add_argument("--skip-masked-inference", action="store_true")
    parser.add_argument(
        "--masked-content-condition",
        choices=["literal_mask_token", "empty_content"],
        default="literal_mask_token",
        help="How to replace README/content during the masked-content inference rerun.",
    )
    parser.add_argument(
        "--baseline-exp-name",
        type=str,
        default=DEFAULT_RUNS["baseline"]["exp_name"],
    )
    parser.add_argument(
        "--baseline-timestamp",
        type=str,
        default=None,
        help="Embedding artifact timestamp for baseline run (auto-detect latest if omitted).",
    )
    parser.add_argument(
        "--baseline-label",
        type=str,
        default=DEFAULT_RUNS["baseline"]["label"],
    )
    parser.add_argument(
        "--mask-exp-name",
        type=str,
        default=DEFAULT_RUNS["masked"]["exp_name"],
    )
    parser.add_argument(
        "--mask-timestamp",
        type=str,
        default=None,
        help="Embedding artifact timestamp for mask run (auto-detect latest if omitted).",
    )
    parser.add_argument(
        "--mask-label",
        type=str,
        default=DEFAULT_RUNS["masked"]["label"],
    )
    parser.add_argument(
        "--metric-mode",
        choices=["optimized", "fixed_0_5"],
        default="optimized",
        help="Which thresholding regime to plot as MCC.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    output_dir = args.output_dir or Path(config["output_dir"])
    out_dir = args.analysis_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = {
        "baseline": {
            "exp_name": args.baseline_exp_name,
            "timestamp": resolve_timestamp(output_dir, args.baseline_exp_name, args.baseline_timestamp),
            "label": args.baseline_label,
        },
        "masked": {
            "exp_name": args.mask_exp_name,
            "timestamp": resolve_timestamp(output_dir, args.mask_exp_name, args.mask_timestamp),
            "label": args.mask_label,
        },
    }

    split = load_split(output_dir, runs["baseline"]["exp_name"])
    split_map = split.set_index("repo_name")["set"]

    run_frames: dict[str, pd.DataFrame] = {}
    metrics_rows: list[dict[str, Any]] = []
    masked_prediction_paths: list[str] = []

    for key, run in runs.items():
        frame = load_run_frame(output_dir, run["exp_name"], run["timestamp"])
        frame["set"] = frame["repo_name"].map(split_map)
        if frame["set"].isna().any():
            raise ValueError(f"{key} has rows not covered by cached split")
        test_frame = frame[frame["set"] == "test"].copy()
        run_frames[key] = frame
        metrics_rows.append(
            metric_row(
                model_key=key,
                model_label=run["label"],
                test_condition="full_content",
                frame=test_frame,
                metric_mode=args.metric_mode,
            )
        )

    baseline_names = run_frames["baseline"]["repo_name"].tolist()
    mask_names = run_frames["masked"]["repo_name"].tolist()
    if baseline_names != mask_names:
        raise ValueError("Baseline and masked-run artifacts do not use the same repo order")

    labels = run_frames["baseline"]["y_true"].to_numpy(dtype=int)
    if not np.array_equal(labels, run_frames["masked"]["y_true"].to_numpy(dtype=int)):
        raise ValueError("Baseline and masked-run labels differ")

    test_positions = np.flatnonzero(run_frames["baseline"]["set"].to_numpy() == "test")

    if not args.skip_masked_inference:
        for key, run in runs.items():
            eval_config = find_eval_config(config, run["exp_name"])
            masked_frame = run_content_mask_inference(
                config=config,
                output_dir=output_dir,
                exp_name=run["exp_name"],
                timestamp=run["timestamp"],
                repo_names=baseline_names,
                labels=labels,
                test_positions=test_positions,
                eval_config=eval_config,
                content_condition=args.masked_content_condition,
            )
            masked_path = out_dir / f"{key}_test_time_content_mask_predictions.parquet"
            masked_frame.to_parquet(masked_path, index=False)
            masked_prediction_paths.append(str(masked_path))
            metrics_rows.append(
                metric_row(
                    model_key=key,
                    model_label=run["label"],
                    test_condition="test_time_content_mask",
                    frame=masked_frame,
                    metric_mode=args.metric_mode,
                )
            )

    metrics = pd.DataFrame(metrics_rows)
    metrics = metrics.sort_values(["model_key", "test_condition"]).reset_index(drop=True)
    metrics_csv = out_dir / "mask_token_offline_mcc_metrics.csv"
    metrics_json = out_dir / "mask_token_offline_mcc_summary.json"
    metrics.to_csv(metrics_csv, index=False)

    plot_paths = plot_mcc(metrics, out_dir)

    summary = {
        "comparison": "held-out offline test split only",
        "split_source": str(
            output_dir
            / "transformer_model_cache"
            / "repo"
            / runs["baseline"]["exp_name"]
            / "train_test_split.parquet"
        ),
        "n_test": int(len(test_positions)),
        "n_test_malicious": int(labels[test_positions].sum()),
        "runs": runs,
        "masked_content_condition": args.masked_content_condition,
        "metrics": metrics.to_dict(orient="records"),
        "metrics_csv": str(metrics_csv),
        "plots": [str(path) for path in plot_paths],
        "masked_prediction_paths": masked_prediction_paths,
        "fairness_notes": [
            "All MCC values are computed on the same cached held-out split.",
            "Full-content rows use saved cached-model predictions from the same repo order.",
            "Test-time content masking reruns inference with only README/content replaced according to masked_content_condition.",
            "No online/full-eval discovery rows are used.",
        ],
    }
    metrics_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(metrics.to_string(index=False))
    print(f"Wrote {metrics_csv}")
    print(f"Wrote {metrics_json}")
    for path in plot_paths:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()

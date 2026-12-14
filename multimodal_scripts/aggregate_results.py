from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "src/system/output_imbalanced/baseline_results"
DATA = ROOT / "imbalanced_data"

MODALITIES = ["C", "T", "G", "CT", "CG", "TG", "CTG"]

METRICS = [
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "mcc",
    "roc_auc",
    "average_precision",
    "false_positive_rate",
    "false_negative_rate"
]

cohort = pd.read_parquet(DATA / "clean_cohort.parquet")

fold_results = []
summary_results = []
pooled_results = []
progress = []

for modality in MODALITIES:

    rows = []
    predictions = []

    for fold in range(1, 6):

        name = f"Imbalanced-{modality}-Fold{fold}"

        metrics_file = RESULTS / f"{name}_metrics.json"
        predictions_file = RESULTS / f"{name}_test_predictions.csv"

        if not metrics_file.exists() or not predictions_file.exists():
            continue

        with metrics_file.open() as f:
            metrics = json.load(f)

        metrics["modality"] = modality

        rows.append(metrics)
        fold_results.append(metrics)

        pred = pd.read_csv(predictions_file)
        pred["outer_fold"] = fold
        predictions.append(pred)

    progress.append({
        "modality": modality,
        "completed_folds": len(rows),
        "required_folds": 5
    })

    print(f"{modality}: {len(rows)}/5 folds completed")

    if len(rows) != 5:
        continue

    frame = pd.DataFrame(rows)

    summary = {"modality": modality}

    for metric in METRICS:
        summary[f"{metric}_mean"] = frame[metric].mean()
        summary[f"{metric}_std"] = frame[metric].std(ddof=1)

    summary_results.append(summary)

    pooled = pd.concat(predictions, ignore_index=True)

    assert len(pooled) == 1099
    assert pooled["repo_name"].is_unique
    assert set(pooled["repo_name"]) == set(cohort["repo_name"])

    expected_labels = cohort.set_index("repo_name")["label"]

    assert pooled["repo_name"].map(expected_labels).eq(
        pooled["label"]
    ).all()

    y = pooled["label"].astype(int).to_numpy()
    prob = pooled["prediction_prob_1"].to_numpy()

    assert np.isfinite(prob).all()
    assert ((prob >= 0) & (prob <= 1)).all()
    assert (y == 0).sum() == 1068
    assert (y == 1).sum() == 31

    pred = (prob >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    pooled_metrics = {
        "modality": modality,
        "repositories": len(pooled),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "specificity": tn / (tn + fp),
        "f1": f1_score(y, pred, zero_division=0),
        "mcc": matthews_corrcoef(y, pred),
        "roc_auc": roc_auc_score(y, prob),
        "average_precision": average_precision_score(y, prob),
        "false_positive_rate": fp / (fp + tn),
        "false_negative_rate": fn / (fn + tp),
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp
    }

    pooled_results.append(pooled_metrics)

    pooled.to_csv(
        RESULTS / f"{modality}_pooled_predictions.csv",
        index=False
    )

pd.DataFrame(progress).to_csv(
    RESULTS / "experiment_progress.csv",
    index=False
)

if fold_results:
    pd.DataFrame(fold_results).to_csv(
        RESULTS / "all_fold_metrics.csv",
        index=False
    )

if summary_results:
    pd.DataFrame(summary_results).to_csv(
        RESULTS / "cross_validation_summary.csv",
        index=False
    )

if pooled_results:

    final = pd.DataFrame(pooled_results)

    final.to_csv(
        RESULTS / "pooled_baseline_results.csv",
        index=False
    )

    print("\n===== POOLED BASELINE RESULTS =====")

    print(
        final[
            [
                "modality",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "mcc",
                "roc_auc",
                "average_precision"
            ]
        ].round(4).to_string(index=False)
    )

print(f"\nCompleted experiments: {len(fold_results)}/35")
print(f"Completed modality configurations: {len(pooled_results)}/7")
print(f"Results directory: {RESULTS}")


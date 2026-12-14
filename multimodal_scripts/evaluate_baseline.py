from pathlib import Path
import sys
import json
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "src/system/output_multimodal"
DATA = ROOT / "multimodal_data"

experiment = sys.argv[1]

predictions = pd.read_parquet(
    OUTPUT / f"{experiment}_predictions.parquet"
)

actual_split = pd.read_parquet(
    OUTPUT / "transformer_model_cache/repo" /
    experiment / "train_test_split.parquet"
)

expected = pd.read_csv(
    DATA / "expected_baseline_split.csv"
)

df = expected.merge(
    actual_split,
    on="repo_name",
    validate="one_to_one"
).merge(
    predictions,
    on="repo_name",
    validate="one_to_one"
)

assert len(df) == 2580
assert (df["split"] == df["set"]).all()

print("Train/test split verification: PASSED")

test = df[df["set"] == "test"].copy()

assert len(test) == 517
assert test["prediction_prob_1"].between(0, 1).all()

y_true = test["label"].to_numpy()
y_prob = test["prediction_prob_1"].to_numpy()

# Fixed threshold for consistent comparison
y_pred = (y_prob >= 0.5).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_true, y_pred, labels=[0, 1]
).ravel()

metrics = {
    "experiment": experiment,
    "test_samples": len(test),
    "threshold": 0.5,
    "accuracy": accuracy_score(y_true, y_pred),
    "precision": precision_score(y_true, y_pred, zero_division=0),
    "recall": recall_score(y_true, y_pred, zero_division=0),
    "specificity": tn / (tn + fp),
    "f1": f1_score(y_true, y_pred, zero_division=0),
    "roc_auc": roc_auc_score(y_true, y_prob),
    "average_precision": average_precision_score(y_true, y_prob),
    "mcc": matthews_corrcoef(y_true, y_pred),
    "true_negatives": int(tn),
    "false_positives": int(fp),
    "false_negatives": int(fn),
    "true_positives": int(tp)
}

print("\n" + "=" * 60)
print(experiment, "- TEST RESULTS")
print("=" * 60)

print("Test repositories:", len(test))
print("Benign:", int((y_true == 0).sum()))
print("Malicious:", int((y_true == 1).sum()))
print("Classification threshold: 0.5")

print("\nPERFORMANCE METRICS")

for metric in [
    "accuracy", "precision", "recall",
    "specificity", "f1", "roc_auc",
    "average_precision", "mcc"
]:
    print(f"{metric:20s}: {metrics[metric]:.4f}")

print("\nCONFUSION MATRIX")
print(pd.DataFrame(
    [[tn, fp], [fn, tp]],
    index=["Actual Benign", "Actual Malicious"],
    columns=["Predicted Benign", "Predicted Malicious"]
))

print("\nSaved-label disagreement:",
      int((test["predicted_label"] != y_pred).sum()))

results_dir = OUTPUT / "baseline_results"
results_dir.mkdir(exist_ok=True)

with (results_dir / f"{experiment}_metrics.json").open("w") as f:
    json.dump(metrics, f, indent=4)

test["fixed_threshold_prediction"] = y_pred

test.to_csv(
    results_dir / f"{experiment}_test_predictions.csv",
    index=False
)

print("\nResults saved to:", results_dir)

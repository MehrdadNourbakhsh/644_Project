from pathlib import Path
import sys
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
OUTPUT = ROOT / "src/system/output_imbalanced"
DATA = ROOT / "imbalanced_data"

name = sys.argv[1]
fold = int(name.split("Fold")[-1])

assignments = pd.read_csv(
    DATA / "cv_train_val_test_assignments.csv"
)

expected = assignments[
    assignments["outer_fold"] == fold
].copy()

saved = pd.read_parquet(
    OUTPUT / "transformer_model_cache/repo"
    / name / "train_test_split.parquet"
)

predictions = pd.read_parquet(
    OUTPUT / f"{name}_predictions.parquet"
)

assert len(expected) == 1099
assert len(saved) == 1099
assert len(predictions) == 1099

assert expected["repo_name"].is_unique
assert saved["repo_name"].is_unique
assert predictions["repo_name"].is_unique

assert set(expected["repo_name"]) == set(saved["repo_name"])
assert set(expected["repo_name"]) == set(predictions["repo_name"])

merged = expected.merge(
    saved,
    on="repo_name",
    validate="one_to_one"
)

assert merged["split"].eq(merged["set"]).all()

merged = merged.merge(
    predictions,
    on="repo_name",
    validate="one_to_one"
)

test = merged[merged["split"] == "test"].copy()

y = test["label"].astype(int).to_numpy()
prob = test["prediction_prob_1"].to_numpy()

assert np.isfinite(prob).all()
assert ((prob >= 0) & (prob <= 1)).all()

threshold = 0.5
pred = (prob >= threshold).astype(int)

test["fixed_threshold_prediction"] = pred

tn, fp, fn, tp = confusion_matrix(
    y, pred, labels=[0, 1]
).ravel()

metrics = {
    "experiment": name,
    "fold": fold,
    "threshold": threshold,
    "test_repositories": len(test),
    "benign": int((y == 0).sum()),
    "malicious": int((y == 1).sum()),
    "accuracy": float(accuracy_score(y, pred)),
    "precision": float(precision_score(y, pred, zero_division=0)),
    "recall": float(recall_score(y, pred, zero_division=0)),
    "specificity": float(tn / (tn + fp)),
    "f1": float(f1_score(y, pred, zero_division=0)),
    "mcc": float(matthews_corrcoef(y, pred)),
    "roc_auc": float(roc_auc_score(y, prob)),
    "average_precision": float(average_precision_score(y, prob)),
    "false_positive_rate": float(fp / (fp + tn)),
    "false_negative_rate": float(fn / (fn + tp)),
    "true_negatives": int(tn),
    "false_positives": int(fp),
    "false_negatives": int(fn),
    "true_positives": int(tp)
}

results = OUTPUT / "baseline_results"
results.mkdir(parents=True, exist_ok=True)

with (results / f"{name}_metrics.json").open("w") as f:
    json.dump(metrics, f, indent=4)

test.to_csv(
    results / f"{name}_test_predictions.csv",
    index=False
)

print("Exact split verification: PASSED")
print("\n===== HELD-OUT TEST RESULTS =====")
print(json.dumps(metrics, indent=4))

print("\nResults saved to:", results)

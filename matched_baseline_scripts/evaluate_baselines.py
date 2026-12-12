from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = ROOT / "src/system"

VARIANTS = ["owner_included", "owner_removed"]
MODALITIES = ["C", "T", "G", "CT", "CG", "TG", "CTG"]

RESULTS = ROOT / "matched_baseline_results"
RESULTS.mkdir(exist_ok=True)

results = []

for variant in VARIANTS:

    output = SYSTEM / f"output_matched_{variant}"

    assignments = pd.read_csv(
        output / "splits/fixed_splits.csv"
    )

    for modality in MODALITIES:

        for fold in range(1, 6):

            name = f"Matched-{variant}-{modality}-Fold{fold}"

            prediction_file = (
                output / f"{name}_predictions.parquet"
            )

            if not prediction_file.exists():
                continue

            predictions = pd.read_parquet(prediction_file)

            fixed = assignments[
                assignments["outer_fold"] == fold
            ].copy()

            actual_splits = pd.read_parquet(
                output / "transformer_model_cache/repo"
                / name / "train_test_split.parquet"
            )

            # Verify actual splits against predefined splits.
            check = fixed.merge(
                actual_splits,
                on="repo_name",
                validate="one_to_one"
            )

            assert len(check) == 1226
            assert (check["split"] == check["set"]).all()

            assert predictions["repo_name"].is_unique
            assert set(predictions["repo_name"]) == set(fixed["repo_name"])

            # Evaluate held-out test repositories only.
            test = fixed[
                fixed["split"] == "test"
            ].merge(
                predictions,
                on="repo_name",
                validate="one_to_one"
            )

            assert len(test) == (fixed["split"] == "test").sum()

            y_true = test["label"].astype(int)
            y_pred = test["predicted_label"].astype(int)
            y_prob = test["prediction_prob_1"].astype(float)

            assert np.isfinite(y_prob).all()
            assert y_prob.between(0, 1).all()

            tn, fp, fn, tp = confusion_matrix(
                y_true, y_pred, labels=[0, 1]
            ).ravel()

            result = {
                "dataset": variant,
                "modality": modality,
                "fold": fold,
                "test_size": len(test),
                "benign": int((y_true == 0).sum()),
                "malicious": int((y_true == 1).sum()),
                "accuracy": accuracy_score(y_true, y_pred),
                "precision": precision_score(
                    y_true, y_pred, zero_division=0
                ),
                "recall": recall_score(
                    y_true, y_pred, zero_division=0
                ),
                "f1": f1_score(
                    y_true, y_pred, zero_division=0
                ),
                "mcc": matthews_corrcoef(y_true, y_pred),
                "roc_auc": roc_auc_score(y_true, y_prob),
                "pr_auc_ap": average_precision_score(
                    y_true, y_prob
                ),
                "specificity": tn / (tn + fp),
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
            }

            results.append(result)

            test.to_csv(
                RESULTS / f"{name}_test_predictions.csv",
                index=False
            )

            print("\n" + "=" * 65)
            print(name)
            print("=" * 65)

            for key, value in result.items():
                if isinstance(value, (float, np.floating)):
                    print(f"{key:15s}: {value:.4f}")
                else:
                    print(f"{key:15s}: {value}")

if not results:
    raise RuntimeError("No completed experiments found.")

df = pd.DataFrame(results)

df.to_csv(
    RESULTS / "baseline_fold_results.csv",
    index=False
)

print("\n" + "=" * 65)
print(f"Evaluated experiments: {len(df)}/70")
print("Results saved to:", RESULTS)
print("=" * 65)

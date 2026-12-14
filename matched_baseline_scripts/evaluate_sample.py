from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]

results = []

for variant in ["included", "removed"]:

    output = (
        ROOT / "src/system"
        / f"output_sample_owner_{variant}"
    )

    fixed = pd.read_csv(
        output / "splits/fixed_splits.csv"
    )

    for modality in ["C", "T", "G", "CT", "CG", "TG", "CTG"]:

        pooled = []

        for fold in range(1, 6):

            name = f"Matched-owner_{variant}-{modality}-Fold{fold}"

            prediction_path = output / f"{name}_predictions.parquet"

            if not prediction_path.exists():
                continue

            predictions = pd.read_parquet(prediction_path)

            actual = pd.read_parquet(
                output / "transformer_model_cache/repo"
                / name / "train_test_split.parquet"
            )

            expected = fixed[
                fixed["outer_fold"] == fold
            ].copy()

            assert len(predictions) == 70
            assert len(expected) == 70
            assert len(actual) == 70

            aligned = expected.merge(
                actual,
                on="repo_name",
                validate="one_to_one"
            )

            assert len(aligned) == 70
            assert (aligned["split"] == aligned["set"]).all()

            merged = aligned.merge(
                predictions,
                on="repo_name",
                validate="one_to_one"
            )

            assert len(merged) == 70

            test = merged[
                merged["split"] == "test"
            ].copy()

            assert len(test) == 14

            pooled.append(test)

        if not pooled:
            continue

        combined = pd.concat(pooled, ignore_index=True)

        assert combined["repo_name"].is_unique

        y = combined["label"]
        p = combined["predicted_label"]
        prob = combined["prediction_prob_1"]

        results.append({
            "Variant": variant,
            "Modality": modality,
            "Folds": len(pooled),
            "Test samples": len(combined),
            "Accuracy": accuracy_score(y, p),
            "Precision": precision_score(y, p, zero_division=0),
            "Recall": recall_score(y, p, zero_division=0),
            "F1": f1_score(y, p, zero_division=0),
            "MCC": matthews_corrcoef(y, p),
            "ROC-AUC": roc_auc_score(y, prob),
        })

if not results:
    raise RuntimeError("No completed experiments found.")

summary = pd.DataFrame(results)

print("\nSYNTHETIC SAMPLE - HELD-OUT EVALUATION\n")

print(summary.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

print("\nAll evaluated splits and predictions aligned.")
print("Only held-out test samples were evaluated.")
print("Synthetic metrics are not research results.")

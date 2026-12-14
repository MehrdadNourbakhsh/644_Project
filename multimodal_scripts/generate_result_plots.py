from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    ConfusionMatrixDisplay
)

ROOT = Path(__file__).resolve().parents[1]

RESULTS = (
    ROOT / "src/system/output_imbalanced/baseline_results"
)

PLOTS = RESULTS / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)

pooled_file = RESULTS / "pooled_baseline_results.csv"
summary_file = RESULTS / "cross_validation_summary.csv"

if not pooled_file.exists() or not summary_file.exists():
    print("No completed five-fold configurations yet.")
    print("Plots will be generated once results are available.")
    raise SystemExit(0)

pooled = pd.read_csv(pooled_file)
summary = pd.read_csv(summary_file)

def save_plot(name):
    plt.tight_layout()
    plt.savefig(PLOTS / f"{name}.png", dpi=300)
    plt.savefig(PLOTS / f"{name}.pdf")
    plt.close()

def comparison_plot(metrics, labels, title, filename):

    x = np.arange(len(pooled))
    width = 0.8 / len(metrics)

    plt.figure(figsize=(11, 6))

    for i, (metric, label) in enumerate(zip(metrics, labels)):

        offset = (i - (len(metrics) - 1) / 2) * width

        plt.bar(
            x + offset,
            pooled[metric],
            width,
            label=label
        )

    plt.xticks(x, pooled["modality"])
    plt.xlabel("Modality configuration")
    plt.ylabel("Score")
    plt.title(title)
    plt.legend()
    plt.grid(axis="y", alpha=0.2)

    save_plot(filename)

comparison_plot(
    ["precision", "recall", "f1"],
    ["Precision", "Recall", "F1"],
    "Classification Performance by Modality",
    "classification_comparison"
)

comparison_plot(
    ["roc_auc", "average_precision", "mcc"],
    ["ROC-AUC", "Average Precision", "MCC"],
    "Detection Performance by Modality",
    "detection_comparison"
)

comparison_plot(
    ["false_positive_rate", "false_negative_rate"],
    ["False Positive Rate", "False Negative Rate"],
    "Classification Error Rates",
    "error_rate_comparison"
)

# Cross-validation variability

for metric in [
    "precision",
    "recall",
    "f1",
    "mcc",
    "roc_auc",
    "average_precision"
]:

    plt.figure(figsize=(9, 5))

    plt.bar(
        summary["modality"],
        summary[f"{metric}_mean"],
        yerr=summary[f"{metric}_std"],
        capsize=5
    )

    plt.xlabel("Modality configuration")
    plt.ylabel(metric.replace("_", " ").upper())
    plt.title(f"Five-fold CV: {metric} (Mean ± SD)")
    plt.grid(axis="y", alpha=0.2)

    save_plot(f"cv_{metric}")

# Confusion matrices

for _, row in pooled.iterrows():

    matrix = np.array([
        [row["true_negatives"], row["false_positives"]],
        [row["false_negatives"], row["true_positives"]]
    ], dtype=int)

    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Benign", "Malicious"]
    ).plot(ax=ax, values_format="d")

    ax.set_title(f'{row["modality"]}: Confusion Matrix')

    save_plot(f'confusion_matrix_{row["modality"]}')

# ROC curves

plt.figure(figsize=(8, 6))

for _, row in pooled.iterrows():

    modality = row["modality"]

    pred = pd.read_csv(
        RESULTS / f"{modality}_pooled_predictions.csv"
    )

    fpr, tpr, _ = roc_curve(
        pred["label"],
        pred["prediction_prob_1"]
    )

    plt.plot(
        fpr,
        tpr,
        label=f'{modality} (AUC={row["roc_auc"]:.3f})'
    )

plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Pooled Out-of-Fold ROC Curves")
plt.legend()
plt.grid(alpha=0.2)

save_plot("roc_curves")

# Precision-recall curves

plt.figure(figsize=(8, 6))

for _, row in pooled.iterrows():

    modality = row["modality"]

    pred = pd.read_csv(
        RESULTS / f"{modality}_pooled_predictions.csv"
    )

    precision, recall, _ = precision_recall_curve(
        pred["label"],
        pred["prediction_prob_1"]
    )

    plt.plot(
        recall,
        precision,
        label=(
            f'{modality} '
            f'(AP={row["average_precision"]:.3f})'
        )
    )

plt.axhline(
    31 / 1099,
    linestyle="--",
    label="Positive class prevalence"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Pooled Out-of-Fold Precision-Recall Curves")
plt.legend()
plt.grid(alpha=0.2)

save_plot("precision_recall_curves")

print("\nAll available result plots generated.")
print(f"Plots saved to: {PLOTS}")


#!/usr/bin/env python3
"""
Plot metrics vs FP label-fraction (20/40/60/80) for retrain-label models vs baseline
CustomGitHubPhishingHA-ContentRepoStat1month.

Top row: sklearn precision (often flat on benign-only holdout).
Bottom row: mean P(malicious) and FPR at 0.5 on the same 42-repo holdout (more informative).

Run:
  python3 plot_retrain_label_fraction_precision.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from retrain_label_online_metrics import (
    cohort_metrics,
    load_embeddings_test_malicious,
    load_jsonl_split,
    load_merged_predictions,
    load_scam,
)

BASELINE_EVAL = "CustomGitHubPhishingHA-ContentRepoStat1month"
SYSTEM_ROOT = Path(__file__).resolve().parent

DATASET_NOTE = (
    "Dataset inspection: malicious count is identical across variants (3928). "
    "Benign reports are nested: benign_20 ⊂ benign_40 ⊂ benign_60 ⊂ benign_80; "
    "each step adds only more unknown-FP repos as labeled benign (+26, +39, +44). "
    "The 20% holdout repo set is the same at every %."
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-root",
        type=Path,
        default=SYSTEM_ROOT / "output",
    )
    parser.add_argument(
        "--scam-jsonl",
        type=Path,
        default=SYSTEM_ROOT / "output" / "retraining" / "scam.jsonl",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=SYSTEM_ROOT / "output" / "retraining" / "figures" / "retrain_label_fraction_metrics.png",
    )
    parser.add_argument(
        "--all-full-eval-dates",
        action="store_true",
        help="Merge all full_eval parquets (slow); default uses latest date per model.",
    )
    args = parser.parse_args()
    root = args.output_root
    scam = load_scam(args.scam_jsonl)

    baseline_emb = (
        root
        / "transformer_model_cache/repo"
        / BASELINE_EVAL
        / f"{BASELINE_EVAL}_eval_embeddings.parquet"
    )
    baseline_test_mal = load_embeddings_test_malicious(baseline_emb)
    baseline_pred = load_merged_predictions(
        root, BASELINE_EVAL, all_full_eval_dates=args.all_full_eval_dates
    )

    pcts = [20, 40, 60, 80]
    holdout_sk = []
    train_sk = []
    holdout_base = []
    train_base = []
    ns_train = []
    hold_mean_re = []
    hold_mean_base = []
    hold_fpr_re = []
    hold_fpr_base = []

    for pct in pcts:
        eval_name = f"CustomGitHubPhishingHA-ContentRepoStat-retrain-labels-{pct}"
        split_path = (
            root
            / "retraining/datasets/splits"
            / f"custom_highactivity_phish_retrain_unknown_fp_085_labels_split_{pct}.jsonl"
        )
        emb_path = (
            root
            / "transformer_model_cache/repo"
            / eval_name
            / f"{eval_name}_eval_embeddings.parquet"
        )
        split_map = load_jsonl_split(split_path)
        test_mal = load_embeddings_test_malicious(emb_path)
        pred_df = load_merged_predictions(
            root, eval_name, all_full_eval_dates=args.all_full_eval_dates
        )

        repos_test = {r for r, s in split_map.items() if s == "test"}
        repos_train = {r for r, s in split_map.items() if s == "train"}

        m_h = cohort_metrics(scam, repos_test, pred_df, test_mal)
        m_t = cohort_metrics(scam, repos_train, pred_df, test_mal)
        b_h = cohort_metrics(scam, repos_test, baseline_pred, baseline_test_mal)
        b_t = cohort_metrics(scam, repos_train, baseline_pred, baseline_test_mal)

        holdout_sk.append(m_h["sklearn_precision"])
        train_sk.append(m_t["sklearn_precision"])
        holdout_base.append(b_h["sklearn_precision"])
        train_base.append(b_t["sklearn_precision"])
        ns_train.append(m_t["n"])
        hold_mean_re.append(m_h["mean_prob_malicious"])
        hold_mean_base.append(b_h["mean_prob_malicious"])
        hold_fpr_re.append(m_h["fpr_at_050"])
        hold_fpr_base.append(b_h["fpr_at_050"])

    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.2))

    def _style_pct(ax, ylabel: str, title: str):
        ax.set_xticks(pcts)
        ax.set_xticklabels([f"{p}%" for p in pcts])
        ax.set_xlabel("Unknown-FP benign labels used (% of pool)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=7)

    ax00 = axes[0, 0]
    ax00.plot(pcts, holdout_sk, "o-", color="C0", lw=2, ms=7, label="Retrain label-fraction")
    ax00.axhline(holdout_base[0], color="C1", ls="--", lw=2, label=f"Baseline ({BASELINE_EVAL})")
    ax00.set_ylim(-0.05, 1.05)
    _style_pct(ax00, "Sklearn precision\n(y = malicious)", "Holdout: sklearn precision")
    ax00.text(
        0.02,
        0.98,
        "All manual benign → precision often 0",
        transform=ax00.transAxes,
        va="top",
        fontsize=7,
        color="0.4",
    )

    ax01 = axes[0, 1]
    ax01.plot(pcts, train_sk, "o-", color="C0", lw=2, ms=7, label="Retrain label-fraction")
    ax01.plot(pcts, train_base, "s--", color="C1", lw=2, ms=6, label=f"Baseline ({BASELINE_EVAL})")
    ax01.set_ylim(-0.05, 1.05)
    _style_pct(ax01, "Sklearn precision\n(y = malicious)", "Train: sklearn precision (nested n)")
    ax01.text(
        0.02,
        0.98,
        "Train n: " + ", ".join(str(n) for n in ns_train),
        transform=ax01.transAxes,
        va="top",
        fontsize=7,
        color="0.4",
    )

    ax10 = axes[1, 0]
    ax10.plot(pcts, hold_mean_re, "o-", color="C0", lw=2, ms=7, label="Retrain label-fraction")
    ax10.axhline(hold_mean_base[0], color="C1", ls="--", lw=2, label=f"Baseline ({BASELINE_EVAL})")
    ax10.set_ylim(0, 1.0)
    _style_pct(ax10, "Mean P(malicious)\n(same 42 holdout repos)", "Holdout: calibration (mean score)")

    ax11 = axes[1, 1]
    ax11.plot(pcts, hold_fpr_re, "o-", color="C2", lw=2, ms=7, label="Retrain label-fraction")
    ax11.axhline(hold_fpr_base[0], color="C1", ls="--", lw=2, label=f"Baseline ({BASELINE_EVAL})")
    ax11.set_ylim(-0.05, 1.05)
    _style_pct(
        ax11,
        "Fraction with P(malicious) > 0.5",
        "Holdout: FPR-like rate at 0.5 (all labels benign)",
    )

    fig.suptitle(
        "Retrain label-fraction vs baseline (latest full_eval per model)",
        fontsize=11,
        y=0.995,
    )
    fig.text(0.5, 0.005, DATASET_NOTE, ha="center", va="bottom", fontsize=8)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0.06, 1, 0.96])
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

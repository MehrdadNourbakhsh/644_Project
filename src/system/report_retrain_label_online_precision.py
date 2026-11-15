#!/usr/bin/env python3
"""
Online precision for retrain-label-fraction models, aligned with notebooks/4-crawl-metrics-v.ipynb.

- Manual / online labels: output/retraining/scam.jsonl (predicted_label 0/1).
- FP label train vs 20% holdout: labels_split_{20,40,60,80}.jsonl (set: train | test).
- Model train/test malicious flags: each model's *_eval_embeddings.parquet (same forced split).

For each label-fraction variant we report, for repos in scam.jsonl that appear in the split:
  - train cohort: set == train in labels_split_*.jsonl
  - holdout cohort: set == test (the fixed 20% unknown-FP test pool)

Precision follows the notebook's ranked definition (see --explain). Because the FP
holdout pool is almost entirely manual benign in scam.jsonl, that metric is often
zero; we also report sklearn-style precision (PPV among model positives).

Prediction scores default to the latest dated full_eval_*_{eval}_predictions.parquet only
(fast). Pass --all-full-eval-dates to merge every matching file with date-sorted
first occurrence (closer to notebooks/4-crawl-metrics-v.ipynb streaming).
Rows are read without a parquet probability filter.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.metrics import precision_score

_FULL_EVAL_DATE = re.compile(r"full_eval_(\d{4}-\d{2}-\d{2})_")
SYSTEM_ROOT = Path(__file__).resolve().parent


def load_jsonl_split(path: Path) -> dict[str, str]:
    m: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        m[row["repo_name"]] = row["set"]
    return m


def load_scam(path: Path) -> pd.DataFrame:
    df = pd.read_json(path, lines=True)[["repo_name", "predicted_label"]]
    df = df.rename(columns={"predicted_label": "manual_label"})
    df["manual_label"] = df["manual_label"].astype(int)
    df["is_manual_malicious"] = df["manual_label"].eq(1)
    return df.drop_duplicates(subset=["repo_name"], keep="first")


def load_embeddings_gt(emb_path: Path) -> tuple[set[str], dict[str, bool]]:
    df = pd.read_parquet(emb_path, columns=["repo_name", "class", "set"])
    train_repos = set(df.loc[df["set"] == "train", "repo_name"])
    test_df = df.loc[df["set"] == "test", ["repo_name", "class"]]
    test_mal = test_df.set_index("repo_name")["class"].astype(bool).to_dict()
    return train_repos, test_mal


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
        "--all-full-eval-dates",
        action="store_true",
        help="Merge all full_eval parquets (sorted by date); first date wins per repo. "
        "Default uses only the latest dated parquet per model (much faster).",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Print metric definitions to stderr.",
    )
    args = parser.parse_args()
    root: Path = args.output_root
    scam = load_scam(args.scam_jsonl)

    if args.explain:
        print(
            "notebook_rank_precision: mean over cohort (after sorting by score desc) of "
            "(model_predicted_label==1) & (eval_test_split_malicious | manual_malicious). "
            "Matches ranked buckets in notebooks/4-crawl-metrics-v.ipynb cell 15–17.\n"
            "sklearn_precision: precision_score(y_true=manual_malicious, y_pred=model_predicted_label, zero_division=0).\n"
            "ppv_at_pred_positive: among rows with model_predicted_label==1, fraction manual_malicious.",
            flush=True,
        )

    variants = [20, 40, 60, 80]
    rows_out: list[dict] = []

    for pct in variants:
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
        _train_repos_emb, test_mal = load_embeddings_gt(emb_path)

        pred_pattern = str(root / f"full_eval_*_{eval_name}_predictions.parquet")
        pred_files = sorted(glob.glob(pred_pattern))
        if not args.all_full_eval_dates and pred_files:

            def _eval_day(path: str) -> str:
                m = _FULL_EVAL_DATE.search(Path(path).name)
                if not m:
                    raise ValueError(f"Could not parse date from {path!r}")
                return m.group(1)

            pred_files = [max(pred_files, key=_eval_day)]
        chunks: list[pd.DataFrame] = []
        for file_order, pf in enumerate(pred_files):
            df = pd.read_parquet(
                pf, columns=["repo_name", "predicted_label", "prediction_prob_1"]
            )
            df["_file_order"] = file_order
            chunks.append(df)
        if not chunks:
            pred_df = pd.DataFrame(
                columns=["repo_name", "predicted_label", "prediction_prob_1"]
            )
        else:
            pred_df = pd.concat(chunks, ignore_index=True)
            pred_df = pred_df.sort_values(["repo_name", "_file_order"], kind="mergesort")
            pred_df = pred_df.drop_duplicates(subset=["repo_name"], keep="first")[
                ["repo_name", "predicted_label", "prediction_prob_1"]
            ]
        pred_first = pred_df.set_index("repo_name")

        for cohort, want in ("fp_train", "train"), ("fp_holdout_20pct", "test"):
            repos_cohort = {r for r, s in split_map.items() if s == want}
            d = scam[scam["repo_name"].isin(repos_cohort)].copy()
            if d.empty:
                rows_out.append(
                    {
                        "label_pct": pct,
                        "cohort": cohort,
                        "n": 0,
                        "malicious_prev": float("nan"),
                        "n_pred_positive": 0,
                        "notebook_rank_precision": float("nan"),
                        "ppv_at_pred_positive": float("nan"),
                        "sklearn_precision": float("nan"),
                        "notebook_tp_sum": 0,
                        "pred_source": "",
                    }
                )
                continue

            sub = d.merge(
                pred_first.reset_index(),
                on="repo_name",
                how="left",
            )
            sub = sub.rename(
                columns={
                    "prediction_prob_1": "prediction_score",
                }
            )
            sub["predicted_label"] = sub["predicted_label"].fillna(0).astype(int)
            sub["prediction_score"] = sub["prediction_score"].fillna(0.0).astype(float)
            sub["is_test_malicious"] = sub["repo_name"].map(
                lambda r: bool(test_mal.get(r, False))
            )
            sub["true_positive"] = (
                (sub["predicted_label"] == 1)
                & (sub["is_test_malicious"] | sub["is_manual_malicious"])
            ).astype(int)
            sub = sub.sort_values("prediction_score", ascending=False)
            n = len(sub)
            tp_sum = int(sub["true_positive"].sum())
            prec_notebook = tp_sum / n if n else float("nan")

            y_true = sub["is_manual_malicious"].to_numpy(dtype=bool)
            y_pred = (sub["predicted_label"].to_numpy(dtype=int) == 1)
            pos_pred = int(y_pred.sum())
            if pos_pred:
                ppv = float((y_true & y_pred).sum() / pos_pred)
            else:
                ppv = float("nan")

            if n and (y_true.any() or (~y_true).any()) and (y_pred.any() or (~y_pred).any()):
                sk_prec = float(
                    precision_score(y_true.astype(int), y_pred.astype(int), zero_division=0)
                )
            else:
                sk_prec = float("nan")

            rows_out.append(
                {
                    "label_pct": pct,
                    "cohort": cohort,
                    "n": n,
                    "malicious_prev": float(y_true.mean()) if n else float("nan"),
                    "n_pred_positive": pos_pred,
                    "notebook_rank_precision": prec_notebook,
                    "ppv_at_pred_positive": ppv,
                    "sklearn_precision": sk_prec,
                    "notebook_tp_sum": tp_sum,
                    "pred_source": Path(pred_files[0]).name
                    if len(pred_files) == 1
                    else f"n_files={len(pred_files)}",
                }
            )

    out = pd.DataFrame(rows_out)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 120)
    print(out.to_string(index=False, float_format=lambda x: f"{x:.6f}" if x == x else "nan"))


if __name__ == "__main__":
    main()

"""Shared helpers for online metrics on FP label-fraction retraining (see report_retrain_label_online_precision.py)."""

from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.metrics import precision_score

_FULL_EVAL_DATE = re.compile(r"full_eval_(\d{4}-\d{2}-\d{2})_")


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


def load_embeddings_test_malicious(emb_path: Path) -> dict[str, bool]:
    df = pd.read_parquet(emb_path, columns=["repo_name", "class", "set"])
    test_df = df.loc[df["set"] == "test", ["repo_name", "class"]]
    return test_df.set_index("repo_name")["class"].astype(bool).to_dict()


def load_merged_predictions(
    root: Path,
    eval_name: str,
    *,
    all_full_eval_dates: bool = False,
) -> pd.DataFrame:
    pred_pattern = str(root / f"full_eval_*_{eval_name}_predictions.parquet")
    pred_files = sorted(glob.glob(pred_pattern))
    if not pred_files:
        return pd.DataFrame(
            columns=["repo_name", "predicted_label", "prediction_prob_1"]
        )
    if not all_full_eval_dates:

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
    pred_df = pd.concat(chunks, ignore_index=True)
    pred_df = pred_df.sort_values(["repo_name", "_file_order"], kind="mergesort")
    return pred_df.drop_duplicates(subset=["repo_name"], keep="first")[
        ["repo_name", "predicted_label", "prediction_prob_1"]
    ]


def cohort_metrics(
    scam: pd.DataFrame,
    repos_cohort: set[str],
    pred_df: pd.DataFrame,
    test_malicious: dict[str, bool],
) -> dict:
    d = scam[scam["repo_name"].isin(repos_cohort)].copy()
    if d.empty:
        return {
            "n": 0,
            "malicious_prev": float("nan"),
            "n_pred_positive": 0,
            "notebook_rank_precision": float("nan"),
            "ppv_at_pred_positive": float("nan"),
            "sklearn_precision": float("nan"),
            "notebook_tp_sum": 0,
            "mean_prob_malicious": float("nan"),
            "fpr_at_050": float("nan"),
            "fpr_at_080": float("nan"),
        }
    pred_first = pred_df.set_index("repo_name")
    sub = d.merge(pred_first.reset_index(), on="repo_name", how="left")
    sub = sub.rename(columns={"prediction_prob_1": "prediction_score"})
    sub["predicted_label"] = sub["predicted_label"].fillna(0).astype(int)
    sub["prediction_score"] = sub["prediction_score"].fillna(0.0).astype(float)
    sub["is_test_malicious"] = sub["repo_name"].map(
        lambda r: bool(test_malicious.get(r, False))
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

    mean_prob = float(sub["prediction_score"].mean())
    fpr_050 = float((sub["prediction_score"] > 0.5).mean())
    fpr_080 = float((sub["prediction_score"] > 0.8).mean())

    return {
        "n": n,
        "malicious_prev": float(y_true.mean()) if n else float("nan"),
        "n_pred_positive": pos_pred,
        "notebook_rank_precision": prec_notebook,
        "ppv_at_pred_positive": ppv,
        "sklearn_precision": sk_prec,
        "notebook_tp_sum": tp_sum,
        "mean_prob_malicious": mean_prob,
        "fpr_at_050": fpr_050,
        "fpr_at_080": fpr_080,
    }

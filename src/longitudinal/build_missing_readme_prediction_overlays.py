#!/usr/bin/env python3
"""Build scoped prediction overlays for eval rows fixed by README repair.

The full daily evals are expensive. This script scores only the VT-labeled repos
used by the longitudinal plot/table for eval days whose README cache changed, and
writes those rows under longitudinal/data/readme_repair_prediction_overlays.
It intentionally does not create ``system/output/full_eval_*`` files.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import clickhouse_connect
import pandas as pd
import pyarrow.parquet as pq
import yaml

LONG_ROOT = Path(__file__).resolve().parent
SYS_ROOT = LONG_ROOT.parent / "system"
OUT_ROOT = SYS_ROOT / "output"
OVERLAY_ROOT = LONG_ROOT / "data" / "readme_repair_prediction_overlays"
PLAN = LONG_ROOT / "data" / "current_p12_to_p3_plot_plan_vtaug20260526T083000Z.json"
BUCKETS = LONG_ROOT / "data" / "period_retrain_period_aggregate_f1_buckets.csv"
CONFIG = SYS_ROOT / "config.yml"
BASELINE_EVAL = "CustomGitHubPhishingHA-ContentRepoStat1month"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _read_filtered(path: Path, repos: set[str], columns: list[str]) -> pd.DataFrame:
    if not repos:
        return pd.DataFrame(columns=columns)
    table = pq.read_table(path, columns=columns, filters=[("repo_name", "in", sorted(repos))])
    return table.to_pandas()


def _evals_by_name(config: dict) -> dict[str, dict]:
    return {row["name"]: row for row in config["evals"]}


def _retrain_eval_by_period(plan: dict) -> dict[str, str]:
    out = {}
    for row in plan["evals"]:
        out[row["target_period"]] = row["eval_name"]
    return out


def _needed_jobs(plot_mod, plan: dict, buckets: pd.DataFrame) -> list[dict]:
    retrain = _retrain_eval_by_period(plan)
    grouped: dict[tuple[str, str, str], dict] = {}
    for row in buckets.to_dict(orient="records"):
        period = str(row["period"]).lower()
        model_type = str(row["model_type"])
        eval_name = BASELINE_EVAL if model_type == "baseline" else retrain[period]
        bucket = str(row["bucket"])
        eval_day = str(row["eval_date"])
        labels = plot_mod._labels_for_first_seen_bin(period, bucket)
        if labels.empty:
            continue
        content_path = OUT_ROOT / "datasets" / eval_day / "features_contents.parquet"
        content = _read_filtered(content_path, set(labels["repo_name"]), ["repo_name", "readme", "status_code"])
        ok_repos = set(
            content.loc[pd.to_numeric(content["status_code"], errors="coerce").eq(200), "repo_name"]
        )
        repos = [r for r in labels["repo_name"].tolist() if r in ok_repos]
        if not repos:
            continue
        key = (eval_day, eval_name, model_type)
        if key not in grouped:
            grouped[key] = {
                "period": period,
                "buckets": [],
                "eval_date": eval_day,
                "model_type": model_type,
                "eval_name": eval_name,
                "repos": set(),
            }
        grouped[key]["buckets"].append(bucket)
        grouped[key]["repos"].update(repos)
    jobs = []
    for job in grouped.values():
        job["repos"] = sorted(job["repos"])
        jobs.append(job)
    return sorted(jobs, key=lambda j: (j["eval_date"], j["eval_name"]))


def main() -> None:
    sys.path.insert(0, str(SYS_ROOT))
    from ground_truth.features.multimodal import eval_multimodal_features_cached  # noqa: PLC0415

    plot_mod = _load_module("period_plot", LONG_ROOT / "plot_period_retrain_baseline_vs_retrain.py")
    config = yaml.safe_load(CONFIG.read_text())
    dropped_features: list[str] = []
    for variant in config.get("variants", [{}]):
        dropped_features.extend(variant.get("dropped_features", []) or [])
    plan = json.loads(PLAN.read_text())
    buckets = pd.read_csv(BUCKETS)
    evals = _evals_by_name(config)
    jobs = _needed_jobs(plot_mod, plan, buckets)
    OVERLAY_ROOT.mkdir(parents=True, exist_ok=True)
    cclient = clickhouse_connect.get_client(host=__import__("os").getenv("CLICKHOUSE_HOST", "localhost"), port=int(__import__("os").getenv("CLICKHOUSE_PORT", "28123")), username=__import__("os").getenv("CLICKHOUSE_USER", "default"), password=__import__("os").getenv("CLICKHOUSE_PASSWORD", ""))

    written = []
    for job in jobs:
        eval_name = job["eval_name"]
        eval_day = job["eval_date"]
        repo_names = job["repos"]
        out_path = OVERLAY_ROOT / f"full_eval_{eval_day}_{eval_name}_predictions.parquet"
        if out_path.exists():
            frame = pd.read_parquet(out_path)
            if set(repo_names).issubset(set(frame["repo_name"])):
                written.append(out_path)
                print(f"SKIP {out_path} rows={len(frame)}")
                continue
        content = _read_filtered(
            OUT_ROOT / "datasets" / eval_day / "features_contents.parquet",
            set(repo_names),
            ["repo_name", "readme", "status_code"],
        )
        content = content.set_index("repo_name").reindex(repo_names).reset_index()
        content = content.drop(columns=["status_code"])
        preds = eval_multimodal_features_cached(
            config,
            repo_names,
            eval_name,
            "repo",
            return_embeddings=False,
            cclient=cclient,
            date=eval_day,
            eval_config=evals[eval_name],
            file_contents=content,
            dropped_features=dropped_features,
            identifier_key="repo_name",
            store_embeddings_in_attrs=False,
        )
        preds.attrs = {}
        preds.to_parquet(out_path, index=False)
        written.append(out_path)
        print(f"WROTE {out_path} rows={len(preds)}")

    manifest = pd.DataFrame({"path": [str(p) for p in written]})
    manifest.to_csv(OVERLAY_ROOT / "manifest.csv", index=False)
    print(f"WROTE {OVERLAY_ROOT / 'manifest.csv'}")


if __name__ == "__main__":
    main()

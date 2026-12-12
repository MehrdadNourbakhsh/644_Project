from pathlib import Path
import sys
import json
import yaml
import numpy as np
import pandas as pd

WORKSPACE = Path(__file__).resolve().parents[1]
ROOT = WORKSPACE.parent
SYSTEM = ROOT / "src/system"

sys.path.insert(0, str(SYSTEM))

from ground_truth.features.multimodal import (
    eval_multimodal_features_cached
)

workspace = WORKSPACE / "owner_included"
name = "Matched-owner_included-C-Fold1"

with open(workspace / "config.yml") as f:
    config = yaml.safe_load(f)

assert Path(config["output_dir"]).resolve() == workspace.resolve()

experiment = next(
    e for e in config["evals"]
    if e["name"] == name
)

embedding_dir = workspace / "evals" / name / "embeddings"

metadata_files = list(embedding_dir.glob("metadata_*.json"))
assert len(metadata_files) == 1

metadata = json.loads(metadata_files[0].read_text())
repo_names = metadata["repo_names"]

# Load copied original content
frames = []

for dataset in [
    "matched_owner_included_benign",
    "matched_owner_included_phishing"
]:
    path = (
        workspace / "datasets"
        / dataset / "features_contents.parquet"
    )

    frames.append(pd.read_parquet(path))

content = pd.concat(frames, ignore_index=True)

assert content["repo_name"].is_unique
assert set(content["repo_name"]) == set(repo_names)

content = (
    content.set_index("repo_name")
    .loc[repo_names]
    .reset_index()
)

splits = pd.read_csv(workspace / "splits/fixed_splits.csv")
splits = splits[splits["outer_fold"] == 1]

labels = (
    splits.set_index("repo_name")
    .loc[repo_names, "label"]
    .to_numpy()
)

assert len(content) == len(labels) == 1226

print("\nRunning clean inference using copied model")
print("Experiment:", name)
print("Workspace:", workspace)
print("Repositories:", len(repo_names))

predictions = eval_multimodal_features_cached(
    config=config,
    repo_names=repo_names,
    exp_name=name,
    class_obj="repo",
    return_embeddings=False,
    eval_config=experiment,
    true_labels=labels,
    file_contents=content.copy(),
    identifier_key="repo_name",
    return_after_graph=False
)

original = pd.read_parquet(
    workspace / f"{name}_predictions.parquet"
)

comparison = original.merge(
    predictions,
    on="repo_name",
    suffixes=("_original", "_reproduced"),
    validate="one_to_one"
)

assert len(comparison) == 1226

comparison["probability_difference"] = (
    comparison["prediction_prob_1_original"]
    - comparison["prediction_prob_1_reproduced"]
).abs()

comparison["label_match"] = (
    comparison["predicted_label_original"]
    == comparison["predicted_label_reproduced"]
)

test = comparison.merge(
    splits[splits["split"] == "test"][
        ["repo_name", "label"]
    ],
    on="repo_name",
    validate="one_to_one"
)

print("\n" + "=" * 65)
print("CLEAN REPRODUCIBILITY CHECK")
print("=" * 65)

print("Total repositories:", len(comparison))
print("Matching predictions:", comparison["label_match"].sum())
print("Prediction agreement:", comparison["label_match"].mean())
print("Mean probability difference:",
      comparison["probability_difference"].mean())
print("Maximum probability difference:",
      comparison["probability_difference"].max())

print("\nHELD-OUT TEST SET")
print("Test repositories:", len(test))
print("Matching predictions:", test["label_match"].sum())
print("Test prediction agreement:", test["label_match"].mean())

results = WORKSPACE / "results" / "verification"
results.mkdir(parents=True, exist_ok=True)

comparison.to_csv(
    results / f"{name}_clean_verification.csv",
    index=False
)

print("\nVerification results saved to:", results)

if (
    comparison["label_match"].all()
    and comparison["probability_difference"].max() <= 1e-4
):
    print("PASS: Clean predictions reproduced")
else:
    print("REVIEW REQUIRED: Predictions differ")


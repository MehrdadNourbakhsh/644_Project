from pathlib import Path
import sys
import os
import json
import yaml
import numpy as np
import pandas as pd
import torch

torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

print("Flash SDP:", torch.backends.cuda.flash_sdp_enabled())
print("Memory efficient SDP:", torch.backends.cuda.mem_efficient_sdp_enabled())
print("Math SDP:", torch.backends.cuda.math_sdp_enabled())


ROOT = Path(os.environ["PROJECT"]) / "OctoWatch"
SYSTEM = ROOT / "project_copy/src/system"
BASE = SYSTEM / "output_stratified_owner_removed"

sys.path.insert(0, str(SYSTEM))

from ground_truth.features.multimodal import (
    eval_multimodal_features_cached
)

modality = sys.argv[1]
fold = int(sys.argv[2])

assert modality in ["CT", "TG", "CTG"]
assert fold in range(1, 6)
assert torch.cuda.is_available(), "GPU unavailable"

name = f"Matched-owner_removed-{modality}-Fold{fold}"

results = Path(os.environ["SCRATCH"]) / "OctoWatch/results/clean_verification_math_sdp"
results.mkdir(parents=True, exist_ok=True)

output = results / f"{name}_verification.csv"

assert not output.exists(), f"Result already exists: {output}"

# Load original configuration
with open(SYSTEM / "config_stratified_owner_removed.yml") as f:
    config = yaml.safe_load(f)

config["output_dir"] = str(BASE)

experiment = next(
    e for e in config["evals"]
    if e["name"] == name
)

modalities = experiment["multimodal"]

assert bool(modalities.get("content")) == ("C" in modality)
assert bool(modalities.get("statistical")) == ("T" in modality)
assert bool(modalities.get("graph")) == ("G" in modality)

# Verify original checkpoint
checkpoint = (
    BASE / "transformer_model_cache/repo"
    / name / "contrastive_model.pt"
)

assert checkpoint.is_file()

if "G" in modality:
    relationships = BASE / name / "relationships.parquet"
    assert relationships.is_file()

# Load original repository order
embedding_dir = BASE / "evals" / name / "embeddings"

metadata_files = list(embedding_dir.glob("metadata_*.json"))
assert len(metadata_files) == 1

metadata = json.loads(metadata_files[0].read_text())
repo_names = metadata["repo_names"]

assert len(repo_names) == 1226
assert len(set(repo_names)) == 1226

# Load original labels and splits
splits = pd.read_csv(BASE / "splits/fixed_splits.csv")
splits = splits[splits["outer_fold"] == fold].copy()

assert splits["repo_name"].is_unique
assert set(splits["repo_name"]) == set(repo_names)

labels = (
    splits.set_index("repo_name")
    .loc[repo_names, "label"]
    .to_numpy()
)

assert (labels == 1).sum() == 200
assert (labels == 0).sum() == 1026

# Load original temporal features
stats = None

if "T" in modality:
    stat_files = list(
        embedding_dir.glob("raw_statistical_features_*.parquet")
    )

    assert len(stat_files) == 1

    stats = pd.read_parquet(stat_files[0])

    assert stats.shape == (1226, 20)
    assert stats.columns.tolist() == metadata["raw_statistical_columns"]

# Load original content
content = None

if "C" in modality:
    content = pd.concat([
        pd.read_parquet(
            BASE / "datasets/matched_owner_removed_benign/features_contents.parquet"
        ),
        pd.read_parquet(
            BASE / "datasets/matched_owner_removed_phishing/features_contents.parquet"
        )
    ], ignore_index=True)

    assert content["repo_name"].is_unique
    assert set(content["repo_name"]) == set(repo_names)

    content = (
        content.set_index("repo_name")
        .loc[repo_names]
        .reset_index()
    )

print("=" * 70)
print("CLEAN MODEL VERIFICATION")
print("=" * 70)
print("Experiment:", name)
print("GPU:", torch.cuda.get_device_name(0))
print("Checkpoint:", checkpoint)
print("Repositories:", len(repo_names))
print("Malicious:", (labels == 1).sum())
print("Benign:", (labels == 0).sum())
print("Modalities:", modalities)
print("Content: ORIGINAL" if "C" in modality else "Content: DISABLED")
print("Temporal: ORIGINAL" if "T" in modality else "Temporal: DISABLED")
print("Graph: ORIGINAL" if "G" in modality else "Graph: DISABLED")

# Run inference using original trained model
predictions = eval_multimodal_features_cached(
    config=config,
    repo_names=repo_names,
    exp_name=name,
    class_obj="repo",
    return_embeddings=False,
    eval_config=experiment,
    true_labels=labels,
    statistical=stats,
    file_contents=content,
    identifier_key="repo_name",
    return_after_graph=False
)

assert len(predictions) == 1226
assert predictions["repo_name"].is_unique
assert set(predictions["repo_name"]) == set(repo_names)

# Compare against original Mac predictions
original = pd.read_parquet(
    BASE / f"{name}_predictions.parquet"
)

columns = [
    "repo_name",
    "predicted_label",
    "prediction_prob_1"
]

comparison = original[columns].merge(
    predictions[columns],
    on="repo_name",
    suffixes=("_original", "_trillium"),
    validate="one_to_one"
)

assert len(comparison) == 1226

comparison["probability_difference"] = (
    comparison["prediction_prob_1_original"]
    - comparison["prediction_prob_1_trillium"]
).abs()


diagnostic = results / f"{name}_diagnostic.csv"
comparison.to_csv(diagnostic, index=False, mode="x")

for col in [
    "prediction_prob_1_original",
    "prediction_prob_1_trillium"
]:
    print(col)
    print("NaN count:", comparison[col].isna().sum())
    print("Infinite count:", np.isinf(comparison[col]).sum())

print("Diagnostic saved:", diagnostic)

assert np.isfinite(comparison["probability_difference"]).all()


comparison["label_match"] = (
    comparison["predicted_label_original"]
    == comparison["predicted_label_trillium"]
)

comparison = comparison.merge(
    splits[["repo_name", "label", "split"]],
    on="repo_name",
    validate="one_to_one"
)

test = comparison[comparison["split"] == "test"]

print("\n" + "=" * 70)
print("VERIFICATION RESULTS")
print("=" * 70)

for title, frame in [
    ("ALL REPOSITORIES", comparison),
    ("HELD-OUT TEST SET", test)
]:
    print("\n", title)
    print("Repositories:", len(frame))
    print("Matching predictions:", frame["label_match"].sum())
    print("Prediction agreement:", frame["label_match"].mean())
    print("Mean probability difference:",
          frame["probability_difference"].mean())
    print("Maximum probability difference:",
          frame["probability_difference"].max())

comparison.to_csv(output, index=False)

print("\nSaved:", output)

if (
    comparison["label_match"].all()
    and comparison["probability_difference"].max() <= 1e-4
):
    print("PASS: Clean predictions reproduced")
else:
    print("REVIEW REQUIRED: Predictions differ")


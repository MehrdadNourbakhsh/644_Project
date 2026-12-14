from pathlib import Path
import sys
import json
import yaml
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = ROOT.parent / "src/system"

sys.path.insert(0, str(SYSTEM))

from ground_truth.features.multimodal import (
    eval_multimodal_features_cached
)

fold = int(sys.argv[1])
assert fold in range(1, 6)

workspace = ROOT / "owner_removed"
name = f"Matched-owner_removed-CTG-Fold{fold}"

with open(SYSTEM / "config_stratified_owner_removed.yml") as f:
    config = yaml.safe_load(f)

config["output_dir"] = str(workspace)

experiment = next(
    e for e in config["evals"]
    if e["name"] == name
)

for modality in ["content", "statistical", "graph"]:
    assert experiment["multimodal"].get(modality), modality

checkpoint = (
    workspace / "transformer_model_cache/repo"
    / name / "contrastive_model.pt"
)

relationships = workspace / name / "relationships.parquet"

assert checkpoint.is_file()
assert relationships.is_file()
assert checkpoint.resolve().is_relative_to(workspace)
assert relationships.resolve().is_relative_to(workspace)

results = ROOT / "results/modified_temporal"
results.mkdir(parents=True, exist_ok=True)

output = results / f"{name}_temporal_attacked_predictions.parquet"

if output.exists():
    print("SKIPPING: Existing result:", output)
    sys.exit(0)

# Original repository ordering and temporal feature columns
embeddings = workspace / "evals" / name / "embeddings"

metadata_files = list(embeddings.glob("metadata_*.json"))
stat_files = list(
    embeddings.glob("raw_statistical_features_*.parquet")
)

assert len(metadata_files) == 1
assert len(stat_files) == 1

metadata = json.loads(metadata_files[0].read_text())
repo_names = metadata["repo_names"]

original_stats = pd.read_parquet(stat_files[0])
features = original_stats.columns.tolist()

assert original_stats.shape == (1226, 20)
assert features == metadata["raw_statistical_columns"]

# Original fixed splits and labels
splits = pd.read_csv(workspace / "splits/fixed_splits.csv")
splits = splits[splits["outer_fold"] == fold]

labels = (
    splits.set_index("repo_name")
    .loc[repo_names, "label"]
    .to_numpy()
)

# ORIGINAL CLEAN CONTENT ONLY
content = pd.concat([
    pd.read_parquet(
        workspace / "datasets/matched_owner_removed_benign/features_contents.parquet"
    ),
    pd.read_parquet(
        workspace / "datasets/matched_owner_removed_phishing/features_contents.parquet"
    )
], ignore_index=True)

assert content["repo_name"].is_unique
assert set(content["repo_name"]) == set(repo_names)

content = (
    content.set_index("repo_name")
    .loc[repo_names]
    .reset_index()
)

# ATTACKED TEMPORAL FEATURES ONLY
attacked = pd.read_parquet(
    workspace / "temporal_attacked/attacked_temporal_features.parquet"
)

assert attacked["repo_name"].is_unique
assert set(attacked["repo_name"]) == set(repo_names)

attacked = attacked.set_index("repo_name").loc[repo_names]

assert np.array_equal(attacked["label"].to_numpy(), labels)

stats = attacked[features].reset_index(drop=True)

assert stats.shape == (1226, 20)

changed = ~np.isclose(
    original_stats.to_numpy(dtype=float),
    stats.to_numpy(dtype=float),
    rtol=0,
    atol=0,
    equal_nan=True
)

changed_rows = changed.any(axis=1)

assert changed_rows[labels == 0].sum() == 0
assert changed_rows[labels == 1].sum() == 189
assert changed.sum() == 688

print("\n=== TEMPORAL-ONLY ATTACK:", name, "===")
print("Content: ORIGINAL")
print("Temporal: ATTACKED")
print("Graph: ORIGINAL OWNER REMOVED")
print("Checkpoint:", checkpoint)
print("Modified malicious:", changed_rows[labels == 1].sum())
print("Modified benign:", changed_rows[labels == 0].sum())

# Frozen model inference
# Original scaler is applied internally
predictions = eval_multimodal_features_cached(
    config=config,
    repo_names=repo_names,
    exp_name=name,
    class_obj="repo",
    return_embeddings=False,
    eval_config=experiment,
    true_labels=labels,
    statistical=stats.copy(),
    file_contents=content.copy(),
    identifier_key="repo_name",
    return_after_graph=False
)

assert len(predictions) == 1226
assert predictions["repo_name"].is_unique
assert set(predictions["repo_name"]) == set(repo_names)

assert not output.exists()
predictions.to_parquet(output, index=False)

print("\nSUCCESS:", name)
print("Predictions:", len(predictions))
print("Saved to:", output)


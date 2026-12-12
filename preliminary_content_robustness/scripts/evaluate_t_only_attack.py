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

workspace = ROOT / "owner_removed_temporal_only"
name = f"Matched-owner_removed-T-Fold{fold}"

with open(SYSTEM / "config_stratified_owner_removed.yml") as f:
    config = yaml.safe_load(f)

config["output_dir"] = str(workspace)

experiment = next(
    e for e in config["evals"]
    if e["name"] == name
)

# Ensure this is strictly the standalone T model
assert experiment["multimodal"]["statistical"] is True
assert experiment["multimodal"]["content"] is False
assert experiment["multimodal"]["graph"] is False
assert experiment["multimodal"]["nlp"] is False

experiment["fixed_split_file"] = str(
    workspace / "splits/fixed_splits.csv"
)

checkpoint = (
    workspace / "transformer_model_cache/repo"
    / name / "contrastive_model.pt"
)

assert checkpoint.is_file()

results = ROOT / "results/temporal_only_attack"
results.mkdir(parents=True, exist_ok=True)

output = results / f"{name}_attacked_predictions.parquet"

if output.exists():
    print("Existing result preserved:", output)
    sys.exit(0)

# Load original temporal features
embeddings = workspace / "evals" / name / "embeddings"

metadata = json.loads(
    next(embeddings.glob("metadata_*.json")).read_text()
)

repo_names = metadata["repo_names"]

original_stats = pd.read_parquet(
    next(embeddings.glob("raw_statistical_features_*.parquet"))
)

features = original_stats.columns.tolist()

assert original_stats.shape == (1226, 20)
assert features == metadata["raw_statistical_columns"]

# Load original fixed splits
splits = pd.read_csv(workspace / "splits/fixed_splits.csv")
splits = splits[splits["outer_fold"] == fold]

labels = (
    splits.set_index("repo_name")
    .loc[repo_names, "label"]
    .to_numpy()
)

# Load attacked temporal features
attacked = pd.read_parquet(
    workspace / "temporal_attacked/attacked_temporal_features.parquet"
)

assert attacked["repo_name"].is_unique
assert set(attacked["repo_name"]) == set(repo_names)

attacked = attacked.set_index("repo_name").loc[repo_names]

assert np.array_equal(
    attacked["label"].to_numpy(), labels
)

modified_stats = attacked[features].reset_index(drop=True)

changed = (
    original_stats.fillna(0).to_numpy() !=
    modified_stats.fillna(0).to_numpy()
).any(axis=1)

assert changed[labels == 0].sum() == 0
assert changed[labels == 1].sum() == 189

print("\n" + "=" * 70)
print("STANDALONE TEMPORAL MODEL:", name)
print("=" * 70)

print("Content: DISABLED")
print("Graph: DISABLED")
print("NLP: DISABLED")
print("Temporal: ENABLED")
print("Modified malicious:", changed[labels == 1].sum())
print("Modified benign:", changed[labels == 0].sum())

def evaluate(stats):

    return eval_multimodal_features_cached(
        config=config,
        repo_names=repo_names,
        exp_name=name,
        class_obj="repo",
        return_embeddings=False,
        eval_config=experiment,
        true_labels=labels,
        statistical=stats.copy(),
        file_contents=None,
        identifier_key="repo_name",
        return_after_graph=False
    )

# Verify clean inference
print("\n=== VERIFYING CLEAN T INFERENCE ===")

clean = evaluate(original_stats)

reference = pd.read_parquet(
    workspace / f"{name}_predictions.parquet"
)

assert clean["repo_name"].is_unique
assert reference["repo_name"].is_unique
assert set(clean["repo_name"]) == set(repo_names)
assert set(reference["repo_name"]) == set(repo_names)

clean = clean.set_index("repo_name").loc[repo_names]
reference = reference.set_index("repo_name").loc[repo_names]

agreement = (
    clean["predicted_label"] ==
    reference["predicted_label"]
).mean()

max_diff = (
    clean["prediction_prob_1"] -
    reference["prediction_prob_1"]
).abs().max()

print("Clean classification agreement:", agreement)
print("Maximum probability difference:", max_diff)

assert agreement == 1.0
assert max_diff < 1e-5

print("CLEAN BASELINE VERIFICATION PASSED")

# Attacked inference using the same frozen T model
print("\n=== RUNNING ATTACKED T INFERENCE ===")

predictions = evaluate(modified_stats)

assert len(predictions) == 1226
assert predictions["repo_name"].is_unique
assert set(predictions["repo_name"]) == set(repo_names)

assert not output.exists()

predictions.to_parquet(output, index=False)

print("\nSUCCESS:", name)
print("Predictions:", len(predictions))
print("Saved:", output)


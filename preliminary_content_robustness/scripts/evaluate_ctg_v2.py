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

assert Path(config["output_dir"]).resolve() == workspace.resolve()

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

results = ROOT / "results/modified_content_v2"
results.mkdir(parents=True, exist_ok=True)

output = results / f"{name}_modified_predictions.parquet"

if output.exists():
    print("SKIPPING: Existing result:", output)
    sys.exit(0)

embeddings = workspace / "evals" / name / "embeddings"

metadata_files = list(embeddings.glob("metadata_*.json"))
stat_files = list(
    embeddings.glob("raw_statistical_features_*.parquet")
)

assert len(metadata_files) == 1
assert len(stat_files) == 1

metadata = json.loads(metadata_files[0].read_text())
repo_names = metadata["repo_names"]

stats = pd.read_parquet(stat_files[0])

assert stats.shape == (1226, 20)
assert stats.columns.tolist() == metadata["raw_statistical_columns"]

splits = pd.read_csv(workspace / "splits/fixed_splits.csv")
splits = splits[splits["outer_fold"] == fold]

labels = (
    splits.set_index("repo_name")
    .loc[repo_names, "label"]
    .to_numpy()
)

clean = pd.concat([
    pd.read_parquet(
        workspace / "datasets/matched_owner_removed_benign/features_contents.parquet"
    ),
    pd.read_parquet(
        workspace / "datasets/matched_owner_removed_phishing/features_contents.parquet"
    )
], ignore_index=True)

modified = pd.read_csv(
    workspace / "content_attacked_v2/attacked_content.csv",
    keep_default_na=False
)

def align(content):
    assert content["repo_name"].is_unique
    assert set(content["repo_name"]) == set(repo_names)
    return (
        content.set_index("repo_name")
        .loc[repo_names]
        .reset_index()
    )

clean = align(clean)
modified = align(modified)

assert len(clean) == len(modified) == len(labels) == 1226
assert (modified["label"].to_numpy() == labels).all()

changed = (
    clean["readme"].fillna("").astype(str).to_numpy()
    != modified["readme"].fillna("").astype(str).to_numpy()
)

assert changed[labels == 0].sum() == 0
assert changed[labels == 1].sum() == 200

def evaluate(content):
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

    return predictions

print("\n=== RUNNING:", name, "===")
print("Checkpoint:", checkpoint)
print("Graph:", relationships)
print("Temporal features:", stats.shape)
print("Modified malicious READMEs:", changed[labels == 1].sum())
print("Modified benign READMEs:", changed[labels == 0].sum())

# Fold 1 was already verified successfully.
# Verify clean reproduction for Folds 2-5.
if fold != 1:
    print("\nVerifying original clean inference...")

    reproduced = evaluate(clean)

    original = pd.read_parquet(
        workspace / f"{name}_predictions.parquet"
    )

    comparison = original.merge(
        reproduced,
        on="repo_name",
        suffixes=("_original", "_reproduced"),
        validate="one_to_one"
    )

    assert len(comparison) == 1226

    agreement = (
        comparison["predicted_label_original"] ==
        comparison["predicted_label_reproduced"]
    ).mean()

    max_difference = np.abs(
        comparison["prediction_prob_1_original"] -
        comparison["prediction_prob_1_reproduced"]
    ).max()

    print("Clean prediction agreement:", agreement)
    print("Maximum probability difference:", max_difference)

    assert agreement == 1.0
    assert max_difference < 1e-5

    print("CLEAN VERIFICATION PASSED")

print("\nRunning modified V2 content inference...")

# Preserve all original content metadata;
# replace only the README and its length.
attacked_input = clean.copy()
attacked_input["readme"] = modified["readme"]

if "readme_length" in attacked_input.columns:
    attacked_input["readme_length"] = modified["readme_length"]

predictions = evaluate(attacked_input)

assert not output.exists()
predictions.to_parquet(output, index=False)

print("\nSUCCESS:", name)
print("Predictions:", len(predictions))
print("Saved to:", output)


from pathlib import Path
import sys
import json
import yaml
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = ROOT.parent / "src/system"

sys.path.insert(0, str(SYSTEM))

from ground_truth.features.multimodal import (
    eval_multimodal_features_cached
)

variant = sys.argv[1]
fold = int(sys.argv[2])

assert variant in ["owner_included", "owner_removed"]
assert fold in range(1, 6)

workspace = ROOT / variant
name = f"Matched-{variant}-C-Fold{fold}"

with open(workspace / "config.yml") as f:
    config = yaml.safe_load(f)

assert Path(config["output_dir"]).resolve() == workspace.resolve()

checkpoint = (
    workspace / "transformer_model_cache/repo"
    / name / "contrastive_model.pt"
)

assert checkpoint.is_file()
assert checkpoint.resolve().is_relative_to(ROOT.resolve())

experiment = next(
    e for e in config["evals"]
    if e["name"] == name
)

assert not experiment["multimodal"].get("graph", False)
assert not experiment["multimodal"].get("statistical", False)

results = ROOT / "results/modified_content_v2"
results.mkdir(parents=True, exist_ok=True)

output = results / f"{name}_modified_predictions.parquet"

if output.exists():
    print("SKIPPING: Existing result:", output)
    sys.exit(0)

metadata_files = list(
    (workspace / "evals" / name / "embeddings")
    .glob("metadata_*.json")
)

assert len(metadata_files) == 1

metadata = json.loads(metadata_files[0].read_text())
repo_names = metadata["repo_names"]

content = pd.read_csv(
    workspace / "content_attacked_v2/attacked_content.csv",
    keep_default_na=False
)

assert content["repo_name"].is_unique
assert set(content["repo_name"]) == set(repo_names)

content = (
    content.set_index("repo_name")
    .loc[repo_names]
    .reset_index()
)

splits = pd.read_csv(workspace / "splits/fixed_splits.csv")
splits = splits[splits["outer_fold"] == fold]

labels = (
    splits.set_index("repo_name")
    .loc[repo_names, "label"]
    .to_numpy()
)

assert len(content) == len(labels) == 1226
assert (content["label"].to_numpy() == labels).all()

print("\nRunning:", name)
print("Checkpoint:", checkpoint)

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

assert len(predictions) == 1226
assert predictions["repo_name"].is_unique
assert set(predictions["repo_name"]) == set(repo_names)

predictions.to_parquet(output, index=False)

print("\nSUCCESS:", name)
print("Saved to:", output)

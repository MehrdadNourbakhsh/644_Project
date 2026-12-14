from pathlib import Path
import os
import sys
import json
import shutil
import hashlib
import yaml
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score
)

# --------------------------------------------------
# 1. Environment
# --------------------------------------------------

torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

assert torch.cuda.is_available()

ROOT = Path(os.environ["PROJECT"]) / "OctoWatch"
COPY = ROOT / "project_copy"
SYSTEM = COPY / "src/system"
BASE = SYSTEM / "output_stratified_owner_removed"
SCRATCH = Path(os.environ["SCRATCH"]) / "OctoWatch"

sys.path.insert(0, str(SYSTEM))

from ground_truth.features.multimodal import (
    eval_multimodal_features_cached
)

import ground_truth.features.multimodal as multimodal_module

# --------------------------------------------------
# 2. Select experiment
# --------------------------------------------------

job_id = int(sys.argv[1])

manifest = pd.read_csv(
    ROOT / "scripts/robustness_manifest.csv",
    keep_default_na=False
)

row = manifest.loc[manifest["job_id"] == job_id]

assert len(row) == 1

row = row.iloc[0]

experiment_id = row["experiment"]
modality = row["model"]
fold = int(row["fold"])

name = f"Matched-owner_removed-{modality}-Fold{fold}"

print("\nEXPERIMENT:", experiment_id)
print("MODEL:", modality)
print("FOLD:", fold)
print("CONTENT:", row["content"])
print("TEMPORAL:", row["temporal"])
print("GRAPH:", row["graph"])
print("GPU:", torch.cuda.get_device_name(0))

# --------------------------------------------------
# 3. Isolated workspace
# --------------------------------------------------

results = SCRATCH / "results/robustness_v1" / experiment_id
results.mkdir(parents=True, exist_ok=True)

output = results / f"Fold{fold}_predictions.csv"
metrics_output = results / f"Fold{fold}_metrics.csv"

assert not output.exists(), output
assert not metrics_output.exists(), metrics_output

run_id = os.environ.get("SLURM_JOB_ID", str(os.getpid()))

workspace = (
    SCRATCH / "robustness_workspaces"
    / f"{experiment_id}_F{fold}_{run_id}"
)

workspace.mkdir(parents=True, exist_ok=False)

config = yaml.safe_load(
    (SYSTEM / "config_stratified_owner_removed.yml").read_text()
)

config["output_dir"] = str(workspace)

experiment = next(
    e for e in config["evals"]
    if e["name"] == name
)

for key, letter in [
    ("content", "C"),
    ("statistical", "T"),
    ("graph", "G")
]:
    assert bool(experiment["multimodal"].get(key)) == (
        letter in modality
    )

# Copy checkpoint metadata and reference trained model.
# Original checkpoint is never rewritten.

source_cache = BASE / "transformer_model_cache/repo" / name
target_cache = workspace / "transformer_model_cache/repo" / name

target_cache.mkdir(parents=True)

checkpoint = source_cache / "contrastive_model.pt"

assert checkpoint.is_file()

(target_cache / "contrastive_model.pt").symlink_to(checkpoint)

shutil.copy2(
    source_cache / "metadata.json",
    target_cache / "metadata.json"
)

# --------------------------------------------------
# 4. Repository alignment and original splits
# --------------------------------------------------

embedding_dir = BASE / "evals" / name / "embeddings"

metadata_files = list(embedding_dir.glob("metadata_*.json"))
assert len(metadata_files) == 1

metadata = json.loads(metadata_files[0].read_text())

repo_names = metadata["repo_names"]

assert len(repo_names) == len(set(repo_names)) == 1226

splits = pd.read_csv(BASE / "splits/fixed_splits.csv")
splits = splits[splits["outer_fold"] == fold].copy()

assert splits["repo_name"].is_unique
assert set(splits["repo_name"]) == set(repo_names)

splits = splits.set_index("repo_name").loc[repo_names].reset_index()

labels = splits["label"].to_numpy()

assert (labels == 1).sum() == 200
assert (labels == 0).sum() == 1026

def align(df):
    assert df["repo_name"].is_unique
    assert set(df["repo_name"]) == set(repo_names)

    return df.set_index("repo_name").loc[repo_names].reset_index()

# --------------------------------------------------
# 5. Content input
# --------------------------------------------------

content = None

if "C" in modality:

    content = align(pd.concat([
        pd.read_parquet(
            BASE / "datasets/matched_owner_removed_benign/features_contents.parquet"
        ),
        pd.read_parquet(
            BASE / "datasets/matched_owner_removed_phishing/features_contents.parquet"
        )
    ], ignore_index=True))

    content_paths = {
        "combined": COPY / "Attacked_Content_Temporal/attacked_content.csv",
        "content_v2": COPY / "content_attacked_v2/attacked_content.csv"
    }

    if row["content"] != "clean":

        modified = align(pd.read_csv(
            content_paths[row["content"]],
            keep_default_na=False
        ))

        assert np.array_equal(modified["label"], labels)

        changed = (
            content["readme"].fillna("").astype(str).to_numpy()
            != modified["readme"].fillna("").astype(str).to_numpy()
        )

        print("Modified malicious READMEs:", changed[labels == 1].sum())
        print("Modified benign READMEs:", changed[labels == 0].sum())

        assert changed[labels == 0].sum() == 0
        assert changed[labels == 1].sum() == 200

        content["readme"] = modified["readme"]

        if "readme_length" in content.columns:
            content["readme_length"] = modified["readme_length"]

# --------------------------------------------------
# 6. Temporal input
# --------------------------------------------------

stats = None

if "T" in modality:

    stat_files = list(
        embedding_dir.glob("raw_statistical_features_*.parquet")
    )

    assert len(stat_files) == 1

    stats = pd.read_parquet(stat_files[0])

    assert stats.shape == (1226, 20)
    assert stats.columns.tolist() == metadata["raw_statistical_columns"]

    temporal_paths = {
        "temporal": COPY / "attacked_temporal_features.parquet",
        "combined": COPY / "Attacked_Content_Temporal/attacked_temporal_features.parquet"
    }

    for scenario in ["A", "B", "C", "D"]:
        temporal_paths[scenario] = (
            COPY / "Attacked_Graph_Temporal"
            / scenario / "attacked_temporal_features.parquet"
        )

    if row["temporal"] != "clean":

        modified = align(pd.read_parquet(
            temporal_paths[row["temporal"]]
        ))

        assert np.array_equal(modified["label"], labels)

        attacked_stats = modified[stats.columns].copy()

        changed = (
            stats.fillna(0).to_numpy()
            != attacked_stats.fillna(0).to_numpy()
        ).any(axis=1)

        print("Modified malicious temporal rows:", changed[labels == 1].sum())
        print("Modified benign temporal rows:", changed[labels == 0].sum())

        if row["temporal"] in ["temporal", "combined"]:
            assert changed[labels == 0].sum() == 0
            assert changed[labels == 1].sum() == 189

        if row["temporal"] == "B":
            assert not changed.any()

        stats = attacked_stats

# --------------------------------------------------
# 7. Graph input
# --------------------------------------------------

if "G" in modality:

    if row["graph"] == "clean":
        graph_source = BASE / name / "relationships.parquet"
    else:
        graph_source = (
            COPY / "Attacked_Graph_Temporal"
            / row["graph"] / "attacked_graph.parquet"
        )

    assert graph_source.is_file()

    graph_target = workspace / name / "relationships.parquet"
    graph_target.parent.mkdir(parents=True)

    shutil.copy2(graph_source, graph_target)

    def sha256(path):
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() \
                if hasattr(hashlib, "file_digest") \
                else hashlib.sha256(f.read()).hexdigest()

    assert sha256(graph_source) == sha256(graph_target)

    print("Graph source:", graph_source)
    print("Graph SHA256:", sha256(graph_target))

    graph_df = pd.read_parquet(graph_target)

    print("Graph events:", len(graph_df))
    print("Graph actors:", graph_df["actor_login"].nunique())
    print("Graph repositories:", graph_df["repo_name"].nunique())

    # Verify positional indexing in the actual graph used for inference.

    original_builder = multimodal_module.get_graph_dataframe

    def checked_graph_builder(*args, **kwargs):

        graph = original_builder(*args, **kwargs)

        assert graph._repo_names[:len(repo_names)] == repo_names, (
            "Graph node ordering does not match evaluation repository ordering"
        )

        print("GRAPH NODE ALIGNMENT: PASSED")

        return graph

    multimodal_module.get_graph_dataframe = checked_graph_builder

# --------------------------------------------------
# 8. Load verified clean predictions
# --------------------------------------------------

baseline_folder = (
    "clean_verification"
    if modality == "TG" and fold == 1
    else "clean_verification_math_sdp"
)

baseline_path = (
    SCRATCH / "results" / baseline_folder
    / f"{name}_verification.csv"
)

baseline = align(pd.read_csv(baseline_path))

assert np.array_equal(baseline["label"], labels)
assert np.array_equal(baseline["split"], splits["split"])

assert np.isfinite(
    baseline["prediction_prob_1_trillium"]
).all()

# --------------------------------------------------
# 9. Attacked inference
# --------------------------------------------------

print("\nSTARTING ROBUSTNESS EVALUATION")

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

predictions = align(predictions)

assert len(predictions) == 1226

assert np.isfinite(
    predictions[["prediction_prob_0", "prediction_prob_1"]]
    .to_numpy()
).all()

assert predictions["predicted_label"].isin([0, 1]).all()

# --------------------------------------------------
# 10. Held-out metrics and attack success rate
# --------------------------------------------------

predictions["label"] = labels
predictions["split"] = splits["split"]
predictions["outer_fold"] = fold
predictions["experiment"] = experiment_id
predictions["model"] = modality

predictions["clean_prediction"] = (
    baseline["predicted_label_trillium"].to_numpy()
)

predictions["clean_probability"] = (
    baseline["prediction_prob_1_trillium"].to_numpy()
)

test = predictions[predictions["split"] == "test"].copy()

assert (test["label"] == 1).sum() == 40

y = test["label"]
p = test["predicted_label"]
prob = test["prediction_prob_1"]

eligible = (
    (test["label"] == 1)
    & (test["clean_prediction"] == 1)
)

successful = eligible & (test["predicted_label"] == 0)

denominator = int(eligible.sum())
numerator = int(successful.sum())

metrics = {
    "Experiment": experiment_id,
    "Model": modality,
    "Fold": fold,
    "Test_repositories": len(test),
    "Malicious_repositories": int((y == 1).sum()),
    "Accuracy": accuracy_score(y, p),
    "Precision": precision_score(y, p, zero_division=0),
    "Recall": recall_score(y, p, zero_division=0),
    "F1": f1_score(y, p, zero_division=0),
    "MCC": matthews_corrcoef(y, p),
    "ROC_AUC": roc_auc_score(y, prob),
    "ASR_numerator": numerator,
    "ASR_denominator": denominator,
    "ASR": numerator / denominator if denominator else np.nan
}

# --------------------------------------------------
# 11. Save results without overwriting
# --------------------------------------------------

predictions.to_csv(output, index=False, mode="x")

pd.DataFrame([metrics]).to_csv(
    metrics_output,
    index=False,
    mode="x"
)

print("\nROBUSTNESS RESULTS")
print(pd.DataFrame([metrics]).to_string(index=False))

print("\nPredictions saved:", output)
print("Metrics saved:", metrics_output)
print("Workspace:", workspace)
print("SUCCESS:", experiment_id, "Fold", fold)


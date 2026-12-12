from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

DATASETS = {
    "owner_included": ROOT / "sample_data/OctoWatch_Sample_Owner_Included",
    "owner_removed": ROOT / "sample_data/OctoWatch_Sample_Owner_Removed",
}

META_COLS = [
    "repo_name", "actor_login", "actor_id", "repo_id"
]

for variant, source in DATASETS.items():

    output = ROOT / "src/system" / f"output_sample_{variant}"

    print("\n" + "=" * 70)
    print("Preparing:", variant)
    print("=" * 70)

    cohort = pd.read_parquet(
        source / "cohort/clean_cohort.parquet"
    )

    temporal = pd.read_parquet(
        source / "temporal/temporal_features.parquet"
    )

    assert len(cohort) == len(temporal) == 70
    assert cohort["repo_id"].is_unique
    assert temporal["repo_id"].is_unique
    assert cohort["repo_name"].is_unique

    stat_cols = [
        col for col in temporal.columns
        if col.endswith("_repo")
    ]

    assert len(stat_cols) == 20

    # Verify temporal features match the cohort.
    aligned = temporal.set_index("repo_id").loc[
        cohort["repo_id"]
    ].reset_index()

    assert aligned["repo_name"].tolist() == cohort["repo_name"].tolist()
    assert aligned["label"].tolist() == cohort["label"].tolist()

    # Preserve reconstructed temporal values.
    # first_seen_repo is already in Unix seconds.
    for col in stat_cols:
        temporal[col] = temporal[col].astype("float64")

    temporal[stat_cols] = temporal[stat_cols].replace(
        [np.inf, -np.inf], np.nan
    )

    for label, class_name, expected in [
        (0, "benign", 50),
        (1, "phishing", 20),
    ]:

        dataset_id = f"matched_{variant}_{class_name}"

        stat_subset = temporal[
            temporal["label"] == label
        ].sort_values("repo_name").reset_index(drop=True)

        content_subset = cohort[
            cohort["label"] == label
        ].sort_values("repo_name").reset_index(drop=True)

        assert len(stat_subset) == expected
        assert len(content_subset) == expected

        assert (
            stat_subset["repo_name"].tolist()
            == content_subset["repo_name"].tolist()
        )

        # Statistical cache.
        stat_dir = (
            output / "datasets/repo"
            / dataset_id / "calendar2025"
        )

        stat_dir.mkdir(parents=True, exist_ok=True)

        stat_subset[META_COLS + stat_cols].to_parquet(
            stat_dir / "features.parquet",
            index=False
        )

        # Content cache.
        content_dir = output / "datasets" / dataset_id
        content_dir.mkdir(parents=True, exist_ok=True)

        content = content_subset[["repo_name", "readme"]].copy()
        content["status_code"] = 200

        content.to_parquet(
            content_dir / "features_contents.parquet",
            index=False
        )

        print("\nDataset:", dataset_id)
        print("Repositories:", len(content))
        print("Temporal features:", len(stat_cols))
        print("Missing temporal values:",
              stat_subset[stat_cols].isna().sum().sum())
        print("Statistical cache:", stat_dir)
        print("Content cache:", content_dir)

    # Create compatible fixed split file.
    splits = pd.read_csv(
        source / "splits/cv_train_val_test_assignments.csv"
    )

    splits = splits.rename(columns={"set": "split"})

    assert set(splits["split"]) == {
        "train", "validation", "test"
    }

    assert set(splits["outer_fold"]) == set(range(1, 6))

    for fold in range(1, 6):

        fold_df = splits[splits["outer_fold"] == fold]

        assert len(fold_df) == 70
        assert fold_df["repo_id"].is_unique
        assert set(fold_df["repo_id"]) == set(cohort["repo_id"])

        # Verify that repository groups do not cross partitions.
        assert fold_df.groupby("group_id")["split"].nunique().max() == 1

    splits_dir = output / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    splits.to_csv(
        splits_dir / "fixed_splits.csv",
        index=False
    )

    print("\nFixed splits:", splits_dir / "fixed_splits.csv")
    print("All five folds validated.")
    print("Cache preparation successful.")

print("\n" + "=" * 70)
print("BOTH DATASETS PREPARED SUCCESSFULLY")
print("=" * 70)



# Prepare graph caches in the locations expected by main_matched.py.
import shutil
import yaml

for variant, source in DATASETS.items():

    config_path = (
        ROOT / "src/system"
        / f"config_sample_{variant}.yml"
    )

    config = yaml.safe_load(config_path.read_text())

    output = ROOT / "src/system" / f"output_sample_{variant}"

    graph_source = (
        source / "graph/expanded_graph_relationships.parquet"
    )

    count = 0

    for experiment in config["evals"]:

        if experiment["multimodal"]["graph"]:

            folder = output / "model" / experiment["name"]
            folder.mkdir(parents=True, exist_ok=True)

            destination = folder / "relationships.parquet"

            if not destination.exists():
                shutil.copy2(graph_source, destination)

            assert destination.read_bytes() == graph_source.read_bytes()

            # Graph cache required during inference.
            inference_folder = output / experiment["name"]
            inference_folder.mkdir(parents=True, exist_ok=True)

            inference_target = inference_folder / "relationships.parquet"

            if not inference_target.exists():
                shutil.copy2(graph_source, inference_target)

            assert inference_target.read_bytes() == graph_source.read_bytes()

            count += 1

    print(f"{variant}: {count} graph caches verified")

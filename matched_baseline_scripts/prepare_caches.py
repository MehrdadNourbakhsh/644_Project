from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

DATASETS = {
    "owner_included": ROOT / "OctoWatch_200_Owner_Included",
    "owner_removed": ROOT / "OctoWatch_200_Owner_Removed",
}

META_COLS = [
    "repo_name", "actor_login", "actor_id", "repo_id"
]

for variant, source in DATASETS.items():

    output = ROOT / "src/system" / f"output_matched_{variant}"

    print("\n" + "=" * 70)
    print("Preparing:", variant)
    print("=" * 70)

    cohort = pd.read_parquet(
        source / "cohort/clean_cohort.parquet"
    )

    temporal = pd.read_parquet(
        source / "temporal/temporal_features.parquet"
    )

    assert len(cohort) == len(temporal) == 1226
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
        (0, "benign", 1026),
        (1, "phishing", 200),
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

        assert len(fold_df) == 1226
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


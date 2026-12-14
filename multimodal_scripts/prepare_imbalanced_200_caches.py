from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NEW = Path.home() / "Documents/cmpt 644/tilling Data"
OUTPUT = ROOT / "src/system/output_imbalanced_200"

FEATURES = [
    "first_seen",
    "total_events",
    "unique_event_types",
    "issues_opened",
    "pull_requests_opened",
    "avg_time_between_events",
    "days_active",
    "stars_received_1d",
    "stars_received_3d",
    "stars_received_14d",
    "stars_received_total",
    "forks_received_total",
    "unique_contributors",
    "issues_closed",
    "pull_requests_merged",
    "comments_received",
    "pushes_received",
    "max_stars_received_per_hour",
    "max_forks_received_per_hour",
    "avg_issue_resolution_time",
    "is_fork"
]

cohort = pd.read_parquet(
    ROOT / "imbalanced_200_data/clean_cohort.parquet"
)

features = pd.read_parquet(
    NEW / "features/repo_features.parquet",
    columns=["repo_id"] + FEATURES
)

combined = cohort.merge(
    features,
    on="repo_id",
    how="left",
    validate="one_to_one"
)

assert len(combined) == len(cohort)
assert combined["first_seen"].notna().all()
assert combined["repo_name"].is_unique

# Match original timestamp representation
combined["first_seen"] = (
    combined["first_seen"].astype("int64") // 10**9
)

# Preserve missing values for later preprocessing
for col in FEATURES:
    combined[col] = combined[col].astype("float64")

combined[FEATURES] = combined[FEATURES].replace(
    [np.inf, -np.inf], np.nan
)

# Owner name from repository path.
# Do not invent unavailable owner IDs.
combined["actor_login"] = (
    combined["repo_name"].str.split("/").str[0]
)

combined["actor_id"] = pd.Series(
    pd.NA, index=combined.index, dtype="Int64"
)

# Use repository suffix consistent with original code
combined = combined.rename(
    columns={col: col + "_repo" for col in FEATURES}
)

stat_cols = [col + "_repo" for col in FEATURES]

for label, dataset_id in [
    (0, "imbalanced_200_benign"),
    (1, "imbalanced_200_phishing")
]:

    subset = combined[
        combined["label"] == label
    ].copy()

    subset = subset.sort_values(
        "repo_name"
    ).reset_index(drop=True)

    # Statistical cache
    stat_dir = (
        OUTPUT / "datasets/repo"
        / dataset_id / "calendar2025"
    )

    stat_dir.mkdir(parents=True, exist_ok=True)

    subset[
        ["repo_name", "actor_login",
         "actor_id", "repo_id"] + stat_cols
    ].to_parquet(
        stat_dir / "features.parquet",
        index=False
    )

    # Content cache
    content_dir = OUTPUT / "datasets" / dataset_id
    content_dir.mkdir(parents=True, exist_ok=True)

    content = subset[["repo_name", "readme"]].copy()
    content["status_code"] = 200

    content.to_parquet(
        content_dir / "features_contents.parquet",
        index=False
    )

    print("\nDATASET:", dataset_id)
    print("Repositories:", len(subset))
    print("Temporal features:", len(stat_cols))
    print("Statistical cache:", stat_dir)
    print("Content cache:", content_dir)

    print("\nMissing temporal values:")
    missing = subset[stat_cols].isna().sum()
    print(missing[missing > 0].to_string())

print("\nBaseline caches created successfully.")

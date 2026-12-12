from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parent
rng = np.random.default_rng(42)

N_BENIGN = 50
N_MALICIOUS = 20
N = N_BENIGN + N_MALICIOUS

labels = np.array([0] * N_BENIGN + [1] * N_MALICIOUS)

cohort = pd.DataFrame({
    "repo_id": np.arange(1, N + 1),
    "repo_name": [
        f"synthetic-owner-{i}/example-project"
        for i in range(1, N + 1)
    ],
    "label": labels,
    "readme": [
        f"# Example Project {i}\n"
        "A fictional repository for software testing.\n"
        "Contains synthetic documentation only."
        for i in range(1, N + 1)
    ],
})

cohort["readme_length"] = cohort["readme"].str.len()

stat_cols = [
    "first_seen_repo",
    "total_events_repo",
    "unique_event_types_repo",
    "issues_opened_repo",
    "pull_requests_opened_repo",
    "avg_time_between_events_repo",
    "days_active_repo",
    "stars_received_1d_repo",
    "stars_received_3d_repo",
    "stars_received_14d_repo",
    "stars_received_total_repo",
    "forks_received_total_repo",
    "unique_contributors_repo",
    "issues_closed_repo",
    "pull_requests_merged_repo",
    "comments_received_repo",
    "pushes_received_repo",
    "max_stars_received_per_hour_repo",
    "max_forks_received_per_hour_repo",
    "avg_issue_resolution_time_repo",
]

splits = []

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

for fold, (development, test) in enumerate(
    cv.split(cohort, labels), start=1
):
    train, validation = train_test_split(
        development,
        test_size=0.2,
        stratify=labels[development],
        random_state=42
    )

    for name, indices in [
        ("train", train),
        ("validation", validation),
        ("test", test)
    ]:
        part = cohort.iloc[indices][
            ["repo_id", "repo_name", "label"]
        ].copy()

        part["group_id"] = part["repo_id"]
        part["outer_fold"] = fold
        part["set"] = name
        splits.append(part)

splits = pd.concat(splits, ignore_index=True)

temporal = pd.DataFrame({
    "repo_name": cohort["repo_name"],
    "actor_login": [
        f"synthetic-contributor-{i % 15}"
        for i in range(N)
    ],
    "actor_id": pd.array(
        np.arange(N) % 15 + 1000,
        dtype="Int64"
    ),
    "repo_id": cohort["repo_id"]
})

for col in stat_cols:
    temporal[col] = rng.integers(
        1, 20, size=N
    ).astype("float64")

temporal["first_seen_repo"] = (
    1735689600 + rng.integers(0, 86400, size=N)
).astype("float64")

temporal["label"] = labels

for variant in ["Owner_Included", "Owner_Removed"]:

    dest = ROOT / f"OctoWatch_Sample_{variant}"

    for folder in ["cohort", "temporal", "graph",
                   "splits", "content"]:
        (dest / folder).mkdir(
            parents=True, exist_ok=True
        )

    cohort.to_parquet(
        dest / "cohort/clean_cohort.parquet",
        index=False
    )

    cohort.to_csv(
        dest / "content/clean_content.csv",
        index=False
    )

    temporal.to_parquet(
        dest / "temporal/temporal_features.parquet",
        index=False
    )

    splits.to_csv(
        dest / "splits/cv_train_val_test_assignments.csv",
        index=False
    )

    edges = []

    for i, repo in enumerate(cohort["repo_name"]):

        for j in range(3):
            edges.append({
                "actor_login":
                    f"synthetic-contributor-{(i+j)%15}",
                "repo_name": repo,
                "type": "PushEvent",
                "created_at": pd.Timestamp(
                    "2025-01-01", tz="UTC"
                ) + pd.Timedelta(hours=i+j),
                "distance": 0
            })

        if variant == "Owner_Included":
            edges.append({
                "actor_login": repo.split("/")[0],
                "repo_name": repo,
                "type": "PushEvent",
                "created_at": pd.Timestamp(
                    "2025-01-02", tz="UTC"
                ),
                "distance": 0
            })

    graph = pd.DataFrame(edges)

    graph.to_parquet(
        dest / "graph/expanded_graph_relationships.parquet",
        index=False
    )

    print("\nDataset:", dest.name)
    print("Repositories:", len(cohort))
    print("Temporal features:", len(stat_cols))
    print("Graph relationships:", len(graph))
    print("Split assignments:", len(splits))

print("\nSynthetic sample generation complete.")

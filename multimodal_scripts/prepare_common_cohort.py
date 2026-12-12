from pathlib import Path
import pandas as pd
import json

ROOT = Path(__file__).resolve().parents[1]

ORIGINAL = ROOT / "data"
NEW = Path.home() / "Documents/cmpt 644/tilling Data"
CACHE = ROOT / "src/system/output/datasets"
OUTPUT = ROOT / "multimodal_data"

OUTPUT.mkdir(parents=True, exist_ok=True)


def report(stage, df):
    print(f"\n{stage}")
    print("Total:", len(df))
    print("Benign:", (df["label"] == 0).sum())
    print("Malicious:", (df["label"] == 1).sum())


def load_names(path):
    return {
        x.strip().lower()
        for x in path.read_text().splitlines()
        if x.strip() and not x.strip().startswith("#")
    }


# 1. Load original repository labels

benign = load_names(
    ORIGINAL / "benign/ground_truth.txt"
)

malicious = load_names(
    ORIGINAL / "phishing/ground_truth.txt"
)

conflicts = benign & malicious

labels = pd.DataFrame(
    [(x, 0) for x in sorted(benign - conflicts)] +
    [(x, 1) for x in sorted(malicious - conflicts)],
    columns=["repo_name", "label"]
)

print("Original label conflicts:", len(conflicts))
report("Original clean labels", labels)


# 2. Validate labels against the new dataset

union = pd.read_parquet(
    NEW / "metadata/repo_union.parquet"
)

union["repo_name"] = union["repo_name"].str.lower()

union = union.groupby(
    "repo_name", as_index=False
).agg({
    "label_conflict": "max",
    "seen_as_benign_source_assertion": "max",
    "seen_as_malicious_source_assertion": "max"
})

cohort = labels.merge(union, on="repo_name")

cohort = cohort[cohort["label_conflict"] == False]

cohort = cohort[
    (
        (cohort["label"] == 0) &
        (cohort["seen_as_benign_source_assertion"] == True) &
        (cohort["seen_as_malicious_source_assertion"] == False)
    )
    |
    (
        (cohort["label"] == 1) &
        (cohort["seen_as_malicious_source_assertion"] == True) &
        (cohort["seen_as_benign_source_assertion"] == False)
    )
]

report("Label-consistent repositories", cohort)


# 3. Resolve repository identities

mapping = pd.read_parquet(
    NEW / "metadata/repo_name_id_map.parquet"
)

mapping["repo_name"] = mapping["repo_name"].str.lower()

counts = mapping.groupby("repo_name")["repo_id"].nunique()

ambiguous = set(counts[counts > 1].index)

ambiguous.update(
    mapping.loc[
        mapping["name_is_ambiguous"] != 0,
        "repo_name"
    ]
)

mapping = mapping[
    ~mapping["repo_name"].isin(ambiguous)
].drop_duplicates(["repo_name", "repo_id"])

cohort = cohort.merge(
    mapping[["repo_name", "repo_id"]],
    on="repo_name"
)

cohort = cohort[
    ~cohort["repo_id"].duplicated(keep=False)
]

report("Unique repository identities", cohort)


# 4. Verify repository temporal coverage

temporal = pd.read_parquet(
    NEW / "features/repo_features.parquet",
    columns=["repo_id", "observed"]
)

temporal = temporal[
    temporal["observed"] == True
][["repo_id"]].drop_duplicates()

cohort = cohort.merge(
    temporal,
    on="repo_id",
    validate="one_to_one"
)

report("Observed temporal features", cohort)


# 5. Load and clean README content

content_frames = []

for label, group in [(0, "benign"), (1, "phishing")]:

    content = pd.read_parquet(
        CACHE / group / "features_contents.parquet"
    )

    content["repo_name"] = content["repo_name"].str.lower()

    content = content[
        (content["status_code"] == 200) &
        (content["readme"].fillna("").str.strip().str.len() > 0)
    ].copy()

    # Remove repositories with conflicting README versions
    versions = content.groupby("repo_name")["readme"].nunique()

    conflicting = set(versions[versions > 1].index)

    print(f"\n{group}: conflicting README names:",
          len(conflicting))

    content = content[
        ~content["repo_name"].isin(conflicting)
    ]

    content = content.drop_duplicates("repo_name")

    content["label"] = label

    content_frames.append(
        content[["repo_name", "label", "readme"]]
    )

content = pd.concat(content_frames, ignore_index=True)


# 6. Construct the common content-temporal cohort

cohort = cohort.merge(
    content,
    on=["repo_name", "label"],
    validate="one_to_one"
)

cohort = cohort[
    ["repo_id", "repo_name", "label", "readme"]
].copy()

cohort["readme_length"] = (
    cohort["readme"].str.strip().str.len()
)

cohort = cohort.sort_values(
    ["label", "repo_id"]
).reset_index(drop=True)

report("FINAL CONTENT-TEMPORAL COHORT", cohort)


# 7. Final validation

assert cohort["repo_id"].is_unique
assert cohort["repo_name"].is_unique
assert cohort["readme"].notna().all()
assert (cohort["readme_length"] > 0).all()
assert set(cohort["label"].unique()) == {0, 1}


# 8. Save the dataset

cohort.to_parquet(
    OUTPUT / "common_cohort.parquet",
    index=False
)

cohort.drop(columns=["readme"]).to_csv(
    OUTPUT / "common_cohort_metadata.csv",
    index=False
)

summary = {
    "total_repositories": int(len(cohort)),
    "benign": int((cohort["label"] == 0).sum()),
    "malicious": int((cohort["label"] == 1).sum()),
    "median_readme_length": float(
        cohort["readme_length"].median()
    ),
    "content_verified": True,
    "temporal_coverage_verified": True,
    "graph_coverage_verified": False
}

with open(OUTPUT / "cohort_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

print("\nSaved files:")
print(OUTPUT / "common_cohort.parquet")
print(OUTPUT / "common_cohort_metadata.csv")
print(OUTPUT / "cohort_summary.json")

print("\nDataset preparation complete.")


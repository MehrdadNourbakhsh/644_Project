from pathlib import Path
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc
import time

ROOT = Path(__file__).resolve().parents[1]
NEW = Path.home() / "Documents/cmpt 644/tilling Data"
OUTPUT = ROOT / "multimodal_data"

cohort = pd.read_parquet(
    OUTPUT / "common_cohort.parquet",
    columns=["repo_id", "repo_name", "label"]
)

files = sorted((NEW / "events").glob("*.parquet"))

target_ids = pa.array(
    cohort["repo_id"].tolist(),
    type=pa.int64()
)

columns = [
    "repo_id",
    "repo_name",
    "actor_id",
    "actor_login",
    "type",
    "created_at"
]

keys = [
    "actor_id",
    "actor_login",
    "repo_id",
    "repo_name",
    "type"
]

all_edges = []
total_events = 0
total_matched = 0
start = time.time()

print("Target repositories:", len(cohort))
print("Event files:", len(files))

for i, path in enumerate(files, 1):

    pf = pq.ParquetFile(path)
    total_events += pf.metadata.num_rows

    shard_edges = []

    for batch in pf.iter_batches(
        batch_size=250000,
        columns=columns
    ):

        mask = pc.is_in(
            batch.column("repo_id"),
            value_set=target_ids
        )

        selected = batch.filter(mask)

        if not selected.num_rows:
            continue

        df = selected.to_pandas()

        total_matched += len(df)

        df = df.dropna(subset=columns)

        df = df[
            df["actor_login"] != "dependabot[bot]"
        ]

        if df.empty:
            continue

        edges = (
            df.groupby(keys, as_index=False)
            ["created_at"].min()
        )

        shard_edges.append(edges)

    if shard_edges:

        shard_df = pd.concat(
            shard_edges, ignore_index=True
        )

        shard_df = (
            shard_df.groupby(keys, as_index=False)
            ["created_at"].min()
        )

        all_edges.append(shard_df)

    if i % 10 == 0 or i == len(files):

        print(
            f"Processed {i}/{len(files)} files | "
            f"Matching events: {total_matched:,} | "
            f"Elapsed: {time.time()-start:.1f}s",
            flush=True
        )

assert all_edges, "No graph relationships found"

relationships = pd.concat(
    all_edges, ignore_index=True
)

relationships = (
    relationships.groupby(keys, as_index=False)
    ["created_at"].min()
)

# Align repository names with the verified cohort IDs.
name_map = cohort.set_index("repo_id")["repo_name"]

relationships["repo_name"] = (
    relationships["repo_id"].map(name_map)
)

relationships = (
    relationships.groupby(keys, as_index=False)
    ["created_at"].min()
)

relationships["distance"] = 1

relationships.to_parquet(
    OUTPUT / "direct_graph_relationships.parquet",
    index=False
)

coverage = cohort.copy()

coverage["graph_observed"] = coverage["repo_id"].isin(
    relationships["repo_id"]
)

print("\n" + "=" * 60)
print("GRAPH EXTRACTION RESULTS")
print("=" * 60)

print("Total events scanned:", f"{total_events:,}")
print("Matching events:", f"{total_matched:,}")
print("Unique relationships:", len(relationships))
print("Unique repositories:", relationships["repo_id"].nunique())
print("Unique actors:", relationships["actor_id"].nunique())

print("\nGraph coverage by class:")
print(pd.crosstab(
    coverage["label"],
    coverage["graph_observed"]
))

print("\nCoverage percentage:")
print(
    coverage.groupby("label")["graph_observed"].mean() * 100
)

print("\nEvent types:")
print(relationships["type"].value_counts())

print("\nTotal time:", round(time.time()-start, 2), "seconds")

print("\nSaved:")
print(OUTPUT / "direct_graph_relationships.parquet")

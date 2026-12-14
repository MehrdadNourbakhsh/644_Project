import json
import tarfile
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.compute as pc
import zstandard as zstd

import build_clean_dataset as base


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent
RAW = Path.home() / "Documents/cmpt 644/tilling Data"
DATA = ROOT / "data"

base.ROOT = ROOT
base.ORIG = RAW
base.EVENTS = RAW / "events"
base.PHISHING = DATA / "phishing"

SEED = 42
N_MALICIOUS = 200

OUT_INCLUDED = ROOT / "OctoWatch_200_Owner_Included"
OUT_REMOVED = ROOT / "OctoWatch_200_Owner_Removed"


# ============================================================
# LOAD ORIGINAL CONTENT
# ============================================================

def load_archive(path, wanted):

    texts = {}

    def read_members(archive):
        for member in archive:
            if not member.isfile():
                continue

            key = Path(member.name).name.lower()

            if key not in wanted:
                continue

            f = archive.extractfile(member)

            if f is not None:
                text = f.read().decode("utf-8", "replace")

                if text.strip():
                    texts[key] = text

    if str(path).endswith(".zst"):
        with open(path, "rb") as f:
            with zstd.ZstdDecompressor().stream_reader(f) as reader:
                with tarfile.open(fileobj=reader, mode="r|") as archive:
                    read_members(archive)
    else:
        with tarfile.open(path, "r:gz") as archive:
            read_members(archive)

    return texts


def load_candidates():

    benign_names = base.read_names(
        DATA / "benign/ground_truth.txt"
    )

    phishing_names = base.read_names(
        DATA / "phishing/ground_truth.txt"
    )

    malicious_keys = {n.lower() for n in phishing_names}

    benign_names = [
        n for n in benign_names
        if n.lower() not in malicious_keys
    ]

    ids = pd.read_parquet(
        RAW / "metadata/repo_name_id_map.parquet"
    )

    ids = ids[ids.name_is_ambiguous == 0].copy()
    ids["key"] = ids.repo_name.str.lower()

    ids = ids[["key", "repo_id"]].drop_duplicates()

    ambiguous = ids.groupby("key").repo_id.nunique()
    ambiguous = set(ambiguous[ambiguous > 1].index)

    ids = ids[~ids.key.isin(ambiguous)]

    frames = []

    for names, label, archive_path in [
        (
            benign_names,
            0,
            DATA / "benign/readme_contents.tar.zst"
        ),
        (
            phishing_names,
            1,
            DATA / "phishing/contents.phishing.tar.gz"
        )
    ]:

        frame = pd.DataFrame({"repo_name": names})
        frame["key"] = frame.repo_name.str.lower()

        frame = frame.drop_duplicates("key")
        frame = frame.merge(ids, on="key")

        frame["archive_key"] = (
            frame.key.str.replace("/", "_", n=1)
            + "_readme.md"
        )

        # Exclude ambiguous archive filenames.
        duplicated = frame.archive_key.duplicated(keep=False)
        frame = frame[~duplicated].copy()

        texts = load_archive(
            archive_path,
            set(frame.archive_key)
        )

        frame["readme"] = frame.archive_key.map(texts)
        frame["label"] = label

        frame = frame[
            frame.readme.fillna("").str.strip() != ""
        ]

        frames.append(
            frame[["repo_id", "repo_name", "label", "readme"]]
        )

    cohort = pd.concat(frames, ignore_index=True)

    cohort["repo_id"] = cohort.repo_id.astype("int64")

    conflicts = cohort.groupby("repo_id").label.nunique()
    conflicts = set(conflicts[conflicts > 1].index)

    cohort = cohort[~cohort.repo_id.isin(conflicts)]
    cohort = cohort.drop_duplicates("repo_id")
    cohort = cohort.reset_index(drop=True)

    cohort["owner"] = (
        cohort.repo_name.str.split("/").str[0].str.lower()
    )

    return cohort, malicious_keys


# ============================================================
# IDENTIFY SHARED ELIGIBLE REPOSITORIES
# ============================================================

def find_eligible(cohort, pairs):

    dataset = ds.dataset(base.EVENTS, format="parquet")

    ids = cohort.repo_id.tolist()
    owner_by_repo = dict(zip(cohort.repo_id, cohort.owner))

    eligible_ids = set()

    for i, fragment in enumerate(dataset.get_fragments(), 1):

        table = fragment.to_table(
            columns=[
                "repo_id",
                "actor_id",
                "actor_login",
                "created_at"
            ],
            filter=pc.field("repo_id").isin(ids)
        )

        if table.num_rows:

            events = base.to_utc(table.to_pandas())

            own = base.owner_mask(
                events, owner_by_repo, pairs
            )

            usable = events[
                ~own
                & ~base.is_bot(events.actor_login)
                & events.actor_login.notna()
            ]

            eligible_ids.update(usable.repo_id.unique())

        if i % 16 == 0:
            base.log(
                f"Eligibility: scanned {i} event shards; "
                f"{len(eligible_ids)} eligible repositories"
            )

    return eligible_ids


# ============================================================
# LOAD SELECTED RAW EVENTS
# ============================================================

def load_events(ids):

    dataset = ds.dataset(base.EVENTS, format="parquet")

    parts = []

    for i, fragment in enumerate(dataset.get_fragments(), 1):

        table = fragment.to_table(
            columns=base.EVENT_COLUMNS,
            filter=pc.field("repo_id").isin(ids)
        )

        if table.num_rows:
            parts.append(base.to_utc(table.to_pandas()))

        if i % 16 == 0:
            base.log(f"Target events: scanned {i} shards")

    if not parts:
        raise RuntimeError("No target events found")

    return (
        pd.concat(parts, ignore_index=True)
        .drop_duplicates("id")
        .reset_index(drop=True)
    )


# ============================================================
# TEMPORAL FEATURES
# ============================================================

def build_temporal(events, cohort):

    feats = base.repo_features(events)
    feats = feats.reindex(cohort.repo_id)

    temporal = cohort[
        ["repo_name", "repo_id", "label"]
    ].copy()

    temporal.insert(
        1, "actor_login", cohort.owner.to_numpy()
    )

    temporal.insert(
        2, "actor_id",
        pd.array([pd.NA] * len(cohort), dtype="Int64")
    )

    for col in base.FEATURES:

        if col == "first_seen":

            values = (
                pd.to_datetime(feats[col], utc=True)
                - pd.Timestamp("1970-01-01", tz="UTC")
            ).dt.total_seconds().to_numpy()

        else:
            values = feats[col].to_numpy()

        temporal[f"{col}_repo"] = values.astype("float64")

    return temporal[
        ["repo_name", "actor_login", "actor_id", "repo_id"]
        + [f"{c}_repo" for c in base.FEATURES]
        + ["label"]
    ]


# ============================================================
# MATCHED GRAPH CONSTRUCTION
# ============================================================

def build_graph(
    target_events,
    cohort,
    pairs,
    excluded_names,
    remove_owner
):

    name_by_id = dict(zip(cohort.repo_id, cohort.repo_name))
    owner_by_repo = dict(zip(cohort.repo_id, cohort.owner))

    # Round 1: target repositories and interacting actors.

    r1 = target_events[
        ~base.is_bot(target_events.actor_login)
        & target_events.actor_login.notna()
    ].copy()

    r1["repo_name"] = r1.repo_id.map(name_by_id)

    r1 = base.ranked(
        base.first_edges(r1),
        ["repo_name", "type"],
        base.GRAPH_LIMIT
    )

    r1["distance"] = 1

    actors = sorted(set(r1.actor_login))

    base.log(
        f"Graph round 1: {len(r1)} edges; "
        f"{len(actors)} actors"
    )

    # Round 2: other repository activity of these actors.

    dataset = ds.dataset(base.EVENTS, format="parquet")
    parts = []

    for i, fragment in enumerate(dataset.get_fragments(), 1):

        table = fragment.to_table(
            columns=base.GRAPH_COLUMNS,
            filter=pc.field("actor_login").isin(actors)
        )

        if table.num_rows:

            events = base.to_utc(table.to_pandas())

            target = events.repo_id.isin(name_by_id)

            events.loc[target, "repo_name"] = (
                events.loc[target, "repo_id"].map(name_by_id)
            )

            unselected = (
                events.repo_name.str.lower().isin(excluded_names)
                & ~target
            )

            keep = (
                ~unselected
                & ~base.is_bot(events.actor_login)
                & events.actor_login.notna()
                & events.repo_name.notna()
            )

            if remove_owner:

                prefix = (
                    events.repo_name.str.split("/")
                    .str[0].str.lower()
                )

                own = (
                    events.actor_login.str.lower() == prefix
                )

                own |= target & base.owner_mask(
                    events, owner_by_repo, pairs
                )

                # Include validated owner matches for context repos.
                keys = zip(
                    events.repo_id.fillna(-1).astype("int64"),
                    events.actor_id.fillna(-1).astype("int64")
                )

                own |= pd.Series(
                    [k in pairs for k in keys],
                    index=events.index
                )

                keep &= ~own

            events = events[keep]

            if len(events):
                parts.append(base.first_edges(events))

        if i % 16 == 0:
            base.log(f"Graph round 2: scanned {i} shards")

    if parts:
        r2 = base.first_edges(
            pd.concat(parts, ignore_index=True)
        )
    else:
        r2 = r1.iloc[:0].drop(columns="distance")

    r2 = base.ranked(
        r2,
        ["actor_login", "type"],
        base.GRAPH_LIMIT
    )

    r2["distance"] = 2

    graph = pd.concat(
        [r1, r2], ignore_index=True
    ).sort_values("distance")

    graph = graph.drop_duplicates(
        ["actor_login", "repo_name", "type"],
        keep="first"
    )

    return graph[
        [
            "actor_login",
            "repo_name",
            "type",
            "created_at",
            "distance"
        ]
    ].reset_index(drop=True)


# ============================================================
# SAVE COMPLETE DATASET
# ============================================================

def save_dataset(
    out, cohort, temporal, graph,
    folds, assignments, report
):

    for folder in [
        "cohort", "content", "temporal", "graph", "splits"
    ]:
        (out / folder).mkdir(parents=True, exist_ok=True)

    content = cohort[
        ["repo_id", "repo_name", "label", "readme"]
    ].copy()

    content["readme_length"] = content.readme.str.len()

    content.to_parquet(
        out / "cohort/clean_cohort.parquet",
        index=False
    )

    content.drop(columns="readme").to_csv(
        out / "cohort/clean_cohort_metadata.csv",
        index=False
    )

    content[content.label == 1].drop(columns="readme").to_csv(
        out / "cohort/selected_malicious.csv",
        index=False
    )

    content.to_csv(
        out / "content/clean_content.csv",
        index=False
    )

    temporal.to_parquet(
        out / "temporal/temporal_features.parquet",
        index=False
    )

    temporal.to_csv(
        out / "temporal/temporal_features.csv",
        index=False
    )

    graph.to_parquet(
        out / "graph/expanded_graph_relationships.parquet",
        index=False
    )

    folds.to_csv(
        out / "splits/cv_fold_assignments_balanced.csv",
        index=False
    )

    folds[
        ["repo_id", "repo_name", "label", "group_id"]
    ].to_csv(
        out / "splits/repository_groups.csv",
        index=False
    )

    assignments.to_csv(
        out / "splits/cv_train_val_test_assignments.csv",
        index=False
    )

    summary = (
        assignments.groupby(["outer_fold", "set"])
        .label.agg(
            total="size",
            benign=lambda x: int((x == 0).sum()),
            malicious="sum"
        )
        .reset_index()
    )

    summary.to_csv(
        out / "splits/cv_train_val_test_summary.csv",
        index=False
    )

    (out / "graph/graph_summary.json").write_text(
        json.dumps(report["graph"], indent=2)
    )

    (out / "build_report.json").write_text(
        json.dumps(report, indent=2, default=str)
    )

    description = f"""
OctoWatch matched dataset

Owner activity removed: {report['owner_removed']}
Benign repositories: {report['benign']}
Malicious repositories: {report['malicious']}
Random seed: {SEED}
Event period: Calendar year 2025

Both datasets use identical repository cohorts,
README content, labels and grouped CV splits.

Temporal features and graph relationships are
recomputed using the same methodology.

The owner-included dataset retains available owner
activity only. Benign owner events withheld by the
authors cannot be restored.

Repository names, IDs and actor identifiers are
metadata and must not be used as direct classifier
features.

No robustness modifications have been applied.

For course research. Do not redistribute publicly.
"""

    (out / "README.txt").write_text(description.strip() + "\n")


# ============================================================
# VALIDATE MATCHED DATASETS
# ============================================================

def validate_datasets():

    shared_files = [
        "cohort/clean_cohort.parquet",
        "content/clean_content.csv",
        "splits/repository_groups.csv",
        "splits/cv_fold_assignments_balanced.csv",
        "splits/cv_train_val_test_assignments.csv"
    ]

    for filename in shared_files:

        a = OUT_INCLUDED / filename
        b = OUT_REMOVED / filename

        if filename.endswith(".parquet"):
            pd.testing.assert_frame_equal(
                pd.read_parquet(a),
                pd.read_parquet(b)
            )
        else:
            assert a.read_bytes() == b.read_bytes(), filename

        print(f"PASS: identical {filename}")

    a = pd.read_parquet(
        OUT_INCLUDED / "temporal/temporal_features.parquet"
    )

    b = pd.read_parquet(
        OUT_REMOVED / "temporal/temporal_features.parquet"
    )

    assert list(a.columns) == list(b.columns)

    pd.testing.assert_frame_equal(
        a[["repo_id", "repo_name", "label"]],
        b[["repo_id", "repo_name", "label"]]
    )

    assert (
        a.total_events_repo >= b.total_events_repo
    ).all()

    print("PASS: identical temporal schemas and targets")
    print("PASS: owner removal did not increase event counts")

    for out in [OUT_INCLUDED, OUT_REMOVED]:

        graph = pd.read_parquet(
            out / "graph/expanded_graph_relationships.parquet"
        )

        targets = set(a.repo_name)

        covered = set(
            graph.loc[graph.distance == 1, "repo_name"]
        )

        assert targets <= covered

        print(f"PASS: complete target coverage in {out.name}")

    print("\nMATCHED DATASET VALIDATION PASSED")


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--benign",
        type=int,
        default=None,
        help="Optional maximum number of benign repositories"
    )

    args = parser.parse_args()

    if OUT_INCLUDED.exists() or OUT_REMOVED.exists():
        raise SystemExit(
            "Output folders already exist. "
            "Stopping to avoid overwriting data."
        )

    base.log("Loading original repository lists and READMEs")

    candidates, phishing_names = load_candidates()

    base.log(
        f"Candidates: "
        f"{int((candidates.label == 0).sum())} benign, "
        f"{int((candidates.label == 1).sum())} malicious"
    )

    base.log("Loading owner mappings")

    candidate_pairs = base.owner_pairs(candidates)

    base.log("Finding shared eligible repositories")

    eligible_ids = find_eligible(
        candidates, candidate_pairs
    )

    eligible = candidates[
        candidates.repo_id.isin(eligible_ids)
    ].copy()

    benign = eligible[
        eligible.label == 0
    ].sort_values("repo_id")

    malicious = eligible[
        eligible.label == 1
    ].sort_values("repo_id")

    base.log(
        f"Eligible: {len(benign)} benign, "
        f"{len(malicious)} malicious"
    )

    if len(malicious) < N_MALICIOUS:
        raise RuntimeError(
            "Fewer than 200 eligible malicious repositories"
        )

    rng = np.random.default_rng(SEED)

    malicious = malicious.iloc[
        np.sort(
            rng.choice(
                len(malicious),
                N_MALICIOUS,
                replace=False
            )
        )
    ]

    if args.benign is not None and len(benign) > args.benign:

        benign = benign.iloc[
            np.sort(
                rng.choice(
                    len(benign),
                    args.benign,
                    replace=False
                )
            )
        ]

    cohort = pd.concat(
        [benign, malicious], ignore_index=True
    ).sort_values("repo_name").reset_index(drop=True)

    base.log(
        f"FINAL SHARED COHORT: {len(benign)} benign, "
        f"{len(malicious)} malicious"
    )

    cohort["group_id"] = base.union_groups(cohort)

    folds, assignments = base.make_splits(cohort, SEED)

    assert (folds.groupby("group_id").fold.nunique() == 1).all()

    for _, split in assignments.groupby("outer_fold"):
        assert (split.groupby("group_id").set.nunique() == 1).all()

    base.log("Loading raw events for the shared cohort")

    events = load_events(cohort.repo_id.tolist())

    owner_by_repo = dict(zip(cohort.repo_id, cohort.owner))

    own = base.owner_mask(
        events, owner_by_repo, candidate_pairs
    )

    labels = events.repo_id.map(
        dict(zip(cohort.repo_id, cohort.label))
    )

    owner_share = {
        "benign": float(own[labels == 0].mean()),
        "malicious": float(own[labels == 1].mean())
    }

    base.log(f"Owner activity before removal: {owner_share}")

    # Load owner ID pairs for context repositories as well.

    all_pairs = pd.read_parquet(
        RAW / "metadata/owner_pairing.parquet",
        columns=["repo_id", "actor_id"]
    ).dropna()

    graph_pairs = set(
        map(tuple, all_pairs.astype("int64").to_numpy())
    )

    graph_pairs.update(candidate_pairs)

    del all_pairs

    excluded_names = (
        phishing_names - set(cohort.repo_name.str.lower())
    )

    for remove_owner, out in [
        (False, OUT_INCLUDED),
        (True, OUT_REMOVED)
    ]:

        base.log(f"Building {out.name}")

        selected_events = (
            events[~own].copy()
            if remove_owner else events
        )

        temporal = build_temporal(
            selected_events, cohort
        )

        graph = build_graph(
            selected_events,
            cohort,
            graph_pairs,
            excluded_names,
            remove_owner
        )

        remaining_owner = base.owner_mask(
            selected_events,
            owner_by_repo,
            candidate_pairs
        )

        if remove_owner:
            assert not remaining_owner.any()

        report = {
            "seed": SEED,
            "owner_removed": remove_owner,
            "benign": int((cohort.label == 0).sum()),
            "malicious": int((cohort.label == 1).sum()),
            "target_events": len(selected_events),
            "owner_events": int(remaining_owner.sum()),
            "owner_share_before_removal": owner_share,
            "graph": {
                "total_relationships": len(graph),
                "target_relationships": int(
                    (graph.distance == 1).sum()
                ),
                "context_relationships": int(
                    (graph.distance == 2).sum()
                ),
                "repository_nodes": graph.repo_name.nunique(),
                "actor_nodes": graph.actor_login.nunique(),
                "owner_events_removed": remove_owner,
                "expansion_rounds": 2,
                "relationship_limit": base.GRAPH_LIMIT
            }
        }

        save_dataset(
            out, cohort, temporal, graph,
            folds, assignments, report
        )

        base.log(f"Completed {out.name}")

        del graph, temporal, selected_events

    validate_datasets()

    base.log("Both datasets completed successfully")


if __name__ == "__main__":
    main()

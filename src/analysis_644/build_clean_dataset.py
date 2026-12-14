import argparse
import json
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
ORIG = ROOT / "original_data"
EVENTS = ORIG / "events"
PHISHING = ROOT / "data" / "phishing"
BENIGN_SOURCE = ROOT / "OctoWatch_Clean_Dataset_200"
DEFAULT_OUT = ROOT / "OctoWatch_Clean_Dataset_200_ownerfree"
START = pd.Timestamp("2025-01-01", tz="UTC")
END = pd.Timestamp("2026-01-01", tz="UTC")
AS_OF = END - pd.Timedelta(microseconds=1)
EVENT_COLUMNS = ["id", "actor_id", "actor_login", "repo_id", "repo_name", "type", "created_at",
                 "payload_action", "payload_pull_request_merged", "payload_issue_id",
                 "payload_issue_created_at", "payload_issue_closed_at", "payload_issue_state"]
GRAPH_COLUMNS = ["actor_id", "actor_login", "repo_id", "repo_name", "type", "created_at"]
GRAPH_LIMIT = 50
HASH_KEY = "octowatch-1337ab"
FEATURES = ["first_seen", "total_events", "unique_event_types", "issues_opened", "pull_requests_opened",
            "avg_time_between_events", "days_active", "stars_received_1d", "stars_received_3d",
            "stars_received_14d", "stars_received_total", "forks_received_total", "unique_contributors",
            "issues_closed", "pull_requests_merged", "comments_received", "pushes_received",
            "max_stars_received_per_hour", "max_forks_received_per_hour", "avg_issue_resolution_time"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_names(path):
    names = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "/" in line and ":" not in line:
                names.append(line)
    return list(dict.fromkeys(names))


def phishing_readmes():
    texts = {}
    with tarfile.open(PHISHING / "contents.phishing.tar.gz") as tf:
        for member in tf:
            if member.isfile():
                texts[Path(member.name).name.lower()] = tf.extractfile(member).read().decode("utf-8", "replace")
    return texts


def load_candidates():
    benign = pd.read_csv(BENIGN_SOURCE / "content" / "clean_content.csv")
    benign = benign[benign.label == 0][["repo_id", "repo_name", "label", "readme"]]
    names = read_names(PHISHING / "ground_truth.txt")
    phishing = pd.DataFrame({"repo_name": names})
    phishing["key"] = phishing.repo_name.str.lower()
    ids = pd.read_parquet(ORIG / "metadata" / "repo_name_id_map.parquet")
    ids = ids[ids.name_is_ambiguous == 0].copy()
    ids["key"] = ids.repo_name.str.lower()
    phishing = phishing.merge(ids[["key", "repo_id"]], on="key")
    texts = phishing_readmes()
    files = phishing.key.str.split("/", n=1).map(lambda p: f"{p[0]}_{p[1]}_readme.md")
    phishing["readme"] = files.map(texts)
    phishing["label"] = 1
    phishing = phishing.drop(columns="key")
    cohort = pd.concat([benign, phishing], ignore_index=True)
    cohort = cohort[cohort.readme.fillna("").str.strip() != ""]
    cohort["repo_id"] = cohort.repo_id.astype("int64")
    cohort = cohort.drop_duplicates("repo_id").reset_index(drop=True)
    cohort["owner"] = cohort.repo_name.str.split("/").str[0].str.lower()
    return cohort, {n.lower() for n in names}


def to_utc(events):
    events["created_at"] = pd.to_datetime(events.created_at, utc=True)
    return events[(events.created_at >= START) & (events.created_at < END)]


def load_target_events(ids):
    parts = []
    issue_cols = ["payload_issue_id", "payload_issue_created_at", "payload_issue_closed_at", "payload_issue_state"]
    for fragment in ds.dataset(EVENTS, format="parquet").get_fragments():
        table = fragment.to_table(columns=EVENT_COLUMNS, filter=pc.field("repo_id").isin(ids))
        if table.num_rows == 0:
            continue
        e = to_utc(table.to_pandas())
        not_issue = e.type != "IssuesEvent"
        e.loc[not_issue, issue_cols] = None
        not_pr = e.type != "PullRequestEvent"
        e.loc[not_pr, "payload_pull_request_merged"] = None
        for col in ["actor_login", "repo_name", "type", "payload_action", "payload_pull_request_merged", "payload_issue_state"]:
            e[col] = e[col].astype("category")
        parts.append(e.drop(columns="repo_name"))
    events = pd.concat(parts, ignore_index=True)
    for col in ["actor_login", "type", "payload_action", "payload_pull_request_merged", "payload_issue_state"]:
        events[col] = events[col].astype("string").astype("category")
    events = events.drop_duplicates()
    conflicting = events.id.duplicated(keep=False)
    return events[~conflicting].reset_index(drop=True)


def owner_pairs(cohort):
    pairs = pd.read_parquet(ORIG / "metadata" / "owner_pairing.parquet", columns=["repo_id", "actor_id"]).dropna()
    pairs = pairs[pairs.repo_id.isin(cohort.repo_id)]
    aliases = pd.read_parquet(ORIG / "metadata" / "validated_owner_aliases.parquet").dropna()
    aliases["owner_login"] = aliases.owner_login.str.lower()
    by_alias = cohort[["repo_id", "owner"]].merge(aliases, left_on="owner", right_on="owner_login")[["repo_id", "actor_id"]]
    return set(map(tuple, pd.concat([pairs, by_alias]).astype("int64").to_numpy()))


def owner_mask(events, owner_by_repo, pairs):
    by_login = events.actor_login.str.lower() == events.repo_id.map(owner_by_repo)
    keys = zip(events.repo_id.astype("int64"), events.actor_id.fillna(-1).astype("int64"))
    by_id = pd.Series([k in pairs for k in keys], index=events.index)
    return by_login | by_id


def is_bot(logins):
    return logins.astype("string").fillna("").str.lower().str.endswith("[bot]").astype(bool)


def issue_resolution(e):
    iss = e[e.type == "IssuesEvent"].copy()
    iss["issue_id"] = pd.to_numeric(iss.payload_issue_id, errors="coerce")
    iss = iss[iss.issue_id > 0]
    if iss.empty:
        return pd.Series(dtype="float64")
    iss = iss.sort_values(["created_at", "id"]).groupby(["repo_id", "issue_id"]).tail(1)
    opened = pd.to_datetime(iss.payload_issue_created_at, utc=True, errors="coerce", format="mixed")
    closed_at = pd.to_datetime(iss.payload_issue_closed_at, utc=True, errors="coerce", format="mixed")
    closed = (iss.payload_issue_state == "closed") | (iss.payload_action == "closed")
    ok = closed & opened.notna() & closed_at.notna() & (closed_at >= opened) & (closed_at <= AS_OF)
    return (closed_at - opened).dt.total_seconds().where(ok).groupby(iss.repo_id).mean()


def repo_features(events):
    e = events.sort_values(["repo_id", "created_at"]).copy()
    t = e.type.astype("string").replace("", pd.NA)
    action = e.payload_action.astype("string").fillna("")
    merged = e.payload_pull_request_merged.astype("string").fillna("").str.lower().isin(["true", "1"]).astype(bool)
    first = e.groupby("repo_id").created_at.transform("min")
    e["type_clean"] = t
    t = t.fillna("")
    e["star"] = t.eq("WatchEvent").astype(bool)
    e["fork"] = t.eq("ForkEvent").astype(bool)
    for d in (1, 3, 14):
        e[f"star_{d}d"] = e.star & (e.created_at <= first + pd.Timedelta(days=d))
    e["issue_open"] = (t.eq("IssuesEvent") & action.eq("opened")).astype(bool)
    e["issue_close"] = (t.eq("IssuesEvent") & action.eq("closed")).astype(bool)
    e["pr_open"] = (t.eq("PullRequestEvent") & action.eq("opened")).astype(bool)
    e["pr_merged"] = (t.eq("PullRequestEvent") & action.eq("closed") & merged).astype(bool)
    e["comment"] = t.isin(["IssueCommentEvent", "PullRequestReviewCommentEvent"]).astype(bool)
    e["push"] = t.eq("PushEvent").astype(bool)
    e["day"] = e.created_at.dt.floor("D")
    e["hour"] = e.created_at.dt.floor("h")
    e["contributor"] = e.actor_id.where(e.actor_id > 0)
    g = e.groupby("repo_id")
    n = g.size()
    span = (g.created_at.max() - g.created_at.min()).dt.total_seconds()
    hourly = e.groupby(["repo_id", "hour"])[["star", "fork"]].sum().groupby("repo_id").max()
    f = pd.DataFrame({
        "first_seen": g.created_at.min(),
        "total_events": n,
        "unique_event_types": g.type_clean.nunique(),
        "issues_opened": g.issue_open.sum(),
        "pull_requests_opened": g.pr_open.sum(),
        "avg_time_between_events": (span / (n - 1)).where(n > 1),
        "days_active": g.day.nunique(),
        "stars_received_1d": g.star_1d.sum(),
        "stars_received_3d": g.star_3d.sum(),
        "stars_received_14d": g.star_14d.sum(),
        "stars_received_total": g.star.sum(),
        "forks_received_total": g.fork.sum(),
        "unique_contributors": g.contributor.nunique(),
        "issues_closed": g.issue_close.sum(),
        "pull_requests_merged": g.pr_merged.sum(),
        "comments_received": g.comment.sum(),
        "pushes_received": g.push.sum(),
        "max_stars_received_per_hour": hourly.star,
        "max_forks_received_per_hour": hourly.fork,
    })
    f["avg_issue_resolution_time"] = issue_resolution(e).reindex(f.index)
    return f[FEATURES]


def unix_seconds(values):
    return (pd.to_datetime(values, utc=True) - pd.Timestamp(0, tz="UTC")).dt.total_seconds()


def validate_features(events, cohort):
    ours = repo_features(events)
    ref = pd.read_parquet(ORIG / "features" / "repo_features.parquet", columns=["repo_id"] + FEATURES)
    ref = ref[ref.repo_id.isin(ours.index)].set_index("repo_id").reindex(ours.index)
    ours = ours.copy()
    ours["first_seen"] = unix_seconds(ours.first_seen)
    ref["first_seen"] = unix_seconds(ref.first_seen)
    rows = {}
    for col in FEATURES:
        a = pd.to_numeric(ours[col], errors="coerce").to_numpy(dtype="float64")
        b = pd.to_numeric(ref[col], errors="coerce").to_numpy(dtype="float64")
        both_nan = np.isnan(a) & np.isnan(b)
        close = np.isclose(a, b, rtol=1e-6, atol=1e-3)
        rows[col] = round(float(np.mean(both_nan | close)), 4)
    return {"repos_compared": int(len(ours)), "share_matching_authors_features": rows}


def ranked(df, partition, limit):
    key = df.actor_login.astype(str) + "\x1f" + df.repo_name.astype(str) + "\x1f" + df.type.astype(str) + "\x1f1337"
    df = df.assign(_h=pd.util.hash_pandas_object(key, index=False, hash_key=HASH_KEY).to_numpy())
    df = df.sort_values(partition + ["_h"])
    df["_rank"] = df.groupby(partition).cumcount()
    return df[df._rank < limit].drop(columns=["_h", "_rank"])


def first_edges(df):
    df = df.assign(actor_login=df.actor_login.astype(str), repo_name=df.repo_name.astype(str), type=df.type.astype(str))
    return df.groupby(["actor_login", "repo_name", "type"], as_index=False, observed=True).created_at.min()


def build_graph(target_events, cohort, pairs, excluded_names):
    name_by_id = dict(zip(cohort.repo_id, cohort.repo_name))
    owner_by_repo = dict(zip(cohort.repo_id, cohort.owner))
    r1 = target_events[~is_bot(target_events.actor_login)].copy()
    r1["repo_name"] = r1.repo_id.map(name_by_id)
    r1 = ranked(first_edges(r1), ["repo_name", "type"], GRAPH_LIMIT)
    r1["distance"] = 1
    actors = sorted(set(r1.actor_login))
    log(f"graph round 1: {len(r1)} edges, expanding {len(actors)} actors")
    dataset = ds.dataset(EVENTS, format="parquet")
    parts = []
    for i, fragment in enumerate(dataset.get_fragments()):
        table = fragment.to_table(columns=GRAPH_COLUMNS, filter=pc.field("actor_login").isin(actors))
        if table.num_rows == 0:
            continue
        e = to_utc(table.to_pandas())
        target = e.repo_id.isin(name_by_id.keys())
        e.loc[target, "repo_name"] = e.loc[target, "repo_id"].map(name_by_id)
        prefix = e.repo_name.str.split("/").str[0].str.lower()
        own = e.actor_login.str.lower() == prefix
        own |= target & owner_mask(e, owner_by_repo, pairs)
        unselected = e.repo_name.str.lower().isin(excluded_names) & ~target
        e = e[~own & ~unselected & e.repo_name.notna()]
        if len(e):
            parts.append(first_edges(e))
        if (i + 1) % 16 == 0:
            log(f"graph round 2: scanned {i + 1} event files")
    r2 = first_edges(pd.concat(parts, ignore_index=True)) if parts else r1.iloc[:0].drop(columns="distance")
    r2 = ranked(r2, ["actor_login", "type"], GRAPH_LIMIT)
    r2["distance"] = 2
    graph = pd.concat([r1, r2], ignore_index=True).sort_values("distance")
    graph = graph.drop_duplicates(["actor_login", "repo_name", "type"], keep="first").reset_index(drop=True)
    return graph[["actor_login", "repo_name", "type", "created_at", "distance"]]


def union_groups(cohort):
    parent = list(range(len(cohort)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for keys in (cohort.owner, cohort.readme.fillna("").str.strip()):
        first = {}
        for i, k in enumerate(keys):
            if k in first:
                parent[find(i)] = find(first[k])
            else:
                first[k] = i
    roots = [find(i) for i in range(len(cohort))]
    return pd.Series(pd.factorize(pd.Series(roots))[0], index=cohort.index)


def make_splits(cohort, seed):
    y = cohort.label.to_numpy()
    g = cohort.group_id.to_numpy()
    fold = np.zeros(len(cohort), dtype=int)
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for k, (_, test) in enumerate(outer.split(np.zeros(len(y)), y, g), start=1):
        fold[test] = k
    base = cohort[["repo_id", "repo_name", "label", "group_id"]]
    folds = base.assign(fold=fold)
    rows = []
    for k in range(1, 6):
        train_idx = np.where(fold != k)[0]
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        _, val = next(inner.split(np.zeros(len(train_idx)), y[train_idx], g[train_idx]))
        sets = np.full(len(cohort), "train", dtype=object)
        sets[fold == k] = "test"
        sets[train_idx[val]] = "validation"
        rows.append(base.assign(outer_fold=k, set=sets))
    return folds, pd.concat(rows, ignore_index=True)


def write_outputs(out, cohort, temporal, graph, folds, assignments, report):
    for sub in ("cohort", "content", "temporal", "graph", "splits"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    content = cohort[["repo_id", "repo_name", "label", "readme"]].assign(readme_length=cohort.readme.str.len())
    content.to_parquet(out / "cohort" / "clean_cohort.parquet", index=False)
    content.drop(columns="readme").to_csv(out / "cohort" / "clean_cohort_metadata.csv", index=False)
    content[content.label == 1].drop(columns="readme").to_csv(out / "cohort" / "selected_malicious.csv", index=False)
    content.to_csv(out / "content" / "clean_content.csv", index=False)
    temporal.to_parquet(out / "temporal" / "temporal_features.parquet", index=False)
    temporal.to_csv(out / "temporal" / "temporal_features.csv", index=False)
    graph.to_parquet(out / "graph" / "expanded_graph_relationships.parquet", index=False)
    (out / "graph" / "graph_summary.json").write_text(json.dumps(report["graph"], indent=2), encoding="utf-8")
    folds[["repo_id", "repo_name", "label", "group_id"]].to_csv(out / "splits" / "repository_groups.csv", index=False)
    folds.to_csv(out / "splits" / "cv_fold_assignments_balanced.csv", index=False)
    summary = []
    for k in range(1, 6):
        tr, te = folds[folds.fold != k], folds[folds.fold == k]
        summary.append({"fold": k, "train_total": len(tr), "train_benign": int((tr.label == 0).sum()),
                        "train_malicious": int((tr.label == 1).sum()), "test_total": len(te),
                        "test_benign": int((te.label == 0).sum()), "test_malicious": int((te.label == 1).sum())})
    pd.DataFrame(summary).to_csv(out / "splits" / "cv_fold_summary_balanced.csv", index=False)
    assignments.to_csv(out / "splits" / "cv_train_val_test_assignments.csv", index=False)
    s = assignments.groupby(["outer_fold", "set"]).label.agg(total="size", benign=lambda x: int((x == 0).sum()), malicious="sum").reset_index()
    s["set"] = pd.Categorical(s.set, ["train", "validation", "test"])
    s.sort_values(["outer_fold", "set"]).to_csv(out / "splits" / "cv_train_val_test_summary.csv", index=False)
    (out / "build_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (out / "README.txt").write_text(readme_text(report), encoding="utf-8")


def readme_text(r):
    c = r["cohort"]
    return f"""OctoWatch Clean Dataset - owner-free, {c['malicious']} malicious repositories

Built by src/analysis_644/build_clean_dataset.py from the authors' calendar-2025 package
(original_data), the released phishing list and READMEs (data/phishing), and the benign
cohort of OctoWatch_Clean_Dataset_200.

COMPOSITION
Benign: {c['benign']}   Malicious: {c['malicious']}   Ratio: {c['benign'] / max(c['malicious'], 1):.2f}:1
Malicious sampled from {r['eligibility']['phishing_eligible']} eligible repositories (seed {r['seed']}).

OWNER ACTIVITY
The authors' package withholds benign owners' events, so every event made by a repository's
owner is removed in both classes before any feature or graph is built. Owners are matched by
login prefix, the authors' owner pairing, and validated owner aliases. Share of target events
made by owners after removal: {r['checks']['owner_share_after_removal']}.

ELIGIBILITY
A repository is eligible if it has a non-empty README and at least one event in 2025 that is
not by its owner and not by a bot account.

TEMPORAL
20 repository features recomputed from owner-free events following the authors'
FEATURE_DEFINITIONS.json (Appendix C1). is_fork is omitted because it is missing for
almost all malicious repositories. first_seen_repo is Unix seconds, left-censored at
2025-01-01. Bot events are kept, as in the authors' definitions. Never use repo_id as a feature.

GRAPH
Two expansion rounds following src/system/ground_truth/features/graph.py: round 1 links target
repositories to the accounts acting on them, round 2 adds those accounts' other activity.
At most {GRAPH_LIMIT} relationships per repository and type (round 1) and per account and type
(round 2), chosen by a fixed hash. Owner events and bot accounts are excluded, as the paper
removes automation accounts. Repository owners are not used as expansion seeds. Unselected
phishing repositories are excluded from the context. Timestamps are UTC.

SPLITS
Five class-balanced grouped outer folds; groups join repositories with the same owner or an
identical README. Each outer training part is split again into train and validation (about 80/20).

This is a reconstruction for course research, not the paper's exact inputs.
Do not redistribute.
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--malicious", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--skip-validation", action="store_true")
    a = p.parse_args()

    log("loading candidates")
    cohort, phishing_names = load_candidates()
    log(f"candidates: {int((cohort.label == 0).sum())} benign, {int((cohort.label == 1).sum())} phishing with README")
    events = load_target_events(cohort.repo_id.tolist())
    log(f"target events in 2025: {len(events)}")

    report = {"seed": a.seed}
    if not a.skip_validation:
        log("validating feature code against the authors' repo_features.parquet")
        report["feature_validation"] = validate_features(events, cohort)
        log(json.dumps(report["feature_validation"]["share_matching_authors_features"]))

    pairs = owner_pairs(cohort)
    owner_by_repo = dict(zip(cohort.repo_id, cohort.owner))
    own = owner_mask(events, owner_by_repo, pairs)
    label = events.repo_id.map(dict(zip(cohort.repo_id, cohort.label)))
    report["owner_share_before_removal"] = {k: round(float(own[label == v].mean()), 4) for k, v in (("benign", 0), ("phishing", 1))}
    clean = events[~own].copy()

    usable = clean[~is_bot(clean.actor_login)].groupby("repo_id").size()
    cohort["eligible"] = cohort.repo_id.isin(usable.index)
    report["eligibility"] = {
        "benign_candidates": int((cohort.label == 0).sum()),
        "benign_eligible": int(((cohort.label == 0) & cohort.eligible).sum()),
        "phishing_candidates": int((cohort.label == 1).sum()),
        "phishing_eligible": int(((cohort.label == 1) & cohort.eligible).sum()),
    }
    log(json.dumps(report["eligibility"]))

    eligible = cohort[cohort.eligible]
    phishing_pool = eligible[eligible.label == 1].sort_values("repo_id")
    if a.malicious > len(phishing_pool):
        raise SystemExit(f"only {len(phishing_pool)} eligible phishing repositories")
    picked = phishing_pool.iloc[np.sort(np.random.default_rng(a.seed).choice(len(phishing_pool), a.malicious, replace=False))]
    final = pd.concat([eligible[eligible.label == 0], picked]).sort_values("repo_name").reset_index(drop=True)
    final = final.drop(columns="eligible")
    excluded = phishing_names - set(final.repo_name.str.lower())

    target_events = clean[clean.repo_id.isin(final.repo_id)]
    feats = repo_features(target_events).reindex(final.repo_id)
    temporal = final[["repo_name", "repo_id", "label"]].copy()
    temporal.insert(1, "actor_login", final.owner.to_numpy())
    temporal.insert(2, "actor_id", pd.array([pd.NA] * len(final), dtype="Int64"))
    for col in FEATURES:
        values = feats[col].to_numpy()
        if col == "first_seen":
            values = unix_seconds(feats[col]).to_numpy()
        temporal[f"{col}_repo"] = values.astype("float64")
    temporal = temporal[["repo_name", "actor_login", "actor_id", "repo_id"] + [f"{c}_repo" for c in FEATURES] + ["label"]]

    log("building graph")
    graph = build_graph(target_events, final, pairs, excluded)
    targets = set(final.repo_name)
    graph_names = set(graph.repo_name)
    report["graph"] = {
        "classification_targets": int(len(final)),
        "benign": int((final.label == 0).sum()),
        "malicious": int((final.label == 1).sum()),
        "total_relationships": int(len(graph)),
        "target_relationships": int((graph.distance == 1).sum()),
        "context_relationships": int((graph.distance == 2).sum()),
        "total_repository_nodes": int(graph.repo_name.nunique()),
        "context_repository_nodes": int(len(graph_names - targets)),
        "total_actor_nodes": int(graph.actor_login.nunique()),
        "interaction_types": int(graph.type.nunique()),
        "target_coverage_percent": round(100 * len(targets & graph_names) / len(targets), 2),
        "expansion_rounds": 2,
        "max_relationships_per_partition": GRAPH_LIMIT,
        "event_window": "2025",
        "owner_events_removed": True,
        "bot_accounts_removed": True,
        "sampling_seed": a.seed,
        "robustness_modifications_applied": False,
    }

    final["group_id"] = union_groups(final)
    folds, assignments = make_splits(final, a.seed)

    t_label = target_events.repo_id.map(dict(zip(final.repo_id, final.label)))
    t_own = owner_mask(target_events, owner_by_repo, pairs)
    g1 = graph[graph.distance == 1]
    g_owner = g1.actor_login.str.lower() == g1.repo_name.str.split("/").str[0].str.lower()
    report["cohort"] = {"benign": int((final.label == 0).sum()), "malicious": int((final.label == 1).sum())}
    report["checks"] = {
        "owner_share_after_removal": {k: round(float(t_own[t_label == v].mean()), 4) for k, v in (("benign", 0), ("phishing", 1))},
        "owner_edges_in_graph": int(g_owner.sum()),
        "targets_without_events": int((feats.total_events.fillna(0) == 0).sum()),
        "targets_without_graph_edges": int(len(targets - set(g1.repo_name))),
        "unselected_phishing_in_graph": int(graph.repo_name.str.lower().isin(excluded).sum()),
        "repos_test_exactly_once": bool((assignments[assignments.set == "test"].groupby("repo_id").size() == 1).all()
                                        and assignments[assignments.set == "test"].repo_id.nunique() == len(final)),
        "groups_crossing_folds": int((folds.groupby("group_id").fold.nunique() > 1).sum()),
    }
    log(json.dumps(report["checks"]))
    write_outputs(a.out, final, temporal, graph, folds, assignments, report)
    log(f"done: {a.out}")


if __name__ == "__main__":
    main()

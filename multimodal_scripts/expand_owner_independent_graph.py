from pathlib import Path
import duckdb
import pandas as pd
import time

ROOT = Path(__file__).resolve().parents[1]
NEW = Path.home() / "Documents/cmpt 644/tilling Data"
OUTPUT = ROOT / "imbalanced_200_owner_independent_data"

cohort = pd.read_parquet(
    OUTPUT / "clean_cohort.parquet",
    columns=["repo_id", "repo_name", "label"]
)

events = str(NEW / "events/*.parquet")

con = duckdb.connect()

con.execute("SET memory_limit='8GB'")
con.execute("SET threads=4")

temp_dir = OUTPUT / "duckdb_temp"
temp_dir.mkdir(exist_ok=True)

con.execute(
    "SET temp_directory = ?",
    [str(temp_dir)]
)

con.read_parquet(events).create_view("events")

con.register(
    "cohort_map",
    cohort[["repo_id", "repo_name"]]
)

repo_queue = set(cohort["repo_name"])

actor_queue = set(
    cohort["repo_name"].str.split("/").str[0]
)

seen_repos = set()
seen_actors = set()

all_edges = []
start = time.time()

def expand(frontier, node_type):

    if not frontier:
        return pd.DataFrame(columns=[
            "actor_login", "repo_name",
            "type", "created_at"
        ])

    con.register(
        "frontier",
        pd.DataFrame({
            "node": sorted(frontier)
        })
    )

    if node_type == "repo":
        join_key = "repo_name"
    else:
        join_key = "actor_login"

    query = f"""
        WITH normalized AS (
            SELECT
                lower(e.actor_login) AS actor_login,
                COALESCE(
                    c.repo_name,
                    lower(e.repo_name)
                ) AS repo_name,
                e.type,
                e.created_at
            FROM events e
            LEFT JOIN cohort_map c
                ON e.repo_id = c.repo_id
            WHERE e.actor_login IS NOT NULL
              AND e.repo_name IS NOT NULL
              AND e.type IS NOT NULL
              AND e.created_at IS NOT NULL
              AND lower(e.actor_login)
                  != 'dependabot[bot]'
        ),
        aggregated AS (
            SELECT
                actor_login,
                repo_name,
                type,
                MIN(created_at) AS created_at
            FROM normalized n
            INNER JOIN frontier f
                ON n.{join_key} = f.node
            GROUP BY actor_login, repo_name, type
        ),
        ranked AS (
            SELECT *,
                ROW_NUMBER() OVER (
                    PARTITION BY {join_key}, type
                    ORDER BY hash(
                        actor_login,
                        repo_name,
                        type,
                        1337
                    ), actor_login, repo_name
                ) AS rn
            FROM aggregated
        )
        SELECT
            actor_login,
            repo_name,
            type,
            created_at
        FROM ranked
        WHERE rn <= 50
    """

    result = con.execute(query).fetchdf()

    con.unregister("frontier")

    return result


for round_number in range(1, 3):

    print(
        f"\nROUND {round_number}",
        flush=True
    )

    current_repos = repo_queue - seen_repos
    current_actors = actor_queue - seen_actors

    seen_repos.update(current_repos)
    seen_actors.update(current_actors)

    print(
        "Expanding repositories:",
        len(current_repos),
        flush=True
    )

    repo_edges = expand(current_repos, "repo")

    print(
        "Repository relationships:",
        len(repo_edges),
        flush=True
    )

    print(
        "Expanding actors:",
        len(current_actors),
        flush=True
    )

    actor_edges = expand(current_actors, "actor")

    print(
        "Actor relationships:",
        len(actor_edges),
        flush=True
    )

    current = pd.concat(
        [repo_edges, actor_edges],
        ignore_index=True
    )

    if current.empty:
        break

    current["distance"] = round_number
    all_edges.append(current)

    repo_queue = (
        set(current["repo_name"]) - seen_repos
    )

    actor_queue = (
        set(current["actor_login"]) - seen_actors
    )

    print("Next repository frontier:", len(repo_queue))
    print("Next actor frontier:", len(actor_queue))
    print(
        "Elapsed:",
        round(time.time() - start, 2),
        "seconds",
        flush=True
    )

assert all_edges, "No graph relationships found"

relationships = pd.concat(
    all_edges,
    ignore_index=True
)

print("\nRelationships before deduplication:",
      len(relationships))

relationships = (
    relationships.groupby(
        ["actor_login", "repo_name", "type"],
        as_index=False
    )
    .agg({
        "created_at": "min",
        "distance": "min"
    })
)

relationships = relationships.sort_values(
    ["repo_name", "actor_login", "type"]
).reset_index(drop=True)

path = OUTPUT / "expanded_graph_relationships.parquet"

relationships.to_parquet(path, index=False)

coverage = cohort.copy()

coverage["graph_observed"] = coverage["repo_name"].isin(
    relationships["repo_name"]
)

print("\n" + "=" * 60)
print("FINAL EXPANDED GRAPH")
print("=" * 60)

print("Relationships:", len(relationships))
print("Repository nodes:",
      relationships["repo_name"].nunique())
print("Actor nodes:",
      relationships["actor_login"].nunique())
print("Event types:",
      relationships["type"].nunique())

print("\nTarget repository coverage:")
print(pd.crosstab(
    coverage["label"],
    coverage["graph_observed"]
))

print("\nRelationships by expansion round:")
print(relationships["distance"].value_counts())

print("\nTotal time:",
      round(time.time() - start, 2),
      "seconds")

print("\nSaved:", path)

con.close()

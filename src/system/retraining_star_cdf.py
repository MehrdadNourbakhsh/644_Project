#!/usr/bin/env python3
"""Retraining JSONL repos: star counts from CH 2024/2025 WatchEvents + CDF by dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from clickhouse_driver import Client


def load_repos_by_dataset(retraining_dir: Path) -> dict[str, set[str]]:
    by_ds: dict[str, set[str]] = {}
    for path in sorted(retraining_dir.glob("*.jsonl")):
        label = path.stem
        repos: set[str] = set()
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                name = row["repo_name"]
                if not isinstance(name, str) or not name.strip():
                    raise ValueError(f"Invalid repo_name in {path}: {row!r}")
                repos.add(name.strip())
        by_ds[label] = repos
    if not by_ds:
        raise FileNotFoundError(f"No *.jsonl under {retraining_dir}")
    return by_ds


def fetch_star_counts(client: Client, repo_names: list[str], batch_size: int) -> dict[str, int]:
    out: dict[str, int] = {}
    for i in range(0, len(repo_names), batch_size):
        batch = repo_names[i : i + batch_size]
        query = """
        SELECT repo_name, count() AS stars
        FROM (
            SELECT repo_name
            FROM github_events_2024
            WHERE type = 'WatchEvent'
              AND repo_name IN %(repos)s
            UNION ALL
            SELECT repo_name
            FROM github_events_2025
            WHERE type = 'WatchEvent'
              AND repo_name IN %(repos)s
        )
        GROUP BY repo_name
        """
        rows = client.execute(query, {"repos": batch})
        for repo_name, stars in rows:
            out[repo_name] = int(stars)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--retraining-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "output" / "retraining",
    )
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=29000)
    # Keep batches small: IN (...) can exceed server max_query_size (~256KiB).
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--star-threshold", type=int, default=50)
    parser.add_argument(
        "--xlim-max",
        type=int,
        default=None,
        metavar="N",
        help="If set, cap the CDF x-axis at [0, N] (e.g. 100 for the low-star bulk).",
    )
    parser.add_argument("--output-plot", type=Path, default=None)
    args = parser.parse_args()

    by_ds = load_repos_by_dataset(args.retraining_dir)
    all_repos = sorted({r for s in by_ds.values() for r in s})

    client = Client(args.host, port=args.port)
    star_map = fetch_star_counts(client, all_repos, args.batch_size)

    rows: list[dict] = []
    for dataset, repos in sorted(by_ds.items()):
        for repo in repos:
            rows.append(
                {"dataset": dataset, "repo_name": repo, "stars": star_map.get(repo, 0)}
            )

    df = pd.DataFrame(rows)

    print("Stars = WatchEvent in github_events_2024 + github_events_2025")
    print(f"Repos with more than {args.star_threshold} stars:\n")
    for dataset in sorted(by_ds.keys()):
        sub = df[df["dataset"] == dataset]
        n = len(sub)
        hi = int((sub["stars"] > args.star_threshold).sum())
        print(f"  {dataset}: {hi} / {n}")

    plot_path = args.output_plot or (args.retraining_dir / "star_cdf.png")
    plot_path.parent.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.ecdfplot(data=df, x="stars", hue="dataset", ax=ax)
    ax.set_xlabel("Stars (WatchEvent count, 2024 + 2025)")
    ax.set_ylabel("CDF")
    ax.set_title("Empirical CDF of star events per retraining dataset")
    if args.xlim_max is not None:
        ax.set_xlim(0, args.xlim_max)
    else:
        ax.set_xlim(left=0)
    ax.set_ylim(0, 1.05)

    cutoff = args.star_threshold
    ax.axvline(cutoff, color="red", linestyle=":", linewidth=1.25, zorder=5)
    x0, x1 = ax.get_xlim()
    ax.text(
        cutoff + (x1 - x0) * 0.015,
        0.99,
        "StarScout cutoff",
        color="red",
        ha="left",
        va="top",
        fontsize=9,
    )
    fig.tight_layout()
    lo, hi = ax.get_xlim()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"xlim to {lo:g}, {hi:g}")
    print(f"\nWrote CDF plot to {plot_path}")


if __name__ == "__main__":
    main()

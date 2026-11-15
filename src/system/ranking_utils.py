import argparse
import yaml
import sys
import json
import pandas as pd
import requests
from pathlib import Path
from clickhouse_driver import Client
from analysis.topk_sha_analysis import run_topk_sha_analysis
from crawl.heavy_tail_crawl import run_heavy_tail_crawl
from model.heavy_tail_model import run_heavy_tail_model
from github_utils import get_features_from_ti_sources, read_report_file
from ground_truth.model_integration import run_ground_truth_pipeline
from virustotal_integration import VirusTotalAPI
from wayback_integration import WaybackMachineAPI
from model.clickhouse_utils import get_days_seen_actors, get_days_seen_repos
import collections
from multiprocessing import Pool
from functools import partial

def get_event_dates():
    print(f"Fetching event dates for report {report_id}...")
    get_event_dates()
    unique_repos = report_data['repo_name']
    unique_users = report_data['actor_login']

    # Get event dates for actors and repos
    if not (event_dates_dir / 'actor_event_dates.parquet').exists():
        actor_event_dates = get_days_seen_actors(unique_users, use_fill_tables=args.fill_table)
        actor_event_dates.to_parquet(event_dates_dir / 'actor_event_dates.parquet', index=False)
    else:
        actor_event_dates = pd.read_parquet(event_dates_dir / 'actor_event_dates.parquet')
    if not (event_dates_dir / 'repo_event_dates.parquet').exists():
        repo_event_dates = get_days_seen_repos(unique_repos, use_fill_tables=args.fill_table)
        repo_event_dates.to_parquet(event_dates_dir / 'repo_event_dates.parquet', index=False)
    else:
        repo_event_dates = pd.read_parquet(event_dates_dir / 'repo_event_dates.parquet')

    # Get unique dates where either an actor or repo had an event
    actor_dates = set(actor_event_dates['event_date'].unique())
    repo_dates = set(repo_event_dates['event_date'].unique())
    all_dates = sorted(actor_dates.union(repo_dates))
    
    print(f"Processing {len(all_dates)} days where actors/repos had events")

    # Create rankings directory in the common output location
    rankings_dir = output_dir / 'daily_rankings'
    rankings_dir.mkdir(parents=True, exist_ok=True)

    # Process each date
    all_daily_rankings = []
    total_rankings = 0
    for date in all_dates:
        date_str = date.strftime('%Y-%m-%d')
        daily_file = rankings_dir / f"{date_str}_rankings.parquet"
        
        # Skip if file already exists
        if daily_file.exists():
            print(f"\nSkipping {date_str} - file already exists")
            continue
            
        print(f"\nProcessing rankings for {date_str}")
        
        try:
            # Get all rankings for this date
            daily_rankings = get_daily_rankings(date_str, use_fill_tables=args.fill_table)  # Pass date_str instead of date object
            if daily_rankings:
                # Save daily rankings
                daily_rankings_df = pd.DataFrame(daily_rankings)
                daily_rankings_df.to_parquet(daily_file, index=False)
                print(f"Saved {len(daily_rankings_df)} rankings to {daily_file}")
                
                # Add to all rankings
                all_daily_rankings.extend(daily_rankings)
                total_rankings += len(daily_rankings)
            else:
                print(f"No rankings found for {date_str}")
        except Exception as e:
            print(f"Error processing {date_str}: {str(e)}")
            continue

    # Save all rankings if we have new data
    if all_daily_rankings:
        all_file = rankings_dir / "all_rankings.parquet"
        
        # If all_rankings.parquet exists, merge with existing data
        if all_file.exists():
            existing_rankings = pd.read_parquet(all_file)
            all_rankings_df = pd.concat([existing_rankings, pd.DataFrame(all_daily_rankings)], ignore_index=True)
            # Remove duplicates if any
            all_rankings_df = all_rankings_df.drop_duplicates(subset=['event_date', 'actor_id', 'actor_login'])
        else:
            all_rankings_df = pd.DataFrame(all_daily_rankings)
            
        all_rankings_df.to_parquet(all_file, index=False)
        print(f"\nSaved {total_rankings} new rankings to {all_file}")
        
        # Verify the data
        print("\nVerifying saved data:")
        print(f"Total unique dates: {all_rankings_df['event_date'].nunique()}")
        print(f"Total unique actors: {all_rankings_df['actor_login'].nunique()}")
        print(f"Total events: {all_rankings_df['event_count'].sum()}")
        print(f"Total commits: {all_rankings_df['sha_count'].sum()}")
        print(f"Total repos: {all_rankings_df['repo_count'].sum()}")


def get_table_names(use_fill_tables=False):
    """Get the appropriate table names based on the use_fill_tables flag."""
    if use_fill_tables:
        return {
            'github_events': 'github_events_fill',
            'actor_features': 'actor_features_fill',
            'repo_features': 'repo_features_fill'
        }
    else:
        return {
            'github_events': ['github_events_2025', 'github_events', 'github_events_2024', 'github_events_2022', 'github_events_2020', 'github_events_2019', 'github_events_2018', "github_events_2017", "github_events_2016", "github_events_2015"],
            'actor_features': 'actor_features',
            'repo_features': 'repo_features'
        }

def get_clickhouse_data(date, use_fill_tables=False):
    # Connect to Clickhouse
    client = Client('localhost', port=29000)
    
    if use_fill_tables:
        query = """
        SELECT 
            toDate(created_at) as date,
            actor_login,
            actor_id,
            payload_commits_sha as sha,
            repo_name,
            repo_id
        FROM github_events_fill
        WHERE payload_commits_sha != '' AND toDate(created_at) = %(date)s
        """
    else:
        query = """
        SELECT 
            toDate(created_at) as date,
            actor_login,
            actor_id,
            payload_commits_sha as sha,
            repo_name,
            repo_id
        FROM (
            SELECT 
                created_at,
                actor_login,
                actor_id,
                payload_commits_sha,
                repo_name,
                repo_id
            FROM github_events_2025
            WHERE payload_commits_sha != ''

            UNION ALL

            SELECT 
                created_at,
                actor_login,
                actor_id,
                payload_commits_sha,
                repo_name,
                repo_id
            FROM github_events
            WHERE payload_commits_sha != ''

            UNION ALL

            SELECT 
                created_at,
                actor_login,
                actor_id,
                payload_commits_sha,
                repo_name,
                repo_id
            FROM github_events_2024
            WHERE payload_commits_sha != ''

            UNION ALL

            SELECT 
                created_at,
                actor_login,
                actor_id,
                payload_commits_sha,
                repo_name,
                repo_id
            FROM github_events_2022
            WHERE payload_commits_sha != ''

            UNION ALL

            SELECT 
                created_at,
                actor_login,
                actor_id,
                payload_commits_sha,
                repo_name,
                repo_id
            FROM github_events_2020
            WHERE payload_commits_sha != ''

            UNION ALL

            SELECT 
                created_at,
                actor_login,
                actor_id,
                payload_commits_sha,
                repo_name,
                repo_id
            FROM github_events_2019
            WHERE payload_commits_sha != ''

            UNION ALL

            SELECT 
                created_at,
                actor_login,
                actor_id,
                payload_commits_sha,
                repo_name,
                repo_id
            FROM github_events_2018
            WHERE payload_commits_sha != ''
        )
        WHERE toDate(created_at) = %(date)s
        """
    rows, _ = client.execute(query, {'date': date}, with_column_types=True)
    return [dict(zip(['date', 'actor_login', 'actor_id', 'sha', 'repo_name', 'repo_id'], row)) for row in rows]


def get_daily_rankings(date, actors=None, repos=None, batch_size=500, use_fill_tables=False):
    client = Client('localhost', port=29000)
    all_results = []
    
    if use_fill_tables:
        # Base query for all data on a given day using fill table
        query = """
        SELECT 
            toDate(created_at) as event_date,
            actor_id,
            actor_login,
            count(DISTINCT payload_commits_sha) AS sha_count,
            count(DISTINCT repo_id) AS repo_count,
            count(*) AS event_count
        FROM github_events_fill
        WHERE payload_commits_sha != '' AND toDate(created_at) = %(date)s
        GROUP BY actor_id, actor_login, event_date
        ORDER BY sha_count DESC
        """
    else:
        # Base query for all data on a given day
        query = """
        SELECT 
            event_date,
            actor_id,
            actor_login,
            sum(sha_count) AS sha_count,
            sum(repo_count) AS repo_count,
            sum(event_count) AS event_count
        FROM (
            SELECT 
                toDate(created_at) as event_date,
                actor_id,
                actor_login,
                count(DISTINCT payload_commits_sha) AS sha_count,
                count(DISTINCT repo_id) AS repo_count,
                count(*) AS event_count
            FROM github_events_2025
            WHERE payload_commits_sha != ''
              AND toDate(created_at) = %(date)s
            GROUP BY actor_id, actor_login, event_date

            UNION ALL

            SELECT 
                toDate(created_at) as event_date,
                actor_id,
                actor_login,
                count(DISTINCT payload_commits_sha) AS sha_count,
                count(DISTINCT repo_id) AS repo_count,
                count(*) AS event_count
            FROM github_events
            WHERE payload_commits_sha != ''
              AND toDate(created_at) = %(date)s
            GROUP BY actor_id, actor_login, event_date

            UNION ALL

            SELECT 
                toDate(created_at) as event_date,
                actor_id,
                actor_login,
                count(DISTINCT payload_commits_sha) AS sha_count,
                count(DISTINCT repo_id) AS repo_count,
                count(*) AS event_count
            FROM github_events_2024
            WHERE payload_commits_sha != ''
              AND toDate(created_at) = %(date)s
            GROUP BY actor_id, actor_login, event_date

            UNION ALL

            SELECT 
                toDate(created_at) as event_date,
                actor_id,
                actor_login,
                count(DISTINCT payload_commits_sha) AS sha_count,
                count(DISTINCT repo_id) AS repo_count,
                count(*) AS event_count
            FROM github_events_2022
            WHERE payload_commits_sha != ''
              AND toDate(created_at) = %(date)s
            GROUP BY actor_id, actor_login, event_date

            UNION ALL

            SELECT 
                toDate(created_at) as event_date,
                actor_id,
                actor_login,
                count(DISTINCT payload_commits_sha) AS sha_count,
                count(DISTINCT repo_id) AS repo_count,
                count(*) AS event_count
            FROM github_events_2020
            WHERE payload_commits_sha != ''
              AND toDate(created_at) = %(date)s
            GROUP BY actor_id, actor_login, event_date

            UNION ALL

            SELECT 
                toDate(created_at) as event_date,
                actor_id,
                actor_login,
                count(DISTINCT payload_commits_sha) AS sha_count,
                count(DISTINCT repo_id) AS repo_count,
                count(*) AS event_count
            FROM github_events_2019
            WHERE payload_commits_sha != ''
              AND toDate(created_at) = %(date)s
            GROUP BY actor_id, actor_login, event_date

            UNION ALL

            SELECT 
                toDate(created_at) as event_date,
                actor_id,
                actor_login,
                count(DISTINCT payload_commits_sha) AS sha_count,
                count(DISTINCT repo_id) AS repo_count,
                count(*) AS event_count
            FROM github_events_2018
            WHERE payload_commits_sha != ''
              AND toDate(created_at) = %(date)s
            GROUP BY actor_id, actor_login, event_date
        )
        GROUP BY event_date, actor_id, actor_login
        ORDER BY sha_count DESC
        """
    
    # If specific actors are provided, filter for them
    if actors:
        query = query.replace("WHERE payload_commits_sha != ''", "WHERE payload_commits_sha != '' AND actor_login IN %(actors)s")
        all_results = client.execute(query, {'date': date, 'actors': actors})
    else:
        all_results = client.execute(query, {'date': date})
    
    # Process repos if needed
    if repos:
        if use_fill_tables:
            repo_query = """
            SELECT 
                toDate(created_at) as event_date,
                repo_id,
                repo_name,
                count(DISTINCT payload_commits_sha) AS sha_count,
                count(DISTINCT actor_id) AS actor_count,
                count(*) AS event_count
            FROM github_events_fill
            WHERE payload_commits_sha != ''
              AND toDate(created_at) = %(date)s
              AND repo_name IN %(repos)s
            GROUP BY repo_id, repo_name, event_date
            ORDER BY sha_count DESC
            """
        else:
            repo_query = """
            SELECT 
                event_date,
                repo_id,
                repo_name,
                sum(sha_count) AS sha_count,
                sum(actor_count) AS actor_count,
                sum(event_count) AS event_count
            FROM (
                SELECT 
                    toDate(created_at) as event_date,
                    repo_id,
                    repo_name,
                    count(DISTINCT payload_commits_sha) AS sha_count,
                    count(DISTINCT actor_id) AS actor_count,
                    count(*) AS event_count
                FROM github_events_2025
                WHERE payload_commits_sha != ''
                  AND toDate(created_at) = %(date)s
                  AND repo_name IN %(repos)s
                GROUP BY repo_id, repo_name, event_date

                UNION ALL

                SELECT 
                    toDate(created_at) as event_date,
                    repo_id,
                    repo_name,
                    count(DISTINCT payload_commits_sha) AS sha_count,
                    count(DISTINCT actor_id) AS actor_count,
                    count(*) AS event_count
                FROM github_events
                WHERE payload_commits_sha != ''
                  AND toDate(created_at) = %(date)s
                  AND repo_name IN %(repos)s
                GROUP BY repo_id, repo_name, event_date

                UNION ALL

                SELECT 
                    toDate(created_at) as event_date,
                    repo_id,
                    repo_name,
                    count(DISTINCT payload_commits_sha) AS sha_count,
                    count(DISTINCT actor_id) AS actor_count,
                    count(*) AS event_count
                FROM github_events_2024
                WHERE payload_commits_sha != ''
                  AND toDate(created_at) = %(date)s
                  AND repo_name IN %(repos)s
                GROUP BY repo_id, repo_name, event_date

                UNION ALL

                SELECT 
                    toDate(created_at) as event_date,
                    repo_id,
                    repo_name,
                    count(DISTINCT payload_commits_sha) AS sha_count,
                    count(DISTINCT actor_id) AS actor_count,
                    count(*) AS event_count
                FROM github_events_2022
                WHERE payload_commits_sha != ''
                  AND toDate(created_at) = %(date)s
                  AND repo_name IN %(repos)s
                GROUP BY repo_id, repo_name, event_date

                UNION ALL

                SELECT 
                    toDate(created_at) as event_date,
                    repo_id,
                    repo_name,
                    count(DISTINCT payload_commits_sha) AS sha_count,
                    count(DISTINCT actor_id) AS actor_count,
                    count(*) AS event_count
                FROM github_events_2020
                WHERE payload_commits_sha != ''
                  AND toDate(created_at) = %(date)s
                  AND repo_name IN %(repos)s
                GROUP BY repo_id, repo_name, event_date

                UNION ALL

                SELECT 
                    toDate(created_at) as event_date,
                    repo_id,
                    repo_name,
                    count(DISTINCT payload_commits_sha) AS sha_count,
                    count(DISTINCT actor_id) AS actor_count,
                    count(*) AS event_count
                FROM github_events_2019
                WHERE payload_commits_sha != ''
                  AND toDate(created_at) = %(date)s
                  AND repo_name IN %(repos)s
                GROUP BY repo_id, repo_name, event_date

                UNION ALL

                SELECT 
                    toDate(created_at) as event_date,
                    repo_id,
                    repo_name,
                    count(DISTINCT payload_commits_sha) AS sha_count,
                    count(DISTINCT actor_id) AS actor_count,
                    count(*) AS event_count
                FROM github_events_2018
                WHERE payload_commits_sha != ''
                  AND toDate(created_at) = %(date)s
                  AND repo_name IN %(repos)s
                GROUP BY repo_id, repo_name, event_date
            )
            GROUP BY repo_id, repo_name, event_date
            ORDER BY sha_count DESC
            """
        repo_results = client.execute(repo_query, {'date': date, 'repos': repos})
        all_results.extend(repo_results)
    
    return [dict(zip(['event_date', 'actor_id', 'actor_login', 'sha_count', 'repo_count', 'event_count'], row)) for row in all_results]

def process_daily_ranking(args):
    date, actors, repos, config, use_fill_tables = args
    daily_dir = Path(config["output_dir"]) / "daily_analysis" / date.strftime("%Y-%m-%d") / "ranking"
    daily_dir.mkdir(parents=True, exist_ok=True)

    if not (daily_dir / f"daily_rankings.parquet").exists():
        # Get all rankings for the day
        daily_rankings = get_daily_rankings(date, use_fill_tables=use_fill_tables)
        daily_rankings_df = pd.DataFrame(daily_rankings)
        daily_rankings_df.to_parquet(daily_dir / f"daily_rankings.parquet", index=False)
        
        # If specific actors are provided, filter for them
        if actors:
            actor_rankings = daily_rankings_df[daily_rankings_df["actor_login"].isin(actors)]
            actor_rankings.to_parquet(daily_dir / f"actor_rankings.parquet", index=False)
        
        # If specific repos are provided, get their rankings
        if repos:
            repo_rankings = get_daily_rankings(date, repos=repos, use_fill_tables=use_fill_tables)
            repo_rankings_df = pd.DataFrame(repo_rankings)
            repo_rankings_df.to_parquet(daily_dir / f"repo_rankings.parquet", index=False)
    else:
        daily_rankings_df = pd.read_parquet(daily_dir / f"daily_rankings.parquet")

    # Create entity ranks for the specific actors if provided
    if actors:
        daily_entity_ranks = []
        for actor in actors:
            actor_data = daily_rankings_df[daily_rankings_df["actor_login"] == actor]
            daily_entity_ranks.append({
                "date": date, 
                "entity": actor, 
                "sha_count": actor_data["sha_count"].values[0] if not actor_data.empty else 0,
                "event_count": actor_data["event_count"].values[0] if not actor_data.empty else 0
            })
        
        daily_entity_ranks_df = pd.DataFrame(daily_entity_ranks, columns=["date", "entity", "sha_count", "event_count"])
        daily_entity_ranks_df.to_parquet(daily_dir / f"entity_ranks.parquet", index=False)
        return daily_entity_ranks
    
    return []

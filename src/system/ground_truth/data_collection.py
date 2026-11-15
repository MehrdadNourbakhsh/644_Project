import pandas as pd
from pathlib import Path
from clickhouse_driver import Client
from typing import Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def get_random_benign_samples(n_samples: int = 10000, client: Optional[Client] = None) -> pd.DataFrame:
    """
    Get random benign samples from all GitHub events tables.
    
    Args:
        n_samples: Number of samples to collect
        client: Optional ClickHouse client instance
    
    Returns:
        DataFrame containing random benign samples
    """
    if client is None:
        client = Client('localhost', port=29000)
    
    query = """
    SELECT 
        actor_id,
        actor_login,
        repo_id,
        repo_name,
        payload_commits_sha AS sha,
        created_at
    FROM (
        SELECT 
            actor_id,
            actor_login,
            repo_id,
            repo_name,
            payload_commits_sha,
            created_at
        FROM github_events_2015
        WHERE payload_commits_sha != ''

        UNION ALL

        SELECT 
            actor_id,
            actor_login,
            repo_id,
            repo_name,
            payload_commits_sha,
            created_at
        FROM github_events_2016
        WHERE payload_commits_sha != ''

        UNION ALL

        SELECT 
            actor_id,
            actor_login,
            repo_id,
            repo_name,
            payload_commits_sha,
            created_at
        FROM github_events_2017
        WHERE payload_commits_sha != ''

        UNION ALL

        SELECT 
            actor_id,
            actor_login,
            repo_id,
            repo_name,
            payload_commits_sha,
            created_at
        FROM github_events_2018
        WHERE payload_commits_sha != ''

        UNION ALL

        SELECT 
            actor_id,
            actor_login,
            repo_id,
            repo_name,
            payload_commits_sha,
            created_at
        FROM github_events_2019
        WHERE payload_commits_sha != ''

        UNION ALL

        SELECT 
            actor_id,
            actor_login,
            repo_id,
            repo_name,
            payload_commits_sha,
            created_at
        FROM github_events_2020
        WHERE payload_commits_sha != ''
    )
    ORDER BY rand()
    LIMIT %(n_samples)s
    """
    samples = client.execute(query, {'n_samples': n_samples})
    df = pd.DataFrame(samples, columns=['actor_id', 'actor_login', 'repo_id', 'repo_name', 'sha', 'created_at'])

    return df

def get_long_tail_benign_samples(crawl_dir: Path) -> pd.DataFrame:
    """
    Get benign samples from long tail data, filtering for non-deleted commits.
    
    Args:
        crawl_dir: Directory containing crawl results
    
    Returns:
        DataFrame containing long tail benign samples
    """
    # Read the crawl results
    crawl_files = list(crawl_dir.glob('*.jsonl'))
    if not crawl_files:
        raise ValueError(f"No crawl results found in {crawl_dir}")
    
    dfs = []
    for file in crawl_files:
        df = pd.read_json(file, lines=True)
        # Filter for non-deleted commits
        df = df[~df['deleted']]
        dfs.append(df)
    
    return pd.concat(dfs, ignore_index=True)

def get_sourcefinder_benign_samples(client: Optional[Client] = None, n_samples: int = 10000) -> pd.DataFrame:
    """
    Get benign samples from the SourceFinder-era GitHub event tables.

    This helper is retained for baseline/compatibility paths. Public OctoWatch
    evaluations use the released benign corpus configured in config.yml.
    """
    if client is None:
        client = Client('localhost', port=29000)

    query = """
    SELECT
        actor_id,
        actor_login,
        repo_id,
        repo_name,
        payload_commits_sha AS sha,
        created_at
    FROM (
        SELECT actor_id, actor_login, repo_id, repo_name, payload_commits_sha, created_at
        FROM github_events_2015
        WHERE payload_commits_sha != ''

        UNION ALL

        SELECT actor_id, actor_login, repo_id, repo_name, payload_commits_sha, created_at
        FROM github_events_2016
        WHERE payload_commits_sha != ''

        UNION ALL

        SELECT actor_id, actor_login, repo_id, repo_name, payload_commits_sha, created_at
        FROM github_events_2017
        WHERE payload_commits_sha != ''

        UNION ALL

        SELECT actor_id, actor_login, repo_id, repo_name, payload_commits_sha, created_at
        FROM github_events_2018
        WHERE payload_commits_sha != ''

        UNION ALL

        SELECT actor_id, actor_login, repo_id, repo_name, payload_commits_sha, created_at
        FROM github_events_2019
        WHERE payload_commits_sha != ''

        UNION ALL

        SELECT actor_id, actor_login, repo_id, repo_name, payload_commits_sha, created_at
        FROM github_events_2020
        WHERE payload_commits_sha != ''
    )
    ORDER BY rand()
    LIMIT %(n_samples)s
    """
    samples = client.execute(query, {'n_samples': n_samples})
    return pd.DataFrame(samples, columns=['actor_id', 'actor_login', 'repo_id', 'repo_name', 'sha', 'created_at'])

def load_ground_truth_data(output_dir: Path, source_type: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load ground truth data from parquet files.
    
    Args:
        output_dir: Directory containing the data
        source_type: Type of benign data source ('random' or 'long_tail')
    
    Returns:
        Tuple of (malicious_df, benign_df)
    """
    ground_truth_dir = output_dir / 'ground_truth'
    
    malicious_df = pd.read_parquet(ground_truth_dir / 'malicious_samples.parquet')
    benign_df = pd.read_parquet(ground_truth_dir / f'benign_samples_{source_type}.parquet')
    
    return malicious_df, benign_df 

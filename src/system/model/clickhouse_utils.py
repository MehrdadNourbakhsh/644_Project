from clickhouse_driver import Client
import pandas as pd
from tqdm import tqdm
import concurrent.futures
from functools import partial
from pathlib import Path
from .utils import log_memory_usage, logger, get_optimal_workers

BATCH_SIZE = 2500  # Define batch size at module level

def process_actor_batch(batch_ids, actor_column_names, use_fill_tables=False):
    """Process a batch of actor IDs to fetch their features from ClickHouse."""
    # Create a new client connection for this process
    client = Client('localhost', port=29000)
    
    table_name = "actor_features_fill" if use_fill_tables else "actor_features_2015_2020"
    query = f"""
    SELECT * FROM {table_name} WHERE actor_id IN %(ids)s
    """
    batch_results = client.execute(query, {'ids': batch_ids})
    return [dict(zip(actor_column_names, row)) for row in batch_results]

def process_repo_batch(batch_ids, repo_column_names, use_fill_tables=False):
    """Process a batch of repo IDs to fetch their features from ClickHouse."""
    # Create a new client connection for this process
    client = Client('localhost', port=29000)
    
    table_name = "repo_features_fill" if use_fill_tables else "repo_features_2015_2020"
    query = f"""
    SELECT * FROM {table_name} WHERE repo_id IN %(ids)s
    """
    batch_results = client.execute(query, {'ids': batch_ids})
    return [dict(zip(repo_column_names, row)) for row in batch_results]

def fetch_features_from_clickhouse(actor_ids, repo_ids, client, output_dir, use_fill_tables=False):
    logger.info("Starting feature fetching from ClickHouse")
    log_memory_usage()
    
    # Increase batch size for better memory utilization
    BATCH_SIZE = 7500  # Increased from 9000
    all_actor_features = []
    all_repo_features = []

    # Get column names for both tables
    logger.info("Fetching table schemas...")
    actor_table = "actor_features_fill" if use_fill_tables else "actor_features_2015_2020"
    repo_table = "repo_features_fill" if use_fill_tables else "repo_features_2015_2020"
    
    actor_column_names = [desc[0] for desc in client.execute(f'DESCRIBE TABLE {actor_table}')]
    repo_column_names = [desc[0] for desc in client.execute(f'DESCRIBE TABLE {repo_table}')]
    logger.info(f"Found {len(actor_column_names)} actor features and {len(repo_column_names)} repo features")

    # Process in parallel using optimal number of workers
    num_workers, _ = get_optimal_workers()
    
    # Process actor features in parallel
    logger.info("Processing actor features...")
    actor_batches = [actor_ids[i:i + BATCH_SIZE] for i in range(0, len(actor_ids), BATCH_SIZE)]
    logger.info(f"Created {len(actor_batches)} batches for actor features")
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        # Create partial functions with just the column names and use_fill_tables flag
        process_actor_partial = partial(process_actor_batch, actor_column_names=actor_column_names, use_fill_tables=use_fill_tables)
        for batch_results in tqdm(executor.map(process_actor_partial, actor_batches), 
                                total=len(actor_batches), 
                                desc="Fetching actor features",
                                unit="batch"):
            all_actor_features.extend(batch_results)
            if len(all_actor_features) % (BATCH_SIZE * 5) == 0:
                log_memory_usage()

    # Process repo features in parallel
    logger.info("Processing repo features...")
    repo_batches = [repo_ids[i:i + BATCH_SIZE] for i in range(0, len(repo_ids), BATCH_SIZE)]
    logger.info(f"Created {len(repo_batches)} batches for repo features")
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        # Create partial function with just the column names and use_fill_tables flag
        process_repo_partial = partial(process_repo_batch, repo_column_names=repo_column_names, use_fill_tables=use_fill_tables)
        for batch_results in tqdm(executor.map(process_repo_partial, repo_batches), 
                                total=len(repo_batches), 
                                desc="Fetching repo features",
                                unit="batch"):
            all_repo_features.extend(batch_results)
            if len(all_repo_features) % (BATCH_SIZE * 5) == 0:
                log_memory_usage()

    # Convert to DataFrames with optimized memory usage
    logger.info("Converting to DataFrames...")
    actor_features_df = pd.DataFrame(all_actor_features)
    repo_features_df = pd.DataFrame(all_repo_features)
    logger.info(f"Actor features shape: {actor_features_df.shape}")
    logger.info(f"Repo features shape: {repo_features_df.shape}")

    # Optimize memory usage
    logger.info("Optimizing memory usage...")
    for df_name, df in [("actor", actor_features_df), ("repo", repo_features_df)]:
        for col in tqdm(df.columns, desc=f"Optimizing {df_name} features", unit="column"):
            if df[col].dtype == 'float64':
                df[col] = df[col].astype('float32')
            elif df[col].dtype == 'int64':
                df[col] = df[col].astype('int32')
        logger.info(f"{df_name.capitalize()} features memory usage: {df.memory_usage(deep=True).sum() / (1024**3):.2f} GB")

    # Save feature vectors to parquet files with compression
    logger.info("Saving feature vectors to parquet files...")
    actor_features_df.to_parquet(output_dir / 'ground_truth' / 'actor_features.parquet', 
                               index=False, 
                               compression='zstd')
    repo_features_df.to_parquet(output_dir / 'ground_truth' / 'repo_features.parquet', 
                              index=False, 
                              compression='zstd')
    logger.info("Feature vectors saved successfully")

    return actor_features_df, repo_features_df 

def process_actor_login_batch(batch_logins):
    """Process a batch of actor logins to fetch their IDs from ClickHouse."""
    # Create a new client connection for this process
    client = Client('localhost', port=29000)
    query = """
    SELECT DISTINCT actor_id, actor_login
    FROM (
        SELECT DISTINCT actor_id, actor_login
        FROM github_events_2015
        WHERE actor_login IN %(actor_logins)s

        UNION ALL

        SELECT DISTINCT actor_id, actor_login
        FROM github_events_2016
        WHERE actor_login IN %(actor_logins)s

        UNION ALL

        SELECT DISTINCT actor_id, actor_login
        FROM github_events_2017
        WHERE actor_login IN %(actor_logins)s

        UNION ALL

        SELECT DISTINCT actor_id, actor_login
        FROM github_events_2018
        WHERE actor_login IN %(actor_logins)s

        UNION ALL

        SELECT DISTINCT actor_id, actor_login
        FROM github_events_2019
        WHERE actor_login IN %(actor_logins)s

        UNION ALL

        SELECT DISTINCT actor_id, actor_login
        FROM github_events_2020
        WHERE actor_login IN %(actor_logins)s

        UNION ALL

        SELECT DISTINCT actor_id, actor_login
        FROM github_events_2021
        WHERE actor_login IN %(actor_logins)s
    )
    """
    batch_results = client.execute(query, {'actor_logins': batch_logins})
    return batch_results

def process_days_seen_actors_batch(batch_logins, use_fill_tables=False):
    """Process a batch of actor logins to fetch their event dates from ClickHouse."""
    client = Client('localhost', port=29000)
    
    if use_fill_tables:
        query = """
            SELECT DISTINCT actor_id, type, actor_login, toDate(created_at) AS event_date
            FROM github_events_fill
            WHERE actor_login IN %(actor_logins)s
            AND created_at IS NOT NULL
        """
    else:
        query = """
            SELECT DISTINCT actor_id, type, actor_login, toDate(created_at) AS event_date
            FROM (
                SELECT actor_id, type, actor_login, created_at
                FROM github_events_2015
                WHERE actor_login IN %(actor_logins)s
                AND created_at IS NOT NULL

                UNION ALL

                SELECT actor_id, type, actor_login, created_at
                FROM github_events_2016
                WHERE actor_login IN %(actor_logins)s
                AND created_at IS NOT NULL

                UNION ALL

                SELECT actor_id, type, actor_login, created_at
                FROM github_events_2017
                WHERE actor_login IN %(actor_logins)s
                AND created_at IS NOT NULL

                UNION ALL

                SELECT actor_id, type, actor_login, created_at
                FROM github_events_2018
                WHERE actor_login IN %(actor_logins)s
                AND created_at IS NOT NULL

                UNION ALL

                SELECT actor_id, type, actor_login, created_at
                FROM github_events_2019
                WHERE actor_login IN %(actor_logins)s
                AND created_at IS NOT NULL

                UNION ALL

                SELECT actor_id, type, actor_login, created_at
                FROM github_events_2020
                WHERE actor_login IN %(actor_logins)s
                AND created_at IS NOT NULL
            ) AS unioned_events
        """
    batch_results = client.execute(query, {'actor_logins': batch_logins})
    return batch_results

def process_days_seen_repos_batch(batch_repos, use_fill_tables=False):
    """Process a batch of repo names to fetch their event dates from ClickHouse."""
    client = Client('localhost', port=29000)
    
    if use_fill_tables:
        query = """
            SELECT DISTINCT repo_id, type, repo_name, toDate(created_at) AS event_date
            FROM github_events_fill
            WHERE repo_name IN %(repo_names)s
            AND created_at IS NOT NULL
        """
    else:
        query = """
        SELECT DISTINCT repo_id, type, repo_name, toDate(created_at) AS event_date
        FROM (
            SELECT repo_id, type, repo_name, created_at
            FROM github_events_2015
            WHERE repo_name IN %(repo_names)s
              AND created_at IS NOT NULL

            UNION ALL

            SELECT repo_id, type, repo_name, created_at
            FROM github_events_2016
            WHERE repo_name IN %(repo_names)s
              AND created_at IS NOT NULL

            UNION ALL

            SELECT repo_id, type, repo_name, created_at
            FROM github_events_2017
            WHERE repo_name IN %(repo_names)s
              AND created_at IS NOT NULL

            UNION ALL

            SELECT repo_id, type, repo_name, created_at
            FROM github_events_2018
            WHERE repo_name IN %(repo_names)s
              AND created_at IS NOT NULL

            UNION ALL

            SELECT repo_id, type, repo_name, created_at
            FROM github_events_2019
            WHERE repo_name IN %(repo_names)s
              AND created_at IS NOT NULL

            UNION ALL

            SELECT repo_id, type, repo_name, created_at
            FROM github_events_2020
            WHERE repo_name IN %(repo_names)s
              AND created_at IS NOT NULL
        ) AS unioned_events"""
    batch_results = client.execute(query, {'repo_names': batch_repos})
    return batch_results

def get_days_seen_actors(actor_logins, client=None, use_fill_tables=False):
    """
    Get event dates for a list of actor logins using batching.
    
    Args:
        actor_logins: List or set of actor login names
        client: Optional ClickHouse client instance
        use_fill_tables: Whether to use fill tables instead of regular tables
        
    Returns:
        DataFrame with actor_id, type, actor_login, and event_date columns
    """
    logger.info("Starting actor event date fetching")
    log_memory_usage()
    
    if not actor_logins:
        return pd.DataFrame(columns=['actor_id', 'type', 'actor_login', 'event_date'])
    
    # Convert set to list if necessary
    actor_logins = list(actor_logins) if isinstance(actor_logins, set) else actor_logins
    
    # Process in parallel using optimal number of workers
    num_workers, _ = get_optimal_workers()
    
    # Create batches
    batches = [actor_logins[i:i + BATCH_SIZE] for i in range(0, len(actor_logins), BATCH_SIZE)]
    logger.info(f"Created {len(batches)} batches for actor event dates")
    
    all_actor_events = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        # Create partial function to include use_fill_tables parameter
        process_batch_partial = partial(process_days_seen_actors_batch, use_fill_tables=use_fill_tables)
        for batch_results in tqdm(executor.map(process_batch_partial, batches),
                                total=len(batches),
                                desc="Fetching actor event dates",
                                unit="batch"):
            all_actor_events.extend(batch_results)
            if len(all_actor_events) % (BATCH_SIZE * 5) == 0:
                log_memory_usage()
    
    # Convert to DataFrame
    actor_events_df = pd.DataFrame(all_actor_events, columns=['actor_id', 'type', 'actor_login', 'event_date'])
    logger.info(f"Found {len(actor_events_df)} unique actor events")
    
    return actor_events_df

def get_days_seen_repos(repo_names, client=None, use_fill_tables=False):
    """
    Get event dates for a list of repo names using batching.
    
    Args:
        repo_names: List or set of repo names
        client: Optional ClickHouse client instance
        use_fill_tables: Whether to use fill tables instead of regular tables
        
    Returns:
        DataFrame with repo_id, type, repo_name, and event_date columns
    """
    logger.info("Starting repo event date fetching")
    log_memory_usage()
    
    if not repo_names:
        return pd.DataFrame(columns=['repo_id', 'type', 'repo_name', 'event_date'])
    
    # Convert set to list if necessary
    repo_names = list(repo_names) if isinstance(repo_names, set) else repo_names
    
    # Process in parallel using optimal number of workers
    num_workers, _ = get_optimal_workers()
    
    # Create batches
    batches = [repo_names[i:i + BATCH_SIZE] for i in range(0, len(repo_names), BATCH_SIZE)]
    logger.info(f"Created {len(batches)} batches for repo event dates")
    
    all_repo_events = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        # Create partial function to include use_fill_tables parameter
        process_batch_partial = partial(process_days_seen_repos_batch, use_fill_tables=use_fill_tables)
        for batch_results in tqdm(executor.map(process_batch_partial, batches),
                                total=len(batches),
                                desc="Fetching repo event dates",
                                unit="batch"):
            all_repo_events.extend(batch_results)
            if len(all_repo_events) % (BATCH_SIZE * 5) == 0:
                log_memory_usage()
    
    # Convert to DataFrame
    repo_events_df = pd.DataFrame(all_repo_events, columns=['repo_id', 'type', 'repo_name', 'event_date'])
    logger.info(f"Found {len(repo_events_df)} unique repo events")
    
    return repo_events_df

def get_actor_ids_from_logins(actor_logins, client=None):
    """
    Get actor IDs for a list of actor logins using batching to avoid query too long errors.
    
    Args:
        actor_logins: List of actor login names
        client: Optional ClickHouse client instance
        
    Returns:
        DataFrame with actor_id and actor_login columns
    """
    logger.info("Starting actor login to ID mapping")
    log_memory_usage()
    
    if not actor_logins:
        return pd.DataFrame(columns=['actor_id', 'actor_login'])
    
    # Process in parallel using optimal number of workers
    num_workers, _ = get_optimal_workers()
    
    # Create batches
    batches = [actor_logins[i:i + BATCH_SIZE] for i in range(0, len(actor_logins), BATCH_SIZE)]
    logger.info(f"Created {len(batches)} batches for actor login mapping")
    
    all_actor_mappings = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        for batch_results in tqdm(executor.map(process_actor_login_batch, batches),
                                total=len(batches),
                                desc="Fetching actor IDs",
                                unit="batch"):
            all_actor_mappings.extend(batch_results)
            if len(all_actor_mappings) % (BATCH_SIZE * 5) == 0:
                log_memory_usage()
    
    # Convert to DataFrame
    actor_df = pd.DataFrame(all_actor_mappings, columns=['actor_id', 'actor_login'])
    logger.info(f"Found {len(actor_df)} unique actor mappings")
    
    return actor_df 

def process_sha_batch(batch_shas):
    """Process a batch of commit SHAs to fetch related actor and repo information from all GitHub events tables."""
    # Create a new client connection for this process
    client = Client('localhost', port=29000)
    query = """
    SELECT DISTINCT 
        actor_id,
        actor_login,
        repo_id,
        repo_name,
        payload_commits_sha AS sha
    FROM (
        SELECT 
            actor_id,
            actor_login,
            repo_id,
            repo_name,
            payload_commits_sha
        FROM github_events_2015
        WHERE payload_commits_sha IN %(shas)s
        AND type IN ('PushEvent', 'CreateEvent')

        UNION ALL

        SELECT 
            actor_id,
            actor_login,
            repo_id,
            repo_name,
            payload_commits_sha
        FROM github_events_2016 
        WHERE payload_commits_sha IN %(shas)s
        AND type IN ('PushEvent', 'CreateEvent')

        UNION ALL

        SELECT 
            actor_id,
            actor_login,
            repo_id,
            repo_name,
            payload_commits_sha
        FROM github_events_2017 
        WHERE payload_commits_sha IN %(shas)s
        AND type IN ('PushEvent', 'CreateEvent')

        UNION ALL

        SELECT 
            actor_id,
            actor_login,
            repo_id,
            repo_name,
            payload_commits_sha
        FROM github_events_2018 
        WHERE payload_commits_sha IN %(shas)s
        AND type IN ('PushEvent', 'CreateEvent')

        UNION ALL

        SELECT 
            actor_id,
            actor_login,
            repo_id,
            repo_name,
            payload_commits_sha
        FROM github_events_2019 
        WHERE payload_commits_sha IN %(shas)s
        AND type IN ('PushEvent', 'CreateEvent')

        UNION ALL

        SELECT 
            actor_id,
            actor_login,
            repo_id,
            repo_name,
            payload_commits_sha
        FROM github_events_2020
        WHERE payload_commits_sha IN %(shas)s
        AND type IN ('PushEvent', 'CreateEvent')
    )
    """
    batch_results = client.execute(query, {'shas': batch_shas})
    return batch_results

def get_actor_repo_info_from_shas(shas, client=None):
    """
    Get actor and repo information for a list of commit SHAs using batching.
    
    Args:
        shas: List of commit SHAs
        client: Optional ClickHouse client instance
        
    Returns:
        DataFrame with actor_id, actor_login, repo_id, repo_name, and sha columns
    """
    logger.info("Starting SHA to actor/repo mapping")
    log_memory_usage()
    
    if not shas:
        return pd.DataFrame(columns=['actor_id', 'actor_login', 'repo_id', 'repo_name', 'sha'])
    
    # Process in parallel using optimal number of workers
    num_workers, _ = get_optimal_workers()
    sha_batch_size = 1000
    # Create batches
    batches = [shas[i:i + sha_batch_size] for i in range(0, len(shas), sha_batch_size)]
    logger.info(f"Created {len(batches)} batches for SHA mapping")
    
    all_mappings = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        for batch_results in tqdm(executor.map(process_sha_batch, batches),
                                total=len(batches),
                                desc="Fetching actor/repo info from SHAs",
                                unit="batch"):
            all_mappings.extend(batch_results)
            if len(all_mappings) % (sha_batch_size * 5) == 0:
                log_memory_usage()
    
    # Convert to DataFrame
    info_df = pd.DataFrame(all_mappings, columns=['actor_id', 'actor_login', 'repo_id', 'repo_name', 'sha'])
    logger.info(f"Found {len(info_df)} unique SHA mappings")
    
    return info_df 

def get_github_io_repos():
    """
    Get repository information for all .github.io repositories.
    Returns a DataFrame with repo_name, first_seen, and last_seen columns.
    """
    logger.info("Starting .github.io repository analysis")
    
    client = Client('localhost', port=29000)
    query = """
    SELECT 
        repo_name,
        min(created_at) as first_seen,
        max(created_at) as last_seen
    FROM (
        SELECT repo_name, created_at
        FROM github_events
        WHERE repo_name LIKE '%.github.io'
        
        UNION ALL
        
        SELECT repo_name, created_at
        FROM github_events_2022
        WHERE repo_name LIKE '%.github.io'
        
        UNION ALL
        
        SELECT repo_name, created_at
        FROM github_events_2024
        WHERE repo_name LIKE '%.github.io'
        
        UNION ALL
        
        SELECT repo_name, created_at
        FROM github_events_2025
        WHERE repo_name LIKE '%.github.io'
        
        UNION ALL
        
        SELECT repo_name, created_at
        FROM github_events_2020
        WHERE repo_name LIKE '%.github.io'
        
        UNION ALL
        
        SELECT repo_name, created_at
        FROM github_events_2019
        WHERE repo_name LIKE '%.github.io'
        
        UNION ALL
        
        SELECT repo_name, created_at
        FROM github_events_2018
        WHERE repo_name LIKE '%.github.io'
    ) AS unioned_events
    GROUP BY repo_name
    ORDER BY first_seen
    """
    
    results = client.execute(query)
    df = pd.DataFrame(results, columns=['repo_name', 'first_seen', 'last_seen'])
    
    # Save to CSV
    output_path = Path('github_io_repos.csv')
    df.to_csv(output_path, index=False)
    logger.info(f"Saved {len(df)} .github.io repositories to {output_path}")
    
    return df

if __name__ == '__main__':
    get_github_io_repos() 
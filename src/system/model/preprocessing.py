import pandas as pd
import numpy as np
from pathlib import Path
from glob import glob
import concurrent.futures
from tqdm import tqdm
from collections import deque
from clickhouse_driver import Client
from .utils import logger, log_memory_usage
from .batch_processing import process_batch
import orjson
from datetime import datetime
from .clickhouse_utils import fetch_features_from_clickhouse, get_actor_repo_info_from_shas


def preprocess_data(input_dir: Path, output_dir: Path, use_fill_tables: bool = False) -> None:
    """Preprocess the JSON files and create feature vectors.
    
    Args:
        input_dir: Directory containing the input JSON files
        output_dir: Directory to save the processed data
        use_fill_tables: Whether to use fill tables instead of regular tables
    """
    # Create output directory if it doesn't exist
    daily_analysis_dir = output_dir
    daily_analysis_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Using output directory: {daily_analysis_dir}")

    if not (daily_analysis_dir / 'api_results_df.parquet').exists():
        json_files = glob(str(input_dir / 'crawl_results' / '*.json'))
        # logger.info(f"[preprocess_data] Found {len(json_files)} JSON files to process.")
        records = []
        
        # Process files in batches of 10,000
        batch_size = 5000
        num_workers = 24
        
        tail = pd.read_json(input_dir / 'free_api_heavy_tail.jsonl', lines=True)
        shas = set(tail["sha"].unique())
        json_files = [file for file in json_files if file.split("/")[-1].split(".")[0] in shas]
        print(f"[preprocess_data] Found {len(json_files)} JSON files to process.")

        logger.info(f"[preprocess_data] Processing files in batches of {batch_size} with {num_workers} workers")


        # Create batches of 10,000 files
        batches = [json_files[i:i + batch_size] for i in range(0, len(json_files), batch_size)]
        logger.info(f"[preprocess_data] Created {len(batches)} batches to process")
        
        # Initialize time tracking
        batch_times = deque(maxlen=5)  # Keep last 5 batch times for rolling average
        
        with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
            try:
                # Submit all batches as jobs
                future_to_batch = {executor.submit(process_batch, batch): i for i, batch in enumerate(batches)}
                
                # Process results as they complete
                for future in tqdm(concurrent.futures.as_completed(future_to_batch), total=len(batches), desc="Processing batches"):
                    batch_idx = future_to_batch[future]
                    try:
                        batch_records, batch_time = future.result()
                        batch_times.append(batch_time)
                        rolling_avg = sum(batch_times) / len(batch_times)
                        
                        records.extend(batch_records)
                        logger.info(f"[preprocess_data] Completed batch {batch_idx + 1}/{len(batches)} in {batch_time:.2f}s "
                                  f"(Rolling avg: {rolling_avg:.2f}s). Total records so far: {len(records)}")
                    except Exception as e:
                        logger.error(f"[preprocess_data] Error processing batch {batch_idx + 1}: {str(e)}")
                        raise
                        
            except Exception as e:
                logger.error(f"[preprocess_data] Error during batch processing: {str(e)}")
                raise
                
        logger.info(f"[preprocess_data] Finished processing all JSON files. Total valid records: {len(records)}")
        results_df = pd.DataFrame(records)
        logger.info(f"[preprocess_data] Created DataFrame from records. Shape: {results_df.shape}")
        results_df.to_parquet(daily_analysis_dir / 'api_results_df.parquet', index=False)
    else:
        results_df = pd.read_parquet(daily_analysis_dir / 'api_results_df.parquet')

    # Connect to ClickHouse and fetch features
    logger.info(f"[preprocess_data] Connecting to ClickHouse...")
    client = Client('localhost', port=29000)

    # Get the list of SHAs from the results_df
    shas = results_df['sha'].dropna().unique().tolist()
    logger.info(f"[preprocess_data] Found {len(shas)} unique SHAs to process")
    
    # Fetch actor and repo information for these SHAs
    actor_repo_info = get_actor_repo_info_from_shas(shas, client)
    logger.info(f"[preprocess_data] Retrieved actor/repo info for {len(actor_repo_info)} SHAs")
    # Need to get the relevant actor_id, repo_id, and repo_owner_id from the results_df (which contains sha).
    
    actor_ids = actor_repo_info['actor_id'].dropna().unique().tolist()
    repo_ids = actor_repo_info['repo_id'].dropna().unique().tolist()
    logger.info(f"[preprocess_data] Unique actor_ids: {len(actor_ids)}; Unique repo_ids: {len(repo_ids)}")

    print(f"[preprocess_data] Fetching features from ClickHouse...")
    actor_features_df, repo_features_df = fetch_features_from_clickhouse(actor_ids, repo_ids, client, daily_analysis_dir, use_fill_tables)
    actor_features_df = actor_features_df.merge(actor_repo_info[["sha", "actor_id"]], on='actor_id', how='inner', suffixes=('_actor', ''))
    repo_features_df = repo_features_df.merge(actor_repo_info[["sha", "repo_id"]], on='repo_id', how='inner', suffixes=('_repo', ''))
    print(f"[preprocess_data] Actor features shape: {actor_features_df.shape}; Repo features shape: {repo_features_df.shape}")

    # Merge data
    logger.info(f"[preprocess_data] Merging dataframes...")
    merged_df = pd.merge(results_df[["files", "sha", "error", "commit_datetime"]], actor_features_df, on='sha', how='inner')
    merged_df = pd.merge(merged_df, repo_features_df, on='sha', how='inner', suffixes=('_actor', '_repo'))
    logger.info(f"[preprocess_data] Merged DataFrame shape: {merged_df.shape}")

    # Create binary target - using error column to indicate malicious commits
    merged_df["files_is_none"] = (merged_df["error"].notna() & (merged_df["error"] != "")).astype(int)
    
    # Validate target variable
    n_samples = len(merged_df)
    n_positive = merged_df["files_is_none"].sum()
    logger.info(f"[preprocess_data] Total samples: {n_samples}")
    logger.info(f"[preprocess_data] Positive samples: {n_positive} ({n_positive/n_samples*100:.2f}%)")
    
    if n_positive == 0 or n_positive == n_samples:
        raise ValueError("Target variable is not binary - all samples are of the same class")

    # Write all feature vectors to a parquet file
    merged_df.to_parquet(daily_analysis_dir / 'all_feature_vectors.parquet', index=False)
    logger.info(f"[preprocess_data] Wrote all feature vectors to {daily_analysis_dir / 'all_feature_vectors.parquet'}")

def load_data_from_parquet(output_dir):
    """
    Load feature vectors from parquet files and prepare them for model training.
    
    Args:
        output_dir (str or Path): Directory containing the parquet files
        
    Returns:
        tuple: (X, y) where X is the feature matrix and y is the target variable
    """
    output_dir = Path(output_dir)
    
    # Load feature vectors
    actor_features_df = pd.read_parquet(output_dir / 'ground_truth' / 'actor_features.parquet')
    repo_features_df = pd.read_parquet(output_dir / 'ground_truth' / 'repo_features.parquet')
    
    # Load the original results to get the target variable
    results_df = pd.read_parquet(output_dir / 'results_df.parquet')
    
    # Merge data
    merged_df = pd.merge(results_df[["actor_id", "repo_id", "files", "error", "commit_datetime"]], actor_features_df, on='actor_id', how='inner')
    merged_df = pd.merge(merged_df, repo_features_df, on='repo_id', how='inner')
    
    # Create binary target
    merged_df['files_is_none'] = (merged_df['error'].notna() & (merged_df['error'] != "")).astype(int)
    
    # Select numeric features
    feature_cols = [col for col in merged_df.columns if col not in ['actor_id', 'repo_id', 'files_is_none', 'files', 'error', 'commit_datetime', 'first_seen_actor']]
    X = merged_df[feature_cols].select_dtypes(include=[np.number])
    y = merged_df['files_is_none']
    
    return X, y 
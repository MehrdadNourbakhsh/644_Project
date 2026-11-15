import os
import orjson
import pandas as pd
from glob import glob
import concurrent.futures
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from clickhouse_driver import Client
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, precision_recall_curve, average_precision_score, confusion_matrix, roc_curve, auc
from imblearn.under_sampling import RandomUnderSampler
import xgboost as xgb
from sklearn.tree import DecisionTreeClassifier
from pathlib import Path
import time
from collections import deque
import wandb
from datetime import datetime
import joblib
import psutil
import multiprocessing
from functools import partial
import logging
from sklearn.model_selection import KFold
from itertools import product
from .preprocessing import preprocess_data, load_data_from_parquet
from .training import train_and_evaluate_model
from .utils import logger
from system.ground_truth.data_collection import get_random_benign_samples, get_sourcefinder_benign_samples
from typing import Any


group_id = datetime.now().strftime("%Y%m%d_%H%M%S")


# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

def log_memory_usage():
    """Log current memory usage."""
    process = psutil.Process()
    memory_info = process.memory_info()
    memory_gb = memory_info.rss / (1024**3)
    logger.info(f"Current memory usage: {memory_gb:.2f} GB")

def get_optimal_workers():
    """Return fixed worker configuration of 5 processes with 3 threads each."""
    outer_workers = 24  # Number of processes for GridSearchCV
    inner_workers = 4  # Number of threads per process for model training
    
    logger.info(f"Using fixed worker configuration: {outer_workers} processes with {inner_workers} threads each")
    return outer_workers, inner_workers

def process_json_file(json_file):
    try:
        with open(json_file, 'r') as f:
            data = orjson.loads(f.read())
        record = {
            'actor_login': data.get('actor_login'),
            'actor_id': data.get('actor_id'),
            'sha': data.get('sha'),
            'repo_name': data.get('repo_name'),
            'repo_id': data.get('repo_id'),
            'files': data.get('commit_info', {}).get("files"),
            'error': data.get('commit_info', {}).get("error"),
            'commit_datetime': data.get('commit_info', {}).get("commit", {}).get("committer", {}).get("date")
        }
        return record
    except Exception as e:
        logger.error(f"Error loading {json_file}: {e}")
        return None

def process_actor_batch(batch_ids, actor_column_names):
    """Process a batch of actor IDs to fetch their features from ClickHouse."""
    # Create a new client connection for this process
    client = Client('localhost', port=29000)
    query = f"""
    SELECT * FROM actor_features WHERE actor_id IN %(ids)s
    """
    batch_results = client.execute(query, {'ids': batch_ids})
    return [dict(zip(actor_column_names, row)) for row in batch_results]

def process_repo_batch(batch_ids, repo_column_names):
    """Process a batch of repo IDs to fetch their features from ClickHouse."""
    # Create a new client connection for this process
    client = Client('localhost', port=29000)
    query = f"""
    SELECT * FROM repo_features WHERE repo_id IN %(ids)s
    """
    batch_results = client.execute(query, {'ids': batch_ids})
    return [dict(zip(repo_column_names, row)) for row in batch_results]

def fetch_features_from_clickhouse(actor_ids, repo_ids, client, output_dir):
    logger.info("Starting feature fetching from ClickHouse")
    log_memory_usage()
    
    # Check if parquet files already exist
    actor_features_path = output_dir / 'actor_features.parquet'
    repo_features_path = output_dir / 'repo_features.parquet'
    if actor_features_path.exists() and repo_features_path.exists():
        logger.info("Found existing feature parquet files. Loading from disk...")
        actor_features_df = pd.read_parquet(actor_features_path)
        repo_features_df = pd.read_parquet(repo_features_path)
        logger.info(f"Actor features shape: {actor_features_df.shape}")
        logger.info(f"Repo features shape: {repo_features_df.shape}")
        return actor_features_df, repo_features_df
    
    # Increase batch size for better memory utilization
    BATCH_SIZE = 7500  # Increased from 9000
    all_actor_features = []
    all_repo_features = []

    # Get column names for both tables
    logger.info("Fetching table schemas...")
    actor_column_names = [desc[0] for desc in client.execute('DESCRIBE TABLE actor_features_2025')]
    repo_column_names = [desc[0] for desc in client.execute('DESCRIBE TABLE repo_features_2025')]
    logger.info(f"Found {len(actor_column_names)} actor features and {len(repo_column_names)} repo features")

    # Process in parallel using optimal number of workers
    num_workers, _ = get_optimal_workers()
    
    # Process actor features in parallel
    logger.info("Processing actor features...")
    actor_batches = [actor_ids[i:i + BATCH_SIZE] for i in range(0, len(actor_ids), BATCH_SIZE)]
    logger.info(f"Created {len(actor_batches)} batches for actor features")
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        # Create partial functions with just the column names
        process_actor_partial = partial(process_actor_batch, actor_column_names=actor_column_names)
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
        # Create partial function with just the column names
        process_repo_partial = partial(process_repo_batch, repo_column_names=repo_column_names)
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
    actor_features_df.to_parquet(actor_features_path, 
                               index=False, 
                               compression='zstd')
    repo_features_df.to_parquet(repo_features_path, 
                              index=False, 
                              compression='zstd')
    logger.info("Feature vectors saved successfully")

    return actor_features_df, repo_features_df

def process_batch(batch_files):
    batch_start_time = time.time()
    batch_records = []
    for json_file in batch_files:
        try:
            with open(json_file, 'r') as f:
                data = orjson.loads(f.read())
            record = {
                'actor_login': data.get('actor_login'),
                'actor_id': data.get('actor_id'),
                'sha': data.get('sha'),
                'repo_name': data.get('repo_name'),
                'repo_id': data.get('repo_id'),
                'files': orjson.dumps(data.get('commit_info', {}).get("files")).decode('utf-8'),  # Convert to string
                'error': data.get('commit_info', {}).get("error"),
                'commit_datetime': data.get('commit_info', {}).get("commit", {}).get("committer", {}).get("date")
            }
            batch_records.append(record)
        except Exception as e:
            print(f"[process_batch] Error loading {json_file}: {e}")
    batch_time = time.time() - batch_start_time
    return batch_records, batch_time

# def preprocess_data(input_dir: Path, output_dir: Path) -> None:
#     """Preprocess the JSON files and create feature vectors.
    
#     Args:
#         input_dir: Directory containing the input JSON files
#         output_dir: Directory to save the processed data
#     """
#     # Create output directory if it doesn't exist

#     daily_analysis_dir = output_dir
#     # daily_analysis_dir.mkdir(parents=True, exist_ok=True)
#     # logger.info(f"Using output directory: {daily_analysis_dir}")

#     if not (daily_analysis_dir / 'results_df.parquet').exists():
#         print(input_dir)
#         json_files = glob(str(input_dir / 'crawl_results' / '*.json'))
#         records = []
        
#         # Process files in batches of 10,000
#         batch_size = 2500
#         num_workers = 24
        
#         print(f"[preprocess_data] Processing files in batches of {batch_size} with {num_workers} workers")
        
#         tail = pd.read_json(input_dir / 'free_api_heavy_tail.jsonl', lines=True)
#         # Create batches of 10,000 files
#         shas = set(tail["sha"].unique())
#         json_files = [file for file in json_files if file.split("/")[-1].split(".")[0] in shas]
#         print(f"[preprocess_data] Found {len(json_files)} JSON files to process.")
#         batches = [json_files[i:i + batch_size] for i in range(0, len(json_files), batch_size)]

#         print(f"[preprocess_data] Created {len(batches)} batches to process")
        
#         # Initialize time tracking
#         batch_times = deque(maxlen=5)  # Keep last 5 batch times for rolling average
        
#         with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
#             try:
#                 # Submit all batches as jobs
#                 future_to_batch = {executor.submit(process_batch, batch): i for i, batch in enumerate(batches)}
                
#                 # Process results as they complete
#                 for future in tqdm(concurrent.futures.as_completed(future_to_batch), total=len(batches), desc="Processing batches"):
#                     batch_idx = future_to_batch[future]
#                     try:
#                         batch_records, batch_time = future.result()
#                         batch_times.append(batch_time)
#                         rolling_avg = sum(batch_times) / len(batch_times)
                        
#                         records.extend(batch_records)
#                         print(f"[preprocess_data] Completed batch {batch_idx + 1}/{len(batches)} in {batch_time:.2f}s "
#                               f"(Rolling avg: {rolling_avg:.2f}s). Total records so far: {len(records)}")
#                     except Exception as e:
#                         print(f"[preprocess_data] Error processing batch {batch_idx + 1}: {str(e)}")
#                         raise
                        
#             except Exception as e:
#                 print(f"[preprocess_data] Error during batch processing: {str(e)}")
#                 raise
                
#         print(f"[preprocess_data] Finished processing all JSON files. Total valid records: {len(records)}")
#         results_df = pd.DataFrame(records)
#         print(f"[preprocess_data] Created DataFrame from records. Shape: {results_df.shape}")
#         results_df.to_parquet(daily_analysis_dir / 'results_df.parquet', index=False)
#     else:
#         print("[preprocess_data] Loading results_df from disk...")
#         results_df = pd.read_parquet(daily_analysis_dir / 'results_df.parquet')

#     # Connect to ClickHouse and fetch features
#     print(f"[preprocess_data] Connecting to ClickHouse...")
#     client = Client('localhost', port=29000)
#     actor_ids = results_df['actor_id'].dropna().unique().tolist()
#     repo_ids = results_df['repo_id'].dropna().unique().tolist()
#     print(f"[preprocess_data] Unique actor_ids: {len(actor_ids)}; Unique repo_ids: {len(repo_ids)}")

#     print(f"[preprocess_data] Fetching features from ClickHouse...")
#     actor_features_df, repo_features_df = fetch_features_from_clickhouse(actor_ids, repo_ids, client, daily_analysis_dir)
#     print(f"[preprocess_data] Actor features shape: {actor_features_df.shape}; Repo features shape: {repo_features_df.shape}")

#     # Merge data
#     print(f"[preprocess_data] Merging dataframes...")
#     merged_df = pd.merge(results_df[["actor_id", "repo_id", "files", "error", "commit_datetime"]], actor_features_df, on='actor_id', how='inner')
#     merged_df = pd.merge(merged_df, repo_features_df, on='repo_id', how='inner', suffixes=('_actor', '_repo'))
#     print(f"[preprocess_data] Merged DataFrame shape: {merged_df.shape}")

#     # Create binary target - using error column to indicate malicious commits
#     merged_df["files_is_none"] = (merged_df["error"].notna() & (merged_df["error"] != "")).astype(int)
    
#     # Validate target variable
#     n_samples = len(merged_df)
#     n_positive = merged_df["files_is_none"].sum()
#     print(f"[preprocess_data] Total samples: {n_samples}")
#     print(f"[preprocess_data] Positive samples: {n_positive} ({n_positive/n_samples*100:.2f}%)")
    
#     if n_positive == 0 or n_positive == n_samples:
#         raise ValueError("Target variable is not binary - all samples are of the same class")

#     # Write all feature vectors to a parquet file
#     merged_df.to_parquet(daily_analysis_dir / 'all_feature_vectors.parquet', index=False)
#     print(f"[preprocess_data] Wrote all feature vectors to {daily_analysis_dir / 'all_feature_vectors.parquet'}")

def run_heavy_tail_model(input_dir: Path, output_dir: Path, dataset_name: str = None, benign_source: str = None, use_fill_tables: bool = False) -> None:
    """Run the heavy tail model on the data.
    
    Args:
        input_dir: Directory containing the input JSON files
        output_dir: Directory to save the processed data and model results
        dataset_name: Name of the dataset (e.g. 'free', 'premium', 'random', 'long_tail')
        benign_source: Source of benign data ('random', 'long_tail', or 'sourcefinder')
    """
    # Check if we already have the feature vectors
    if not (output_dir / 'all_feature_vectors.parquet').exists():
        logger.info("[run_heavy_tail_model] Feature vectors not found. Running preprocessing...")
        preprocess_data(input_dir, output_dir, use_fill_tables)
    else:
        logger.info("[run_heavy_tail_model] Found existing feature vectors. Skipping preprocessing.")

    # Load the feature vectors
    logger.info("[run_heavy_tail_model] Loading feature vectors...")
    merged_df = pd.read_parquet(output_dir / 'all_feature_vectors.parquet', engine='pyarrow')
    
    # If using random benign source, get additional benign samples
    if benign_source == 'random':
        logger.info("[run_heavy_tail_model] Using random benign source. Fetching additional benign samples...")
        client = Client('localhost', port=29000)
        
        # Get random benign samples
        benign_df = get_random_benign_samples(n_samples=10000, client=client)
        
        # Get actor and repo features for benign samples
        benign_actor_ids = benign_df['actor_id'].unique().tolist()
        benign_repo_ids = benign_df['repo_id'].unique().tolist()
        
        # Fetch features from ClickHouse
        benign_actor_features_df, benign_repo_features_df = fetch_features_from_clickhouse(
            actor_ids=benign_actor_ids,
            repo_ids=benign_repo_ids,
            client=client,
            output_dir=output_dir
        )
        
        # Merge features with benign samples
        benign_df = pd.merge(benign_df, benign_actor_features_df, on='actor_id', how='inner')
        benign_df = pd.merge(benign_df, benign_repo_features_df, on='repo_id', how='inner', suffixes=('_actor', '_repo'))
        
        # Add label column
        benign_df['files_is_none'] = 0
        
        # Combine with original data
        merged_df = pd.concat([merged_df, benign_df], ignore_index=True)
        logger.info(f"[run_heavy_tail_model] Added {len(benign_df)} random benign samples")
    
    elif benign_source == 'sourcefinder':
        logger.info("[run_heavy_tail_model] Using SourceFinder benign source. Fetching additional benign samples...")
        client = Client('localhost', port=29000)
        
        # Get SourceFinder benign samples
        benign_df = get_sourcefinder_benign_samples(client=client)
        
        if not benign_df.empty:
            # Get actor and repo features for benign samples
            benign_actor_ids = benign_df['actor_id'].unique().tolist()
            benign_repo_ids = benign_df['repo_id'].unique().tolist()
            
            # Fetch features from ClickHouse
            benign_actor_features_df, benign_repo_features_df = fetch_features_from_clickhouse(
                actor_ids=benign_actor_ids,
                repo_ids=benign_repo_ids,
                client=client,
                output_dir=output_dir
            )
            
            # Merge features with benign samples
            benign_df = pd.merge(benign_df, benign_actor_features_df, on='actor_id', how='inner')
            benign_df = pd.merge(benign_df, benign_repo_features_df, on='repo_id', how='inner', suffixes=('_actor', '_repo'))
            
            # Add label column
            benign_df['files_is_none'] = 0
            
            # Combine with original data
            merged_df = pd.concat([merged_df, benign_df], ignore_index=True)
            logger.info(f"[run_heavy_tail_model] Added {len(benign_df)} SourceFinder benign samples")
        else:
            logger.warning("[run_heavy_tail_model] No SourceFinder benign samples found")
    
    # Create binary target - using error column to indicate malicious commits
    merged_df["files_is_none"] = merged_df["error"].notna().astype(int)
    
    # Validate target variable
    n_samples = len(merged_df)
    n_positive = merged_df["files_is_none"].sum()
    logger.info(f"[run_heavy_tail_model] Total samples: {n_samples}")
    logger.info(f"[run_heavy_tail_model] Positive samples: {n_positive} ({n_positive/n_samples*100:.2f}%)")
    
    if n_positive == 0 or n_positive == n_samples:
        raise ValueError("Target variable is not binary - all samples are of the same class")
    
    # Select numeric features
    feature_cols = [col for col in merged_df.columns if col not in [
        'actor_id', 'repo_id', 'actor_login', 'repo_name', 'sha', 'files_is_none', 'files', 'error', 'commit_datetime', 'first_seen_actor']]
    X = merged_df[feature_cols].select_dtypes(include=[np.number])
    y = merged_df['files_is_none']
    
    # Validate feature matrix
    if X.shape[1] == 0:
        raise ValueError("No numeric features found in the dataset")
    
    logger.info(f"[run_heavy_tail_model] Selected {X.shape[1]} numeric feature columns for modeling.")
    logger.info(f"[run_heavy_tail_model] Feature matrix shape: {X.shape}")
    logger.info(f"[run_heavy_tail_model] Target variable shape: {y.shape}")

    # Train and evaluate model
    logger.info(f"[run_heavy_tail_model] Training and evaluating model...")
    model = train_and_evaluate_model(X, y, output_dir, dataset_name=dataset_name)
    logger.info(f"[run_heavy_tail_model] Model training and evaluation complete.")

    # Save model
    model_path = output_dir / 'model.joblib'
    joblib.dump(model, model_path)
    logger.info(f"[run_heavy_tail_model] Saved model to {model_path}")

# def load_data_from_parquet(output_dir):
#     """
#     Load feature vectors from parquet files and prepare them for model training.
    
#     Args:
#         output_dir (str or Path): Directory containing the parquet files
        
#     Returns:
#         tuple: (X, y) where X is the feature matrix and y is the target variable
#     """
#     output_dir = Path(output_dir)
    
#     # Load feature vectors
#     actor_features_df = pd.read_parquet(output_dir / 'ground_truth' / 'actor_features.parquet')
#     repo_features_df = pd.read_parquet(output_dir / 'ground_truth' / 'repo_features.parquet')
    
#     # Load the original results to get the target variable
#     json_files = glob(str(output_dir.parent / 'crawl_results' / '*.json'))
#     records = []
#     for json_file in json_files:
#         with open(json_file, 'r') as f:
#             data = orjson.loads(f.read())
#             record = {
#                 'actor_id': data.get('actor_id'),
#                 'repo_id': data.get('repo_id'),
#                 'files': data.get('commit_info', {}).get("files"),
#                 'commit_datetime': data.get('commit_info', {}).get("commit", {}).get("committer", {}).get("date")
#             }
#             records.append(record)
#     results_df = pd.DataFrame(records)
    
#     # Merge data
#     merged_df = pd.merge(results_df[["actor_id", "repo_id", "files", "commit_datetime"]], actor_features_df, on='actor_id', how='inner')
#     merged_df = pd.merge(merged_df, repo_features_df, on='repo_id', how='inner')
    
#     # Create binary target
#     merged_df['files_is_none'] = merged_df['files'].isnull().astype(int)
    
#     # Select numeric features
#     feature_cols = [col for col in merged_df.columns if col not in [
#         'actor_id', 'repo_id', 'actor_login', 'repo_name', 'sha', 'files_is_none', 'files', 'error', 'commit_datetime']]
#     X = merged_df[feature_cols].select_dtypes(include=[np.number])
#     y = merged_df['files_is_none']
    
#     return X, y 
import pandas as pd
from pathlib import Path
import logging
from typing import Tuple, Dict, Any, Optional
from system.model.training import train_and_evaluate_model
from system.github_utils import (
    get_features_from_ti_sources,
    get_features_from_ids,
    get_actor_repo_mappings,
    get_actor_ids_from_logins
)
from system.model.clickhouse_utils import fetch_features_from_clickhouse
from system.ground_truth.data_collection import (
    get_random_benign_samples,
    get_long_tail_benign_samples,
    get_sourcefinder_benign_samples,
    # save_ground_truth_data,
    load_ground_truth_data
)
import numpy as np
from clickhouse_driver import Client
import yaml
import argparse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def prepare_ground_truth_features(
    malicious_df, benign_df, config_path=None, client=None
):
    """
    Prepare feature vectors for both malicious and benign samples.
    
    Args:
        malicious_df: DataFrame containing malicious samples
        benign_df: DataFrame containing benign samples
        config_path: Path to the config file
        client: ClickHouse client
        
    Returns:
        Tuple of (malicious_features_df, benign_features_df)
    """
    # Initialize feature DataFrames with original data
    malicious_features = malicious_df
    benign_features = benign_df
    
    # # Check if parquet files already exist
    # output_dir = Path('ground_truth_features')
    # output_dir.mkdir(exist_ok=True)
    # malicious_features_path = output_dir / 'malicious_features.parquet'
    # benign_features_path = output_dir / 'benign_features.parquet'
    
    # if malicious_features_path.exists() and benign_features_path.exists():
    #     logger.info("Found existing feature parquet files. Loading from disk...")
    #     malicious_features = pd.read_parquet(malicious_features_path)
    #     benign_features = pd.read_parquet(benign_features_path)
    #     logger.info(f"Malicious features shape: {malicious_features.shape}")
    #     logger.info(f"Benign features shape: {benign_features.shape}")
    #     return malicious_features, benign_features
    
    # # Process actor features if actor_id exists
    # if 'actor_id' in malicious_features.columns:
    #     malicious_actor_features, _ = get_features_from_ti_sources(
    #         config_path, client, actor_ids=malicious_features['actor_id'].dropna().unique().tolist()
    #     )
    #     if not malicious_actor_features.empty:
    #         malicious_features = pd.merge(
    #             malicious_features,
    #             malicious_actor_features,
    #             on='actor_id',
    #             how='left'
    #         )
    
    # if 'actor_id' in benign_features.columns:
    #     benign_actor_features, _ = get_features_from_ti_sources(
    #         config_path, client, actor_ids=benign_features['actor_id'].dropna().unique().tolist()
    #     )
    #     if not benign_actor_features.empty:
    #         benign_features = pd.merge(
    #             benign_features,
    #             benign_actor_features,
    #             on='actor_id',
    #             how='left'
    #         )
    
    # # Process repo features if repo_id exists
    # if 'repo_id' in malicious_features.columns:
    #     _, malicious_repo_features = get_features_from_ti_sources(
    #         config_path, client, repo_ids=malicious_features['repo_id'].dropna().unique().tolist()
    #     )
    #     if not malicious_repo_features.empty:
    #         malicious_features = pd.merge(
    #             malicious_features,
    #             malicious_repo_features,
    #             on='repo_id',
    #             how='left'
    #         )
    
    # if 'repo_id' in benign_features.columns:
    #     _, benign_repo_features = get_features_from_ti_sources(
    #         config_path, client, repo_ids=benign_features['repo_id'].dropna().unique().tolist()
    #     )
    #     if not benign_repo_features.empty:
    #         benign_features = pd.merge(
    #             benign_features,
    #             benign_repo_features,
    #             on='repo_id',
    #             how='left'
    #         )
    
    # # Save feature vectors to parquet files
    # malicious_features.to_parquet(malicious_features_path, index=False)
    # benign_features.to_parquet(benign_features_path, index=False)
    # logger.info("Feature vectors saved successfully")
    
    return malicious_features, benign_features

def mer(
    output_dir: Path,
    actor_features: pd.DataFrame,
    repo_features: pd.DataFrame,
    date: str,
    benign_source: str = 'random',
    n_benign_samples: int = 100000,
    crawl_dir: Optional[Path] = None,
    client: Any = None,
    config_path: Optional[Path] = None,
    class_obj: str = 'repo'
) -> None:
    """
    Run the complete ground truth model pipeline.
    
    Args:
        output_dir: Directory to save outputs
        actor_features: DataFrame containing actor features
        repo_features: DataFrame containing repo features
        date: Date to process in YYYY-MM-DD format
        benign_source: Source of benign data ('random', 'long_tail', or 'sourcefinder')
        n_benign_samples: Number of random samples to collect (if using random source)
        crawl_dir: Directory containing crawl results (if using long_tail source)
        client: Optional ClickHouse client instance
        config_path: Path to the config.yml file
        class_obj: Classification target ('repo' or 'actor')
    """
    logger.info(f"Starting ground truth pipeline with {benign_source} benign source for date {date}")
    
    # Extract actor information from repo data
    if client is None:
        client = Client('localhost', port=29000)
    
    # Get actor-repo mappings from ClickHouse using batched queries
    actor_repo_df = None
    if "repo_id" in repo_features.columns:
        repo_ids = repo_features['repo_id'].unique().tolist()
        actor_repo_df = get_actor_repo_mappings(repo_ids, client, eval_param="sourcefinder")

    # Merge repo features with actor-repo mappings
    if Path(output_dir / 'ground_truth' / 'all_feature_vectors.parquet').exists():
        malicious_df = pd.read_parquet(output_dir / 'ground_truth' / 'all_feature_vectors.parquet')
    else:
        # For commit-level, try to merge on sha as well if present
        if class_obj == 'commit':
            # Check if sha is present in all required DataFrames
            merge_cols = ['repo_id', 'actor_id', 'sha']
            missing_cols = [col for col in merge_cols if col not in repo_features.columns or col not in actor_features.columns or (actor_repo_df is not None and col not in actor_repo_df.columns)]
            if missing_cols:
                raise ValueError(f"Cannot do commit-level aggregation: missing columns {missing_cols} in features or actor-repo mapping. Make sure sha is propagated from the source data.")
            # Merge on repo_id, actor_id, sha
            malicious_df = pd.merge(repo_features, actor_repo_df, on=['repo_id', 'sha'], how='inner')
            malicious_df = pd.merge(malicious_df, actor_features, on=['actor_id', 'sha'], how='inner', suffixes=('_repo', '_actor'))
        else:
            malicious_df = pd.merge(repo_features, actor_repo_df, on='repo_id', how='inner')
            malicious_df = pd.merge(malicious_df, actor_features, on='actor_id', how='inner', suffixes=('_repo', '_actor'))
        
        # De-duplicate before aggregation
        if class_obj == 'commit':
            dedup_cols = [col for col in ['repo_id', 'actor_id', 'sha'] if col in malicious_df.columns]
            if dedup_cols:
                malicious_df = malicious_df.drop_duplicates(subset=dedup_cols)
        elif class_obj == 'repo':
            if 'repo_id' in malicious_df.columns:
                malicious_df = malicious_df.drop_duplicates(subset=['repo_id'])
        elif class_obj == 'actor':
            if 'actor_id' in malicious_df.columns:
                malicious_df = malicious_df.drop_duplicates(subset=['actor_id'])
        
        # Group by the appropriate target based on class_obj
        if class_obj == 'repo':
            malicious_df = malicious_df.groupby("repo_id").mean(numeric_only=True).reset_index()
        elif class_obj == 'actor':
            malicious_df = malicious_df.groupby("actor_id").mean(numeric_only=True).reset_index()
        elif class_obj == 'commit':
            malicious_df = malicious_df.groupby("sha").mean(numeric_only=True).reset_index()
        else:
            raise ValueError(f"Unknown class_obj: {class_obj}")

        malicious_df.to_parquet(output_dir / 'ground_truth' / 'all_feature_vectors.parquet', index=False)

    
    # Get benign samples based on source
    if benign_source == 'random':
        # Check if cached random benign samples exist
        cached_benign_path = output_dir / 'ground_truth' / 'benign_feature_vectors.parquet'
        if cached_benign_path.exists():
            logger.info("Found cached random benign samples. Loading from disk...")
            benign_df = pd.read_parquet(cached_benign_path)
            logger.info(f"Loaded {len(benign_df)} cached benign samples")
        else:
            logger.info("No cached benign samples found. Generating new random samples...")
            benign_df = get_random_benign_samples(n_benign_samples, client)
            # Cache the random benign samples
            # benign_df.to_parquet(cached_benign_path, index=False)
            # logger.info(f"Saved {len(benign_df)} random benign samples to cache")

            # Get actor-repo mappings for benign samples
            benign_repo_ids = benign_df['repo_id'].unique().tolist()
            benign_actor_repo_df = get_actor_repo_mappings(benign_repo_ids, client, eval_param="sourcefinder")
            
            # Extract owner logins from repo names
            benign_actor_repo_df['owner_login'] = benign_actor_repo_df['repo_name'].str.split('/').str[0]
            
            # Get actor IDs for both direct actors and repo owners
            benign_actor_logins = benign_actor_repo_df['owner_login'].unique().tolist()
            benign_actor_df = get_actor_ids_from_logins(benign_actor_logins, client)
            
            # Merge repo features with actor-repo mappings for benign samples
            # Only drop columns that exist
            benign_actor_repo_columns_to_drop = []
            if 'actor_id' in benign_actor_repo_df.columns:
                benign_actor_repo_columns_to_drop.append('actor_id')
            if 'actor_login' in benign_actor_repo_df.columns:
                benign_actor_repo_columns_to_drop.append('actor_login')
            if 'repo_name' in benign_actor_repo_df.columns:
                benign_actor_repo_columns_to_drop.append('repo_name')
            
            benign_df = pd.merge(benign_df, benign_actor_repo_df.drop(columns=benign_actor_repo_columns_to_drop), on='repo_id', how='inner', suffixes=('_actor', '_repo'))
            
            # Get actor and repo features for benign samples using the utility
            benign_actor_ids = list(set(benign_df['actor_id'].unique().tolist() + benign_actor_df['actor_id'].unique().tolist()))
            benign_repo_ids = benign_df['repo_id'].unique().tolist()
            
            # Use the utility to fetch features
            benign_actor_features_df, benign_repo_features_df = fetch_features_from_clickhouse(
                actor_ids=benign_actor_ids,
                repo_ids=benign_repo_ids,
                client=client,
                output_dir=output_dir
            )
            
            if benign_actor_features_df.empty:
                raise ValueError("No actor features found for the given benign actor IDs")
            
            # Merge with actor features for benign samples
            benign_df = pd.merge(benign_df, benign_actor_features_df, on='actor_id', how='inner')
            
            # Merge with repo features for benign samples
            if not benign_repo_features_df.empty and benign_source == 'random':
                benign_df = pd.merge(benign_df, benign_repo_features_df, on='repo_id', how='inner', suffixes=('_actor', '_repo'))
            benign_df.to_parquet(output_dir / 'ground_truth' / 'benign_feature_vectors.parquet', index=False)

    elif benign_source == 'sourcefinder':
        # Check if cached SourceFinder benign samples exist
        cached_benign_path = output_dir / 'ground_truth' / 'benign_feature_vectors.parquet'
        if cached_benign_path.exists():
            logger.info("Found cached SourceFinder benign samples. Loading from disk...")
            benign_df = pd.read_parquet(cached_benign_path)
            logger.info(f"Loaded {len(benign_df)} cached SourceFinder benign samples")
        else:
            logger.info("No cached SourceFinder benign samples found. Generating new samples...")
            benign_df = get_sourcefinder_benign_samples(client)
            
            if benign_df.empty:
                raise ValueError("No SourceFinder benign samples found")
            
            logger.info(f"Processing {len(benign_df)} SourceFinder benign samples with {benign_df.repo_id.nunique()} unique repos")
            
            # For SourceFinder, we already have the correct actor-repo pairs, so we don't need get_actor_repo_mappings
            # Extract owner logins from repo names for additional actor features
            benign_df['owner_login'] = benign_df['repo_name'].str.split('/').str[0]
            
            # Get actor IDs for repo owners (additional actors beyond the direct actors)
            owner_logins = benign_df['owner_login'].unique().tolist()
            owner_actor_df = get_actor_ids_from_logins(owner_logins, client)
            
            # Get actor and repo features for benign samples using the utility
            # Use only the actor_ids from the SourceFinder data, plus repo owners
            sourcefinder_actor_ids = benign_df['actor_id'].unique().tolist()
            owner_actor_ids = owner_actor_df['actor_id'].unique().tolist()
            benign_actor_ids = list(set(sourcefinder_actor_ids + owner_actor_ids))
            benign_repo_ids = benign_df['repo_id'].unique().tolist()
            
            logger.info(f"Fetching features for {len(benign_actor_ids)} actors and {len(benign_repo_ids)} repos")
            
            # Use the utility to fetch features
            benign_actor_features_df, benign_repo_features_df = fetch_features_from_clickhouse(
                actor_ids=benign_actor_ids,
                repo_ids=benign_repo_ids,
                client=client,
                output_dir=output_dir
            )
            
            if benign_actor_features_df.empty:
                raise ValueError("No actor features found for the given SourceFinder benign actor IDs")
            
            # Merge with actor features for benign samples
            benign_df = pd.merge(benign_df, benign_actor_features_df, on='actor_id', how='inner')
            
            # Merge with repo features for benign samples
            if not benign_repo_features_df.empty:
                benign_df = pd.merge(benign_df, benign_repo_features_df, on='repo_id', how='inner', suffixes=('_actor', '_repo'))
            
            logger.info(f"Final SourceFinder benign samples after feature merging: {len(benign_df)}")
            benign_df.to_parquet(output_dir / 'ground_truth' / 'benign_feature_vectors.parquet', index=False)

    else:  # long_tail
        # Look for feature vectors in the daily data directory
        feature_vectors_path = output_dir.parent.parent / date / 'ground_truth' / 'benign_feature_vectors.parquet'
        if not feature_vectors_path.exists():
            raise FileNotFoundError(f"Feature vectors file not found at {feature_vectors_path}. Please run the heavy tail model first to generate feature vectors.")
        benign_df = pd.read_parquet(feature_vectors_path)
        benign_df["label"] = 0

    
    logger.info(f"Loaded {len(benign_df)} benign samples with features")
    
    # Prepare features
    # Only drop the appropriate ID column based on class_obj[[]
    benign_features = benign_df.drop(columns=["sha"]).groupby(["actor_id", "actor_login", "repo_id", "repo_name"]).mean(numeric_only=True).reset_index()
    if class_obj == 'repo':
        malicious_features = malicious_df.drop(columns=['actor_id'])
        benign_features = benign_features.drop(columns=["actor_id"])
    elif class_obj == 'actor':
        malicious_features = malicious_df.drop(columns=['repo_id'])
        benign_features = benign_features.drop(columns=["repo_id"])
    
    # Only drop columns that exist
    columns_to_drop = []
    if 'actor_login' in malicious_features.columns:
        columns_to_drop.append('actor_login')
    if 'repo_name' in malicious_features.columns:
        columns_to_drop.append('repo_name')
    
    if columns_to_drop:
        malicious_features = malicious_features.drop(columns=columns_to_drop)
        benign_features = benign_features.drop(columns=columns_to_drop)

    if class_obj == "repo":
        malicious_features = malicious_features.groupby("repo_id").mean(numeric_only=True).reset_index()
        benign_features = benign_features.groupby("repo_id").mean(numeric_only=True).reset_index()
    else:
        malicious_features = malicious_features.groupby("actor_id").mean().reset_index()
        benign_features = benign_features.groupby("actor_id").mean().reset_index()

    # Add labels
    malicious_features['label'] = 1
    benign_features['label'] = 0
    

    # Save malicious and benign feature vectors separately
    malicious_features.to_parquet(output_dir / 'ground_truth' / 'malicious_feature_vectors.parquet', index=False)
    
    logger.info(f"[preprocess_data] Wrote malicious feature vectors to {output_dir / 'ground_truth' / 'malicious_feature_vectors.parquet'}")
    logger.info(f"[preprocess_data] Wrote benign feature vectors to {output_dir / 'ground_truth' / 'benign_feature_vectors.parquet'}")

    # Combine for model training
    # Only drop columns that exist in benign_features
    benign_columns_to_drop = []
    if "sha" in benign_features.columns:
        benign_columns_to_drop.append('sha')
    if "created_at" in benign_features.columns:
        benign_columns_to_drop.append('created_at')
    
    if benign_columns_to_drop:
        combined_features = pd.concat([malicious_features, benign_features.drop(columns=benign_columns_to_drop)], ignore_index=True)
    else:
        combined_features = pd.concat([malicious_features, benign_features], ignore_index=True)

    # Drop non-feature columns and select only numeric columns
    # Only drop columns that exist
    feature_columns_to_drop = ['label']
    if class_obj == 'repo':
        if 'repo_id' in combined_features.columns:
            feature_columns_to_drop.append('repo_id')
    elif class_obj == 'actor':
        if 'actor_id' in combined_features.columns:
            feature_columns_to_drop.append('actor_id')
    elif class_obj == 'commit':
        if 'sha' in combined_features.columns:
            feature_columns_to_drop.append('sha')
    
    if "actor_login" in combined_features.columns:
        feature_columns_to_drop.append('actor_login')
    if "repo_name" in combined_features.columns:
        feature_columns_to_drop.append('repo_name')
    if "first_seen_actor" in combined_features.columns:
        feature_columns_to_drop.append('first_seen_actor')
    
    X = combined_features.drop(feature_columns_to_drop, axis=1)
    X = X.select_dtypes(include=[np.number])  # Only keep numeric columns
    y = combined_features['label']
    print(X.columns)
    print(len(X))
    print(len(y))
    print(y.value_counts())
    
    # Create dataset name based on benign source
    dataset_name = f"ground_truth_{benign_source}"
    
    # Run model training and evaluation
    train_and_evaluate_model(X, y, output_dir, dataset_name=dataset_name)
    
    logger.info("Completed ground truth model pipeline") 
import pandas as pd
import numpy as np
from github_utils import read_report_file, get_github_events_by_actor, get_github_events_by_repo, get_features_from_ids
from npm_utils import get_npm_events

# from ground_truth.model_integration import run_ground_truth_pipeline
from pathlib import Path
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import chi2, SelectKBest
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, matthews_corrcoef
import re
import json
import os
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
import torch
from transformers import AutoTokenizer, AutoModel
from torch.optim import AdamW
import hashlib

import torch.nn.functional as F
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import random
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler
import functools


torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True



def get_cached_dataset(config, dataset_id, class_obj, event_data):
    output_dir = Path(config['output_dir'])
    dataset_dir = output_dir / 'datasets' / class_obj / str(dataset_id) / f"{event_data}"

    if not dataset_dir.exists():
        return None

    return pd.read_parquet(dataset_dir / 'features.parquet')


def write_cached_dataset(config, dataset_id, class_obj, df, event_data):
    output_dir = Path(config['output_dir'])
    dataset_dir = output_dir / 'datasets' / class_obj / str(dataset_id) / f"{event_data}"
    
    if not dataset_dir.exists():
        dataset_dir.mkdir(parents=True, exist_ok=True)

    df.to_parquet(dataset_dir / 'features.parquet', index=False)
    print(f"Cached dataset {dataset_id} for class {class_obj} at {dataset_dir / 'features.parquet'}")


def get_report_data(config, dataset_id):
    """
    Get report data for the given dataset ID.
    
    Args:
        config: Configuration dictionary
        dataset_id: ID of the dataset
    
    Returns:
        Dictionary with report data
    """
    for report in config['datasets']:
        if report.get('id') == dataset_id:
            return report, read_report_file(report['report_path'])
    
    raise ValueError(f"Dataset ID {dataset_id} not found in configuration.")

def get_stat_features(repo_names, actor_logins=[], event_data="2020_apr2025", identifier_key="repo_name"):
    """
    Get statistical features for the given repository names.
    """

    if identifier_key == "repo_name":
        actor_ids = []
        repo_ids = []
        actor_id_to_login = {}  # Map to store actor_id -> actor_login
        repo_id_to_name = {}    # Map to store repo_id -> repo_name
        
        owner_mappings = []
        for repo_name in repo_names:
            if '/' in repo_name:
                owner, repo = repo_name.split('/')
                owner_mappings.append((owner, repo))
        owner_mappings_df = pd.DataFrame(owner_mappings, columns=["actor_login", "repo_name"])


        if len(actor_logins) > 0 or not owner_mappings_df.empty:
            combined_actor_logins = list(set(actor_logins) | set(owner_mappings_df["actor_login"]))
            print(f"Found {len(combined_actor_logins)} actor_logins in report")
            actor_events = get_github_events_by_actor(list(combined_actor_logins), event_data)
            if not actor_events.empty:
                print(f"Found {len(actor_events)} matching actor events")
                for _, row in actor_events.iterrows():
                    actor_ids.append(row['actor_id'])
                    actor_id_to_login[row['actor_id']] = row['actor_login']
            else:
                print("No matching actor events found")

        if len(repo_names) > 0:
            print(f"Found {len(repo_names)} repo_names in report")
            repo_events = get_github_events_by_repo(repo_names, event_data)
            if not repo_events.empty:
                print(f"Found {len(repo_events)} matching repo events")
                for _, row in repo_events.iterrows():
                    repo_ids.append(row["repo_id"])
                    repo_id_to_name[row["repo_id"]] = row["repo_name"]
            else:
                print("No matching repo events found")

        actor_features_df, repo_features_df = get_features_from_ids(actor_ids, repo_ids, event_data)

        actor_id_df = pd.DataFrame(list(actor_id_to_login.items()), columns=["actor_id", "actor_login"])
        repo_id_df = pd.DataFrame(list(repo_id_to_name.items()), columns=["repo_id", "repo_name"])

        # Merge to get actor_id and repo_id into owner_mappings_df
        owner_mappings_df['repo_name_full'] = owner_mappings_df['actor_login'] + "/" + owner_mappings_df['repo_name']
        owner_mappings_enriched = (
            owner_mappings_df
            .merge(actor_id_df, on="actor_login", how="left")
            .drop(columns=["repo_name"])
            .merge(repo_id_df, left_on="repo_name_full", right_on="repo_name", how="left")
            .drop(columns=["repo_name_full"])
        )

        # Now merge with the actual features
        merged_df = (
            owner_mappings_enriched
            .merge(actor_features_df, on="actor_id")
            .merge(repo_features_df, on="repo_id", suffixes=('_actor', '_repo'))
        )
        print(f"Retrieved {len(actor_features_df)} actor features and {len(repo_features_df)} repo features")

        merged_df["first_seen_repo"] = merged_df["first_seen_repo"].astype("int64") // 10**9
        merged_df["first_seen_actor"] = merged_df["first_seen_actor"].astype("int64") // 10**9
    else:
        return get_npm_events(repo_names)
    return merged_df


def get_df(config, dataset_id, class_obj, event_data, statistical=True):
    cached_dataset = get_cached_dataset(config, dataset_id, class_obj, event_data)
    if cached_dataset is not None:
        return cached_dataset

    report, report_data = get_report_data(config, dataset_id)
    # repo_map = get_repo_mapping(report_data["repo"])
    # actor_map = get_actor_mapping(report_data["actor"])

    print(f"\nProcessing report: {report.get('name', 'Unknown')}")
    
    # NPM
    if "type" in report and report["type"] == "npm":
        df = get_npm_events(report_data["package_name"])
        if "creation_date" in df.columns:
            df.drop(columns=["creation_date"], inplace=True)

        write_cached_dataset(config, dataset_id, "package_name", df, "")
        return df

    # GITHUB 
    actor_ids = []
    repo_ids = []
    actor_id_to_login = {}  # Map to store actor_id -> actor_login
    repo_id_to_name = {}    # Map to store repo_id -> repo_name
    
    owner_mappings = []
    for repo_name in report_data.get('repo_name', []):
        if '/' in repo_name:
            owner, repo = repo_name.split('/')
            owner_mappings.append((owner, repo))

    owner_mappings_df = pd.DataFrame(owner_mappings, columns=["actor_login", "repo_name"])

    # Step 2: Process actor_logins and repo_names
    if "actor_login" in report_data or not owner_mappings_df.empty:
        combined_actor_logins = set(report_data.get("actor_login", [])) | set(owner_mappings_df["actor_login"])
        print(f"Found {len(combined_actor_logins)} actor_logins in report")

        actor_events = get_github_events_by_actor(combined_actor_logins, event_data)
        if not actor_events.empty:
            print(f"Found {len(actor_events)} matching actor events")
            for _, row in actor_events.iterrows():
                actor_ids.append(row['actor_id'])
                actor_id_to_login[row['actor_id']] = row['actor_login']
        else:
            print("No matching actor events found")

    if "repo_name" in report_data:
        print(f"Found {len(report_data['repo_name'])} repo_names in report")
        
        repo_events = get_github_events_by_repo(list(report_data["repo_name"]), event_data)
        if not repo_events.empty:
            print(f"Found {len(repo_events)} matching repo events")
            for _, row in repo_events.iterrows():
                repo_ids.append(row["repo_id"])
                repo_id_to_name[row["repo_id"]] = row["repo_name"]
        else:
            print("No matching repo events found")

    # Step 3: Remove duplicates while preserving order
    actor_ids = list(dict.fromkeys(actor_ids))
    repo_ids = list(dict.fromkeys(repo_ids))

    actor_ids = list(set(actor_ids))
    repo_ids = list(set(repo_ids))
    
    print(f"\nFound {len(actor_ids)} unique actor_ids and {len(repo_ids)} unique repo_ids")

    # Step 4: Get features
    if not statistical:
        return pd.DataFrame(columns=["actor_id", "repo_id", "actor_login", "repo_name"], 
                            data={"actor_id": actor_ids, "repo_id": repo_ids, 
                                  "actor_login": [actor_id_to_login.get(aid, "") for aid in actor_ids], 
                                  "repo_name": [repo_id_to_name.get(rid, "") for rid in repo_ids]})


    actor_features_df, repo_features_df = get_features_from_ids(actor_ids, repo_ids, event_data)

    actor_id_df = pd.DataFrame(list(actor_id_to_login.items()), columns=["actor_id", "actor_login"])
    repo_id_df = pd.DataFrame(list(repo_id_to_name.items()), columns=["repo_id", "repo_name"])

    # Merge to get actor_id and repo_id into owner_mappings_df
    owner_mappings_df['repo_name_full'] = owner_mappings_df['actor_login'] + "/" + owner_mappings_df['repo_name']
    owner_mappings_enriched = (
        owner_mappings_df
        .merge(actor_id_df, on="actor_login", how="left")
        .drop(columns=["repo_name"])
        .merge(repo_id_df, left_on="repo_name_full", right_on="repo_name", how="left")
        .drop(columns=["repo_name_full"])
    )

    # Now merge with the actual features
    merged_df = (
        owner_mappings_enriched
        .merge(actor_features_df, on="actor_id")
        .merge(repo_features_df, on="repo_id", suffixes=('_actor', '_repo'))
    )
    print(f"Retrieved {len(actor_features_df)} actor features and {len(repo_features_df)} repo features")

    merged_df["first_seen_repo"] = merged_df["first_seen_repo"].astype("int64") // 10**9
    merged_df["first_seen_actor"] = merged_df["first_seen_actor"].astype("int64") // 10**9

    # def get_tags(repo):
    #     return report_data["tags"].get(repo, None)

    # merged_df["tags"] = merged_df["repo_name"].apply(get_tags)

    merged_df = merged_df.drop_duplicates(["repo_name"])
    
    write_cached_dataset(config, dataset_id, class_obj, merged_df, event_data)
    
    return merged_df


    # print("Coverage: ", (len(actor_features_df) + len(repo_features_df)) / (len(actor_ids) + len(repo_ids)))

    # # Now need to agg by class_obj
    # if class_obj == 'repo':
    #     # For repo-level classification, average over actors and commits for each repo
    #     if not repo_features_df.empty and 'repo_id' in repo_features_df.columns:
    #         # Average repo features over commits for each repo
    #         repo_features_avg = repo_features_df.groupby('repo_id').mean(numeric_only=True).reset_index()
    #     else:
    #         repo_features_avg = repo_features_df
        
    #     if not actor_features_df.empty and 'repo_id' in actor_features_df.columns:
    #         # Average actor features over commits for each repo
    #         actor_features_avg = actor_features_df.groupby('repo_id').mean(numeric_only=True).reset_index()
    #     else:
    #         actor_features_avg = actor_features_df
    # elif class_obj == 'actor':
    #     # For actor-level classification, average over repos and commits for each actor
    #     if not repo_features_df.empty and 'actor_id' in repo_features_df.columns:
    #         # Average repo features over commits for each actor
    #         repo_features_avg = repo_features_df.groupby('actor_id').mean(numeric_only=True).reset_index()
    #     else:
    #         repo_features_avg = repo_features_df
        
    #     if not actor_features_df.empty and 'actor_id' in actor_features_df.columns:
    #         # Average actor features over commits for each actor
    #         actor_features_avg = actor_features_df.groupby('actor_id').mean(numeric_only=True).reset_index()
    #     else:
    #         actor_features_avg = actor_features_df
    # elif class_obj == 'commit':
    #     # For commit-level classification, average over actors and repos for each commit
    #     # This means we need to group by commit (sha) and average the features
    #     if not repo_features_df.empty and 'sha' in repo_features_df.columns:
    #         # Average repo features over actors for each commit
    #         repo_features_avg = repo_features_df.groupby('sha').mean(numeric_only=True).reset_index()
    #     else:
    #         repo_features_avg = repo_features_df
        
    #     if not actor_features_df.empty and 'sha' in actor_features_df.columns:
    #         # Average actor features over repos for each commit
    #         actor_features_avg = actor_features_df.groupby('sha').mean(numeric_only=True).reset_index()
    #     else:
    #         actor_features_avg = actor_features_df
    

    


import setproctitle
import argparse
import yaml
import sys
import json
import pandas as pd
import re
import glob
import hashlib
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from clickhouse_driver import Client
from github_utils import get_github_repos_by_day
from npm_utils import get_npm_packages_by_day
# from ground_truth.model_integration import run_ground_truth_pipeline
from ground_truth.features.stat import get_df, get_report_data
from ground_truth.features.nlp import pretrain
from ground_truth.features.sourcefinder import get_nlp_features
from ground_truth.features.graph import get_relationships_from_repo_list, get_graph_dataframe
from ground_truth.features.content import get_contents
from ground_truth.features.multimodal import eval_multimodal_features_cached, train_multimodal_model_with_files
from model.training import train_and_evaluate_model
import clickhouse_connect
from external_analysis.virustotal_analysis import run_virustotal_analysis
from wayback_integration import WaybackMachineAPI
from sklearn.metrics import classification_report, precision_recall_curve, f1_score, matthews_corrcoef
from model.utils import average_f1_score
from sklearn.model_selection import train_test_split
import torch
import numpy as np

def update_proc_title(title):
    setproctitle.setproctitle("tillson - github project")

def load_config(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    if 'output_dir' not in config:
        config['output_dir'] = './output'
    return config

def filter_evals_by_tags(evals, tags_str):
    """
    Filter evals based on tags.
    
    Args:
        evals: List of eval config dictionaries
        tags_str: Comma-separated string of tags, or None
        
    Returns:
        Filtered list of evals
    """
    if tags_str is None:
        return evals
    
    # Parse comma-separated tags into a set
    requested_tags = set(tag.strip() for tag in tags_str.split(','))
    requested_tags = {tag for tag in requested_tags if tag}  # Remove empty strings
    
    if not requested_tags:
        return evals
    
    # Filter evals: include if eval has tags and any tag matches
    filtered = []
    for eval_config in evals:
        eval_tags = eval_config.get('tags', [])
        # If eval has no tags field, skip it when tags are requested
        if not eval_tags:
            continue
        # Check if any tag matches (OR logic)
        if isinstance(eval_tags, list):
            eval_tag_set = set(eval_tags)
        else:
            # Handle case where tags might be a string
            eval_tag_set = {str(eval_tags)}
        
        if eval_tag_set & requested_tags:  # Set intersection (any match)
            filtered.append(eval_config)
    
    return filtered

def main():
    import os
    config_path = Path(os.environ.get(
        "OCTOWATCH_CONFIG",
        str(Path(__file__).parent / "config.yml")
    ))
    config = load_config(config_path)
    free_tail = config.get('free_tail', 120000)
    premium_tail = config.get('premium_tail', 360000)
    output_dir = Path(config.get('output_dir'))

    parser = argparse.ArgumentParser(description="GitHub SHA Analysis and Crawl System")
    parser.add_argument('--date', type=str, default=config.get('default_date'), help='Date to analyze (YYYY-MM-DD)')
    parser.add_argument('--input', type=str, default=config.get('input_file'), help='Input JSONL file path')
    parser.add_argument('--output-dir', type=str, default=str(output_dir), help='Output directory')
    parser.add_argument('--crawl', action='store_true', help='Run crawl before analysis')
    parser.add_argument('--fetch', action='store_true', help='Fetch data from Clickhouse if input does not exist')
    parser.add_argument('--model', action='store_true', help='Run model training and evaluation')
    parser.add_argument('--class-obj', type=str, choices=['actor', 'repo', 'commit'], default='repo', help='Class object for model: actor, repo, or commit (default: repo)')
    parser.add_argument('--tail', type=str, choices=['free', 'premium'], default='free', help='Which tail to process (free or premium)')
    parser.add_argument('--ground-truth', action='store_true', help='Run ground truth ingest mode')
    parser.add_argument('--report-id', type=str, help='Specific report ID to process (e.g., report_001). If not provided, all reports will be processed.')
    parser.add_argument('--benign-source', type=str, choices=['random', 'long_tail', 'sourcefinder'], default='random',
                      help='Source of benign data for ground truth (random, long_tail, or sourcefinder)')
    parser.add_argument('--virustotal', action='store_true', help='Run VirusTotal analysis on ground truth data')
    parser.add_argument('--wayback', action='store_true', help='Check URLs in ground truth reports against Wayback Machine')
    # parser.add_argument('--check-404', action='store_true', help='Check if GitHub repositories and users still exist')
    parser.add_argument('--parallel', type=int, default=8, help='Number of parallel processes for daily rankings')
    parser.add_argument('--fill-table', action='store_true', help='Use fill tables (github_events_fill, actor_features_fill, repo_features_fill) instead of regular tables')
    parser.add_argument('--evals', action='store_true', help='Run ML evals from config')
    parser.add_argument('--embeddings', action='store_true', help='Extract and save embeddings when running evals')
    parser.add_argument('--full-eval', action='store_true', help='Run full eval over days')
    parser.add_argument('--start-date', type=str, default=None, help='Start date for full eval (YYYY-MM-DD)')
    parser.add_argument('--end-date', type=str, default=None, help='End date for full eval (YYYY-MM-DD)')
    parser.add_argument('--pretrain', action='store_true', help='Run pretraining on repository names using masked language modeling')
    parser.add_argument('--probe', action='store_true', help='Use cached full eval and probe repos')
    parser.add_argument('--validations', action='store_true', help='Run validations')
    parser.add_argument('--diff', action='store_true', help='Only process newly seen repositories each day (maintain set of already processed repos)')
    
    # SHAP analysis arguments
    parser.add_argument('--enable-shap', action='store_true', help='Enable SHAP analysis for feature importance during evaluation')
    parser.add_argument('--shap-samples', type=int, default=50, help='Number of background samples for SHAP analysis (default: 50)')
    parser.add_argument('--shap-target-samples', type=int, default=20, help='Number of target samples to analyze with SHAP (default: 20)')
    parser.add_argument('--shap-output-dir', type=str, default='./shap_results', help='Output directory for SHAP results (default: ./shap_results)')
    parser.add_argument('--tags', type=str, default=None, help='Comma-separated tags to filter evals. Only evals with matching tags will run. If not provided, all evals run.')
    parser.add_argument('--url-extract', action='store_true', help='Extract URLs from repository content in full_eval results')

    args = parser.parse_args()

    if args.evals:
        print("Running ML evals from config...")
        update_proc_title("MMFE training")
        try:
            cclient = clickhouse_connect.get_client(host=__import__("os").getenv("CLICKHOUSE_HOST", "localhost"), port=int(__import__("os").getenv("CLICKHOUSE_PORT", "28123")), username=__import__("os").getenv("CLICKHOUSE_USER", "default"), password=__import__("os").getenv("CLICKHOUSE_PASSWORD", ""))
        except Exception:
            cclient = None


        def _materialize_indices(idx_source):
            if isinstance(idx_source, torch.Tensor):
                return idx_source.detach().cpu().tolist()
            if isinstance(idx_source, np.ndarray):
                return idx_source.tolist()
            if isinstance(idx_source, pd.Index):
                return idx_source.tolist()
            return list(idx_source)

        # Filter evals by tags if --tags is provided
        evals_to_run = filter_evals_by_tags(config.get('evals', []), args.tags)
        if args.tags:
            print(f"Filtering evals by tags: {args.tags}")
            print(f"Found {len(evals_to_run)} evals matching tags (out of {len(config.get('evals', []))} total)")

        for eval_config in evals_to_run:
            malicious_id = eval_config.get('malicious')
            benign_raw = eval_config.get('benign')
            class_obj = eval_config.get('class_obj', 'repo')
            event_data = eval_config.get('event_data', True)

            # Normalize benign to a list (handle both single values and arrays)
            if benign_raw is None:
                benign_ids = []
            elif isinstance(benign_raw, list):
                benign_ids = benign_raw
            else:
                benign_ids = [benign_raw]

            # get_contents(new_repos["repo_name"].tolist(), config, dataset_id=eval_config.get("name", "default"))

            # if eval_config["type"] == "npm":
                

            identifier_key = "repo_name" if ("type" not in eval_config or eval_config["type"] != "npm") else "package_name"

            output_dir = Path(args.output_dir) / "model" / eval_config.get("name", "default")
            output_dir.mkdir(parents=True, exist_ok=True)

            malicious_df = get_df(config, malicious_id, class_obj, event_data)
            if "creation_date" in malicious_df.columns:
                malicious_df.drop(columns=["creation_date"], inplace=True)
            malicious_df["malicious"] = True
            

            benign_dfs = []
            for benign_id in benign_ids:
                benign_df_part = get_df(config, benign_id, class_obj, event_data)
                benign_dfs.append(benign_df_part)
            benign_df = pd.concat(benign_dfs, ignore_index=True)
            benign_df = benign_df.drop_duplicates(subset=[identifier_key])
            benign_df["malicious"] = False
            benign_df = benign_df[~benign_df[identifier_key].isin(malicious_df[identifier_key])]
            combined_features = (pd.concat([benign_df, malicious_df], ignore_index=True))

            # Ensure combined_features has consecutive indices starting at 0 for consistent positional indexing
            if not combined_features.index.equals(pd.RangeIndex(start=0, stop=len(combined_features))):
                combined_features = combined_features.reset_index(drop=True)

            malicious = combined_features[combined_features["malicious"]].copy()
            benign = combined_features[~combined_features["malicious"]].copy()

            combined_content_features = None
            if eval_config.get("multimodal") and eval_config.get("multimodal").get("content"):
                content_features_mal = get_contents(list(malicious[identifier_key]), config, dataset_id=malicious_id, identifier_key=identifier_key, npm_entrypoint_only=eval_config.get("multimodal", {}).get("npm_entrypoint_only", False))
                if benign_ids and len(benign) > 0:
                    content_features_ben = get_contents(list(benign[identifier_key]), config, dataset_id="_".join(benign_ids), identifier_key=identifier_key, npm_entrypoint_only=eval_config.get("multimodal", {}).get("npm_entrypoint_only", False))
                    combined_content_features = pd.concat([content_features_ben, content_features_mal], ignore_index=True)
                else:
                    # Only malicious content features
                    combined_content_features = content_features_mal.copy()
                # Merge with how="right" to preserve order of combined_features
                combined_content_features = combined_content_features.merge(combined_features[[identifier_key, "malicious"]], on=identifier_key, how="right")
                # Validate that merge preserved order and all repos are present
                # if not combined_content_features[identifier_key].equals(combined_features[identifier_key]):
                    # raise ValueError(f"Content features merge failed: order mismatch after merge")
                if len(combined_content_features) != len(combined_features):
                    raise ValueError(f"Content features merge failed: length mismatch after merge ({len(combined_content_features)} vs {len(combined_features)})")

            malicious = combined_features[combined_features["malicious"]].copy()
            benign = combined_features[~combined_features["malicious"]].copy()
            
            # Get random_seed from eval_config, default to 42 if not specified
            random_seed = eval_config.get("random_seed", 42)

            if eval_config.get("fixed_split_file"):
                import random
                import numpy as np

                random.seed(random_seed)
                np.random.seed(random_seed)
                torch.manual_seed(random_seed)

                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(random_seed)

                print(f"[Fixed CV] Random seed initialized: {random_seed}")
            
            if eval_config.get("fixed_split_file"):
                split_path = Path(eval_config["fixed_split_file"])
                outer_fold = int(eval_config["outer_fold"])

                assignments = pd.read_csv(split_path)
                assignments = assignments[
                    assignments["outer_fold"] == outer_fold
                ].copy()

                assert assignments[identifier_key].is_unique
                assert combined_features[identifier_key].is_unique

                assert set(assignments[identifier_key]) == set(
                    combined_features[identifier_key]
                ), "Repository membership mismatch"

                assignments = assignments.set_index(identifier_key)

                aligned = assignments.loc[
                    combined_features[identifier_key].tolist()
                ].reset_index()

                assert (
                    aligned["label"].astype(int).to_numpy()
                    == combined_features["malicious"].astype(int).to_numpy()
                ).all(), "Label mismatch"

                train_df = combined_features.loc[
                    aligned["split"].eq("train").to_numpy()
                ]

                val_df = combined_features.loc[
                    aligned["split"].eq("validation").to_numpy()
                ]

                test_df = combined_features.loc[
                    aligned["split"].eq("test").to_numpy()
                ]

                assert len(train_df) + len(val_df) + len(test_df) == len(combined_features)

                assert not set(train_df.index) & set(val_df.index)
                assert not set(train_df.index) & set(test_df.index)
                assert not set(val_df.index) & set(test_df.index)

                val_idx = val_df.index.values

                print(f"[Fixed CV] Outer fold: {outer_fold}")

                for partition, frame in [
                    ("Train", train_df),
                    ("Validation", val_df),
                    ("Test", test_df)
                ]:
                    print(
                        f"[Fixed CV] {partition}: {len(frame)} | "
                        f"Benign: {(~frame['malicious']).sum()} | "
                        f"Malicious: {frame['malicious'].sum()}"
                    )

            else:
                val_idx = None
                mal_train, mal_test = train_test_split(
                    malicious,
                    test_size=0.2,
                    random_state=random_seed
                )

                # Sample malicious training data if malicious_train_sample_ratio is specified
                malicious_train_sample_ratio = eval_config.get("malicious_train_sample_ratio")
                if malicious_train_sample_ratio is not None:
                    if not (0 < malicious_train_sample_ratio <= 1.0):
                        raise ValueError(f"malicious_train_sample_ratio must be between 0 and 1, got {malicious_train_sample_ratio}")
                    if malicious_train_sample_ratio < 1.0:
                        original_train_size = len(mal_train)
                        sample_size = int(len(mal_train) * malicious_train_sample_ratio)
                        if sample_size < 1:
                            sample_size = 1
                        mal_train = mal_train.sample(n=sample_size, random_state=random_seed).copy()
                        print(f"Sampled {len(mal_train)} malicious training samples ({malicious_train_sample_ratio*100:.1f}% of {original_train_size} training samples)")

                # contents = get_contents(combined_features["repo_name"].tolist(), config, dataset_id=eval_config.get("id", "default"))

                # 2. Split benign repos randomly (if benign data exists)
                if len(benign) > 0:
                    ben_train, ben_test = train_test_split(
                        benign,
                        test_size=0.2,
                        random_state=random_seed
                    )
                    # 3. Combine splits back together
                    train_df = pd.concat([mal_train, ben_train])
                    test_df = pd.concat([mal_test, ben_test])
                else:
                    # Only malicious data - use all for training, test is empty or same as train
                    print(f"[FineTune] No benign data, using only malicious samples for training")
                    train_df = mal_train
                    test_df = mal_test
            
            # Convert DataFrame indices to positional indices (numpy array for consistent indexing)
            # Since combined_features has consecutive indices starting at 0, these are already positional
            train_idx = train_df.index.values
            test_idx = test_df.index.values
            
            # Validate that indices are within bounds and consecutive
            max_train_idx = train_idx.max() if len(train_idx) > 0 else -1
            max_test_idx = test_idx.max() if len(test_idx) > 0 else -1
            if max_train_idx >= len(combined_features) or max_test_idx >= len(combined_features):
                raise IndexError(f"Train/test indices out of bounds: max_train={max_train_idx}, max_test={max_test_idx}, len(combined_features)={len(combined_features)}")

            # Persist train/test membership for this experiment next to the cached
            # multimodal model so we always know which repos were used for training
            # vs. testing, even if the model was trained in a previous run.
            if eval_config.get("multimodal"):
                cache_dir = (
                    Path(config.get("output_dir", "./output"))
                    / "transformer_model_cache"
                    / class_obj
                    / eval_config.get("name", "multimodal_experiment")
                )
                cache_dir.mkdir(parents=True, exist_ok=True)

                repo_to_split = {}
                for idx in _materialize_indices(train_idx):
                    repo_to_split[combined_features.loc[idx, identifier_key]] = "train"
                if val_idx is not None:
                    for idx in _materialize_indices(val_idx):
                        repo_to_split[combined_features.loc[idx, identifier_key]] = "validation"

                for idx in _materialize_indices(test_idx):
                    repo_to_split[combined_features.loc[idx, identifier_key]] = "test"

                split_df = pd.DataFrame(
                    [
                        {identifier_key: name, "set": split}
                        for name, split in repo_to_split.items()
                    ]
                )
                split_parquet_path = cache_dir / "train_test_split.parquet"
                if not split_parquet_path.exists():
                    split_df.to_parquet(split_parquet_path, index=False)
                    print(f"Saved train/test split parquet to {split_parquet_path}")
            statistical_features = None
            if eval_config.get("nlp") == "sourcefinder":
                nlp_features = get_nlp_features(config, list(combined_features[identifier_key]), class_obj, y=combined_features["malicious"], train_idx=train_idx, test_idx=test_idx)
                if eval_config.get("statistical"):
                    combined_features = nlp_features.merge(combined_features, on=identifier_key)
                else:
                    combined_features = nlp_features.merge(combined_features[[identifier_key, "actor_login", "actor_id", "repo_id", "malicious"]], on=identifier_key)
                
                # After merge, indices may change - reset to maintain positional indexing
                combined_features = combined_features.reset_index(drop=True)
                # benign_nlp = get_nlp_features(config, benign_id, class_obj).drop(columns=['repo_name', 'actor_login', 'actor_id'], errors='ignore')
                # malicious_nlp = get_nlp_features(config, malicious_id, class_obj).drop(columns=['repo_name', 'actor_login', 'actor_id'], errors='ignore')

                # # combine these with benign_df and malicious_df. will need to use repo_id column to merge
                # benign_df = pd.merge(benign_df, benign_nlp, on='repo_id')
                # malicious_df = pd.merge(malicious_df, malicious_nlp, on='repo_id')
            elif eval_config.get("nlp") == "multimodal":
                print("Using multimodal (GNN + NLP) feature extraction")
                
                # Verify combined_features has consecutive indices matching positional indices
                expected_indices = list(range(len(combined_features)))
                actual_indices = list(combined_features.index)
                if actual_indices != expected_indices:
                    print(f"Warning: combined_features indices are not consecutive. Resetting indices.")
                    combined_features = combined_features.reset_index(drop=True)
                
                # Get list of repo names and actor names from combined_features
                # Position i in repo_names corresponds to combined_features.iloc[i], which should be index i
                repo_names = list(combined_features[identifier_key])
                
                
                # Validate alignment: repo_names[i] should match combined_features.iloc[i]["repo_name"]
                assert len(repo_names) == len(combined_features), f"repo_names length {len(repo_names)} != combined_features length {len(combined_features)}"
                for i in range(min(10, len(repo_names))):  # Sample check first 10
                    assert repo_names[i] == combined_features.iloc[i][identifier_key], \
                        f"Alignment mismatch at position {i}: repo_names[{i}]={repo_names[i]}, combined_features.iloc[{i}]={combined_features.iloc[i][identifier_key]}"
                
                # Align combined_content_features with repo_names order (assumes no duplicates)
                if combined_content_features is not None:
                    # Set repo_name as index, reindex to match repo_names order, then reset index
                    combined_content_features = combined_content_features.set_index(identifier_key)
                    combined_content_features = combined_content_features.reindex(repo_names)
                    combined_content_features = combined_content_features.reset_index()
                    # Validate alignment: check that order matches and no NaN repo_names
                    if len(combined_content_features) != len(repo_names):
                        raise ValueError(f"Content features alignment failed: length mismatch ({len(combined_content_features)} vs {len(repo_names)})")
                    if combined_content_features[identifier_key].isna().any():
                        raise ValueError(f"Content features alignment failed: Found NaN repo_names after reindexing")
                    if not combined_content_features[identifier_key].equals(pd.Series(repo_names)):
                        raise ValueError(f"Content features alignment failed: order mismatch after reindexing")
                
                # Get graph relationships
                graph_features = None
                multimodal_config = eval_config.get("multimodal")
                if multimodal_config and multimodal_config.get("graph"):
                    actor_names = list(combined_features["actor_login"])
                    print(f"Getting graph relationships for {len(repo_names)} repos and {len(actor_names)} actors...")
                    if (Path(output_dir) / "relationships.parquet").exists():
                        print(f"Loading cached relationships from {Path(output_dir) / 'relationships.parquet'}")
                        relationships = pd.read_parquet(Path(output_dir) / "relationships.parquet")
                        # Compute first_seen from loaded data if created_at is available
                        repo_first_seen = {}
                        actor_first_seen = {}
                        if 'created_at' in relationships.columns and len(relationships) > 0:
                            relationships['created_at'] = pd.to_datetime(relationships['created_at'])
                            repo_first_seen = relationships.groupby('repo_name')['created_at'].min().to_dict()
                            actor_first_seen = relationships.groupby('actor_login')['created_at'].min().to_dict()
                    else:
                        relationships, repo_first_seen, actor_first_seen = get_relationships_from_repo_list(repo_names, actor_names, cclient)
                        relationships.to_parquet(Path(output_dir) / "relationships.parquet")


                    # Create graph features
                    print("Creating graph dataframe...")
                    # if cached
                    if (Path(output_dir) / "graph_features.pt").exists():
                        print(f"Loading cached graph features from {Path(output_dir) / 'graph_features.pt'}")
                        graph_features = torch.load(Path(output_dir) / "graph_features.pt", weights_only=False)
                    else:
                        graph_features = get_graph_dataframe(relationships, repo_names, config=config,
                                                            repo_first_seen=repo_first_seen, actor_first_seen=actor_first_seen)
                        torch.save(graph_features, Path(output_dir) / "graph_features.pt")                
                if multimodal_config and multimodal_config.get("statistical"):
                    # Extract statistical features (excluding metadata columns)
                    feature_columns_to_drop = ["repo_name", "actor_login", "actor_id", "repo_id", "malicious", "package_name", "creation_date"]
                    if "tags" in combined_features.columns:
                        feature_columns_to_drop.append("tags")
                    if "y_prob" in combined_features.columns:
                        feature_columns_to_drop.append("y_prob")
                    
                    # Apply variant dropped features for each variant
                    for variant in (config.get("variants") or [{}]):
                        variant_drop = variant.get("dropped_features", [])
                        if variant_drop:
                            feature_columns_to_drop.extend(variant_drop)
                    
                    statistical_features = combined_features.drop(columns=feature_columns_to_drop, errors='ignore')
                    print(statistical_features.columns)
                    print(f"Statistical features shape: {statistical_features.shape}")
                

                # if eval_config.get("multimodal").get("content"):
                
            
                # Train multimodal model with statistical features
                print("Training multimodal model...")
                train_multimodal_model_with_files(
                    graph_features,
                    repo_names,
                    config,
                    exp_name=eval_config.get("name", "multimodal_experiment"),
                    class_obj=class_obj,
                    y=combined_features["malicious"].values,
                    train_idx=train_idx,
                    test_idx=val_idx if eval_config.get("fixed_split_file") else test_idx,
                    statistical_features=statistical_features,
                    file_contents=combined_content_features,
                    pred=True,
                    nlp=multimodal_config.get("nlp", False) if multimodal_config else False,
                    eval_config=eval_config,
                    identifier_key=identifier_key
                )
                
                # Always run evaluation with cached model (for predictions and optionally embeddings)
                print("Running evaluation with cached multimodal model...")
                
                # Get variant dropped features for evals
                variant_dropped_features = []
                for variant in config.get("variants", [{}]):
                    variant_drop = variant.get("dropped_features", [])
                    if variant_drop:
                        variant_dropped_features.extend(variant_drop)
                
                eval_results = eval_multimodal_features_cached(
                    config, repo_names, eval_config.get("name", "multimodal_experiment"), class_obj,
                    return_embeddings=True, cclient=cclient, statistical=statistical_features,
                    eval_config=eval_config,
                    true_labels=combined_features["malicious"].values,
                    raw_statistical=statistical_features,
                    dropped_features=variant_dropped_features,
                    file_contents=combined_content_features,
                    identifier_key=identifier_key,
                    return_after_graph=False
                )
                # Persist per-repo embeddings next to cached model for downstream analysis
                embeddings_payload = getattr(eval_results, 'attrs', {}).get('embeddings') if hasattr(eval_results, 'attrs') else None
                if embeddings_payload:
                    cache_dir = Path(config.get('output_dir', './output')) / 'transformer_model_cache' / class_obj / eval_config.get("name", "multimodal_experiment")
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    repo_to_class = combined_features.set_index(identifier_key)["malicious"].to_dict()
                    embeddings_df = pd.DataFrame({identifier_key: repo_names})
                    embeddings_df["class"] = embeddings_df[identifier_key].map(repo_to_class).astype(bool)
                    embeddings_df["set"] = embeddings_df[identifier_key].map(repo_to_split).fillna("unassigned")

                    column_map = {
                        "post_fusion_embeddings": "fused_embedding",
                        "gnn_embeddings": "graph_embedding",
                        "nlp_embeddings": "nlp_embedding",
                        "statistical_embeddings": "statistical_embedding",
                        "file_embeddings": "file_embedding"
                    }
                    for key, column_name in column_map.items():
                        modality_array = embeddings_payload.get(key)
                        if modality_array is None:
                            continue
                        embeddings_df[column_name] = [row.tolist() for row in modality_array]

                    parquet_path = cache_dir / f"{eval_config.get('name', 'multimodal_experiment')}_eval_embeddings.parquet"
                    embeddings_df.to_parquet(parquet_path, index=False)
                    print(f"Saved multimodal embedding parquet to {parquet_path}")
                
                # Save predictions parquet file (similar to --full-eval)
                # Use main output directory, not the model subdirectory
                main_output_dir = Path(config.get('output_dir'))
                eval_results_clean = eval_results.copy()
                # Clear attrs if present to avoid serialization issues with numpy arrays
                if hasattr(eval_results_clean, 'attrs'):
                    eval_results_clean.attrs = {}
                predictions_path = main_output_dir / f"{eval_config.get('name', 'multimodal_experiment')}_predictions.parquet"
                eval_results_clean.to_parquet(predictions_path, index=False)
                print(f"Saved predictions parquet to {predictions_path}")
                
                # Display results
                if args.embeddings and hasattr(eval_results, 'attrs') and 'embeddings_saved_to' in eval_results.attrs:
                    print(f"Embeddings saved to: {eval_results.attrs['embeddings_saved_to']}")

                # feature_columns_to_drop = ["repo_name", "actor_login", "actor_id", "repo_id", "malicious", "first_seen_actor"]
                # if "tags" in combined_features.columns:
                #     feature_columns_to_drop.append("tags")
                # if "y_prob" in combined_features.columns:
                #     feature_columns_to_drop.append("y_prob")
                # X = combined_features
                # y = combined_features["malicious"]
                # print(X.columns)
                # # random forest with statistical features
                # for variant in config.get("variants"):
                #     variant_drop = variant.get("dropped_features", [])
                #     if not variant_drop:
                #         variant_drop = []
                #     # get the preds for the test set using the neural network model
                #     y_pred = combined_features.loc[test_idx, "y_pred"]
                #     y_prob = combined_features.loc[test_idx, "y_prob"]
                #     y_test = combined_features.loc[test_idx, "malicious"]
                    
                #     class_report = classification_report(y_test, y_pred, output_dict=True)
                    
                #     # Calculate precision-recall curve for recall at precision metrics
                #     precision, recall, _ = precision_recall_curve(y_test, y_prob)
                    
                #     # Calculate recall at specific precision levels
                #     def recall_at_precision(precision_vals, recall_vals, target_precision):
                #         """Calculate recall at a specific precision level."""
                #         # Find the index where precision is closest to target_precision
                #         # We need precision >= target_precision to ensure we meet the minimum precision requirement
                #         valid_indices = np.where(precision_vals >= target_precision)[0]
                #         if len(valid_indices) == 0:
                #             return 0.0  # No point meets the required precision
                #         # Take the first valid index (highest recall at or above target precision)
                #         # because precision-recall curve is ordered from high recall to low recall
                #         idx = valid_indices[0]
                #         return recall_vals[idx]
                    
                #     # Calculate recall at comprehensive precision levels
                #     precision_levels = [10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 99, 99.9, 99.99]
                #     recall_at_precision_metrics = {}
                    
                #     for precision_level in precision_levels:
                #         precision_decimal = precision_level / 100.0
                #         recall_value = recall_at_precision(precision, recall, precision_decimal)
                #         if precision_level in [99.9, 99.99]:
                #             # Handle decimal cases for naming
                #             key_name = f"recall_at_{str(precision_level).replace('.', '')}_precision"
                #         else:
                #             key_name = f"recall_at_{int(precision_level)}_precision"
                #         recall_at_precision_metrics[key_name] = float(recall_value)
                    
                #     metrics_dict = {
                #         'classification_report': class_report,
                #         # 'roc_auc': float(roc_auc_score(y_test, y_scores)),
                #         'avg_f1': float(average_f1_score(y_test, y_prob)),
                #         'f1': float(f1_score(y_test, y_pred)),
                #         'mcc': float(matthews_corrcoef(y_test, y_pred)),
                #         **recall_at_precision_metrics,
                #         'dataset': {
                #             'train': {
                #                 'num_samples': int(len(train_idx)) if train_idx is not None else None,
                #                 'num_malicious': int(y.loc[train_idx].sum()) if train_idx is not None else None,
                #                 'num_benign': int(len(train_idx) - y.loc[train_idx].sum()) if train_idx is not None else None,
                #             },
                #             'test': {
                #                 'num_samples': int(len(test_idx)),
                #                 'num_malicious': int(y_test.sum()),
                #                 'num_benign': int(len(test_idx) - y_test.sum()),
                #             }
                #         }
                #     }

                #     print(f"Metrics for {eval_config.get('name')} - {variant.get('name', 'default')}:")
                #     print(metrics_dict)
                #     # save to file
                #     with open(output_dir / f"metrics_{eval_config.get('name')}_{variant.get('name', 'default')}.json", "w") as f:
                #         json.dump(metrics_dict, f)

                #     # save preds to file (both train and test)
                #     preds_train = combined_features.loc[train_idx, :].copy()
                #     preds_train["y_pred"] = combined_features.loc[train_idx, "y_pred"] if "y_pred" in combined_features else None
                #     preds_train["y_prob"] = combined_features.loc[train_idx, "y_prob"] if "y_prob" in combined_features else None
                #     preds_train["split"] = "train"

                #     preds_test = combined_features.loc[test_idx, :].copy()
                #     preds_test["y_pred"] = y_pred
                #     preds_test["y_prob"] = y_prob
                #     preds_test["split"] = "test"

                #     preds_df = pd.concat([preds_train, preds_test], ignore_index=True)
                #     with open(output_dir / f"preds_{eval_config.get('name')}_{variant.get('name', 'default')}.json", "w") as f:
                #         preds_df.to_json(f, orient="records", lines=True)

    if args.full_eval:
        update_proc_title("MMFE Discovery")
        print("Running full eval over days...")
        if not args.start_date or not args.end_date:
            print("Please provide both --start_date and --end_date for full eval")
            sys.exit(1)
        
        start_date = pd.to_datetime(args.start_date)
        end_date = pd.to_datetime(args.end_date)
        
        # Filter evals by tags if --tags is provided
        evals_to_run = filter_evals_by_tags(config.get('evals', []), args.tags)
        if args.tags:
            print(f"Filtering evals by tags: {args.tags}")
            print(f"Found {len(evals_to_run)} evals matching tags (out of {len(config.get('evals', []))} total)")
        
        # Determine if any eval in this run requires multimodal content features.
        # Only in that case do we perform crawling (via get_contents).
        
        current_date = start_date
        client = Client('localhost', port=29000, connect_timeout=10, send_receive_timeout=30)
        cclient = clickhouse_connect.get_client(host=__import__("os").getenv("CLICKHOUSE_HOST", "localhost"), port=int(__import__("os").getenv("CLICKHOUSE_PORT", "28123")), username=__import__("os").getenv("CLICKHOUSE_USER", "default"), password=__import__("os").getenv("CLICKHOUSE_PASSWORD", ""))
        # if any evals in evals_to_run are npm, if so, set use_npm=true
        use_npm = any((eval_cfg.get("multimodal") or {}).get("content") for eval_cfg in evals_to_run)


        while current_date <= end_date:
            date_str = current_date.strftime('%Y-%m-%d')
            print(f"Running eval for date: {date_str}")
            end_date_for_day = current_date + pd.Timedelta(days=1)
            if use_npm:
                results = get_npm_packages_by_day(date_str, end_date_for_day.strftime('%Y-%m-%d'), client, num_rows=None)
            else:
                results = get_github_repos_by_day(date_str, end_date_for_day.strftime('%Y-%m-%d'), client, num_rows=None)

            artifact_index = "package_name" if use_npm else "repo_name"

            # Only crawl content if at least one eval needs it
            contents = None

            needs_content_crawl = any(
                (eval_cfg.get("multimodal") or {}).get("content")
                for eval_cfg in evals_to_run
            )
            npm_entrypoint_only = any(
                (eval_cfg.get("multimodal") or {}).get("npm_entrypoint_only")
                for eval_cfg in evals_to_run
            )

            if needs_content_crawl and not results.empty:
                contents = get_contents(results[artifact_index].tolist(), config, dataset_id=date_str + ("_npm" if use_npm else ""), identifier_key=artifact_index, npm_entrypoint_only=npm_entrypoint_only)
                if artifact_index != "package_name":
                    contents = contents[contents["status_code"] == 200].copy()

            for curr_eval in evals_to_run:
                malicious_id = curr_eval.get('malicious')
                benign_raw = curr_eval.get('benign')
                class_obj = curr_eval.get('class_obj', 'repo')
                event_data = curr_eval.get('event_data', True)
                
                # Normalize benign to a list (handle both single values and arrays)
                if benign_raw is None:
                    benign_ids = []
                elif isinstance(benign_raw, list):
                    benign_ids = benign_raw
                else:
                    benign_ids = [benign_raw]

                repo_names_list = results[artifact_index].tolist()
                # align repo_names_list with contents
                if contents is not None:
                    contents = contents.set_index(artifact_index)
                    contents = contents.reindex(repo_names_list)
                    contents = contents.reset_index()
                    if artifact_index == "repo_name":
                        if "status_code" in contents.columns:
                            contents = contents.drop(columns=["status_code"])

                # Get variant dropped features for full_eval
                variant_dropped_features = []
                for variant in config.get("variants", [{}]):
                    variant_drop = variant.get("dropped_features", [])
                    if variant_drop:
                        variant_dropped_features.extend(variant_drop)
                
                operational_set_features = eval_multimodal_features_cached(
                    config, repo_names_list, curr_eval["name"], curr_eval["class_obj"], 
                    return_embeddings=True, cclient=cclient, date=date_str, eval_config=curr_eval,
                    file_contents=contents, dropped_features=variant_dropped_features, identifier_key=artifact_index
                )

                variant = config.get("variants", [{}])[0] if config.get("variants") else {}

                # probs = torch.softmax(logits, dim=1)
                # operational_set_features["malicious_prob"] = probs[:, 1]

                # Save the full DataFrame which now includes both 32-dim embeddings and 2-class logits
                # Create a clean copy without attrs (which may contain numpy arrays that can't be serialized to parquet)
                if operational_set_features is None:
                    print(f"No operational set features found for {date_str}_{curr_eval.get('name')}")
                    continue

                operational_set_features_clean = operational_set_features.copy()
                # Clear attrs if present to avoid serialization issues with numpy arrays
                if hasattr(operational_set_features_clean, 'attrs'):
                    operational_set_features_clean.attrs = {}
                operational_set_features_clean.to_parquet(output_dir / f"full_eval_{date_str}_{curr_eval.get('name')}_predictions.parquet", index=False)
                
                # Save embeddings (always enabled for --full-eval)
                embeddings_payload = getattr(operational_set_features, 'attrs', {}).get('embeddings') if hasattr(operational_set_features, 'attrs') else None
                if embeddings_payload:
                    embeddings_df = pd.DataFrame({artifact_index: repo_names_list})
                    
                    column_map = {
                        "post_fusion_embeddings": "fused_embedding",
                        "gnn_embeddings": "graph_embedding",
                        "nlp_embeddings": "nlp_embedding",
                        "statistical_embeddings": "statistical_embedding",
                        "file_embeddings": "file_embedding"
                    }
                    for key, column_name in column_map.items():
                        modality_array = embeddings_payload.get(key)
                        if modality_array is not None:
                            embeddings_df[column_name] = [row.tolist() for row in modality_array]
                    
                    embeddings_path = output_dir / f"full_eval_{date_str}_{curr_eval.get('name')}_embeddings.parquet"
                    embeddings_df.to_parquet(embeddings_path, index=False)
                    print(f"Saved full eval embeddings to: {embeddings_path}")

            current_date = end_date_for_day


    # if args.validations:
    #     update_proc_title("Content Validation")
    #     cache_dir = Path(config.get("output_dir")) / "content_cache"
    #     cache_dir.mkdir(parents=True, exist_ok=True)
    #     validators = {"bert": ValidationBERT, "llm": ValidationLLM}
    #     for validation in config.get("validations"):
    #         if args.full_eval:
    #             if not args.start_date or not args.end_date:
    #                 print("Please provide both --start_date and --end_date for full eval")
    #                 sys.exit(1)
                
    #             start_date = pd.to_datetime(args.start_date)
    #             end_date = pd.to_datetime(args.end_date)
                
    #             current_date = start_date
    #             client = Client('localhost', port=29000, connect_timeout=10, send_receive_timeout=30)
    #             cclient = clickhouse_connect.get_client(host=__import__("os").getenv("CLICKHOUSE_HOST", "localhost"), port=int(__import__("os").getenv("CLICKHOUSE_PORT", "28123")), username=__import__("os").getenv("CLICKHOUSE_USER", "default"), password=__import__("os").getenv("CLICKHOUSE_PASSWORD", ""))
    #             cached = {}
                
    #             # Initialize set to track already processed repositories when using --diff
    #             processed_repos = set() if args.diff else None

    #             while current_date <= end_date:
    #                 date_str = current_date.strftime('%Y-%m-%d')
    #                 print(f"Collecting repository names for date: {date_str}")
            
    #                 for curr_eval in config.get('evals', []):
    #                     # validator.exp_name = curr_eval.get("name", "default") + "_" + validation.get("id", "default")
    #                     validator = validators[validation.get("type")](config, validation, curr_eval.get("name", "default"))

    #                     #full_df_validation_output = validator.output_dir / validation.get("id", "default")
    #                     #full_df_validation_output.mkdir(parents=True, exist_ok=True)

    #                     # output_file = output_dir / "probes" / date_str / curr_eval.get("name")# / "status_codes.csv"
    #                     # # create dir
    #                     # output_file.mkdir(parents=True, exist_ok=True)
    #                     # output_file = output_file / "status_codes.csv"
    #                     # fhandle = output_file.open('a') if output_file.exists() else output_file.open('w')
    #                     end_date_for_day = current_date + pd.Timedelta(days=1)
                        
    #                     # Check if the prediction file exists
    #                     prediction_file = output_dir / f"full_eval_{date_str}_{curr_eval.get('name')}_predictions.parquet"
    #                     if not prediction_file.exists():
    #                         print(f"Warning: Prediction file {prediction_file} does not exist, skipping {date_str}")
    #                         continue
                            
    #                     operational_set_features = pd.read_parquet(prediction_file)

    #                     # Filter out already processed repos when using --diff
    #                     if args.diff and processed_repos is not None:
    #                         new_repos = operational_set_features[
    #                             (~operational_set_features["repo_name"].isin(cached.keys())) &
    #                             (~operational_set_features["repo_name"].isin(processed_repos))
    #                         ]
    #                     else:
    #                         new_repos = operational_set_features[~operational_set_features["repo_name"].isin(cached.keys())]
    #                     print(f"  Found {len(new_repos)} new repositories for {date_str}")


    #                     top_repos = get_contents(new_repos["repo_name"].tolist(), config, dataset_id=current_date.strftime('%Y%m%d'))
                        
    #                     other_repos = top_repos[top_repos["status_code"] != 200]
    #                     top_repos = top_repos[top_repos["status_code"] == 200]

    #                     print("number of repos with -1", len(top_repos[top_repos["status_code"] == -1]))

    #                     # Use batch validation with 256 batch size
    #                     repo_names = top_repos["repo_name"].tolist()
    #                     readme_contents = top_repos["readme"].tolist()
    #                     validation_results = validator.validate_batch(repo_names, readme_contents, batch_size=256)
    #                     validation_results = pd.DataFrame(validation_results)
    #                     top_repos = pd.concat((top_repos.reset_index(drop=True), validation_results), axis=1)

    #                     # Concatenate disjoint sets; shared columns will be preserved/aligned
    #                     merged_repos = pd.concat([top_repos, other_repos], ignore_index=True, sort=False)
                        
    #                     # Clean string columns for Parquet compatibility
    #                     for col in top_repos.columns:
    #                        if top_repos[col].dtype == 'object':
    #                            top_repos[col] = top_repos[col].astype(str)
                        
    #                     print("Saving to ", full_df_validation_output / (date_str + "_validations.parquet"))
    #                     merged_repos.to_parquet(full_df_validation_output / (date_str + "_validations.parquet"), index=False)
                        
    #                     # Add processed repositories to the set when using --diff
    #                     if args.diff and processed_repos is not None:
    #                        processed_repos.update(merged_repos["repo_name"].tolist())

    #                 current_date = current_date + pd.Timedelta(days=1)

    #         else:
    #             for eval_config in config.get('evals', []):
    #                 validator = validators[validation.get("type")](config, validation, eval_config.get("name"))
    #                 malicious_id = eval_config.get('malicious')
    #                 benign_id = eval_config.get('benign')
    #                 class_obj = eval_config.get('class_obj', 'repo')
    #                 event_data = eval_config.get('event_data', True)

    #                 full_df_output = output_dir / "validations" / eval_config.get("name", "default")
    #                 full_df_output.mkdir(parents=True, exist_ok=True)
    #                 full_df_output_file = full_df_output / "full_df.parquet"

    #                 full_df_validation_output = full_df_output / validation.get("id", "default")
    #                 full_df_validation_output.mkdir(parents=True, exist_ok=True)
    #                 print("VALIDSTION GET STUFKLJF")
    #                 if full_df_output_file.exists():
    #                     print(f"Loading cached full_df from {full_df_output_file}")
    #                     full_df = pd.read_parquet(full_df_output_file)
    #                 else:
    #                     print("No cache found, building full_df from scratch...")
    #                     report, report_data = get_report_data(config, malicious_id)
    #                     repo_names = report_data.get('repo_name', [])
    #                     malicious_df = pd.DataFrame({"repo_name": list(repo_names)})
    #                     malicious_df["readme"] = get_contents(malicious_df["repo_name"].tolist(), config, dataset_id=malicious_id)["readme"]

    #                     report, report_data = get_report_data(config, benign_id)
    #                     repo_names = report_data.get('repo_name', [])
                        
    #                     benign_df = pd.DataFrame({"repo_name": list(repo_names)})#.iloc[:10000]
    #                     benign_df["readme"] = get_contents(benign_df["repo_name"].tolist(), config, dataset_id=benign_id)["readme"]
    #                     benign_df["label"] = False
    #                     malicious_df["label"] = True

    #                     full_df = pd.concat([malicious_df, benign_df], ignore_index=True)
    #                     full_df = full_df.drop_duplicates(subset=['repo_name'])
    #                     cache_dir = Path(config.get("output_dir")) / "content_cache"


    #                     full_df = full_df[full_df["readme"].notna()]
    #                     full_df = full_df.reset_index(drop=True)

    #                     full_df.to_parquet(full_df_output_file, index=False)

                    
    #                 train_idx, test_idx = train_test_split(full_df.index, test_size=0.2, random_state=42)

    #                 max_malicious_samples = validation.get('max_malicious_samples', -1)
    #                 if max_malicious_samples > 0:
    #                     # Identify train and test indices
    #                     train_labels = full_df.loc[train_idx, 'label']
    #                     test_labels = full_df.loc[test_idx, 'label']

    #                     # Split train into malicious and benign
    #                     train_malicious_idx = train_idx[train_labels == True]
    #                     train_benign_idx = train_idx[train_labels == False]

    #                     # Sample malicious in train if needed
    #                     if len(train_malicious_idx) > max_malicious_samples:
    #                         train_malicious_idx = np.random.RandomState(42).choice(
    #                             train_malicious_idx, size=max_malicious_samples, replace=False
    #                         )

    #                     # Combine new train indices
    #                     new_train_idx = np.concatenate([train_malicious_idx, train_benign_idx])
    #                     # Keep test set unchanged
    #                     # Reindex train/test for downstream code
    #                     train_idx = np.sort(new_train_idx)
    #                     test_idx = np.sort(test_idx)


    #                 if validator.trainable:
    #                     print(f"Training validator {validation.get('id', 'default')} on {len(train_idx)} samples")
    #                     preds = validator.train(full_df, train_idx, test_idx)
    #                     preds = pd.concat((full_df, preds), axis=1)
    #                     # Save predictions to CSV
    #                     preds_output = full_df_validation_output / "predictions.jsonl"
    #                     preds.to_json(preds_output, index=False, lines=True, orient="records")



    
    if args.pretrain:
        print("Running pretraining mode...")
        
        if not args.start_date or not args.end_date:
            print("Please provide both --start_date and --end_date for pretraining")
            sys.exit(1)
        
        start_date = pd.to_datetime(args.start_date)
        end_date = pd.to_datetime(args.end_date)
        
        # Collect repository names from daily data
        repo_names = []
        current_date = start_date
        client = Client('localhost', port=29000, connect_timeout=10, send_receive_timeout=30)
        cclient = clickhouse_connect.get_client(host=__import__("os").getenv("CLICKHOUSE_HOST", "localhost"), port=int(__import__("os").getenv("CLICKHOUSE_PORT", "28123")), username=__import__("os").getenv("CLICKHOUSE_USER", "default"), password=__import__("os").getenv("CLICKHOUSE_PASSWORD", ""))
        
        while current_date <= end_date:
            date_str = current_date.strftime('%Y-%m-%d')
            print(f"Collecting repository names for date: {date_str}")
            end_date_for_day = current_date + pd.Timedelta(days=1)
            
            try:
                results = get_github_repos_by_day(date_str, end_date_for_day.strftime('%Y-%m-%d'), client, num_rows=100_000)
                if 'repo_name' in results.columns:
                    daily_repo_names = results['repo_name'].tolist()
                    repo_names.extend(daily_repo_names)
                    print(f"  Found {len(daily_repo_names)} repositories for {date_str}")
                else:
                    print(f"  Warning: No repo_name column found for {date_str}")
            except Exception as e:
                print(f"  Warning: Could not load data for {date_str}: {e}")
            
            current_date = end_date_for_day
        
        # Remove duplicates
        repo_names = list(set(repo_names))
        
        if not repo_names:
            print("ERROR: No repository names found for pretraining")
            return
        
        print(f"Starting pretraining with {len(repo_names)} unique repository names collected from {args.start_date} to {args.end_date}")
        
        # Run pretraining
        pretrained_model, tokenizer, stats = pretrain(config, repo_names)
        
        print("Pretraining completed successfully!")
        print(f"Training stats: {stats}")

    if args.virustotal:
        print("Running VirusTotal analysis...")
        update_proc_title("VirusTotal Analysis")
        dataset_configs = config.get("datasets", [])
        if not dataset_configs:
            raise ValueError("No datasets configured for VirusTotal analysis")

        vt_output_root = Path(config.get("output_dir")) / "virustotal"
        vt_output_root.mkdir(parents=True, exist_ok=True)
        for dataset in dataset_configs:
            dataset_id = str(dataset.get("id", dataset.get("name", "dataset"))).replace("/", "_")
            report_path = dataset.get("report_path")
            if not report_path:
                raise ValueError(f"Dataset {dataset_id} missing report_path for VirusTotal processing")
            report_path_obj = Path(report_path)
            if not report_path_obj.exists():
                raise FileNotFoundError(f"Dataset {dataset_id} report path not found: {report_path}")

            dataset_vt_dir = vt_output_root / dataset_id
            run_virustotal_analysis(
                ground_truth_dir=report_path_obj.parent,
                vt_dir=dataset_vt_dir,
                report_id=dataset_id
            )

    if args.wayback:
        print("Running Wayback Machine analysis...")
        update_proc_title("Wayback Machine Analysis")
        
        wayback_api = WaybackMachineAPI()
        output_dir = Path(config.get("output_dir")) / "wayback"
        output_dir.mkdir(parents=True, exist_ok=True)
        processed_dataset_ids = set()
        
        dataset_configs = config.get("datasets", [])
        if dataset_configs:
            print("Processing configured datasets (Wayback)...")
            for dataset in dataset_configs:
                dataset_id_raw = dataset.get("id")
                dataset_name = dataset.get("name", dataset_id_raw)
                report_path = dataset.get("report_path")
                if not report_path:
                    raise ValueError(f"Dataset {dataset_name} missing report_path for Wayback processing")
                
                dataset_id = str(dataset_id_raw if dataset_id_raw is not None else dataset_name)
                dataset_slug = dataset_id.replace("/", "_")
                report_path_obj = Path(report_path)
                if not report_path_obj.exists():
                    raise FileNotFoundError(f"Dataset {dataset_name} report path not found: {report_path}")
                
                print(f"Processing wayback for dataset {dataset_name} (id={dataset_id}) using {report_path}")
                output_file = output_dir / f"wayback_{dataset_slug}.jsonl"
                wayback_api.process_repos_from_file(str(report_path_obj), output_file, num_workers=4)
                processed_dataset_ids.add(dataset_id)
        
        # Process repos from eval datasets if --evals is set
        if args.evals:
            print("Processing wayback for eval datasets...")
            for eval_config in config.get('evals', []):
                eval_name = eval_config.get('name', 'default')
                print(f"Processing wayback for eval: {eval_name}")
                
                malicious_id = eval_config.get('malicious')
                benign_raw = eval_config.get('benign')
                
                # Normalize benign to a list (handle both single values and arrays)
                if benign_raw is None:
                    benign_ids = []
                elif isinstance(benign_raw, list):
                    benign_ids = benign_raw
                else:
                    benign_ids = [benign_raw]
                
                # Get repo names from malicious and benign datasets
                repo_names = set()
                
                if malicious_id:
                    try:
                        malicious_df = get_df(config, malicious_id, eval_config.get('class_obj', 'repo'), 
                                             eval_config.get('event_data', True))
                        repo_names.update(malicious_df['repo_name'].tolist())
                        print(f"  Added {len(malicious_df)} repos from malicious dataset {malicious_id}")
                    except Exception as e:
                        print(f"  Warning: Could not load malicious dataset {malicious_id}: {e}")
                
                if benign_ids:
                    for benign_id in benign_ids:
                        try:
                            benign_df = get_df(config, benign_id, eval_config.get('class_obj', 'repo'), 
                                             eval_config.get('event_data', True))
                            repo_names.update(benign_df['repo_name'].tolist())
                            print(f"  Added {len(benign_df)} repos from benign dataset {benign_id}")
                        except Exception as e:
                            print(f"  Warning: Could not load benign dataset {benign_id}: {e}")
                
                if repo_names:
                    output_file = output_dir / f"wayback_{eval_name}.jsonl"
                    print(f"  Processing {len(repo_names)} unique repos for eval {eval_name}")
                    wayback_api.process_repos_from_list(list(repo_names), output_file, num_workers=4)
                else:
                    print(f"  No repos found for eval {eval_name}")
        
        # Process repos from daily results if --full-eval is set
        if args.full_eval:
            print("Processing wayback for full eval datasets...")
            if not args.start_date or not args.end_date:
                print("Please provide both --start_date and --end_date for full eval wayback processing")
            else:
                start_date = pd.to_datetime(args.start_date)
                end_date = pd.to_datetime(args.end_date)
                current_date = start_date
                client = Client('localhost', port=29000, connect_timeout=10, send_receive_timeout=30)
                
                while current_date <= end_date:
                    date_str = current_date.strftime('%Y-%m-%d')
                    print(f"Processing wayback for date: {date_str}")
                    
                    try:
                        end_date_for_day = current_date + pd.Timedelta(days=1)
                        results = get_github_repos_by_day(date_str, end_date_for_day.strftime('%Y-%m-%d'), client, num_rows=None)
                        
                        if 'repo_name' in results.columns and len(results) > 0:
                            repo_names = results['repo_name'].unique().tolist()
                            output_file = output_dir / f"wayback_full_eval_{date_str}.jsonl"
                            print(f"  Processing {len(repo_names)} repos for {date_str}")
                            wayback_api.process_repos_from_list(repo_names, output_file, num_workers=4)
                        else:
                            print(f"  No repos found for {date_str}")
                    except Exception as e:
                        print(f"  Error processing {date_str}: {e}")
                    
                    current_date = current_date + pd.Timedelta(days=1)
        
    if args.url_extract:
        print("Running URL extraction from full_eval results...")
        update_proc_title("URL Extraction")
        
        url_pattern = re.compile(
            r'https?://[^\s\)\]\>\"\'\`]+',
            re.IGNORECASE
        )
        
        def extract_urls_from_text(text):
            """Extract all URLs from text content."""
            if pd.isna(text) or not isinstance(text, str):
                return []
            return url_pattern.findall(text)
        
        def probe_url(url, timeout=10):
            """
            Probe a URL to check if it exists, get MIME type, and SHA256 hash.
            
            Returns:
                dict with keys: is_404, mime_type, sha256_hash, status_code, error
            """
            result = {
                'is_404': None,
                'mime_type': None,
                'sha256_hash': None,
                'status_code': None,
                'error': None
            }
            
            try:
                # Use a reasonable user agent to avoid being blocked
                headers = {'User-Agent': 'Mozilla/5.0 (compatible; URL-Probe/1.0)'}
                response = requests.get(url, timeout=timeout, allow_redirects=True, stream=True, headers=headers)
                result['status_code'] = response.status_code
                result['is_404'] = (response.status_code == 404)
                
                # Get MIME type from Content-Type header
                content_type = response.headers.get('Content-Type', '')
                if content_type:
                    # Extract MIME type (remove charset and other parameters)
                    result['mime_type'] = content_type.split(';')[0].strip()
                
                # Calculate SHA256 hash of the content
                if response.status_code == 200 and not result['is_404']:
                    sha256 = hashlib.sha256()
                    # Stream the content to avoid loading large files into memory
                    # Limit to first 100MB to avoid excessive memory usage
                    max_size = 100 * 1024 * 1024  # 100MB
                    bytes_read = 0
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            bytes_read += len(chunk)
                            if bytes_read > max_size:
                                # Truncate if too large
                                break
                            sha256.update(chunk)
                    result['sha256_hash'] = sha256.hexdigest()
                
            except requests.exceptions.Timeout:
                result['error'] = 'timeout'
            except requests.exceptions.ConnectionError:
                result['error'] = 'connection_error'
            except requests.exceptions.RequestException as e:
                result['error'] = f'request_error: {str(e)}'
            except Exception as e:
                result['error'] = f'unexpected_error: {str(e)}'
            
            return result
        
        # Filter evals by tags if --tags is provided
        evals_to_run = filter_evals_by_tags(config.get('evals', []), args.tags)
        eval_names = set()
        if args.tags:
            print(f"Filtering evals by tags: {args.tags}")
            print(f"Found {len(evals_to_run)} evals matching tags (out of {len(config.get('evals', []))} total)")
            eval_names = {eval_config.get('name') for eval_config in evals_to_run if eval_config.get('name')}
            print(f"Eval names to process: {eval_names}")
        
        # Find all full_eval prediction parquet files
        full_eval_pattern = str(output_dir / "full_eval_*_*_predictions.parquet")
        full_eval_files = glob.glob(full_eval_pattern)
        
        if not full_eval_files:
            print(f"No full_eval prediction files found matching pattern: {full_eval_pattern}")
            return
        
        print(f"Found {len(full_eval_files)} full_eval prediction files")
        
        # Filter by eval names (from tags) if provided
        if eval_names:
            filtered_files = []
            for file_path in full_eval_files:
                # Extract eval name from filename: full_eval_YYYY-MM-DD_{eval_name}_predictions.parquet
                filename = Path(file_path).name
                # Match pattern: full_eval_DATE_EVALNAME_predictions.parquet
                match = re.search(r'full_eval_\d{4}-\d{2}-\d{2}_(.+?)_predictions\.parquet', filename)
                if match:
                    file_eval_name = match.group(1)
                    if file_eval_name in eval_names:
                        filtered_files.append(file_path)
            full_eval_files = filtered_files
            print(f"Filtered to {len(full_eval_files)} files matching eval names from tags")
        
        # Filter by date range if provided
        if args.start_date and args.end_date:
            start_date = pd.to_datetime(args.start_date)
            end_date = pd.to_datetime(args.end_date)
            filtered_files = []
            for file_path in full_eval_files:
                # Extract date from filename: full_eval_YYYY-MM-DD_*_predictions.parquet
                filename = Path(file_path).name
                try:
                    date_match = re.search(r'full_eval_(\d{4}-\d{2}-\d{2})_', filename)
                    if date_match:
                        file_date = pd.to_datetime(date_match.group(1))
                        if start_date <= file_date <= end_date:
                            filtered_files.append(file_path)
                except Exception as e:
                    print(f"Warning: Could not parse date from {filename}: {e}")
            full_eval_files = filtered_files
            print(f"Filtered to {len(full_eval_files)} files in date range {args.start_date} to {args.end_date}")
        
        if not full_eval_files:
            print("No files to process after filtering")
            return
        
        # Load full_eval prediction files and rank by prediction probability
        all_eval_dfs = []
        file_to_repos = {}
        
        for file_path in full_eval_files:
            try:
                df = pd.read_parquet(file_path)
                if 'repo_name' not in df.columns:
                    print(f"  Warning: No 'repo_name' column in {Path(file_path).name}")
                    continue
                
                # Check if prediction_prob_1 column exists
                if 'prediction_prob_1' not in df.columns:
                    print(f"  Warning: No 'prediction_prob_1' column in {Path(file_path).name}, skipping ranking")
                    # Fall back to using all repos if no prediction column
                    repo_names = df['repo_name'].dropna().unique().tolist()
                    file_to_repos[file_path] = repo_names
                    continue
                
                # Rank by prediction_prob_1 (descending)
                df = df.drop_duplicates(subset=['repo_name']).reset_index(drop=True)
                df['rank'] = df['prediction_prob_1'].rank(ascending=False, method='first').astype(int)
                
                # Keep only top 10,000
                df_top = df.nlargest(10000, 'prediction_prob_1').copy()
                all_eval_dfs.append(df_top)
                
                repo_names = df_top['repo_name'].dropna().unique().tolist()
                file_to_repos[file_path] = repo_names
                print(f"  Loaded {len(repo_names)} repos (top 10k) from {Path(file_path).name}")
                
            except Exception as e:
                print(f"  Error reading {file_path}: {e}")
        
        if not all_eval_dfs:
            print("No repository data found in full_eval files")
            return
        
        # Combine all DataFrames and get unique repo names
        combined_eval_df = pd.concat(all_eval_dfs, ignore_index=True)
        all_repo_names = set(combined_eval_df['repo_name'].dropna().unique())
        
        print(f"Total unique repositories (top 10k per file): {len(all_repo_names)}")
        
        # Store combined_eval_df for later use in URL results
        ranking_data = combined_eval_df[['repo_name', 'prediction_prob_1', 'rank']].drop_duplicates(subset=['repo_name']).copy() if 'prediction_prob_1' in combined_eval_df.columns else None
        
        # Construct cache key (dataset_id) - use just the date if provided
        if args.start_date:
            dataset_id = args.start_date
        else:
            # Fallback to constructed key if no date provided
            cache_key_parts = ["url_extract"]
            if eval_names:
                # Sort eval names for consistent cache key
                sorted_eval_names = sorted(eval_names)
                eval_names_str = "_".join(sorted_eval_names)
                cache_key_parts.append(eval_names_str)
            if args.start_date and args.end_date:
                cache_key_parts.append(f"{args.start_date}_{args.end_date}")
            dataset_id = "_".join(cache_key_parts)
        
        # Get repository content (readme and other files)
        print(f"Fetching repository content (using cache key: {dataset_id})...")
        repo_names_list = list(all_repo_names)
        contents_df = get_contents(repo_names_list, config, dataset_id=dataset_id)
        
        # Filter to only successful fetches
        contents_df = contents_df[contents_df["status_code"] == 200].copy()
        print(f"Successfully fetched content for {len(contents_df)} repositories")
        
        # Extract URLs from readme content
        print("Extracting URLs from repository content...")
        url_results = []
        
        for _, row in contents_df.iterrows():
            repo_name = row['repo_name']
            readme = row.get('readme', '')
            
            urls = extract_urls_from_text(readme)
            
            for url in urls:
                url_results.append({
                    'repo_name': repo_name,
                    'url': url,
                    'source': 'readme'
                })
        
        # Drop duplicate URLs before probing to avoid redundant requests
        if url_results:
            url_df_temp = pd.DataFrame(url_results)
            print(f"Extracted {len(url_df_temp)} URLs (before deduplication)")
            # Keep first occurrence of each URL, but track all repo_name associations
            url_df_temp = url_df_temp.drop_duplicates(subset=['url'], keep='first')
            print(f"After dropping duplicates: {len(url_df_temp)} unique URLs")
            
            # Probe each unique URL to get status, MIME type, and SHA256 hash
            print(f"Probing {len(url_df_temp)} unique URLs using 16 parallel threads...")
            from tqdm import tqdm
            
            # Create a mapping of URL to probe results
            url_probe_results = {}
            unique_urls = url_df_temp['url'].tolist()
            
            # Use ThreadPoolExecutor for parallel URL probing
            with ThreadPoolExecutor(max_workers=16) as executor:
                # Submit all tasks
                future_to_url = {executor.submit(probe_url, url): url for url in unique_urls}
                
                # Process completed tasks with progress bar
                for future in tqdm(as_completed(future_to_url), total=len(unique_urls), desc="Probing URLs"):
                    url = future_to_url[future]
                    try:
                        probe_result = future.result()
                        url_probe_results[url] = {
                            'is_404': probe_result['is_404'],
                            'mime_type': probe_result['mime_type'],
                            'sha256_hash': probe_result['sha256_hash'],
                            'url_status_code': probe_result['status_code'],
                            'url_error': probe_result['error']
                        }
                    except Exception as e:
                        # Handle any exceptions from probing
                        url_probe_results[url] = {
                            'is_404': None,
                            'mime_type': None,
                            'sha256_hash': None,
                            'url_status_code': None,
                            'url_error': f'exception: {str(e)}'
                        }
            
            # Apply probe results to all URL entries (including duplicates)
            for url_result in url_results:
                url = url_result['url']
                if url in url_probe_results:
                    probe_data = url_probe_results[url]
                    url_result['is_404'] = probe_data['is_404']
                    url_result['mime_type'] = probe_data['mime_type']
                    url_result['sha256_hash'] = probe_data['sha256_hash']
                    url_result['url_status_code'] = probe_data['url_status_code']
                    url_result['url_error'] = probe_data['url_error']
        
        if url_results:
            url_df = pd.DataFrame(url_results)
            
            # Merge ranking information if available
            if ranking_data is not None:
                url_df = url_df.merge(ranking_data, on='repo_name', how='left')
            
            # Save results
            url_output_dir = output_dir / "url_extraction"
            url_output_dir.mkdir(parents=True, exist_ok=True)
            
            # Save per-file URL extraction results
            for file_path, repo_names in file_to_repos.items():
                file_df = url_df[url_df['repo_name'].isin(repo_names)].copy()
                if len(file_df) > 0:
                    output_filename = Path(file_path).stem.replace('_predictions', '_urls') + '.parquet'
                    output_path = url_output_dir / output_filename
                    file_df.to_parquet(output_path, index=False)
                    print(f"  Saved {len(file_df)} URLs from {len(file_df['repo_name'].unique())} repos to {output_path}")
            
            # Save combined results
            combined_output = url_output_dir / "all_extracted_urls.parquet"
            url_df.to_parquet(combined_output, index=False)
            print(f"Saved {len(url_df)} total URLs from {len(url_df['repo_name'].unique())} repositories to {combined_output}")
            
            # Save summary statistics
            summary = {
                'total_repos_processed': len(contents_df),
                'total_repos_with_urls': len(url_df['repo_name'].unique()),
                'total_urls_extracted': len(url_df),
                'unique_urls': len(url_df['url'].unique()),
                'repos_per_file': {Path(f).name: len(repos) for f, repos in file_to_repos.items()}
            }
            summary_path = url_output_dir / "extraction_summary.json"
            with open(summary_path, 'w') as f:
                json.dump(summary, f, indent=2)
            print(f"Saved extraction summary to {summary_path}")
        else:
            print("No URLs extracted from repository content")


print(0)
if __name__ == "__main__":
    main()


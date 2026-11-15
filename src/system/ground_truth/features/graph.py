import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from tqdm import tqdm
from model.models.GNNModel import HeteroSAGE
from transformers import AutoModel, AutoTokenizer
from typing import List
import warnings

# Ch3ater2/siluro3

# Global cache for model and tokenizer to avoid reloading
_modernbert_model = None
_modernbert_tokenizer = None


def extract_repo_owner(repo_name: str) -> str:
    """
    Extract the owner username from a repo name in 'owner/repo' format.
    
    Args:
        repo_name: Repository name, typically in 'owner/repo' format
        
    Returns:
        Owner username if '/' exists, otherwise returns the repo_name itself
    """
    if not repo_name:
        return repo_name
    
    parts = repo_name.split('/', 1)
    if len(parts) > 1:
        return parts[0]
    return repo_name


def get_modernbert_embeddings(texts: List[str], batch_size: int = 32) -> torch.Tensor:
    """
    Generate ModernBERT embeddings for a list of texts.
    
    Args:
        texts: List of text strings to embed
        batch_size: Batch size for processing (default: 32)
        
    Returns:
        Tensor of shape [len(texts), 768] containing embeddings
    """
    global _modernbert_model, _modernbert_tokenizer
    
    if not texts:
        return torch.empty((0, 768), dtype=torch.float32)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model and tokenizer (cached globally)
    if _modernbert_model is None or _modernbert_tokenizer is None:
        try:
            model_name = 'answerdotai/ModernBERT-base'
            print(f"Loading ModernBERT model: {model_name}")
            _modernbert_tokenizer = AutoTokenizer.from_pretrained(model_name)
            _modernbert_model = AutoModel.from_pretrained(model_name)
            _modernbert_model = _modernbert_model.to(device)
            _modernbert_model.eval()
            print(f"ModernBERT model loaded successfully on {device}")
        except Exception as e:
            warnings.warn(f"Failed to load ModernBERT model: {e}. Falling back to ones tensor.")
            return torch.ones((len(texts), 768), dtype=torch.float32)
    
    # Pre-allocate output tensor on device to avoid CPU-GPU transfers
    num_texts = len(texts)
    embedding_dim = 768
    result = torch.empty((num_texts, embedding_dim), dtype=torch.float32, device=device)
    
    with torch.inference_mode():
        for i in tqdm(range(0, len(texts), batch_size), desc="Generating embeddings"):
            batch_texts = texts[i:i + batch_size]
            batch_end = min(i + batch_size, num_texts)
            actual_batch_size = batch_end - i
            
            # Tokenize
            encoded = _modernbert_tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors='pt'
            )
            encoded = {k: v.to(device, non_blocking=True) for k, v in encoded.items()}
            
            # Get embeddings with autocast for mixed precision
            with torch.cuda.amp.autocast():
                outputs = _modernbert_model(**encoded)
                
                # Optimized mean pooling over token embeddings (excluding padding tokens)
                attention_mask = encoded['attention_mask'].float()  # Convert once
                token_embeddings = outputs.last_hidden_state
                
                # More efficient mean pooling: use bmm or direct multiplication
                # Sum embeddings weighted by attention mask
                sum_embeddings = (token_embeddings * attention_mask.unsqueeze(-1)).sum(dim=1)
                sum_mask = attention_mask.sum(dim=1, keepdim=True).clamp(min=1e-9)
                embeddings = sum_embeddings / sum_mask
            
            # Write directly to pre-allocated tensor
            result[i:batch_end] = embeddings[:actual_batch_size]
    
    # Move to CPU only once at the end
    return result.cpu()


def compute_edge_features(relationship_df: pd.DataFrame, repo_first_seen: dict, actor_first_seen: dict) -> dict:
    """
    Compute edge features for each edge type.
    
    Args:
        relationship_df: DataFrame with columns: actor_login, repo_name, type, created_at
        repo_first_seen: Dictionary mapping repo_name to first_seen datetime
        actor_first_seen: Dictionary mapping actor_login to first_seen datetime
        
    Returns:
        Dictionary mapping edge types to feature tensors of shape [num_edges, 2]
        Features are: [time_since_repo_creation_days, time_since_actor_creation_days]
    """
    edge_features = {}
    
    if 'created_at' not in relationship_df.columns or len(relationship_df) == 0:
        return edge_features
    
    # Ensure created_at is datetime
    relationship_df = relationship_df.copy()
    relationship_df['created_at'] = pd.to_datetime(relationship_df['created_at'])
    
    # Group by edge type
    for edge_type, group in relationship_df.groupby('type'):
        features_list = []
        
        for _, row in group.iterrows():
            event_time = row['created_at']
            repo_name = row['repo_name']
            actor_login = row['actor_login']
            
            # Calculate time since repo creation (in days)
            repo_first = repo_first_seen.get(repo_name)
            if repo_first is not None:
                time_since_repo = (event_time - repo_first).total_seconds() / 86400.0  # Convert to days
            else:
                # If no first_seen, use 0 (event is the first seen)
                time_since_repo = 0.0
            
            # Calculate time since actor creation (in days)
            actor_first = actor_first_seen.get(actor_login)
            if actor_first is not None:
                time_since_actor = (event_time - actor_first).total_seconds() / 86400.0  # Convert to days
            else:
                # If no first_seen, use 0 (event is the first seen)
                time_since_actor = 0.0
            
            # Ensure non-negative (shouldn't happen, but handle gracefully)
            time_since_repo = max(0.0, time_since_repo)
            time_since_actor = max(0.0, time_since_actor)
            
            features_list.append([time_since_repo, time_since_actor])
        
        if features_list:
            # Create tensor for this edge type
            edge_features[edge_type] = torch.tensor(features_list, dtype=torch.float32)
    
    return edge_features


def get_graph_dataframe(relationship_df: pd.DataFrame, ground_truth_repos, config: dict = None, 
                        repo_first_seen: dict = None, actor_first_seen: dict = None, use_modernbert_node_features: bool = False) -> HeteroData:
    # Check if edge features are enabled to determine if we need created_at
    use_edge_features = False
    if config is not None:
        multimodal_config = config.get('multimodal', {})
        use_edge_features = multimodal_config.get('use_edge_features', False)
    
    # Keep only what we use and drop rows with missing keys
    # Include created_at if edge features are enabled
    columns_needed = ['actor_login', 'repo_name', 'type']
    if use_edge_features and 'created_at' in relationship_df.columns:
        columns_needed.append('created_at')
    
    rel = relationship_df[columns_needed].dropna(subset=['actor_login', 'repo_name', 'type'])

    # Ensure all ground_truth_repos are included in repo list (even if isolated)
    # Start with ground_truth_repos in order, then add any additional repos from relationships
    ground_truth_repos_set = set(ground_truth_repos)
    repos_from_relationships = set(rel['repo_name'].unique())
    additional_repos = sorted(repos_from_relationships - ground_truth_repos_set)
    all_repos = list(ground_truth_repos) + additional_repos
    
    # Create mapping from repo names to indices
    repo_to_idx = {repo: idx for idx, repo in enumerate(all_repos)}
    
    # Map relationship repos to their indices
    repo_codes = rel['repo_name'].map(repo_to_idx).values
    repo_uniques = pd.Index(all_repos, dtype=object)

    # Factorize actors and types (repos already handled above)
    actor_codes, actor_uniques = pd.factorize(rel['actor_login'], sort=False)
    type_codes,  type_uniques  = pd.factorize(rel['type'],       sort=False)

    # Build the hetero graph shell
    data = HeteroData()
    data['actor'].num_nodes = len(actor_uniques)
    data['repo'].num_nodes  = len(repo_uniques)

    print(f"Creating graph with {len(actor_uniques)} actors and {len(repo_uniques)} repos")

    # --- Fast grouping by type without Pandas groupby ---
    # Sort once by type code, then slice contiguous segments (cache-friendly)
    order = np.argsort(type_codes, kind='stable')
    t_sorted = type_codes[order]

    # Find segment boundaries where type changes
    # Example: [0,0,0,1,1,2] -> bounds at indices [0,3,5,6]
    change = np.empty_like(t_sorted, dtype=bool)
    change[0] = True
    change[1:] = t_sorted[1:] != t_sorted[:-1]
    bounds = np.flatnonzero(change)
    # Add the end sentinel
    bounds = np.r_[bounds, len(order)]

    edge_type_counts = {}
    
    # Store edge data for feature computation (if needed)
    edge_data_by_type = {}  # Maps edge type to list of (actor_idx, repo_idx, original_row_idx)

    # Reuse arrays to avoid Pandas indirection
    actor_codes_np = np.asarray(actor_codes, dtype=np.int64)
    repo_codes_np  = np.asarray(repo_codes,  dtype=np.int64)

    for i in range(len(bounds) - 1):
        start = bounds[i]
        end   = bounds[i + 1]
        idx   = order[start:end]                # rows belonging to this edge type
        tcode = t_sorted[start]                 # the type code for this segment
        etype = type_uniques[tcode]             # original type string

        if idx.size == 0:
            continue

        src = actor_codes_np[idx]
        dst = repo_codes_np[idx]

        # Build edge_index as int64 without extra copies
        eidx = torch.from_numpy(np.vstack((src, dst)))

        # forward: actor -> repo
        data[('actor', etype, 'repo')].edge_index = eidx
        edge_type_counts[('actor', etype, 'repo')] = idx.size
        
        # Store edge data for feature computation
        edge_data_by_type[etype] = {
            'indices': idx,  # Original row indices in rel dataframe
            'forward_edge_index': eidx
        }

        # reverse: repo -> actor
        data[('repo', f'rev_{etype}', 'actor')].edge_index = eidx.flip(0)
        edge_type_counts[('repo', f'rev_{etype}', 'actor')] = idx.size

    print(f"Edge type counts: {edge_type_counts}")

    # Check if ModernBERT node features are enabled in config
    if use_modernbert_node_features:
        # Generate ModernBERT embeddings for node features
        print("Generating ModernBERT embeddings for node features...")
        
        try:
            # Generate actor embeddings (using actor usernames)
            actor_names_list = actor_uniques.tolist()
            print(f"Generating embeddings for {len(actor_names_list)} actors...")
            actor_embeddings = get_modernbert_embeddings(actor_names_list)
            
            # Generate repo owner embeddings (extract owner from repo names)
            repo_owners = [extract_repo_owner(repo) for repo in repo_uniques]
            print(f"Generating embeddings for {len(repo_owners)} repo owners...")
            repo_owner_embeddings = get_modernbert_embeddings(repo_owners)
            
            # Set node features
            data['actor'].x = actor_embeddings  # Shape: [num_actors, 768]
            data['repo'].x = repo_owner_embeddings  # Shape: [num_repos, 768]
            
            print(f"Actor features shape: {data['actor'].x.shape}")
            print(f"Repo features shape: {data['repo'].x.shape}")
            
        except Exception as e:
            warnings.warn(f"Failed to generate ModernBERT embeddings: {e}. Falling back to ones tensor.")
            # Fallback to ones tensor with 768 dimensions to match expected embedding size
            data['actor'].x = torch.ones((data['actor'].num_nodes, 768), dtype=torch.float32)
            data['repo'].x = torch.ones((data['repo'].num_nodes, 768), dtype=torch.float32)
    else:
        # Use placeholder features (original behavior)
        data['actor'].x = torch.ones((data['actor'].num_nodes, 16), dtype=torch.float32)
        data['repo'].x = torch.ones((data['repo'].num_nodes, 16), dtype=torch.float32)

    # Check if edge features are enabled in config
    use_edge_features = False
    if config is not None:
        multimodal_config = config.get('multimodal', {})
        use_edge_features = multimodal_config.get('use_edge_features', False)
    
    if use_edge_features and repo_first_seen is not None and actor_first_seen is not None and 'created_at' in rel.columns:
        # Compute edge features in the same order as edges were created
        print("Computing edge features...")
        try:
            # Ensure created_at is datetime
            rel['created_at'] = pd.to_datetime(rel['created_at'])
            
            # Compute features for each edge type in the order they were created
            for etype, edge_data in edge_data_by_type.items():
                indices = edge_data['indices']  # Original row indices in rel dataframe
                num_edges = len(indices)
                
                if num_edges == 0:
                    continue
                
                features_list = []
                for orig_idx in indices:
                    row = rel.iloc[orig_idx]
                    event_time = row['created_at']
                    repo_name = row['repo_name']
                    actor_login = row['actor_login']
                    
                    # Calculate time since repo creation (in days)
                    repo_first = repo_first_seen.get(repo_name)
                    if repo_first is not None:
                        time_since_repo = (event_time - repo_first).total_seconds() / 86400.0  # Convert to days
                    else:
                        # If no first_seen, use 0 (event is the first seen)
                        time_since_repo = 0.0
                    
                    # Calculate time since actor creation (in days)
                    actor_first = actor_first_seen.get(actor_login)
                    if actor_first is not None:
                        time_since_actor = (event_time - actor_first).total_seconds() / 86400.0  # Convert to days
                    else:
                        # If no first_seen, use 0 (event is the first seen)
                        time_since_actor = 0.0
                    
                    # Ensure non-negative (shouldn't happen, but handle gracefully)
                    time_since_repo = max(0.0, time_since_repo)
                    time_since_actor = max(0.0, time_since_actor)
                    
                    features_list.append([time_since_repo, time_since_actor])
                
                if features_list:
                    features = torch.tensor(features_list, dtype=torch.float32)
                    
                    # Forward edge: actor -> repo
                    forward_edge_type = ('actor', etype, 'repo')
                    if forward_edge_type in data.edge_types:
                        data[forward_edge_type].edge_attr = features
                    
                    # Reverse edge: repo -> actor (same features, same order)
                    reverse_edge_type = ('repo', f'rev_{etype}', 'actor')
                    if reverse_edge_type in data.edge_types:
                        data[reverse_edge_type].edge_attr = features
            
            print(f"Added edge features to {len(edge_data_by_type)} edge types")
        except Exception as e:
            warnings.warn(f"Failed to compute edge features: {e}. Continuing without edge features.")
    
    # Store name ↔ id maps for later lookup (not used by PyG)
    data._actor_names = actor_uniques.tolist()
    data._repo_names  = repo_uniques.tolist()

    return data

# def get_graph_dataframe(relationship_df):
#     actors = pd.Index(relationship_df['actor_login'].unique(), name='actor_login')
#     repos  = pd.Index(relationship_df['repo_name'].unique(),  name='repo_name')
#     actor_id = pd.Series(range(len(actors)), index=actors)
#     repo_id  = pd.Series(range(len(repos)),  index=repos)

#     # 2) create hetero graph with typed edges
#     data = HeteroData()
#     data['actor'].num_nodes = len(actors)
#     data['repo'].num_nodes  = len(repos)

#     print(f"Creating graph with {len(actors)} actors and {len(repos)} repos")
#     edge_type_counts = {}

#     for etype in relationship_df['type'].unique():
#         m = (relationship_df['type'] == etype)
#         src = actor_id[relationship_df.loc[m, 'actor_login']].to_numpy()
#         dst = repo_id[relationship_df.loc[m, 'repo_name']].to_numpy()
#         if len(src) == 0: 
#             continue
#         eidx = torch.tensor(np.array([src, dst]), dtype=torch.long)

#         # forward: actor -> repo
#         data[('actor', etype, 'repo')].edge_index = eidx
#         edge_type_counts[('actor', etype, 'repo')] = len(src)
        
#         # reverse: repo -> actor (to ensure bidirectional message passing)
#         data[('repo', f'rev_{etype}', 'actor')].edge_index = eidx.flip(0)
#         edge_type_counts[('repo', f'rev_{etype}', 'actor')] = len(src)

#     print(f"Edge type counts: {edge_type_counts}")

#     # Optional node features (or leave empty and use nn.Embedding per type)
#     # Use empty tensors with 0 features to trigger embedding-based initialization
#     data['actor'].x = torch.ones((data['actor'].num_nodes, 1), dtype=torch.float32)
#     data['repo'].x  = torch.ones((data['repo'].num_nodes, 1), dtype=torch.float32)

#     # Store the mapping of repo names to indices in the data object
#     # Use a separate attribute that won't be processed by PyTorch Geometric as a feature
#     data._repo_names = repos.tolist()  # Store ordered repo names
#     data._actor_names = actors.tolist()  # Store ordered actor names for completeness
    
#     return data


def train_model(graph_features, class_obj, y=None, train_idx=None, test_idx=None, pred=False):
    """
    Train a HeteroSAGE model for graph-based classification.
    
    Args:
        graph_features: HeteroData object containing the graph
        class_obj: Target node type for classification ('repo', 'actor', 'commit')
        y: Labels (0/1 for benign/malicious)
        train_idx: Training indices
        test_idx: Test indices
        pred: Whether to return predictions instead of training
    
    Returns:
        model: Trained model or predictions depending on pred flag
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    edge_types = graph_features.metadata()[1]  # list of (src, rel, dst)
    node_types = graph_features.metadata()[0]  # list of node types
    
    # Determine target node type
    target_node_type = class_obj if class_obj in node_types else 'repo'
    
    model = HeteroSAGE(
        node_types=node_types, 
        edge_types=edge_types, 
        hidden=32, 
        out_dim=2, 
        num_layers=2,
        target_node_type=target_node_type,
        dropout=0.5
    )
    model = model.to(device)
    
    # Move graph to device
    graph_features = graph_features.to(device)
    
    # If only prediction is requested or no labels provided, return untrained model
    if pred or y is None:
        return model
    
    # Convert labels to tensor
    y_tensor = torch.tensor(y, dtype=torch.long).to(device)
    
    # Training setup
    num_epochs = 200
    learning_rate = 0.01
    patience = 20
    
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss()
    
    # Training indices
    if train_idx is not None:
        train_mask = torch.zeros(len(y_tensor), dtype=torch.bool)
        train_mask[train_idx] = True
        train_mask = train_mask.to(device)
    else:
        train_mask = torch.ones(len(y_tensor), dtype=torch.bool).to(device)
    
    # Test indices for validation
    if test_idx is not None:
        test_mask = torch.zeros(len(y_tensor), dtype=torch.bool)
        test_mask[test_idx] = True
        test_mask = test_mask.to(device)
    else:
        test_mask = None
    
    # Training loop
    model.train()
    best_val_acc = 0
    patience_counter = 0
    best_model_state = None
    
    print(f"Training HeteroSAGE model for {num_epochs} epochs...")
    print(f"Target node type: {target_node_type}")
    print(f"Training samples: {train_mask.sum().item()}")
    if test_mask is not None:
        print(f"Test samples: {test_mask.sum().item()}")
    
    for epoch in range(num_epochs):
        model.train()
        optimizer.zero_grad()
        
        # Forward pass
        logits, _ = model(graph_features.x_dict, graph_features.edge_index_dict)
        
        # Compute loss only on training nodes
        loss = criterion(logits[train_mask], y_tensor[train_mask])
        loss.backward()
        optimizer.step()
        
        # Validation
        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                val_logits, _ = model(graph_features.x_dict, graph_features.edge_index_dict)
                train_pred = val_logits[train_mask].argmax(dim=1)
                train_acc = (train_pred == y_tensor[train_mask]).float().mean().item()
                
                if test_mask is not None:
                    test_pred = val_logits[test_mask].argmax(dim=1)
                    test_acc = (test_pred == y_tensor[test_mask]).float().mean().item()
                    
                    # Early stopping based on validation accuracy
                    if test_acc > best_val_acc:
                        best_val_acc = test_acc
                        best_model_state = model.state_dict().copy()
                        patience_counter = 0
                    else:
                        patience_counter += 1
                    
                    if epoch % 50 == 0:
                        print(f'Epoch {epoch:03d}, Loss: {loss:.4f}, Train Acc: {train_acc:.4f}, Test Acc: {test_acc:.4f}')
                else:
                    if epoch % 50 == 0:
                        print(f'Epoch {epoch:03d}, Loss: {loss:.4f}, Train Acc: {train_acc:.4f}')
                
                # Early stopping
                if test_mask is not None and patience_counter >= patience:
                    print(f'Early stopping at epoch {epoch}')
                    break
    
    # Load best model if validation was used
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f'Loaded best model with validation accuracy: {best_val_acc:.4f}')
    
    # Final evaluation
    model.eval()
    with torch.no_grad():
        final_logits, _ = model(graph_features.x_dict, graph_features.edge_index_dict)
        
        if train_idx is not None:
            train_pred = final_logits[train_mask].argmax(dim=1)
            train_acc = (train_pred == y_tensor[train_mask]).float().mean().item()
            print(f'Final Training Accuracy: {train_acc:.4f}')
        
        if test_mask is not None:
            test_pred = final_logits[test_mask].argmax(dim=1)
            test_acc = (test_pred == y_tensor[test_mask]).float().mean().item()
            
            # Calculate additional metrics
            test_labels = y_tensor[test_mask].cpu().numpy()
            test_predictions = test_pred.cpu().numpy()
            test_probs = F.softmax(final_logits[test_mask], dim=1)[:, 1].cpu().numpy()
            
            precision = precision_score(test_labels, test_predictions, average='binary')
            recall = recall_score(test_labels, test_predictions, average='binary')
            f1 = f1_score(test_labels, test_predictions, average='binary')
            auc = roc_auc_score(test_labels, test_probs)
            
            print(f'Final Test Metrics:')
            print(f'  Accuracy: {test_acc:.4f}')
            print(f'  Precision: {precision:.4f}')
            print(f'  Recall: {recall:.4f}')
            print(f'  F1-Score: {f1:.4f}')
            print(f'  AUC: {auc:.4f}')
    
    return model


def predict_with_model(model, graph_features, indices=None):
    """
    Make predictions using a trained HeteroSAGE model.
    
    Args:
        model: Trained HeteroSAGE model
        graph_features: HeteroData object containing the graph
        indices: Optional indices to get predictions for specific nodes
    
    Returns:
        predictions: Binary predictions (0/1)
        probabilities: Prediction probabilities for class 1
    """
    device = next(model.parameters()).device
    graph_features = graph_features.to(device)
    
    model.eval()
    with torch.no_grad():
        logits, _ = model(graph_features.x_dict, graph_features.edge_index_dict)
        
        # Get predictions and probabilities
        probabilities = F.softmax(logits, dim=1)[:, 1]  # Probability of class 1
        predictions = logits.argmax(dim=1)
        
        if indices is not None:
            predictions = predictions[indices]
            probabilities = probabilities[indices]
        
        return predictions.cpu().numpy(), probabilities.cpu().numpy()


def get_relationships_from_repo_list(repo_names, actor_names, cclient):
    seen_repos = set()
    seen_actors = set()
    seen_edges = set()

    # Store (repo_name, distance)
    repo_queue = repo_names
    # Store (actor_login, distance)
    actor_queue = actor_names

    max_rounds = 2
    full_df = []

    i = 0
    while i < max_rounds:
        print("Round :", i)
        i += 1

        # REPO
        curr_repo_names = [repo for repo in repo_queue if repo not in seen_repos]
        for repo in curr_repo_names:
            seen_repos.add(repo)
        temp_table = "temp_repo_names_" + str(hash(str(repo_names)) % 1000000)
        cclient.command(f"DROP TABLE IF EXISTS {temp_table}")
        temp_df = pd.DataFrame({'repo_name': curr_repo_names})
        print("Expanding", len(curr_repo_names), "repos")

        cclient.command(f"""
        CREATE TABLE {temp_table} (
            repo_name String
        ) ENGINE = Memory
        """)
        cclient.insert_df(temp_table, temp_df)

        # query = f"""
        # SELECT actor_login, repo_name, type, min(created_at) as created_at
        # FROM (
        #     SELECT actor_login, repo_name, type, created_at FROM github_events_2024 WHERE actor_login != 'dependabot[bot]'
        #     UNION ALL
        #     SELECT actor_login, repo_name, type, created_at FROM github_events_2025 WHERE actor_login != 'dependabot[bot]'
        # ) ge
        # INNER JOIN {temp_table} t ON ge.repo_name = t.repo_name
        # GROUP BY actor_login, repo_name, type
        # """
        # repo_df = cclient.query_df(query)
        seed = 1337
        # np.random.seed(seed)
        query = f"""
        WITH ge AS (
            SELECT actor_login, repo_name, type, created_at
            FROM github_events_2024
            WHERE actor_login != 'dependabot[bot]'
            UNION ALL
            SELECT actor_login, repo_name, type, created_at
            FROM github_events_2025
            WHERE actor_login != 'dependabot[bot]'
        ),
        agg AS (
            SELECT
                actor_login,
                repo_name,
                type,
                min(created_at) AS created_at
            FROM ge
            INNER JOIN {temp_table} t ON ge.repo_name = t.repo_name
            GROUP BY actor_login, repo_name, type
        ),
        ranked AS (
            SELECT
                actor_login,
                repo_name,
                type,
                created_at,
                row_number() OVER (
                    PARTITION BY repo_name, type
                    ORDER BY cityHash64(actor_login, repo_name, type, {seed})
                ) AS rn
            FROM agg
        )
        SELECT actor_login, repo_name, type, created_at
        FROM ranked
        WHERE rn <= 50
        """
        repo_df = cclient.query_df(query)

        repo_df["distance"] = i
        if len(repo_df) > 0:
            full_df.append(repo_df)
        curr_df = repo_df

        cclient.command(f"DROP TABLE IF EXISTS {temp_table}")

        # ACTOR

        curr_actor_logins = [actor for actor in actor_queue if actor not in seen_actors]
        print("Expanding", len(curr_actor_logins), "actors")
        for actor in curr_actor_logins:
            seen_actors.add(actor)
        temp_df = pd.DataFrame({'actor_login': curr_actor_logins})
        cclient.command(f"""
        CREATE TABLE {temp_table} (
            actor_login String
        ) ENGINE = Memory
        """)
        cclient.insert_df(temp_table, temp_df)

        query = f"""
        WITH ge AS (
            SELECT actor_login, repo_name, type, created_at
            FROM github_events_2024
            WHERE actor_login != 'dependabot[bot]'
            UNION ALL
            SELECT actor_login, repo_name, type, created_at
            FROM github_events_2025
            WHERE actor_login != 'dependabot[bot]'
        ),
        agg AS (
            -- collapse to unique (actor, repo, type) with first-seen timestamp
            SELECT
                actor_login,
                repo_name,
                type,
                min(created_at) AS created_at
            FROM ge
            INNER JOIN {temp_table} t ON ge.actor_login = t.actor_login
            GROUP BY actor_login, repo_name, type
        ),
        ranked AS (
            SELECT
                actor_login,
                repo_name,
                type,
                created_at,
                row_number() OVER (
                    PARTITION BY actor_login, type
                    ORDER BY cityHash64(actor_login, repo_name, type, {seed})
                ) AS rn
            FROM agg
        )
        SELECT actor_login, repo_name, type, created_at
        FROM ranked
        WHERE rn <= 50
        """
        actor_df = cclient.query_df(query)
        actor_df["distance"] = i
        if len(actor_df) > 0:
            full_df.append(actor_df)
            curr_df = pd.concat([repo_df, actor_df], ignore_index=True)

        # drop the temporary table
        cclient.command(f"DROP TABLE IF EXISTS {temp_table}")

        # actor_queue = set()
        # repo_queue = set()
        # for _, row in curr_df.iterrows():
        #     edge = (row['actor_login'], row['repo_name'])
        #     if edge not in seen_edges:
        #         seen_edges.add(edge)
        #         if row['actor_login'] not in seen_actors:
        #             actor_queue.add(row["actor_login"])
        #         if row['repo_name'] not in seen_repos:
                    # repo_queue.add(row['repo_name'])
        # ======== FAST VECTORIZED FRONTIER UPDATE (with type kept) ========

        # Merge repo and actor results
        if len(actor_df) > 0:
            curr_df = pd.concat([repo_df, actor_df], ignore_index=True)
        else:
            curr_df = repo_df

        if curr_df.empty:
            actor_queue, repo_queue = [], []
        else:
            # Deduplicate on actor, repo, and type
            pairs = curr_df[["actor_login", "repo_name", "type"]].drop_duplicates()

            # Ensure string dtypes for fast vector ops
            pairs["actor_login"] = pairs["actor_login"].astype("string")
            pairs["repo_name"]   = pairs["repo_name"].astype("string")
            pairs["type"]        = pairs["type"].astype("string")

            # Build a stable edge key that includes type
            delim = "\x1f"  # safe delimiter
            edge_keys_series = (
                pairs["actor_login"] + delim + pairs["repo_name"] + delim + pairs["type"]
            )
            # Find edges not seen before
            mask_new = ~edge_keys_series.isin(seen_edges)

            if mask_new.any():
                new_pairs = pairs.loc[mask_new]

                # Update seen_edges in bulk
                seen_edges.update(edge_keys_series.loc[mask_new].tolist())

                # Compute next frontiers
                new_actor_set = set(new_pairs["actor_login"]) - seen_actors
                new_repo_set  = set(new_pairs["repo_name"])  - seen_repos

                # seen_actors |= new_actor_set
                # seen_repos  |= new_repo_set

                actor_queue = list(new_actor_set)
                repo_queue  = list(new_repo_set)
            else:
                actor_queue, repo_queue = [], []

        # ======== END VECTORIZED FRONTIER UPDATE ========


    df = pd.concat(full_df, ignore_index=True)
    df = df[df["actor_login"] != "dependabot[bot]"]
    
    # Compute first_seen dates for repos and actors
    # Convert created_at to datetime if it's not already
    if 'created_at' in df.columns and len(df) > 0:
        df['created_at'] = pd.to_datetime(df['created_at'])
        repo_first_seen = df.groupby('repo_name')['created_at'].min().to_dict()
        actor_first_seen = df.groupby('actor_login')['created_at'].min().to_dict()
    else:
        repo_first_seen = {}
        actor_first_seen = {}
    
    return df, repo_first_seen, actor_first_seen

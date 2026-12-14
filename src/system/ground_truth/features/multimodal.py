import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch_geometric.loader import NeighborLoader, ImbalancedSampler
import pandas as pd
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, matthews_corrcoef, roc_curve
from sklearn.model_selection import StratifiedKFold
from collections import Counter
from sklearn.preprocessing import StandardScaler
from model.models.MultiModalModel import MultiModalModel
from model.models.ContrastiveModel import ContrastiveModel
from model.models.ClassificationModel import ClassificationModel
from model.models.MultiModalModelFileContents import MultiModalModelFileContents
from model.models.MultiModalContrastiveClassifier import MultiModalContrastiveClassifier
from model.models.ContrastiveModel import weighted_contrastive_loss_for_imbalanced
from transformers import AutoModel
from ground_truth.transformer_utils import load_cached_transformer_model, get_tokenizer, write_cached_transformer_model
from ground_truth.features.graph import get_relationships_from_repo_list, get_graph_dataframe
import torch
import pandas as pd
from torch_geometric.data import HeteroData
from pathlib import Path
# For statistical features
import numpy as np
from ground_truth.features.stat import get_stat_features
# For SHAP explainability
import shap
import warnings
torch.set_float32_matmul_precision('high')
import os

# Configure multiprocessing sharing strategy to avoid "received 0 items of ancdata" errors
# and give a way to override DataLoader worker/pin_memory behaviour via environment vars.
try:
    import torch.multiprocessing as _mp
    # Prefer file_system sharing for robustness in constrained/container environments.
    _mp.set_sharing_strategy('file_system')
except Exception:
    pass

# Defaults for DataLoader/NeighborLoader. These can be overridden with env vars:
# DATA_LOADER_NUM_WORKERS (default 0) and DATA_LOADER_PIN_MEMORY (0/1 default 0).
DEFAULT_NUM_WORKERS = int(os.environ.get('DATA_LOADER_NUM_WORKERS', '0'))
DEFAULT_PIN_MEMORY = bool(int(os.environ.get('DATA_LOADER_PIN_MEMORY', '0')))
N_CV_FOLDS = 5

            # # Evaluate on training set
            # train_metrics = evaluate_multimodal_model(
            #     model, tokenizer, repo_to_idx, graph_features, eval_repo_names, eval_labels, 
            #     train_idx, config, normalized_statistical_features, nlp=nlp
            # )

def compute_kl_divergence_loss(original_logits, tuned_logits):
    """
    Compute KL divergence loss between original and tuned model logits.
    
    Args:
        original_logits: Logits from the original (frozen) model [batch_size, num_classes]
        tuned_logits: Logits from the tuned (training) model [batch_size, num_classes]
    
    Returns:
        KL divergence loss (scalar tensor)
    """
    # KL divergence: KL(P || Q) where P is original, Q is tuned
    # Using log_softmax for original (P) and softmax for tuned (Q)
    # F.kl_div expects log-probabilities for first arg and probabilities for second
    original_log_probs = F.log_softmax(original_logits, dim=1)
    tuned_probs = F.softmax(tuned_logits, dim=1)
    
    # Compute KL divergence with batchmean reduction
    kl_loss = F.kl_div(original_log_probs, tuned_probs, reduction='batchmean')
    
    return kl_loss

def compute_kl_divergence_loss_embeddings(original_embeddings, tuned_embeddings):
    """
    Compute KL divergence loss between original and tuned model embeddings.
    
    Since embeddings are L2-normalized, we convert them to probability distributions
    using softmax to maintain consistency with logit-based KL divergence.
    
    Args:
        original_embeddings: Normalized embeddings from the original (frozen) model [batch_size, embedding_dim]
        tuned_embeddings: Normalized embeddings from the tuned (training) model [batch_size, embedding_dim]
    
    Returns:
        KL divergence loss (scalar tensor)
    """
    # Convert normalized embeddings to probability distributions using softmax
    # This treats the embedding dimensions as logits for probability distribution
    original_log_probs = F.log_softmax(original_embeddings, dim=1)
    tuned_probs = F.softmax(tuned_embeddings, dim=1)
    
    # Compute KL divergence with batchmean reduction
    # KL(P || Q) where P is original, Q is tuned
    kl_loss = F.kl_div(original_log_probs, tuned_probs, reduction='batchmean')
    
    return kl_loss

def compute_roc_curve_data(y_true, y_scores, threshold_step=0.05):
    """
    Compute ROC curve data sampled at regular threshold intervals.
    
    Args:
        y_true: True binary labels
        y_scores: Predicted probabilities for positive class
        threshold_step: Step size for threshold sampling (default 0.05)
    
    Returns:
        Dictionary with 'fpr', 'tpr', and 'thresholds' arrays sampled at threshold_step intervals
    """
    # Compute full ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    
    # Sample at regular threshold intervals (0.0 to 1.0 with step threshold_step)
    target_thresholds = np.arange(0.0, 1.0 + threshold_step, threshold_step)
    
    # Find closest threshold in the computed ROC curve for each target threshold
    sampled_fpr = []
    sampled_tpr = []
    sampled_thresholds = []
    
    for target_thresh in target_thresholds:
        # Find the index where threshold is closest to target_thresh
        # Note: roc_curve returns thresholds in descending order
        # We want the point where threshold <= target_thresh (most permissive)
        idx = np.where(thresholds <= target_thresh)[0]
        if len(idx) > 0:
            # Use the first (most permissive) threshold <= target_thresh
            closest_idx = idx[0]
        else:
            # If no threshold <= target_thresh, use the last point
            closest_idx = len(thresholds) - 1
        
        sampled_fpr.append(float(fpr[closest_idx]))
        sampled_tpr.append(float(tpr[closest_idx]))
        sampled_thresholds.append(float(thresholds[closest_idx]))
    
    return {
        'fpr': sampled_fpr,
        'tpr': sampled_tpr,
        'thresholds': sampled_thresholds
    }


def evaluate_multimodal_model(model, tokenizer, repo_to_idx, graph_features, repo_names, 
                             labels, indices, config, statistical_features=None, nlp=False, 
                             optimize_threshold=True, return_preds=False, extract_embeddings=False, file_inputs=None, eval_config=None):
    """
    Evaluate multi-modal model performance on a dataset.
    
    Args:
        model: The multi-modal model to evaluate
        tokenizer: The tokenizer
        repo_to_idx: Mapping from repo names to graph node indices
        graph_features: Graph structure data
        repo_names: List of repository names
        labels: List of true labels (0/1)
        indices: Indices of samples to evaluate
        config: Configuration dictionary
        statistical_features: Statistical features (optional)
        nlp: Whether to use NLP features
        optimize_threshold: Whether to optimize classification threshold for MCC
        return_preds: Whether to return predictions and probabilities
        extract_embeddings: Whether to extract and return embeddings for each modality
        file_inputs: File content inputs (optional)
        eval_config: Evaluation configuration dictionary for per-experiment overrides (optional)
    
    Returns:
        Dictionary with evaluation metrics and optionally embeddings
        
    Examples:
        # Basic evaluation (existing functionality)
        results = evaluate_multimodal_model(model, tokenizer, repo_to_idx, 
                                           graph_features, repo_names, labels, 
                                           test_idx, config)
        
        # Evaluation with embedding extraction (NEW)
        results = evaluate_multimodal_model(model, tokenizer, repo_to_idx,
                                           graph_features, repo_names, labels,
                                           test_idx, config, extract_embeddings=True)
        
        # Access extracted embeddings
        if 'embeddings' in results:
            embeddings = results['embeddings']
            gnn_emb = embeddings['gnn_embeddings']          # Graph structure embeddings
            nlp_emb = embeddings['nlp_embeddings']          # Text/name embeddings  
            stat_emb = embeddings['statistical_embeddings'] # Statistical feature embeddings
            fusion_emb = embeddings['post_fusion_embeddings'] # Combined multimodal embeddings
    """

    transformer_config = config.get('transformer', {})
    max_length = transformer_config.get('max_length', 128)
    batch_size = transformer_config.get('inference_batch_size', 32)
    use_mixed_precision = transformer_config.get('training', {}).get('use_mixed_precision', True)
    
    # Get neighbor sampling parameters from config
    gnn_config = config.get('gnn', {})
    gnn_layers = gnn_config.get('num_layers', 2)
    
    # Check for per-experiment gnn_num_layers override
    if eval_config is not None and 'gnn_num_layers' in eval_config:
        gnn_layers = eval_config.get('gnn_num_layers')
    # Otherwise, try to get from model if available (most accurate)
    elif hasattr(model, 'gnn') and hasattr(model.gnn, 'num_layers'):
        gnn_layers = model.gnn.num_layers
    
    # Get edge types from graph to create per-edge-type sampling config
    edge_types = []
    if graph_features is not None:
        edge_types = graph_features.metadata()[1]
    
    # Use fewer neighbors for inference (faster) - can be overridden in config
    inference_num_neighbors = 100 # gnn_config.get('inference_num_neighbors', None)
    if inference_num_neighbors is not None:
        # Create dict: map each edge type tuple to list of neighbors per layer
        # Format: Dict[Tuple[str, str, str], List[int]] as per PyTorch Geometric docs
        if edge_types:
            num_neighbors = {edge_type: [inference_num_neighbors] * gnn_layers 
                           for edge_type in edge_types}
        else:
            num_neighbors = [100] * gnn_layers
    else:
        # Sample 250 neighbors for each edge type per layer
        # Format: Dict[Tuple[str, str, str], List[int]] as per PyTorch Geometric docs
        if edge_types:
            num_neighbors = {edge_type: [100] * gnn_layers 
                           for edge_type in edge_types}
        else:
            num_neighbors = [100] * gnn_layers
    print("Using num_neighbors:", num_neighbors)
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    model.eval()
    
    # # Create idx_to_position mapping if using graph features
    # # This maps graph node indices to positional indices in repo_names
    # idx_to_position_eval = None
    # if graph_features is not None and repo_to_idx:
    #     position_to_graph_idx = {name: idx for name, idx in repo_to_idx.items()}
    #     idx_to_position_eval = {}
    #     for pos, repo_name in enumerate(repo_names):
    #         if repo_name in position_to_graph_idx:
    #             graph_idx = position_to_graph_idx[repo_name]
    #             idx_to_position_eval[graph_idx] = pos
    
    # # Prepare evaluation data - get node indices for evaluation set
    # eval_node_indices = []
    # eval_repo_names = []
    # eval_labels = labels[indices]
    
    # for i in indices:
    #     repo_name = repo_names[i]
    #     if repo_name in repo_to_idx:
    #         eval_node_indices.append(repo_to_idx[repo_name])
    #         eval_repo_names.append(repo_name)

    # eval_node_indices = torch.tensor(eval_node_indices, dtype=torch.long)
    
    # Normalize indices to tensor form for loaders and keep ordering for reconstruction
    # indices should be positional indices (0, 1, 2, ...) mapping to positions in repo_names
    if isinstance(indices, torch.Tensor):
        eval_indices_positional = indices.clone().detach()
    else:
        eval_indices_positional = torch.tensor(indices, dtype=torch.long)
    ordered_eval_indices = eval_indices_positional.cpu().numpy()

    # Create evaluation loader
    if graph_features is not None:
        # Create NeighborLoader for evaluation (uses graph node indices)
        eval_loader = NeighborLoader(graph_features, num_neighbors=num_neighbors, input_nodes=('repo', indices), batch_size=batch_size, shuffle=False)
    else:
        from torch.utils.data import DataLoader, TensorDataset
        # When no graph, use indices directly
        dataset = TensorDataset(indices.unsqueeze(1))
        eval_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=DEFAULT_NUM_WORKERS, pin_memory=DEFAULT_PIN_MEMORY)
    repo_names = np.array(repo_names)
    
    # Pre-convert statistical features to tensor for faster batch indexing
    statistical_features_tensor = None
    if statistical_features is not None:
        statistical_features_tensor = torch.tensor(
            statistical_features.values,
            dtype=torch.float32,
            device=device
        )
    
    # Pre-move file inputs to device if provided
    if file_inputs is not None:
        file_inputs = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v 
                      for k, v in file_inputs.items()}
    
    # Evaluate
    all_preds = []
    all_probs = []
    # all_labels_list = []
    
    if nlp:
        text_all = tokenizer(
            repo_names.tolist(),
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding=True
        )
        text_all['input_ids'] = text_all['input_ids'].to(device, non_blocking=True)
        text_all['attention_mask'] = text_all['attention_mask'].to(device, non_blocking=True)

    # name_to_idx = {name: i     i, name in enumerate(eval_repo_names)}

    all_labels_list = []
    
    # Initialize embedding storage if requested
    embedding_batches = {} if (extract_embeddings and hasattr(model, 'extract_embeddings')) else None
    if extract_embeddings and embedding_batches is None:
        print("Warning: extract_embeddings=True but model does not support embedding extraction")
    
    # Use no_grad() here instead of inference_mode() because
    # torch_geometric's NeighborLoader / samplers may perform in-place
    # updates on tensors during sampling which is disallowed for
    # inference-mode tensors. no_grad() disables grad but allows such
    # in-place operations.
    with torch.no_grad():
        for batch in tqdm(eval_loader):
            # print(cursor)
            
            # Ensure batch_indices is always 1-dimensional array
            # batch_indices should be positional indices (0, 1, 2, ...) mapping to positions in repo_names
            repo_indices = None
            if graph_features is not None:
                # batch['repo'].n_id returns graph node indices, need to convert to positional indices
                graph_node_indices = batch['repo'].n_id[:batch['repo'].batch_size].cpu().numpy()
                batch_indices = graph_node_indices
                repo_indices = torch.arange(batch['repo'].batch_size, device=device)
                # Move sampled batch to target device; keep full graph on CPU to avoid sampler issues
                batch = batch.to(device, non_blocking=True)
            else:
                batch_indices = batch[0].squeeze().cpu().numpy()
                if batch_indices.ndim == 0:
                    batch_indices = np.array([batch_indices])
            
            all_labels_list.extend(labels[batch_indices])

            if nlp:
                input_ids = text_all['input_ids'][batch_indices].to(device, non_blocking=True)
                attention_mask = text_all['attention_mask'][batch_indices].to(device, non_blocking=True)
            else:
                input_ids = None
                attention_mask = None
                # File inputs for this batch

            if file_inputs is not None:
                file_input_ids = file_inputs['input_ids'][batch_indices]
                file_attention_mask = file_inputs.get('attention_mask', None)
                if file_attention_mask is not None:
                    file_attention_mask = file_attention_mask[batch_indices]
            else:
                file_input_ids = None
                file_attention_mask = None

            # Statistical features (optional) - use pre-converted tensor
            if statistical_features_tensor is not None:
                batch_stat = statistical_features_tensor[batch_indices]
            else:
                batch_stat = None

            # Use autocast only if mixed precision is enabled and on CUDA
            autocast_enabled = use_mixed_precision and device.type == 'cuda'
            autocast_dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
            
            # Check if model is contrastive_classifier type and use appropriate forward method
            if hasattr(model, 'forward_classifier'):
                # MultiModalContrastiveClassifier: use forward_classifier for evaluation
                forward_method = model.forward_classifier
            else:
                # MultiModalModelFileContents: use standard forward
                forward_method = model
            
            if autocast_enabled:
                with torch.amp.autocast(device_type="cuda", dtype=autocast_dtype):
                    outputs = forward_method(batch, input_ids, attention_mask, repo_indices=repo_indices, statistical_features=batch_stat, file_input_ids=file_input_ids, file_attention_mask=file_attention_mask)
                    probs = torch.softmax(outputs, dim=1)
                    preds = torch.argmax(probs, dim=1)
            else:
                outputs = forward_method(batch, input_ids, attention_mask, repo_indices=repo_indices, statistical_features=batch_stat, file_input_ids=file_input_ids, file_attention_mask=file_attention_mask)
                probs = torch.softmax(outputs, dim=1)
                preds = torch.argmax(probs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
            if embedding_batches is not None:
                try:
                    batch_embeddings = model.extract_embeddings(
                        batch if graph_features is not None else None,
                        input_ids,
                        attention_mask,
                        repo_indices=repo_indices if graph_features is not None else None,
                        statistical_features=batch_stat,
                        file_input_ids=file_input_ids,
                        file_attention_mask=file_attention_mask
                    )
                    for modality, emb_tensor in batch_embeddings.items():
                        if emb_tensor is None:
                            continue
                        emb_np = emb_tensor.detach().cpu().numpy()
                        embedding_batches.setdefault(modality, []).append((batch_indices.copy(), emb_np))
                except Exception as e:
                    print(f"Warning: Failed to extract embeddings for batch: {e}")
    
    # Convert to numpy arrays
    predictions_array = np.array(all_preds)
    probabilities_array = np.array(all_probs)

    # all_labels_list can contain python scalars, numpy arrays, or torch Tensors
    # (possibly on CUDA). Normalize to a flat numpy 1-D array on host memory.
    processed_labels = []
    for item in all_labels_list:
        # Torch tensor -> move to CPU and convert
        if isinstance(item, torch.Tensor):
            arr = item.detach().cpu().numpy()
            # flatten and extend by elements
            processed_labels.extend(np.asarray(arr).reshape(-1).tolist())
        # Numpy array -> flatten and extend
        elif isinstance(item, np.ndarray):
            processed_labels.extend(item.reshape(-1).tolist())
        else:
            # Python scalar (int/float/np.int64, etc.)
            processed_labels.append(item)

    labels_array = np.array(processed_labels)
    
    # Use probability of positive class (class 1) for threshold optimization
    positive_probs = probabilities_array[:, 1] if probabilities_array.shape[1] > 1 else probabilities_array[:, 0]
    
    # If threshold optimization is requested, find optimal threshold
    best_threshold = 0.5  # Default threshold
    best_mcc = -1.0
    threshold_metrics = {}
    
    if optimize_threshold:
        print("Optimizing classification threshold for MCC...")
        # Test thresholds from 0.0 to 1.0 in increments of 0.05
        thresholds = np.arange(0.0, 1.05, 0.05)
        
        for threshold in thresholds:
            # Apply threshold to get predictions
            threshold_preds = (positive_probs >= threshold).astype(int)
            
            # Compute MCC for this threshold
            try:
                threshold_mcc = matthews_corrcoef(labels_array, threshold_preds)
                threshold_metrics[float(threshold)] = {
                    'mcc': float(threshold_mcc),
                    'accuracy': float(accuracy_score(labels_array, threshold_preds)),
                    'precision': float(precision_score(labels_array, threshold_preds, zero_division=0)),
                    'recall': float(recall_score(labels_array, threshold_preds, zero_division=0)),
                    'f1': float(f1_score(labels_array, threshold_preds, zero_division=0))
                }
                
                if threshold_mcc > best_mcc:
                    best_mcc = threshold_mcc
                    best_threshold = threshold
                    
            except (ValueError, ZeroDivisionError):
                # Handle edge cases where MCC cannot be computed
                threshold_metrics[float(threshold)] = {
                    'mcc': 0.0,
                    'accuracy': 0.0,
                    'precision': 0.0,
                    'recall': 0.0,
                    'f1': 0.0
                }
        
        print(f"Best threshold: {best_threshold:.3f} with MCC: {best_mcc:.4f}")
        
        # Use optimal threshold for final predictions
        predictions_array = (positive_probs >= best_threshold).astype(int)
    
    model.train()

    # Compute overall metrics with the (possibly optimized) predictions
    accuracy = accuracy_score(labels_array, predictions_array)
    precision = precision_score(labels_array, predictions_array, zero_division=0)
    recall = recall_score(labels_array, predictions_array, zero_division=0)
    f1 = f1_score(labels_array, predictions_array, zero_division=0)
    mcc = matthews_corrcoef(labels_array, predictions_array)
    
    # Compute per-class metrics
    precision_per_class = precision_score(labels_array, predictions_array, average=None, zero_division=0)
    recall_per_class = recall_score(labels_array, predictions_array, average=None, zero_division=0)
    f1_per_class = f1_score(labels_array, predictions_array, average=None, zero_division=0)
    
    # Extract benign (class 0) and malicious (class 1) metrics
    benign_precision = precision_per_class[0] if len(precision_per_class) > 0 else 0.0
    benign_recall = recall_per_class[0] if len(recall_per_class) > 0 else 0.0
    benign_f1 = f1_per_class[0] if len(f1_per_class) > 0 else 0.0
    
    malicious_precision = precision_per_class[1] if len(precision_per_class) > 1 else 0.0
    malicious_recall = recall_per_class[1] if len(recall_per_class) > 1 else 0.0
    malicious_f1 = f1_per_class[1] if len(f1_per_class) > 1 else 0.0
    
    # Compute per-class accuracy
    benign_predictions = predictions_array[labels_array == 0]
    benign_labels = labels_array[labels_array == 0]
    benign_accuracy = accuracy_score(benign_labels, benign_predictions) if len(benign_labels) > 0 else 0.0
    
    malicious_predictions = predictions_array[labels_array == 1]
    malicious_labels = labels_array[labels_array == 1]
    malicious_accuracy = accuracy_score(malicious_labels, malicious_predictions) if len(malicious_labels) > 0 else 0.0
    
    # Compute AUC if we have both classes and probabilities
    try:
        auc = roc_auc_score(labels_array, positive_probs)
    except:
        auc = 0.0
    
    # Compute ROC curve data at 0.05 threshold increments
    roc_data = None
    try:
        if len(np.unique(labels_array)) > 1:  # Need at least 2 classes
            roc_data = compute_roc_curve_data(labels_array, positive_probs, threshold_step=0.05)
    except Exception as e:
        print(f"Warning: Failed to compute ROC curve data: {e}")
        roc_data = None
    
    results = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'auc': float(auc),
        'mcc': float(mcc),
        'benign_accuracy': float(benign_accuracy),
        'benign_precision': float(benign_precision),
        'benign_recall': float(benign_recall),
        'benign_f1': float(benign_f1),
        'malicious_accuracy': float(malicious_accuracy),
        'malicious_precision': float(malicious_precision),
        'malicious_recall': float(malicious_recall),
        'malicious_f1': float(malicious_f1),
        'num_samples': len(labels_array),
        'class_distribution': {
            'class_0': int(np.sum(labels_array == 0)),
            'class_1': int(np.sum(labels_array == 1))
        }
    }
    
    # Add ROC curve data if computed
    if roc_data is not None:
        results['roc_curve'] = roc_data
    
    # Add threshold optimization results if performed
    if optimize_threshold:
        results.update({
            'optimal_threshold': float(best_threshold),
            'optimal_mcc': float(best_mcc),
            'threshold_search_results': threshold_metrics
        })
    
    # Process and add embeddings if requested
    if extract_embeddings:
        if embedding_batches:
            processed_embeddings = {}
            index_lookup = {int(idx): pos for pos, idx in enumerate(ordered_eval_indices)}
            total_samples = len(ordered_eval_indices)
            for modality, batches in embedding_batches.items():
                first_valid = next((vals for _, vals in batches if vals is not None and len(vals) > 0), None)
                if first_valid is None:
                    processed_embeddings[modality] = None
                    continue
                feature_dim = first_valid.shape[1] if first_valid.ndim > 1 else 1
                modality_array = np.zeros((total_samples, feature_dim), dtype=np.float32)
                for batch_idx_array, batch_values in batches:
                    if batch_values is None:
                        continue
                    for row_pos, idx_val in enumerate(batch_idx_array):
                        dest = index_lookup.get(int(idx_val))
                        if dest is None or row_pos >= len(batch_values):
                            continue
                        modality_array[dest] = batch_values[row_pos]
                processed_embeddings[modality] = modality_array
            results['embeddings'] = processed_embeddings
        else:
            # extract_embeddings was requested but no embeddings were extracted (model doesn't support it or all extractions failed)
            results['embeddings'] = None
    
    if not return_preds and not extract_embeddings:
        return results
    elif not return_preds and extract_embeddings:
        return results
    elif return_preds and not extract_embeddings:
        return results, predictions_array, probabilities_array
    else:  # return_preds and extract_embeddings
        return results, predictions_array, probabilities_array



def train_multimodal_model_with_files(graph_features, repo_names, config, exp_name, class_obj,
                                     y=None, train_idx=None, test_idx=None, pred=False,
                                     statistical_features=None, nlp=True, file_contents=None, eval_config=None, identifier_key="repo_name"):
    """
    Version of train_multimodal_model that also accounts for optional file-contents.

    Args:
        file_contents: list-like of strings (one per repo in `repo_names`) or None.
                       Entries should align with `repo_names` order.

    Notes/assumptions:
      - File-related config is read from `config.get('file_contents', {})` with keys:
          - enabled (bool)
          - model_name (str)
          - projection_dim (int)
          - max_length (int)
      - If `file_contents` is None but file module is enabled, the model will be created
        with file support but no file inputs will be provided during training.
    """
    # We'll reuse most of the logic from train_multimodal_model but add file handling
    edge_types = []
    node_types = []
    repo_to_idx = {}

    if graph_features is not None:
        edge_types = graph_features.metadata()[1]
        node_types = graph_features.metadata()[0]
    else:
        print("[MultiModal] No graph features provided, GNN disabled")

    # Load NLP config
    transformer_config = config.get('transformer', {})
    model_name = transformer_config.get('model_name', 'answerdotai/ModernBERT-base')
    embedding_dim = transformer_config.get('embedding_dim', 128)
    projection_dim = transformer_config.get('projection_dim', 32)
    # Check for training method override in eval_config first, then use global config
    training_method = 'classification'
    if eval_config is not None and 'training_method' in eval_config:
        training_method = eval_config.get('training_method')
    elif 'training_method' in transformer_config:
        training_method = transformer_config.get('training_method')
    max_length = transformer_config.get('max_length', 128)
    
    # Check if using contrastive_classifier mode
    use_contrastive_classifier = (training_method == 'contrastive_classifier')

    # File-contents config (optional)
    file_config = config.get('file_contents', {})
    file_enabled = file_contents is not None
    # Allow eval_config to override file_contents model_name, max_length, etc. for per-experiment config
    if eval_config is not None and 'file_contents' in eval_config:
        eval_file_config = eval_config.get('file_contents', {})
        file_model_name = eval_file_config.get('model_name', file_config.get('model_name', 'answerdotai/ModernBERT-base'))
        file_projection_dim = eval_file_config.get('projection_dim', file_config.get('projection_dim', 32))
        file_max_length = eval_file_config.get('max_length', file_config.get('max_length', 256))
    else:
        file_model_name = file_config.get('model_name', 'answerdotai/ModernBERT-base')
        file_projection_dim = file_config.get('projection_dim', 32)
        file_max_length = file_config.get('max_length', 256)

    # Load GNN config
    gnn_config = config.get('gnn', {})
    gnn_hidden = gnn_config.get('hidden_dim', 64)
    gnn_layers = gnn_config.get('num_layers', 2)
    
    # Check for per-experiment gnn_num_layers override
    if eval_config is not None and 'gnn_num_layers' in eval_config:
        gnn_layers = eval_config.get('gnn_num_layers')

    # Load fusion config
    fusion_config = config.get('fusion', {})
    fusion_hidden = fusion_config.get('hidden_dim', 64)
    dropout = fusion_config.get('dropout', 0.1)
    fusion_num_layers = fusion_config.get('num_layers', 1)
    
    # Check for per-experiment fusion_type override
    # Check eval_config first, then fall back to fusion_config
    if eval_config is not None and 'fusion_type' in eval_config:
        fusion_type = eval_config.get('fusion_type')
    else:
        fusion_type = fusion_config.get('type', 'concat')
    
    # Check for per-experiment fusion_num_layers override
    if eval_config is not None and 'fusion_num_layers' in eval_config:
        fusion_num_layers = eval_config.get('fusion_num_layers')
    
    # Load feedforward config
    feedforward_config = config.get('feedforward', {})
    feedforward_depth = feedforward_config.get('content_repo_depth', 1)
    # Check for per-experiment feedforward_depth override
    if eval_config is not None and 'feedforward_depth' in eval_config:
        feedforward_depth = eval_config.get('feedforward_depth')

    # Training config
    training_config = transformer_config.get('training', {})
    epochs = training_config.get('num_epochs', 5)
    batch_size = training_config.get('batch_size', 32)
    # Check eval_config first, then fall back to training_config
    if eval_config is not None and 'learning_rate' in eval_config:
        learning_rate = float(eval_config.get('learning_rate', 2e-5))
    else:
        learning_rate = float(training_config.get('learning_rate', 2e-5))  # Ensure it's a float
    use_mixed_precision = training_config.get('use_mixed_precision', True)

    # Regularization config
    weight_decay = training_config.get('weight_decay', 0.1)
    # Increase default label smoothing for extreme class imbalance (500K:1)
    label_smoothing = training_config.get('label_smoothing', 0.15)
    gradient_clip_norm = training_config.get('gradient_clip_norm', 1.0)
    # Max weight ratio for extreme class imbalance
    # Check eval_config first, then fall back to training_config
    if eval_config is not None and 'class_imbalance_sensitivity' in eval_config:
        # class_imbalance_sensitivity can be specified as a ratio string like "100:1" or as a number
        imbalance_spec = eval_config.get('class_imbalance_sensitivity')
        if isinstance(imbalance_spec, str) and ':' in imbalance_spec:
            # Interpret "a:b" as a ratio >= 1.0 by dividing the larger by the smaller
            parts = imbalance_spec.split(':', 1)
            try:
                left = float(parts[0])
                right = float(parts[1])
                lower = min(left, right)
                upper = max(left, right)
                if lower <= 0:
                    raise ValueError("class_imbalance_sensitivity ratio parts must be > 0")
                max_weight_ratio = upper / lower
            except (ValueError, ZeroDivisionError):
                raise ValueError(f"Invalid class_imbalance_sensitivity value: {imbalance_spec}")
        else:
            max_weight_ratio = float(imbalance_spec)
    else:
        max_weight_ratio = training_config.get('max_weight_ratio', 100000.0)
    # Class-weighting config (shared with transformer.contrastive_loss defaults)
    contrastive_loss_config = transformer_config.get('contrastive_loss', {})
    class_weighting_config = dict(contrastive_loss_config.get('class_weighting', {}) or {})
    if eval_config is not None:
        eval_class_weighting = eval_config.get('class_weighting')
        if eval_class_weighting:
            class_weighting_config.update(eval_class_weighting)
    early_stopping_patience = training_config.get('early_stopping_patience', 3)
    lr_scheduler_factor = training_config.get('lr_scheduler_factor', 0.5)
    lr_scheduler_patience = training_config.get('lr_scheduler_patience', 2)
    
    # Regularization penalty config (for model-specific regularization)
    # Check eval_config first, then fall back to training_config
    regularization_penalty_weight = 0.0
    regularization_penalty_type = 'l2'
    if eval_config is not None and 'regularization_penalty' in eval_config:
        regularization_penalty_weight = eval_config.get('regularization_penalty', {}).get('weight', 0.0)
        regularization_penalty_type = eval_config.get('regularization_penalty', {}).get('type', 'l2')
    elif 'regularization_penalty' in training_config:
        regularization_penalty_weight = training_config.get('regularization_penalty', {}).get('weight', 0.0)
        regularization_penalty_type = training_config.get('regularization_penalty', {}).get('type', 'l2')

    # Fine-tuning config - load early to get pretrained model's modalities
    fine_tune_enabled = False
    pretrained_model_name = None
    pretrained_model = None
    pretrained_eval_config = None
    kl_weight = 0.1
    fine_tune_samples = None  # Optional filter for malicious/benign only
    fine_tune_method = 'standard'  # Default to standard fine-tuning
    if eval_config is not None and 'fine_tune' in eval_config:
        fine_tune_config = eval_config.get('fine_tune', {})
        fine_tune_enabled = True
        pretrained_model_name = fine_tune_config.get('pretrained_model')
        if not pretrained_model_name:
            raise ValueError("fine_tune.pretrained_model must be specified when fine_tune is enabled")
        kl_weight = float(fine_tune_config.get('kl_weight', 0.1))
        fine_tune_method = fine_tune_config.get('method', 'standard')
        if fine_tune_method not in ['standard', 'contrastive']:
            raise ValueError(f"fine_tune.method must be 'standard' or 'contrastive', got '{fine_tune_method}'")
        fine_tune_samples = fine_tune_config.get('fine_tune_samples')  # Optional: 'malicious', 'benign', or None for both
        print(f"[FineTune] Fine-tuning enabled with pretrained model: {pretrained_model_name}, method: {fine_tune_method}, KL weight: {kl_weight}")
        
        # Find pretrained model's eval config to validate modalities match
        for eval_cfg in config.get('evals', []):
            if eval_cfg.get('name') == pretrained_model_name:
                pretrained_eval_config = eval_cfg
                break
        
        if pretrained_eval_config is None:
            raise ValueError(f"Could not find eval config for pretrained model '{pretrained_model_name}' in config.yml")
        
        # Verify modalities match (they should be set correctly in config.yml)
        pretrained_multimodal = pretrained_eval_config.get('multimodal', {})
        current_multimodal = eval_config.get('multimodal', {}) if eval_config else {}
        
        if pretrained_multimodal != current_multimodal:
            raise ValueError(
                f"Fine-tuning config modalities do not match pretrained model '{pretrained_model_name}'. "
                f"Pretrained: {pretrained_multimodal}, Fine-tuning: {current_multimodal}. "
                f"Please update the fine-tuning config in config.yml to use the same modalities."
            )
        
        print(f"[FineTune] Verified modalities match pretrained model: {pretrained_multimodal}")

    # Create or load base NLP model
    cached_model, model_metadata = load_cached_transformer_model(config, exp_name, class_obj)
    if cached_model is not None:
        print(f"[MultiModal] Found cached model for experiment: {exp_name}")
        if pred or train_idx is None or y is None:
            print(f"[MultiModal] Using cached model (prediction mode or no training data)")
            if graph_features is not None:
                if hasattr(graph_features, '_repo_names'):
                    repo_names_in_graph = graph_features._repo_names
                else:
                    repo_names_in_graph = list(range(graph_features['repo'].num_nodes))
                repo_to_idx = {repo: idx for idx, repo in enumerate(repo_names_in_graph)}
            else:
                repo_to_idx = {repo: idx for idx, repo in enumerate(repo_names)}

            tokenizer = None
            if nlp:
                # Use model_name from metadata if available (to match the tokenizer used during training),
                # otherwise fall back to config (for backward compatibility with old cached models)
                cached_model_name = model_metadata.get('model_name', model_name) if model_metadata else model_name
                if cached_model_name != model_name:
                    print(f"[MultiModal] Using model_name from cached metadata: {cached_model_name} (config had: {model_name})")
                # Use the model_name from metadata to load the matching tokenizer
                tokenizer = get_tokenizer(cached_model, model_name=cached_model_name)
            return cached_model, tokenizer, repo_to_idx

    if nlp:
        base_nlp_model = AutoModel.from_pretrained(model_name)
        # Freeze the transformer encoder parameters to avoid fine-tuning (save memory and compute)
        try:
            for param in base_nlp_model.parameters():
                param.requires_grad = False
        except Exception:
            pass
        tokenizer = get_tokenizer(base_nlp_model, model_name)
        actual_embedding_dim = base_nlp_model.config.hidden_size
        print(f"[MultiModal] Model {model_name} has embedding dim: {actual_embedding_dim}, config requested: {embedding_dim}")
    else:
        base_nlp_model = None
        tokenizer = None
        embedding_dim = 0
        projection_dim = 0
        actual_embedding_dim = 0
        print("[MultiModal] NLP model disabled as per configuration")

    # Prepare file model and tokenizer if enabled and file_contents provided
    base_file_model = None
    file_tokenizer = None
    file_inputs_all = None
    file_embedding_dim = 768  # Default fallback
    if file_enabled:
        try:
            base_file_model = AutoModel.from_pretrained(file_model_name)
            # Freeze file transformer parameters to avoid fine-tuning
            try:
                for param in base_file_model.parameters():
                    param.requires_grad = False
            except Exception:
                pass
            file_tokenizer = get_tokenizer(base_file_model, file_model_name)
            # Get file embedding dimension dynamically
            if hasattr(base_file_model, 'config'):
                file_embedding_dim = base_file_model.config.hidden_size
            print(f"[MultiModal] Loaded file transformer: {file_model_name} (embedding dim: {file_embedding_dim})")
        except Exception as e:
            print(f"[MultiModal] Warning: could not load file transformer {file_model_name}: {e}")
            base_file_model = None
            file_tokenizer = None

        # Align file_contents with repo_names order (assumes no duplicates)
        if identifier_key in file_contents.columns:
            file_contents = file_contents.set_index(identifier_key)
            file_contents = file_contents.reindex(repo_names)
            file_contents = file_contents.reset_index()
            
            # Validate alignment: file_contents[i] should correspond to repo_names[i]
            assert len(file_contents) == len(repo_names), \
                f"file_contents length {len(file_contents)} != repo_names length {len(repo_names)}"
            for i in range(min(10, len(repo_names))):  # Sample check first 10
                if i < len(file_contents):
                    assert file_contents.iloc[i][identifier_key] == repo_names[i], \
                        f"Alignment mismatch at position {i}: file_contents[{i}]={file_contents.iloc[i][identifier_key]}, repo_names[{i}]={repo_names[i]}"
            
            # # Count missing content features and warn if significant
            # missing_content = file_contents["readme"].isna().sum() + (file_contents["readme"] == "").sum()
            # if missing_content > 0:
            #     missing_pct = (missing_content / len(file_contents)) * 100
            #     print(f"Warning: {missing_content}/{len(file_contents)} ({missing_pct:.1f}%) repos have missing/empty content features")
        
        file_contents["readme"] = (
            file_contents["readme"]
            .fillna("")
            .replace({None: ""})
        )

        # If file_contents provided, tokenize them now
        if file_contents is not None and file_tokenizer is not None:
            file_inputs_all = file_tokenizer(
                list(file_contents["readme"]),
                return_tensors='pt',
                truncation=True,
                max_length=file_max_length,
                padding=True
            )

    # repo_to_idx mapping: maps repo names to graph node indices
    # Also create idx_to_position mapping: maps graph node indices to positional indices in repo_names
    idx_to_position = None
    if graph_features is not None:
        if hasattr(graph_features, '_repo_names'):
            repo_names_in_graph = graph_features._repo_names
        else:
            repo_names_in_graph = list(range(graph_features['repo'].num_nodes))
        repo_to_idx = {repo: idx for idx, repo in enumerate(repo_names_in_graph)}
        # Create reverse mapping: graph node index -> positional index in repo_names
        # This is needed because batch['repo'].n_id returns graph node indices,
        # but we need positional indices to index into repo_names, file_inputs_all, etc.
        position_to_graph_idx = {name: idx for name, idx in repo_to_idx.items()}
        idx_to_position = {}
        for pos, repo_name in enumerate(repo_names):
            if repo_name in position_to_graph_idx:
                graph_idx = position_to_graph_idx[repo_name]
                idx_to_position[graph_idx] = pos
    else:
        repo_to_idx = {repo: idx for idx, repo in enumerate(repo_names)}

    # Determine statistical features dimension
    statistical_dim = 0
    normalized_statistical_features = None
    stat_scaler_params = {}
    # Build training iterations using fixed validation when provided.
    if eval_config and eval_config.get("fixed_split_file"):
        assert train_idx is not None
        assert test_idx is not None
        assert len(test_idx) > 0
        assert not set(train_idx) & set(test_idx)

        training_iterations = [
            (train_idx, test_idx, True)
        ]

        print("[Fixed CV] Using predefined training and validation partitions")

    elif train_idx is not None and y is not None:
        train_idx_arr = np.asarray(train_idx)
        y_train = np.array([y[i] for i in train_idx_arr])
        if len(train_idx_arr) >= N_CV_FOLDS and len(np.unique(y_train)) >= 2:
            kf = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=42)
            fold_splits = list(kf.split(np.arange(len(train_idx_arr)), y_train))
            training_iterations = [
                (train_idx_arr[train_pos], train_idx_arr[val_pos], False)
                for train_pos, val_pos in fold_splits
            ]
            training_iterations.append((train_idx_arr, test_idx, True))
        else:
            training_iterations = [(train_idx_arr, test_idx, True)]
    else:
        training_iterations = [(train_idx, test_idx, True)]

    cv_metrics_list = []
    for _iter_idx, (current_train_idx, current_val_idx, is_final) in enumerate(training_iterations):
        best_eval_metrics = None
        train_idx = current_train_idx
        test_idx = current_val_idx
        if not is_final:
            print(f"[MultiModal] 5-fold CV: Fold {_iter_idx + 1}/{N_CV_FOLDS}")
        elif len(training_iterations) > 1:
            print(f"[MultiModal] Final model training on full training set")

        if statistical_features is not None:
            statistical_dim = len(statistical_features.columns)
            if train_idx is not None:
                # Compute initial scaler from training data
                # This will be replaced with pretrained scaler params if fine-tuning is enabled
                scaler = StandardScaler()
                statistical_features = statistical_features.fillna(0)
                train_stat_features = statistical_features.iloc[train_idx]
                scaler.fit(train_stat_features)
                stat_scaler_params["mean"] = scaler.mean_.tolist()
                stat_scaler_params["std"] = scaler.scale_.tolist()
                normalized_statistical_features = pd.DataFrame(
                    scaler.transform(statistical_features),
                    index=statistical_features.index,
                    columns=statistical_features.columns
                )
            else:
                normalized_statistical_features = statistical_features

        # Create multi-modal model with optional file support
        if use_contrastive_classifier:
            # Load contrastive config
            contrastive_config = transformer_config.get('contrastive_stage', {})
            contrastive_projection_dim = contrastive_config.get('projection_dim', 128)
            
            model = MultiModalContrastiveClassifier(
                gnn_node_types=node_types,
                gnn_edge_types=edge_types,
                nlp_base_model=base_nlp_model,
                gnn_hidden=gnn_hidden,
                gnn_layers=gnn_layers,
                nlp_embedding_dim=actual_embedding_dim,
                nlp_projection_dim=projection_dim,
                statistical_dim=statistical_dim,
                fusion_hidden=fusion_hidden,
                num_classes=2,
                dropout=dropout,
                fusion_type=fusion_type,
                file_enabled=file_enabled,
                file_model_name=file_model_name,
                file_projection_dim=file_projection_dim,
                file_embedding_dim=file_embedding_dim,
                contrastive_projection_dim=contrastive_projection_dim,
            )
            print(f"[MultiModal] Created MultiModalContrastiveClassifier for two-stage training")
        else:
            model = MultiModalModelFileContents(
                gnn_node_types=node_types,
                gnn_edge_types=edge_types,
                gnn_hidden=gnn_hidden,
                gnn_layers=gnn_layers,
                nlp_base_model=base_nlp_model,
                nlp_embedding_dim=actual_embedding_dim,
                nlp_projection_dim=projection_dim,
                statistical_dim=statistical_dim,
                fusion_hidden=fusion_hidden,
                num_classes=2,
                dropout=dropout,
                model_type=training_method,
                fusion_type=fusion_type,
                fusion_num_layers=fusion_num_layers,
                feedforward_depth=feedforward_depth,
                file_enabled=file_enabled,
                file_model_name=file_model_name,
                file_projection_dim=file_projection_dim,
                file_embedding_dim=file_embedding_dim,
            )

        # Initialize device early for pretrained model loading
        device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

        # Load pretrained model for fine-tuning if enabled
        if fine_tune_enabled and pretrained_model_name:
            print(f"[FineTune] Loading pretrained model: {pretrained_model_name}")
            pretrained_model, pretrained_metadata = load_cached_transformer_model(config, pretrained_model_name, class_obj)
            if pretrained_model is None:
                raise ValueError(f"Pretrained model '{pretrained_model_name}' not found in cache. Please ensure the model has been trained first.")
            
            # Check if pretrained model is compatible (should be a multimodal model)
            if not (hasattr(pretrained_model, 'gnn') or hasattr(pretrained_model, 'nlp_encoder')):
                raise ValueError(f"Pretrained model '{pretrained_model_name}' is not a multimodal model")
            
            # Find pretrained model's eval config to get its modalities
            pretrained_eval_config = None
            for eval_cfg in config.get('evals', []):
                if eval_cfg.get('name') == pretrained_model_name:
                    pretrained_eval_config = eval_cfg
                    break
            
            if pretrained_eval_config is None:
                raise ValueError(f"Could not find eval config for pretrained model '{pretrained_model_name}' in config.yml")
            
            # Verify that fine-tuning config matches pretrained model's modalities
            pretrained_multimodal = pretrained_eval_config.get('multimodal', {})
            current_multimodal = eval_config.get('multimodal', {}) if eval_config else {}
            
            # Check if modalities match
            if pretrained_multimodal != current_multimodal:
                raise ValueError(
                    f"Fine-tuning config modalities do not match pretrained model '{pretrained_model_name}'. "
                    f"Pretrained: {pretrained_multimodal}, Fine-tuning: {current_multimodal}. "
                    f"Please update the fine-tuning config in config.yml to use the same modalities as the pretrained model."
                )
            
            print(f"[FineTune] Verified modalities match pretrained model: {pretrained_multimodal}")
            
            # Use pretrained model's statistical feature scaler parameters if available
            if statistical_features is not None and pretrained_metadata is not None:
                pretrained_scaler_params = pretrained_metadata.get("stat_scaler_params", {})
                pretrained_mean = pretrained_scaler_params.get("mean")
                pretrained_std = pretrained_scaler_params.get("std")
                
                if pretrained_mean is not None and pretrained_std is not None:
                    print(f"[FineTune] Using pretrained model's statistical feature normalization parameters")
                    # Create scaler with pretrained parameters
                    scaler = StandardScaler()
                    scaler.mean_ = np.array(pretrained_mean)
                    scaler.scale_ = np.array(pretrained_std)
                    scaler.n_features_in_ = len(scaler.mean_)
                    
                    # Re-normalize statistical features using pretrained scaler
                    normalized_statistical_features = pd.DataFrame(
                        scaler.transform(statistical_features),
                        index=statistical_features.index,
                        columns=statistical_features.columns
                    )
                    
                    # Update stat_scaler_params to use pretrained values
                    stat_scaler_params["mean"] = pretrained_mean
                    stat_scaler_params["std"] = pretrained_std
                else:
                    print(f"[FineTune] Warning: Pretrained model does not have stat_scaler_params, using fine-tuning data normalization")
            
            # Copy compatible weights from pretrained model to new model
            pretrained_state = pretrained_model.state_dict()
            model_state = model.state_dict()
            
            # Layers to skip (these are created dynamically based on modalities and may have different dimensions)
            skip_layers = {'fusion', 'classifier', 'projector'}
            
            # Load compatible weights (skip incompatible layers and dynamically created layers)
            loaded_count = 0
            skipped_count = 0
            for key in model_state.keys():
                # Skip fusion, classifier, and projector layers as they depend on active modalities
                if any(skip_key in key for skip_key in skip_layers):
                    skipped_count += 1
                    continue
                
                if key in pretrained_state:
                    if model_state[key].shape == pretrained_state[key].shape:
                        model_state[key] = pretrained_state[key].clone()
                        loaded_count += 1
                    else:
                        print(f"[FineTune] Warning: Skipping {key} due to shape mismatch: {model_state[key].shape} vs {pretrained_state[key].shape}")
                        skipped_count += 1
                else:
                    skipped_count += 1
            
            model.load_state_dict(model_state, strict=False)
            
            # Explicitly reset fusion and classifier to None so they're recreated with correct dimensions
            # based on fine-tuning modalities (not pretrained modalities)
            if hasattr(model, 'fusion'):
                model.fusion = None
            if hasattr(model, 'classifier'):
                model.classifier = None
            if hasattr(model, 'projector'):
                model.projector = None
            
            print(f"[FineTune] Loaded {loaded_count} compatible weights from pretrained model, skipped {skipped_count} layers")
            print(f"[FineTune] Note: Fusion and classifier layers will be created fresh based on fine-tuning modalities")
            
            # Create a frozen copy of the pretrained model for KL divergence
            # We'll use the pretrained model directly but keep it frozen
            for param in pretrained_model.parameters():
                param.requires_grad = False
            pretrained_model.eval()
            pretrained_model.to(device)
            
            # Freeze classifier head if using contrastive fine-tuning method
            if fine_tune_method == 'contrastive':
                if hasattr(model, 'classifier') and model.classifier is not None:
                    for param in model.classifier.parameters():
                        param.requires_grad = False
                    print(f"[FineTune] Frozen classifier head for contrastive fine-tuning")
                else:
                    print(f"[FineTune] Warning: Model does not have classifier head to freeze")
        else:
            pretrained_model = None

        # Training loop follows same logic as original function but will pass file inputs to model
        if train_idx is not None and y is not None:
            model.to(device)

            if graph_features is not None:
                # Convert graph tensors to device similar to original function
                # (re-use conversion logic from original)
                for node_type in graph_features.node_types:
                    node_store = graph_features[node_type]
                    if hasattr(node_store, 'x') and node_store.x is not None:
                        if isinstance(node_store.x, list):
                            node_store.x = torch.tensor(node_store.x, dtype=torch.float32, device=device)
                        elif not isinstance(node_store.x, torch.Tensor):
                            node_store.x = torch.tensor(node_store.x, dtype=torch.float32, device=device)
                        else:
                            node_store.x = node_store.x.to(device)
                    else:
                        node_store.x = torch.randn(node_store.num_nodes, 16, dtype=torch.float32, device=device)

                # Move remaining tensors to device
                for node_type in graph_features.node_types:
                    node_store = graph_features[node_type]
                    for attr_name, attr_value in node_store.items():
                        if isinstance(attr_value, torch.Tensor):
                            node_store[attr_name] = attr_value.to(device)
                for edge_type in graph_features.edge_types:
                    edge_store = graph_features[edge_type]
                    for attr_name, attr_value in edge_store.items():
                        if isinstance(attr_value, torch.Tensor):
                            edge_store[attr_name] = attr_value.to(device)
                graph_features = graph_features.to(device)

            # Convert train_idx/test_idx to positional indices (numpy array then tensor)
        # Ensure they are positional indices that map directly to positions in repo_names
        if isinstance(train_idx, (pd.Index, pd.Series)):
            train_idx = train_idx.values
        if isinstance(test_idx, (pd.Index, pd.Series)) and test_idx is not None:
            test_idx = test_idx.values
        
        # Validate indices are within bounds before tokenization
        if len(repo_names) == 0:
            raise ValueError("repo_names is empty")
        if train_idx is not None and len(train_idx) > 0:
            max_train_idx = int(np.max(train_idx))
            if max_train_idx >= len(repo_names):
                raise IndexError(f"train_idx contains out-of-bounds indices: max={max_train_idx}, len(repo_names)={len(repo_names)}")
        if test_idx is not None and len(test_idx) > 0:
            max_test_idx = int(np.max(test_idx))
            if max_test_idx >= len(repo_names):
                raise IndexError(f"test_idx contains out-of-bounds indices: max={max_test_idx}, len(repo_names)={len(repo_names)}")
        
        if not isinstance(train_idx, torch.Tensor):
            train_idx = torch.tensor(train_idx, dtype=torch.long)
        if not isinstance(test_idx, torch.Tensor) and test_idx is not None:
            test_idx = torch.tensor(test_idx, dtype=torch.long)

        # Count class frequencies for balanced sampling and weighting
        # train_idx values are now guaranteed to be valid positional indices
        counts = Counter(int(y[i]) for i in train_idx)

        # Create loaders
        if graph_features is not None:
            # graph_features["repo"].y = y
            sampler = ImbalancedSampler(torch.tensor(y, dtype=torch.long), train_idx)
            # Sample 25 neighbors for each edge type per layer
            # Format: Dict[Tuple[str, str, str], List[int]] as per PyTorch Geometric docs
            if edge_types:
                train_num_neighbors = {edge_type: [100] * gnn_layers 
                                      for edge_type in edge_types}
            else:
                train_num_neighbors = [100] * gnn_layers
            graph_loader = NeighborLoader(
                graph_features,
                num_neighbors=train_num_neighbors,
                batch_size=batch_size,
                shuffle=False,
                input_nodes=('repo', train_idx),
                num_workers=DEFAULT_NUM_WORKERS,
                pin_memory=DEFAULT_PIN_MEMORY,
                sampler=sampler
            )
        else:
            from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
            train_indices_tensor = train_idx.clone().detach()
            dataset = TensorDataset(train_indices_tensor)
            
            # Use balanced sampling for extreme class imbalance
            # Assign higher sampling weights to minority class samples
            sample_weights = []
            for idx in train_idx:
                label = int(y[idx])
                # Inverse frequency weighting: minority class gets higher weight
                sample_weights.append(1.0 / max(1, counts[label]))
            
            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(train_idx),
                replacement=True
            )
            
            graph_loader = DataLoader(
                dataset, 
                batch_size=batch_size, 
                num_workers=DEFAULT_NUM_WORKERS, 
                sampler=sampler,
                pin_memory=DEFAULT_PIN_MEMORY
            )

        optimizer = torch.optim.AdamW(model.parameters(), lr=float(learning_rate), fused=True)
        
        # Base balanced weights: n_samples / (n_classes * class_counts)
        # Gives each class equal total weight, preventing extreme weights
        total_samples = len(train_idx)
        n_classes = 2
        balanced_weights = torch.tensor([
            total_samples / (n_classes * max(1, counts[0])),  # weight for class 0
            total_samples / (n_classes * max(1, counts[1]))   # weight for class 1
        ], dtype=torch.float, device=device)

        class_weights = balanced_weights.clone()
        weighting_descriptor = "balanced"
        if class_weighting_config.get('enabled'):
            method = class_weighting_config.get('method', 'imbalanced')
            if method == 'dict':
                # Directly respect supplied weights (fallback to balanced if missing)
                weight0 = float(class_weighting_config.get(
                    'class0_weight',
                    class_weighting_config.get('false_positive_weight', class_weights[0].item())
                ))
                weight1 = float(class_weighting_config.get(
                    'class1_weight',
                    class_weighting_config.get('false_negative_weight', class_weights[1].item())
                ))
                class_weights = torch.tensor([weight0, weight1], dtype=torch.float, device=device)
            else:  # default: imbalance-aware scaling with optional penalties
                fp_scale = float(class_weighting_config.get('false_positive_weight', 1.0))
                fn_scale = float(class_weighting_config.get('false_negative_weight', 1.0))
                class_weights[0] = class_weights[0] * fp_scale
                class_weights[1] = class_weights[1] * fn_scale

            weighting_descriptor = f"config (method={method})"
        else:
            weighting_descriptor = "balanced (config disabled)"

        # Enforce maximum weight ratio if specified
        min_weight = torch.min(class_weights).item()
        max_weight = torch.max(class_weights).item()
        if min_weight > 0 and max_weight_ratio is not None:
            ratio = max_weight / min_weight
            if ratio > max_weight_ratio:
                if class_weights[0].item() > class_weights[1].item():
                    class_weights[0] = class_weights[1] * max_weight_ratio
                else:
                    class_weights[1] = class_weights[0] * max_weight_ratio
        
        print(f"Class counts: {dict(counts)}")
        print(f"Class weights ({weighting_descriptor}): {class_weights.tolist()}")
        
        criterion = nn.CrossEntropyLoss() # weight=class_weights, label_smoothing=label_smoothing)

        scaler = torch.amp.GradScaler('cuda', enabled=use_mixed_precision)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=lr_scheduler_factor, patience=lr_scheduler_patience)

        # Early stopping variables
        best_val_f1 = 0.0
        best_eval_metrics = None
        patience_counter = 0
        best_model_state = None

        # Create metrics output directory and file
        output_dir = Path(config.get('output_dir', '.'))
        metrics_dir = output_dir / 'training_metrics' / exp_name / class_obj
        metrics_dir.mkdir(parents=True, exist_ok=True)
        metrics_file = metrics_dir / 'epoch_metrics.jsonl'
        with open(metrics_file, 'w') as f:
            pass

        statistical_features_tensor = None
        if normalized_statistical_features is not None:
            statistical_features_tensor = torch.tensor(normalized_statistical_features.values, dtype=torch.float32, device=device)
            # Validate statistical features align with repo_names
            assert statistical_features_tensor.shape[0] == len(repo_names), \
                f"statistical_features rows {statistical_features_tensor.shape[0]} != repo_names length {len(repo_names)}"

        # Prepare tokenized text inputs for NLP and file contents and move to device
        # These arrays use positional indexing: position i corresponds to repo_names[i]
        if nlp:
            text_inputs_all = tokenizer(repo_names, return_tensors='pt', truncation=True, max_length=max_length, padding=True)
            text_inputs_all = {k: v.to(device, non_blocking=True) for k, v in text_inputs_all.items()}
            # Validate: text_inputs_all should have same length as repo_names
            assert text_inputs_all['input_ids'].shape[0] == len(repo_names), \
                f"text_inputs_all rows {text_inputs_all['input_ids'].shape[0]} != repo_names length {len(repo_names)}"
        else:
            text_inputs_all = None

        if file_inputs_all is not None:
            file_inputs_all = {k: v.to(device, non_blocking=True) for k, v in file_inputs_all.items()}
            # Validate: file_inputs_all should have same length as repo_names
            assert file_inputs_all['input_ids'].shape[0] == len(repo_names), \
                f"file_inputs_all rows {file_inputs_all['input_ids'].shape[0]} != repo_names length {len(repo_names)}"

        labels_all = torch.tensor(y, dtype=torch.long, device=device)
        # Validate: labels_all should have same length as repo_names
        assert labels_all.shape[0] == len(repo_names), \
            f"labels_all length {labels_all.shape[0]} != repo_names length {len(repo_names)}"

        # Two-stage training for contrastive_classifier mode
        if use_contrastive_classifier:
            print("=" * 80)
            print("STAGE 1: Contrastive Learning")
            print("=" * 80)
            
            # Load contrastive stage config
            contrastive_config = transformer_config.get('contrastive_stage', {})
            contrastive_epochs = contrastive_config.get('num_epochs', epochs)
            contrastive_lr = float(contrastive_config.get('learning_rate', learning_rate * 0.1))  # Lower LR for contrastive
            contrastive_batch_size = contrastive_config.get('batch_size', batch_size)
            temperature = contrastive_config.get('temperature', 0.1)
            
            # Contrastive loss weighting
            contrastive_weighting = contrastive_config.get('class_weighting', {})
            fp_weight = contrastive_weighting.get('fp_weight', 1.0) if contrastive_weighting.get('enabled', False) else 1.0
            fn_weight = contrastive_weighting.get('fn_weight', 1.0) if contrastive_weighting.get('enabled', False) else 1.0
            
            # Create optimizer for contrastive stage (all parameters trainable)
            contrastive_optimizer = torch.optim.AdamW(model.parameters(), lr=float(contrastive_lr), fused=True)
            contrastive_scaler = torch.amp.GradScaler('cuda', enabled=use_mixed_precision)
            
            # Training data for contrastive pairs
            train_labels_array = np.array([int(y[i]) for i in train_idx])
            
            model.train()
            for epoch in range(contrastive_epochs):
                total_loss = 0
                num_batches = 0
                progress_bar = tqdm(graph_loader, desc=f'Contrastive Epoch {epoch+1}/{contrastive_epochs}')
                
                for batch in progress_bar:
                    contrastive_optimizer.zero_grad(set_to_none=True)
                    
                    if graph_features is not None:
                        graph_batch = batch
                        # batch['repo'].n_id returns graph node indices, need to convert to positional indices
                        graph_node_indices = batch['repo'].n_id[:batch['repo'].batch_size].cpu().numpy()
                        # Convert graph node indices to positional indices in repo_names
                        if idx_to_position is not None:
                            batch_node_indices = np.array([idx_to_position[gidx] for gidx in graph_node_indices if gidx in idx_to_position])
                            if len(batch_node_indices) != len(graph_node_indices):
                                missing = [gidx for gidx in graph_node_indices if gidx not in idx_to_position]
                                raise IndexError(f"Graph node indices {missing} not found in idx_to_position mapping in contrastive training")
                        else:
                            batch_node_indices = graph_node_indices
                    else:
                        batch_node_indices = batch[0].squeeze().cpu().numpy()
                        if batch_node_indices.ndim == 0:
                            batch_node_indices = np.array([batch_node_indices])
                        graph_batch = None
                    
                    if isinstance(batch_node_indices, np.ndarray):
                        batch_idx_t = torch.from_numpy(batch_node_indices).to(device, dtype=torch.long)
                    elif torch.is_tensor(batch_node_indices):
                        batch_idx_t = batch_node_indices.to(device, dtype=torch.long)
                    else:
                        batch_idx_t = torch.tensor(batch_node_indices, device=device, dtype=torch.long)
                    
                    # Validate batch indices are within bounds
                    batch_max = int(batch_idx_t.max().item()) if len(batch_idx_t) > 0 else -1
                    batch_min = int(batch_idx_t.min().item()) if len(batch_idx_t) > 0 else -1
                    if batch_min < 0:
                        raise IndexError(f"batch index out of range in contrastive training: min index {batch_min} < 0")
                    if batch_max >= len(repo_names):
                        raise IndexError(f"batch index out of range in contrastive training: max index {batch_max} >= len(repo_names) {len(repo_names)}")
                    
                    # Get batch data
                    if nlp and text_inputs_all is not None:
                        input_ids = text_inputs_all['input_ids'][batch_idx_t]
                        attention_mask = text_inputs_all['attention_mask'][batch_idx_t]
                    else:
                        input_ids = None
                        attention_mask = None
                    
                    if file_inputs_all is not None:
                        file_input_ids = file_inputs_all['input_ids'][batch_idx_t]
                        file_attention_mask = file_inputs_all.get('attention_mask', None)
                        if file_attention_mask is not None:
                            file_attention_mask = file_attention_mask[batch_idx_t]
                    else:
                        file_input_ids = None
                        file_attention_mask = None
                    
                    if statistical_features_tensor is not None:
                        batch_stat = statistical_features_tensor[batch_idx_t]
                    else:
                        batch_stat = None
                    
                    if graph_batch is not None:
                        repo_indices = torch.arange(graph_batch['repo'].batch_size, device=device)
                    else:
                        repo_indices = torch.arange(len(batch_node_indices), device=device)
                    
                    # Get batch labels for contrastive pairs
                    batch_labels = labels_all[batch_idx_t].cpu().numpy()
                    
                    # Create positive and negative pairs
                    batch_size_actual = len(batch_labels)
                    anchor_labels = torch.tensor(batch_labels, device=device)
                    positive_indices = []
                    negative_indices = []
                    
                    for i, label in enumerate(batch_labels):
                        # Find positive (same class) in batch
                        pos_candidates = [j for j, lbl in enumerate(batch_labels) if lbl == label and j != i]
                        if pos_candidates:
                            positive_indices.append(np.random.choice(pos_candidates))
                        else:
                            positive_indices.append(i)  # Fallback to self
                        
                        # Find negative (different class) in batch
                        neg_candidates = [j for j, lbl in enumerate(batch_labels) if lbl != label]
                        if neg_candidates:
                            negative_indices.append(np.random.choice(neg_candidates))
                        else:
                            # Fallback: find negative from full training set
                            neg_in_train = [idx for idx, lbl in enumerate(train_labels_array) if lbl != label]
                            if neg_in_train:
                                # Map back to batch if possible, otherwise use random
                                neg_idx = np.random.choice(neg_in_train)
                                # Find closest index in batch or use first
                                negative_indices.append(0)
                            else:
                                negative_indices.append((i + 1) % batch_size_actual)
                    
                    # Get embeddings for anchor, positive, negative
                    anchor_emb = model(graph_batch, input_ids, attention_mask, repo_indices, batch_stat, file_input_ids, file_attention_mask)
                    
                    # Get positive embeddings (reuse same inputs but reorder)
                    if graph_batch is not None:
                        pos_repo_indices = repo_indices[positive_indices]
                    else:
                        pos_repo_indices = torch.tensor(positive_indices, device=device)
                    
                    pos_input_ids = input_ids[positive_indices] if input_ids is not None else None
                    pos_attention_mask = attention_mask[positive_indices] if attention_mask is not None else None
                    pos_stat = batch_stat[positive_indices] if batch_stat is not None else None
                    pos_file_ids = file_input_ids[positive_indices] if file_input_ids is not None else None
                    pos_file_mask = file_attention_mask[positive_indices] if file_attention_mask is not None else None
                    positive_emb = model(graph_batch, pos_input_ids, pos_attention_mask, pos_repo_indices, pos_stat, pos_file_ids, pos_file_mask)
                    
                    # Get negative embeddings
                    if graph_batch is not None:
                        neg_repo_indices = repo_indices[negative_indices]
                    else:
                        neg_repo_indices = torch.tensor(negative_indices, device=device)
                    
                    neg_input_ids = input_ids[negative_indices] if input_ids is not None else None
                    neg_attention_mask = attention_mask[negative_indices] if attention_mask is not None else None
                    neg_stat = batch_stat[negative_indices] if batch_stat is not None else None
                    neg_file_ids = file_input_ids[negative_indices] if file_input_ids is not None else None
                    neg_file_mask = file_attention_mask[negative_indices] if file_attention_mask is not None else None
                    negative_emb = model(graph_batch, neg_input_ids, neg_attention_mask, neg_repo_indices, neg_stat, neg_file_ids, neg_file_mask)
                    
                    # Compute contrastive loss
                    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_mixed_precision):
                        loss = weighted_contrastive_loss_for_imbalanced(
                            anchor_emb, positive_emb, negative_emb, anchor_labels,
                            temperature=temperature, fp_weight=fp_weight, fn_weight=fn_weight
                        )
                        
                        # Add regularization penalty if enabled (only in contrastive stage if specified)
                        # Note: regularization_penalty_weight is set earlier in the function
                        if regularization_penalty_weight > 0.0 and hasattr(model, 'get_regularization_penalty'):
                            reg_penalty = model.get_regularization_penalty(penalty_type=regularization_penalty_type, penalty_weight=regularization_penalty_weight)
                            loss = loss + reg_penalty
                    
                    contrastive_scaler.scale(loss).backward()
                    contrastive_scaler.unscale_(contrastive_optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                    contrastive_scaler.step(contrastive_optimizer)
                    contrastive_scaler.update()
                    
                    total_loss += loss.item()
                    num_batches += 1
                    progress_bar.set_postfix({'loss': f"{total_loss / max(1, num_batches):.4f}"})
                
                avg_loss = total_loss / max(1, num_batches)
                print(f"Contrastive Epoch {epoch+1}/{contrastive_epochs} avg loss: {avg_loss:.4f}")
            
            # Freeze embeddings after contrastive stage
            print("Freezing embeddings after contrastive learning...")
            model.freeze_embeddings()
            
            # STAGE 2: Classification
            print("=" * 80)
            print("STAGE 2: Classifier Training")
            print("=" * 80)
            
            # Load classification stage config
            classification_config = transformer_config.get('classification_stage', {})
            classification_epochs = classification_config.get('num_epochs', epochs)
            classification_lr = classification_config.get('learning_rate', learning_rate)
            
            # Create new optimizer for classification stage (only classifier head trainable)
            optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=float(classification_lr), fused=True)
            scaler = torch.amp.GradScaler('cuda', enabled=use_mixed_precision)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=lr_scheduler_factor, patience=lr_scheduler_patience)
            epochs = classification_epochs  # Update epochs for classification stage
            
            print(f"Classifier head learning rate: {classification_lr}")
            print(f"Training classifier for {classification_epochs} epochs")
        else:
            # Standard training (existing code path)
            # For contrastive fine-tuning, only optimize trainable parameters (exclude frozen classifier)
            if fine_tune_enabled and fine_tune_method == 'contrastive':
                trainable_params = [p for n, p in model.named_parameters() if p.requires_grad]
                print(f"[FineTune] Contrastive fine-tuning: optimizing {len(trainable_params)} trainable parameters (classifier frozen)")
                optimizer = torch.optim.AdamW(trainable_params, lr=float(learning_rate), fused=True)
            else:
                optimizer = torch.optim.AdamW(model.parameters(), lr=float(learning_rate), fused=True)
            scaler = torch.amp.GradScaler('cuda', enabled=use_mixed_precision)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=lr_scheduler_factor, patience=lr_scheduler_patience)

        # Early stopping variables
        best_val_f1 = 0.0
        best_eval_metrics = None
        patience_counter = 0
        best_model_state = None

        # Create metrics output directory and file
        output_dir = Path(config.get('output_dir', '.'))
        metrics_dir = output_dir / 'training_metrics' / exp_name / class_obj
        metrics_dir.mkdir(parents=True, exist_ok=True)
        metrics_file = metrics_dir / 'epoch_metrics.jsonl'
        with open(metrics_file, 'w') as f:
            pass

        model.train()
        for epoch in range(epochs):
            total_loss = 0
            total_kl_loss = 0.0
            num_batches = 0
            progress_bar = tqdm(graph_loader, desc=f'Epoch {epoch+1}/{epochs}')
            for batch in progress_bar:
                optimizer.zero_grad(set_to_none=True)
                if graph_features is not None:
                    graph_batch = batch
                    # batch['repo'].n_id returns graph node indices, need to convert to positional indices
                    graph_node_indices = batch['repo'].n_id[:batch['repo'].batch_size].cpu().numpy()
                    batch_node_indices = graph_node_indices
                else:
                    batch_node_indices = batch[0]
                    graph_batch = None
                

                batch_labels = labels_all[batch_node_indices]

                if nlp and text_inputs_all is not None:
                    input_ids = text_inputs_all['input_ids'][batch_node_indices]
                    attention_mask = text_inputs_all['attention_mask'][batch_node_indices]
                else:
                    input_ids = None
                    attention_mask = None

                # File inputs for this batch
                if file_inputs_all is not None:
                    file_input_ids = file_inputs_all['input_ids'][batch_node_indices]
                    file_attention_mask = file_inputs_all.get('attention_mask', None)
                    if file_attention_mask is not None:
                        file_attention_mask = file_attention_mask[batch_node_indices]
                else:
                    file_input_ids = None
                    file_attention_mask = None

                batch_statistical_features = None
                if statistical_features_tensor is not None:
                    batch_statistical_features = statistical_features_tensor[batch_node_indices]

                if graph_batch is not None:
                    repo_indices = torch.arange(graph_batch['repo'].batch_size, device=device)
                else:
                    repo_indices = torch.arange(len(batch_node_indices), device=device)

                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_mixed_precision):
                    # Contrastive fine-tuning path
                    if fine_tune_enabled and fine_tune_method == 'contrastive':
                        # Get embeddings from finetuned model
                        anchor_emb = model(graph_batch, input_ids, attention_mask, repo_indices, batch_statistical_features, file_input_ids=file_input_ids, file_attention_mask=file_attention_mask)
                        
                        # Create positive and negative pairs for contrastive loss
                        batch_labels_np = batch_labels.cpu().numpy()
                        batch_size_actual = len(batch_labels_np)
                        anchor_labels = batch_labels
                        positive_indices = []
                        negative_indices = []
                        
                        for i, label in enumerate(batch_labels_np):
                            # Find positive (same class) in batch
                            pos_candidates = [j for j, lbl in enumerate(batch_labels_np) if lbl == label and j != i]
                            if pos_candidates:
                                positive_indices.append(np.random.choice(pos_candidates))
                            else:
                                positive_indices.append(i)  # Fallback to self
                            
                            # Find negative (different class) in batch
                            neg_candidates = [j for j, lbl in enumerate(batch_labels_np) if lbl != label]
                            if neg_candidates:
                                negative_indices.append(np.random.choice(neg_candidates))
                            else:
                                negative_indices.append((i + 1) % batch_size_actual)
                        
                        # Get positive embeddings
                        if graph_batch is not None:
                            pos_repo_indices = repo_indices[positive_indices]
                        else:
                            pos_repo_indices = torch.tensor(positive_indices, device=device)
                        
                        pos_input_ids = input_ids[positive_indices] if input_ids is not None else None
                        pos_attention_mask = attention_mask[positive_indices] if attention_mask is not None else None
                        pos_stat = batch_statistical_features[positive_indices] if batch_statistical_features is not None else None
                        pos_file_ids = file_input_ids[positive_indices] if file_input_ids is not None else None
                        pos_file_mask = file_attention_mask[positive_indices] if file_attention_mask is not None else None
                        positive_emb = model(graph_batch, pos_input_ids, pos_attention_mask, pos_repo_indices, pos_stat, pos_file_ids, pos_file_mask)
                        
                        # Get negative embeddings
                        if graph_batch is not None:
                            neg_repo_indices = repo_indices[negative_indices]
                        else:
                            neg_repo_indices = torch.tensor(negative_indices, device=device)
                        
                        neg_input_ids = input_ids[negative_indices] if input_ids is not None else None
                        neg_attention_mask = attention_mask[negative_indices] if attention_mask is not None else None
                        neg_stat = batch_statistical_features[negative_indices] if batch_statistical_features is not None else None
                        neg_file_ids = file_input_ids[negative_indices] if file_input_ids is not None else None
                        neg_file_mask = file_attention_mask[negative_indices] if file_attention_mask is not None else None
                        negative_emb = model(graph_batch, neg_input_ids, neg_attention_mask, neg_repo_indices, neg_stat, neg_file_ids, neg_file_mask)
                        
                        # Load contrastive loss configuration
                        contrastive_config = transformer_config.get('contrastive_stage', {})
                        temperature = contrastive_config.get('temperature', 0.1)
                        contrastive_weighting = contrastive_config.get('class_weighting', {})
                        fp_weight = contrastive_weighting.get('fp_weight', 1.0) if contrastive_weighting.get('enabled', False) else 1.0
                        fn_weight = contrastive_weighting.get('fn_weight', 1.0) if contrastive_weighting.get('enabled', False) else 1.0
                        
                        # Compute contrastive loss
                        contrastive_loss_value = weighted_contrastive_loss_for_imbalanced(
                            anchor_emb, positive_emb, negative_emb, anchor_labels,
                            temperature=temperature, fp_weight=fp_weight, fn_weight=fn_weight
                        )
                        
                        # Compute KL divergence on embeddings if pretrained model is available
                        kl_loss_value = torch.tensor(0.0, device=device)
                        if pretrained_model is not None:
                            # Get reference embeddings from pretrained model (frozen)
                            with torch.no_grad():
                                reference_emb = pretrained_model(graph_batch, input_ids, attention_mask, repo_indices, batch_statistical_features, file_input_ids=file_input_ids, file_attention_mask=file_attention_mask)
                            
                            # Compute KL divergence between reference and finetuned embeddings
                            kl_loss_value = compute_kl_divergence_loss_embeddings(reference_emb, anchor_emb)
                        
                        # Combine contrastive loss and KL divergence
                        loss = contrastive_loss_value + kl_weight * kl_loss_value
                    
                    else:
                        # Standard fine-tuning or regular training path
                        # Use forward_classifier for contrastive_classifier mode, forward for standard mode
                        if use_contrastive_classifier:
                            outputs = model.forward_classifier(graph_batch, input_ids, attention_mask, repo_indices, batch_statistical_features, file_input_ids=file_input_ids, file_attention_mask=file_attention_mask)
                        else:
                            outputs = model(graph_batch, input_ids, attention_mask, repo_indices, batch_statistical_features, file_input_ids=file_input_ids, file_attention_mask=file_attention_mask)
                        loss = criterion(outputs, batch_labels)
                        
                        # Add KL divergence loss if fine-tuning is enabled
                        kl_loss_value = 0.0
                        if fine_tune_enabled and pretrained_model is not None:
                            # Compute original model logits (frozen model, eval mode)
                            with torch.no_grad():
                                if use_contrastive_classifier:
                                    original_outputs = pretrained_model.forward_classifier(graph_batch, input_ids, attention_mask, repo_indices, batch_statistical_features, file_input_ids=file_input_ids, file_attention_mask=file_attention_mask)
                                else:
                                    original_outputs = pretrained_model(graph_batch, input_ids, attention_mask, repo_indices, batch_statistical_features, file_input_ids=file_input_ids, file_attention_mask=file_attention_mask)
                            
                            # Compute KL divergence between original and tuned logits
                            kl_loss_value = compute_kl_divergence_loss(original_outputs, outputs)
                            loss = loss + kl_weight * kl_loss_value
                    
                    # Add regularization penalty if enabled
                    if regularization_penalty_weight > 0.0 and hasattr(model, 'get_regularization_penalty'):
                        reg_penalty = model.get_regularization_penalty(penalty_type=regularization_penalty_type, penalty_weight=regularization_penalty_weight)
                        loss = loss + reg_penalty
                    
                    scaler.scale(loss).backward()
                    # Apply gradient clipping to prevent extreme gradients
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()

                    total_loss += loss.item()
                    if fine_tune_enabled and pretrained_model is not None:
                        if isinstance(kl_loss_value, torch.Tensor):
                            total_kl_loss += kl_loss_value.item()
                        else:
                            total_kl_loss += float(kl_loss_value)
                    num_batches += 1
                    loss_str = f"{total_loss / max(1,num_batches):.4f}"
                    if fine_tune_enabled and pretrained_model is not None:
                        kl_val = kl_loss_value.item() if isinstance(kl_loss_value, torch.Tensor) else float(kl_loss_value)
                        if fine_tune_method == 'contrastive':
                            loss_str += f", kl_emb:{kl_val:.4f}"
                        else:
                            loss_str += f", kl:{kl_val:.4f}"
                    progress_bar.set_postfix({'loss': loss_str, 'bs': batch_size})

            avg_loss = total_loss / max(1, num_batches)
            avg_kl_loss = total_kl_loss / max(1, num_batches) if fine_tune_enabled and pretrained_model is not None else 0.0
            print(f"Epoch {epoch+1}/{epochs} avg loss: {avg_loss:.4f}", end="")
            if fine_tune_enabled and pretrained_model is not None:
                if fine_tune_method == 'contrastive':
                    print(f", avg KL embedding loss: {avg_kl_loss:.4f}")
                else:
                    print(f", avg KL loss: {avg_kl_loss:.4f}")
            else:
                print()

            # Evaluate on training set
            train_metrics = evaluate_multimodal_model(
                model, tokenizer, repo_to_idx, graph_features, repo_names, labels_all,
                train_idx, config, normalized_statistical_features, nlp=nlp, file_inputs=file_inputs_all,
                eval_config=eval_config
            )

            # Evaluate on test/validation set if provided
            eval_metrics = None
            if test_idx is not None and len(test_idx) > 0:
                eval_metrics = evaluate_multimodal_model(
                    model, tokenizer, repo_to_idx, graph_features, repo_names, labels_all,
                    test_idx, config, normalized_statistical_features, nlp=nlp,
                    optimize_threshold=not bool(
                        eval_config and eval_config.get("fixed_split_file")
                    ),
                    file_inputs=file_inputs_all,
                    eval_config=eval_config
                )

            current_val_f1 = eval_metrics['f1'] if eval_metrics else train_metrics['f1']
            scheduler.step(current_val_f1)

            # Early stopping logic
            if eval_metrics and (
                eval_metrics['f1'] > best_val_f1
                or (
                    eval_config
                    and eval_config.get("fixed_split_file")
                    and best_model_state is None
                )
            ):
                best_val_f1 = eval_metrics['f1']
                best_eval_metrics = dict(eval_metrics)
                patience_counter = 0
                # Save best model state
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                print(f"  New best validation F1: {best_val_f1:.4f}")
            else:
                patience_counter += 1
                print(f"  No improvement. Patience: {patience_counter}/{early_stopping_patience}")
                
                if patience_counter >= early_stopping_patience:
                    print(f"  Early stopping triggered after {epoch + 1} epochs")
                    if best_model_state is not None:
                        # Restore best model state
                        model.load_state_dict({k: v.to(device) for k, v in best_model_state.items()})
                        print(f"  Restored model to best validation F1: {best_val_f1:.4f}")
                    break


            # Log metrics
            epoch_data = {
                'epoch': epoch + 1,
                'train_loss': avg_loss,
                'train_metrics': train_metrics,
                'eval_metrics': eval_metrics,
                'best_val_f1': best_val_f1,
                'patience_counter': patience_counter,
                # 'current_lr': optimizer.param_groups[0]['lr'],
                'config': {
                    'learning_rate': learning_rate,
                    'batch_size': batch_size,
                    'gnn_hidden': gnn_hidden,
                    'gnn_layers': gnn_layers,
                    'fusion_hidden': fusion_hidden,
                    'dropout': dropout,
                    'weight_decay': weight_decay,
                    'label_smoothing': label_smoothing,
                    'gradient_clip_norm': gradient_clip_norm
                }
            }
            
            # Add fine-tuning metrics if enabled
            if fine_tune_enabled and pretrained_model is not None and pretrained_model_name is not None:
                epoch_data['kl_loss'] = avg_kl_loss
                epoch_data['fine_tune_config'] = {
                    'pretrained_model': pretrained_model_name,
                    'kl_weight': kl_weight
                }
            
            # Save metrics to file
            with open(metrics_file, 'a') as f:
                f.write(json.dumps(epoch_data) + '\n')




        # end training

        if not is_final and best_eval_metrics is not None:
            cv_metrics_list.append(best_eval_metrics)
        if is_final:
            if eval_config and eval_config.get("fixed_split_file"):
                assert best_model_state is not None, "No validation checkpoint saved"

                model.load_state_dict({
                    k: v.to(device)
                    for k, v in best_model_state.items()
                })

                print(
                    f"[Fixed CV] Restored best validation checkpoint "
                    f"(F1={best_val_f1:.4f})"
                )

            write_cached_transformer_model(config, exp_name, class_obj, model, stat_scaler_params, model_name=model_name, file_max_length=file_max_length)
            print(f"Saved multi-modal model (with file support) and metadata to cache")

    if len(cv_metrics_list) > 0:
        f1_scores = [m['f1'] for m in cv_metrics_list]
        acc_scores = [m.get('accuracy', 0) for m in cv_metrics_list]
        print(f"[MultiModal] 5-fold CV summary: F1 = {np.mean(f1_scores):.4f} ± {np.std(f1_scores):.4f}, "
              f"Accuracy = {np.mean(acc_scores):.4f} ± {np.std(acc_scores):.4f}")

    return model, tokenizer, repo_to_idx


def eval_multimodal_features_cached(config, repo_names, exp_name, class_obj, return_embeddings=False, cclient=None, statistical=None, date=None, eval_config=None, enable_shap=False, shap_config=None, true_labels=None, raw_statistical=None, file_contents=None, dropped_features=None, identifier_key="repo_name", return_after_graph=True):
    """
    Evaluate multi-modal model on operational data (cached version).
    Similar to eval_nlp_features_cached_transformer but for multimodal models.
    
    Args:
        config: Configuration dictionary
        repo_names: List of repository names to evaluate (must be in order for positional indexing)
        exp_name: Experiment name used as cache key
        class_obj: Class object ('repo', 'actor', etc.)
        dropped_features: List of feature names to drop (e.g., from variants config)
        return_embeddings: Whether to return embeddings alongside predictions
        cclient: ClickHouse client for graph relationship queries
        statistical: Statistical features (if not provided, will be computed)
        date: Date for data filtering
        eval_config: Evaluation configuration
        enable_shap: Whether to perform SHAP analysis
        shap_config: SHAP-specific configuration
        true_labels: True labels for the samples (for saving alongside embeddings)
        raw_statistical: Raw (unnormalized) statistical features for saving
    
    Returns:
        DataFrame with predictions and optionally SHAP analysis results
    """
    
    # Ensure repo_names is a list for consistent positional indexing
    if isinstance(repo_names, (pd.Series, pd.Index)):
        repo_names = repo_names.tolist()
    if len(repo_names) == 0:
        raise ValueError("repo_names is empty")

    # repo_names = list(set(repo_names))
    # Get transformer config first to get model_name before using it
    transformer_config = config.get('transformer', {})
    config_model_name = transformer_config.get('model_name', 'answerdotai/ModernBERT-base')
    max_length = transformer_config.get('max_length', 128)
    
    # Load cached multimodal model
    cached_model, model_metadata = load_cached_transformer_model(config, exp_name, class_obj)
    if cached_model is None:
        raise ValueError(f"No cached multimodal model found for experiment: {exp_name}")
    
    # Check if model is a multimodal model (supports both types)
    if not hasattr(cached_model, 'gnn') or not hasattr(cached_model, 'nlp_encoder'):
        raise ValueError(f"Cached model is not a multimodal model: {type(cached_model)}")
    
    # Check if it's the contrastive classifier type
    is_contrastive_classifier = hasattr(cached_model, 'forward_classifier')
    if is_contrastive_classifier:
        print(f"[Eval] Using MultiModalContrastiveClassifier model")
    else:
        print(f"[Eval] Using MultiModalModelFileContents model")
    
    model = cached_model
    # Use model_name from metadata if available (to match the tokenizer used during training),
    # otherwise fall back to config (for backward compatibility with old cached models)
    model_name = model_metadata.get('model_name', config_model_name) if model_metadata else config_model_name
    if model_name != config_model_name:
        print(f"[Eval] Using model_name from cached metadata: {model_name} (config had: {config_model_name})")
    # Use the model_name from metadata to load the matching tokenizer
    tokenizer = get_tokenizer(model, model_name=model_name)
    
    # Set up device
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    model = model.to(device)
    
    batch_size = transformer_config.get('inference_batch_size', 128)
    use_mixed_precision = transformer_config.get('training', {}).get('use_mixed_precision', True)
    
    # Check if graph features should be used based on eval_config

    multimodal_config = eval_config['multimodal']
    use_graph = multimodal_config.get('graph', False)
    use_nlp = multimodal_config.get('nlp', False)
    use_stat = multimodal_config.get('statistical', False)
    use_content = multimodal_config.get('content', False)

    graph_features = None
    # repo_to_idx = {}
    
    if use_graph:
        # Load graph features needed for multimodal inference
        output_dir = Path(config['output_dir'])
        if date is None:
            relationships_file = output_dir / exp_name / "relationships.parquet"
        else:
            relationships_file = output_dir / exp_name / f"relationships_{date}.parquet"
        # create directory if it doesn't exist
        relationships_file.parent.mkdir(parents=True, exist_ok=True)
        
        if not relationships_file.exists():
            print("Graph relationships not found, generating...")
            # Generate graph relationships
            actor_names = []  # We'll only use repos for operational evaluation
            if cclient is None:
                # Try to create a clickhouse client if none provided
                import clickhouse_connect
                cclient = clickhouse_connect.get_client(host=__import__("os").getenv("CLICKHOUSE_HOST", "localhost"), port=int(__import__("os").getenv("CLICKHOUSE_PORT", "28123")), username=__import__("os").getenv("CLICKHOUSE_USER", "default"), password=__import__("os").getenv("CLICKHOUSE_PASSWORD", ""))
            relationships, repo_first_seen, actor_first_seen = get_relationships_from_repo_list(repo_names, actor_names, cclient)
            
            # Save relationships for future use
            relationships.to_parquet(relationships_file)
            print("Saved to :", relationships_file)
        else:
            print(f"Loading graph relationships from: {relationships_file}")
            relationships = pd.read_parquet(relationships_file, engine="pyarrow")
            # Compute first_seen from loaded data if created_at is available
            repo_first_seen = {}
            actor_first_seen = {}
            if 'created_at' in relationships.columns and len(relationships) > 0:
                relationships['created_at'] = pd.to_datetime(relationships['created_at'])
                repo_first_seen = relationships.groupby('repo_name')['created_at'].min().to_dict()
                actor_first_seen = relationships.groupby('actor_login')['created_at'].min().to_dict()

        if return_after_graph:
            return None
        use_modernbert_node_features = multimodal_config.get('use_modernbert_node_features', False)
        graph_features = get_graph_dataframe(relationships, repo_names, config=config, 
                                            repo_first_seen=repo_first_seen, actor_first_seen=actor_first_seen, use_modernbert_node_features=use_modernbert_node_features)
        # repo_name_set = set(graph_features._repo_names)
        # repo_names = [r for r in repo_names if r in repo_name_set]


    # Prepare statistical features if the model expects them
    stat_df = None
    if use_stat:
        if statistical is not None:
            stat_df = statistical.copy().reset_index(drop=True)

            if len(stat_df) != len(repo_names):
                raise ValueError(
                    "Statistical features and repository names are misaligned"
                )

            print("[Eval] Using provided local statistical features")
        else:
            stat_df = get_stat_features(repo_names, actor_logins=[], event_data=config.get('event_data', '2020_apr2025'), identifier_key=identifier_key).drop_duplicates(identifier_key)
            # need to join with eval_repo_names to ensure correct order. fill with 0's if missing
        
            # Keep only numeric columns and align to eval_repo_names_final order
            stat_df = pd.merge(
                pd.DataFrame({identifier_key: repo_names}),
                stat_df,
                on=identifier_key,
                how="left"
            )
            # Drop standard metadata columns
            columns_to_drop = ["actor_login", "actor_id", "repo_id", "repo_name", "package_name", "creation_date"]
            # Also drop variant-specified features if provided
            if dropped_features:
                columns_to_drop.extend(dropped_features)
            stat_df = stat_df.drop(columns=columns_to_drop, errors='ignore')
        scaler = StandardScaler()
        mean = model_metadata.get("stat_scaler_params", {}).get("mean")
        std = model_metadata.get("stat_scaler_params", {}).get("std")
        scaler.mean_ = np.array(mean)
        scaler.scale_ = np.array(std)
        scaler.n_features_in_ = len(scaler.mean_)
        stat_df = pd.DataFrame(
            scaler.transform(stat_df.fillna(0)),
            columns=stat_df.columns,
            index=stat_df.index
        )

    file_inputs_all = None
    if use_content:
        # Prepare file contents if the model expects them
        if file_contents is None:
            raise ValueError("File contents must be provided for evaluation when 'file_contents' modality is enabled")
        # Validate that file_contents is already aligned with repo_names order
        # (alignment should be done by caller - main.py handles this for full_eval and evals modes)
        if identifier_key in file_contents.columns:
            # Check if order already matches - if not, raise error to catch misalignment early
            if len(file_contents) != len(repo_names):
                raise ValueError(f"file_contents length {len(file_contents)} does not match repo_names length {len(repo_names)}")
            if not file_contents[identifier_key].equals(pd.Series(repo_names)):
                # Order doesn't match - reindex to fix (but this should not happen if main.py alignment works correctly)
                print(f"Warning: file_contents order does not match repo_names, reindexing (this should not happen if alignment in main.py is correct)")
                file_contents = file_contents.set_index(identifier_key)
                file_contents = file_contents.reindex(repo_names)
                file_contents = file_contents.reset_index()
                # Validate after reindexing
                if file_contents[identifier_key].isna().any():
                    raise ValueError(f"Reindexing failed: Found NaN repo_names in file_contents after reindexing")
                if not file_contents[identifier_key].equals(pd.Series(repo_names)):
                    raise ValueError(f"Reindexing failed: file_contents order still does not match repo_names after reindexing")
        file_contents["readme"] = (
            file_contents["readme"]
            .fillna("")
            .replace({None: ""})
        )
        # Get file_max_length from eval_config if available, otherwise from model_metadata, otherwise from transformer_config
        file_config = config.get('file_contents', {})
        if eval_config is not None and 'file_contents' in eval_config:
            eval_file_config = eval_config.get('file_contents', {})
            file_max_length = eval_file_config.get('max_length', model_metadata.get('file_max_length', file_config.get('max_length', 256))) if model_metadata else eval_file_config.get('max_length', file_config.get('max_length', 256))
        else:
            file_max_length = model_metadata.get('file_max_length', transformer_config.get('file_max_length', 256)) if model_metadata else transformer_config.get('file_max_length', 256)
        file_inputs_all = tokenizer(
            list(file_contents["readme"]),
            return_tensors='pt',
            truncation=True,
            max_length=file_max_length,
            padding=True
        )
        file_inputs_all = {k: v.to(device, non_blocking=True) for k, v in file_inputs_all.items()}


    # Create positional indices for evaluation (0, 1, 2, ...) matching repo_names order
    # These indices directly map to positions in repo_names, file_inputs_all, text_inputs_all, etc.
    indices = torch.arange(len(repo_names), dtype=torch.long)
    labels = true_labels  # Dummy labels since we don't have true labels for eval
    if labels is None:
        labels = torch.arange(len(repo_names)) % 2
    
    # Validate indices are in bounds
    assert indices.max().item() < len(repo_names), \
        f"Max index {indices.max().item()} >= len(repo_names) {len(repo_names)}"
    
    # Call evaluate_multimodal_model with embedding extraction if requested
    if return_embeddings:
        eval_results, predictions_array, probabilities_array = evaluate_multimodal_model(
            model, tokenizer, None, graph_features, repo_names, labels, indices, config, 
            stat_df, nlp=use_nlp, return_preds=True, optimize_threshold=False, 
            extract_embeddings=True, file_inputs=file_inputs_all if use_content else None,
            eval_config=eval_config
        )
        # Extract embeddings from results
        embeddings = eval_results.get('embeddings', {})
    else:
        _, predictions_array, probabilities_array = evaluate_multimodal_model(
            model, tokenizer, None, graph_features, repo_names, labels, indices, config, 
            stat_df, nlp=use_nlp, return_preds=True, optimize_threshold=False, 
            file_inputs=file_inputs_all if use_content else None,
            eval_config=eval_config
        )
        embeddings = None
    
    # Create base results
    results_data = {identifier_key: repo_names}
    results_data["predicted_label"] = predictions_array
    results_data["prediction_prob_0"] = probabilities_array[:, 0]
    results_data["prediction_prob_1"] = probabilities_array[:, 1]
    
    results_df = pd.DataFrame(results_data)
    
    # Save embeddings if requested and available
    if return_embeddings and embeddings is not None:
        # Create embeddings output directory
        output_dir = Path(config.get('output_dir', '.'))
        # Use different directory for full eval to avoid overwriting ground truth embeddings
        if date is not None:
            embeddings_dir = output_dir / 'full_eval' / date / exp_name / 'embeddings'
        else:
            embeddings_dir = output_dir / 'evals' / exp_name / 'embeddings'
        embeddings_dir.mkdir(parents=True, exist_ok=True)
        
        # Save embeddings for each modality
        timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
        for modality, embedding_array in embeddings.items():
            if embedding_array is not None:
                embedding_file = embeddings_dir / f'{modality}_{timestamp}.npy'
                np.save(embedding_file, embedding_array)
                print(f"Saved {modality} embeddings to: {embedding_file}")
        
        # Also save a combined file with all embeddings
        combined_file = embeddings_dir / f'all_embeddings_{timestamp}.npz'
        valid_embeddings = {k: v for k, v in embeddings.items() if v is not None}
        if valid_embeddings:
            np.savez(combined_file, **valid_embeddings)
            print(f"Saved combined embeddings to: {combined_file}")
        
        # Save predicted labels
        predictions_file = embeddings_dir / f'predictions_{timestamp}.npy'
        np.save(predictions_file, predictions_array)
        print(f"Saved predicted labels to: {predictions_file}")
        
        # Save prediction probabilities
        probabilities_file = embeddings_dir / f'probabilities_{timestamp}.npy'
        np.save(probabilities_file, probabilities_array)
        print(f"Saved prediction probabilities to: {probabilities_file}")
        
        # Save true labels if provided
        if true_labels is not None:
            labels_file = embeddings_dir / f'true_labels_{timestamp}.npy'
            labels_array = np.array(true_labels)
            np.save(labels_file, labels_array)
            print(f"Saved true labels to: {labels_file}")
        
        # Save raw statistical features if provided
        if raw_statistical is not None:
            # Save as parquet for preserving column names and data types
            raw_stat_file = embeddings_dir / f'raw_statistical_features_{timestamp}.parquet'
            raw_statistical.to_parquet(raw_stat_file, index=False)
            print(f"Saved raw statistical features to: {raw_stat_file}")
        
        # Save metadata about the embeddings
        metadata = {
            'timestamp': timestamp,
            'experiment_name': exp_name,
            'num_samples': len(repo_names),
            'repo_names': repo_names,
            'modalities': list(valid_embeddings.keys()),
            'embedding_shapes': {k: v.shape for k, v in valid_embeddings.items()},
            'has_true_labels': true_labels is not None,
            'has_raw_statistical': raw_statistical is not None,
            'config_summary': {
                'use_graph': use_graph,
                'use_nlp': use_nlp, 
                'use_stat': use_stat
            }
        }
        if true_labels is not None:
            metadata['labels_shape'] = labels_array.shape
            metadata['label_distribution'] = {
                'num_benign': int(np.sum(labels_array == 0)),
                'num_malicious': int(np.sum(labels_array == 1))
            }
        if raw_statistical is not None:
            if isinstance(raw_statistical, pd.DataFrame):
                metadata['raw_statistical_shape'] = raw_statistical.shape
                metadata['raw_statistical_columns'] = list(raw_statistical.columns)
            else:
                metadata['raw_statistical_shape'] = raw_statistical.shape
                
        metadata_file = embeddings_dir / f'metadata_{timestamp}.json'
        import json
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        print(f"Saved embedding metadata to: {metadata_file}")
        
        # Store embeddings reference in results attributes
        results_df.attrs['embeddings'] = embeddings
        results_df.attrs['embeddings_saved_to'] = str(embeddings_dir)
    
    
    return results_df




import pandas as pd
import numpy as np
from github_utils import read_report_file, get_github_events_by_actor, get_github_events_by_repo, get_features_from_ids
# from ground_truth.model_integration import run_ground_truth_pipeline
from pathlib import Path
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import chi2, SelectKBest
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, matthews_corrcoef, roc_curve
import re
import json
import os
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
import torch
from transformers import AutoModel
from torch.optim import AdamW
import hashlib

import torch.nn.functional as F
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import random
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler
import functools
from ..transformer_dataset import ContrastiveDataset, RepoNameDataset
from model.models.ContrastiveModel import ContrastiveModel, contrastive_loss, weighted_contrastive_loss_for_imbalanced
from model.models.ClassificationModel import ClassificationModel
from ..transformer_utils import load_cached_transformer_model, write_cached_transformer_model, get_tokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

def pretrain(config, repo_names, y=None, train_idx=None, test_idx=None):
    """
    Denoising autoencoder pretraining for ModernBERT using masked language modeling.
    Uses the existing ContrastiveModel structure for consistency.
    
    Args:
        config: Configuration dictionary
        repo_names: List of repository names for pretraining
        y: Labels (optional, not used in pretraining)
        train_idx: Indices of training samples (optional)
        test_idx: Indices of test samples (optional)
    
    Returns:
        pretrained_model: ContrastiveModel with pretrained encoder
        tokenizer: tokenizer used (with special tokens)
        stats: dict with training stats/paths
    """
    # Validate inputs
    if not repo_names or len(repo_names) == 0:
        raise ValueError("repo_names cannot be empty")
    
    if not isinstance(repo_names, (list, np.ndarray, pd.Series)):
        repo_names = list(repo_names)
    
    print(f"Starting MLM pretraining with {len(repo_names)} repository names")
    
    # --------- Config ---------
    transformer_cfg = config.get('transformer', {})
    model_name = transformer_cfg.get('model_name', 'answerdotai/ModernBERT-base')
    embedding_dim = transformer_cfg.get('embedding_dim', 768)
    projection_dim = transformer_cfg.get('projection_dim', 128)

    pre_cfg = config.get('pretrain', {})
    pt_epochs = int(pre_cfg.get('num_epochs', 5))
    pt_batch_size = int(pre_cfg.get('batch_size', 64))
    pt_lr = float(pre_cfg.get('learning_rate', 2e-5))
    pt_max_len = int(pre_cfg.get('max_length', transformer_cfg.get('max_length', 128)))
    pt_mask_prob = float(pre_cfg.get('mask_prob', 0.15))  # standard MLM masking prob
    pt_compile = bool(pre_cfg.get('compile', False))
    pt_use_amp = bool(transformer_cfg.get('training', {}).get('use_mixed_precision', True))
    pt_workers = int(transformer_cfg.get('training', {}).get('num_workers', 8))
    pt_pin_mem = bool(transformer_cfg.get('training', {}).get('pin_memory', True))
    pt_persist = bool(transformer_cfg.get('training', {}).get('persistent_workers', True))
    pt_prefetch = int(transformer_cfg.get('training', {}).get('prefetch_factor', 2))
    pt_fused = bool(transformer_cfg.get('training', {}).get('fused_optimizer', True))
    cache_after = bool(pre_cfg.get('save_to_cache', True))
    cache_exp_name = pre_cfg.get('exp_name', 'pretrained_mlm')
    cache_class_obj = pre_cfg.get('class_obj', 'repo')

    # Validate configuration
    if pt_epochs <= 0:
        raise ValueError("num_epochs must be positive")
    if pt_batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if pt_lr <= 0:
        raise ValueError("learning_rate must be positive")
    if pt_mask_prob <= 0 or pt_mask_prob >= 1:
        raise ValueError("mask_prob must be between 0 and 1")
    
    print(f"Configuration: epochs={pt_epochs}, batch_size={pt_batch_size}, lr={pt_lr}, mask_prob={pt_mask_prob}")

    output_dir = Path(config.get('output_dir', '.'))
    metrics_dir = output_dir / 'pretrain_metrics' / cache_exp_name / cache_class_obj
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = metrics_dir / 'epoch_metrics.jsonl'

    # --------- Data subset (optional) ---------
    # If train_idx is provided, restrict pretraining to that subset; else use all repo_names
    if train_idx is not None and len(train_idx) > 0:
        texts = [repo_names[i] for i in train_idx]
    else:
        texts = repo_names.tolist() if hasattr(repo_names, 'tolist') else list(repo_names)

    # --------- Check for cached model first ---------
    if cache_after:
        cached_model, model_metadata = load_cached_transformer_model(config, cache_exp_name, cache_class_obj, model_name)
        if cached_model is not None:
            print(f"Using cached pretrained model for exp='{cache_exp_name}', class='{cache_class_obj}'")
            # Use model_name from metadata if available (to match the tokenizer used during training),
            # otherwise fall back to config (for backward compatibility with old cached models)
            cached_model_name = model_metadata.get('model_name', model_name) if model_metadata else model_name
            if cached_model_name != model_name:
                print(f"[Pretrain] Using model_name from cached metadata: {cached_model_name} (config had: {model_name})")
            # Get tokenizer for consistency
            tokenizer = get_tokenizer(cached_model, model_name=cached_model_name)
            return cached_model, tokenizer, {'cached': True, 'metrics_file': str(metrics_file)}

    # --------- Encoder / Tokenizer ---------
    base_encoder = AutoModel.from_pretrained(model_name)
    tokenizer = get_tokenizer(base_encoder, model_name)

    mask_id = tokenizer.mask_token_id
    if mask_id is None:
        raise ValueError(f"Model {model_name} doesn't have a mask token, required for MLM pretraining")

    # --------- Create dataset using existing RepoNameDataset ---------
    pretrain_dataset = RepoNameDataset(
        texts, 
        tokenizer, 
        max_length=pt_max_len,
        format_repo_names=True  # Use formatted repo names with [USER] and [REPO] tokens
    )
    
    # Create custom dataset for MLM that wraps RepoNameDataset
    class MLMDataset(Dataset):
        def __init__(self, base_dataset, mask_prob, mask_id):
            self.base_dataset = base_dataset
            self.mask_prob = mask_prob
            self.mask_id = mask_id

        def __len__(self):
            return len(self.base_dataset)

        def __getitem__(self, idx):
            item = self.base_dataset[idx]
            input_ids = item['input_ids'].clone()
            attention_mask = item['attention_mask']
            
            # Create labels (original tokens)
            labels = input_ids.clone()
            
            # Mask random tokens for MLM
            special_tokens = {tokenizer.cls_token_id, tokenizer.sep_token_id, 
                            tokenizer.pad_token_id, tokenizer.mask_token_id}
            
            # Only mask non-special tokens that are not padding
            maskable = (attention_mask == 1) & (~torch.isin(input_ids, torch.tensor(list(special_tokens))))
            
            # Random masking
            prob = torch.rand_like(input_ids.float())
            mask_positions = (prob < self.mask_prob) & maskable
            
            # Set labels to -100 for non-masked positions (ignore in loss)
            labels[~mask_positions] = -100
            
            # Replace masked positions with [MASK] token
            input_ids[mask_positions] = self.mask_id
            
            return {
                'input_ids': input_ids,
                'attention_mask': attention_mask,
                'labels': labels
            }

    mlm_dataset = MLMDataset(pretrain_dataset, pt_mask_prob, mask_id)
    train_loader = DataLoader(
        mlm_dataset,
        batch_size=pt_batch_size,
        shuffle=True,
        num_workers=pt_workers,
        pin_memory=pt_pin_mem,
        persistent_workers=pt_persist if pt_workers > 0 else False,
        prefetch_factor=pt_prefetch if pt_workers > 0 else 2
    )

    # --------- MLM Training Setup ---------
    # Use standard MLM with the encoder only
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    base_encoder.to(device)
    
    # Initialize MLM head properly before training
    vocab_size = len(tokenizer)
    mlm_head = nn.Linear(embedding_dim, vocab_size).to(device)
    
    # Initialize weights properly for better training stability
    nn.init.normal_(mlm_head.weight, mean=0.0, std=0.02)
    nn.init.zeros_(mlm_head.bias)
    
    # Use standard CrossEntropy loss for MLM
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    
    # Setup optimizer with L2 weight decay (AdamW)
    # Don't decay biases/LayerNorm (common transformer practice)
    decay, no_decay = [], []
    for n, p in base_encoder.named_parameters():
        if p.requires_grad:
            if n.endswith("bias") or "LayerNorm" in n or "layer_norm" in n:
                no_decay.append(p)
            else:
                decay.append(p)
    
    # Add MLM head parameters to optimizer
    decay.append(mlm_head.weight)
    no_decay.append(mlm_head.bias)
    
    optimizer = AdamW(
        [
            {"params": decay, "weight_decay": 0.01},
            {"params": no_decay, "weight_decay": 0.0}
        ],
        lr=pt_lr,
        fused=pt_fused
    )
    
    # Add learning rate scheduler for better convergence
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=pt_epochs, eta_min=pt_lr * 0.1)
    
    scaler = torch.amp.GradScaler(enabled=pt_use_amp)

    # Optional: compile for speed
    if pt_compile:
        base_encoder = torch.compile(base_encoder, mode='reduce-overhead')

    # Configure for optimal performance
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision('medium')

    # --------- Training loop ---------
    epoch_stats = []
    for epoch in range(1, pt_epochs + 1):
        base_encoder.train()
        mlm_head.train()
        total_loss = 0.0
        n_tokens = 0
        pbar = tqdm(train_loader, desc=f"[MLM] Epoch {epoch}/{pt_epochs}")
        
        for batch in pbar:
            input_ids = batch['input_ids'].to(device, non_blocking=True)
            attention_mask = batch['attention_mask'].to(device, non_blocking=True)
            labels = batch['labels'].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=pt_use_amp):
                # Forward pass through encoder
                outputs = base_encoder(input_ids=input_ids, attention_mask=attention_mask)
                
                # Get logits for MLM prediction
                sequence_output = outputs.last_hidden_state
                prediction_scores = mlm_head(sequence_output)
                
                # Compute MLM loss
                loss = criterion(prediction_scores.view(-1, vocab_size), labels.view(-1))

            if pt_use_amp:
                scaler.scale(loss).backward()
                # Add gradient clipping for stability
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(base_encoder.parameters(), max_norm=1.0)
                torch.nn.utils.clip_grad_norm_(mlm_head.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                # Add gradient clipping for stability
                torch.nn.utils.clip_grad_norm_(base_encoder.parameters(), max_norm=1.0)
                torch.nn.utils.clip_grad_norm_(mlm_head.parameters(), max_norm=1.0)
                optimizer.step()

            bs = labels.size(0)
            valid_tokens = (labels != -100).sum().item()
            n_tokens += valid_tokens
            total_loss += loss.item() * bs
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        avg_loss = total_loss / max(1, len(train_loader))
        # Clamp perplexity to reasonable range to avoid overflow
        ppl = np.exp(min(10.0, avg_loss))  # clamp to prevent extremely high values
        rec = {'epoch': epoch, 'loss': avg_loss, 'ppl': ppl, 'tokens': int(n_tokens)}
        epoch_stats.append(rec)
        
        # Step the scheduler
        scheduler.step()
        
        with open(metrics_file, 'a') as f:
            f.write(json.dumps(rec) + '\n')
        print(f"[MLM] Epoch {epoch}: loss={avg_loss:.4f}, ppl≈{ppl:.2f}")

    # --------- Write out the BERT encoder directly ---------
    # Remove the temporary MLM head before saving
    if hasattr(base_encoder, 'mlm_head'):
        delattr(base_encoder, 'mlm_head')

    # Cache for reuse (optional)
    if cache_after:
        try:
            write_cached_transformer_model(config, cache_exp_name, cache_class_obj, base_encoder, model_name=model_name)
            print(f"Pretrained encoder cached under exp='{cache_exp_name}', class='{cache_class_obj}'.")
        except Exception as e:
            print(f"WARNING: failed to cache pretrained encoder: {e}")

    return base_encoder, tokenizer, {'metrics_file': str(metrics_file), 'epochs': epoch_stats}




def evaluate_contrastive_model(model, tokenizer, repo_names, labels, indices, max_length, device, use_mixed_precision=True, batch_size=32):
    """
    Evaluate contrastive model performance on a dataset.
    
    Args:
        model: The contrastive model to evaluate
        tokenizer: The tokenizer
        repo_names: List of repository names
        labels: List of true labels (0/1)
        indices: Indices of samples to evaluate
        max_length: Maximum sequence length
        device: Device to run evaluation on
        use_mixed_precision: Whether to use mixed precision
        batch_size: Batch size for evaluation
    
    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    
    # Prepare evaluation data
    eval_repo_names = [repo_names[i] for i in indices]
    eval_labels = [labels[i] for i in indices]
    
    # Get embeddings for all samples
    all_embeddings = []
    with torch.no_grad():
        for i in range(0, len(eval_repo_names), batch_size):
            batch_repo_names = eval_repo_names[i:i+batch_size]
            
            # Tokenize batch
            inputs = tokenizer(batch_repo_names, return_tensors="pt", truncation=True,
                             max_length=max_length, padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Get embeddings with mixed precision
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_mixed_precision):
                embeddings = model(inputs['input_ids'], inputs['attention_mask'])
            
            all_embeddings.extend(embeddings.cpu().numpy())
    
    # Convert to numpy arrays
    embeddings_array = np.array(all_embeddings)
    labels_array = np.array(eval_labels)
    
    # Compute pairwise similarities for classification
    # For each sample, compute similarity to class centroids
    class_0_indices = np.where(labels_array == 0)[0]
    class_1_indices = np.where(labels_array == 1)[0]
    
    if len(class_0_indices) > 0 and len(class_1_indices) > 0:
        # Compute class centroids
        centroid_0 = embeddings_array[class_0_indices].mean(axis=0)
        centroid_1 = embeddings_array[class_1_indices].mean(axis=0)
        
        # Compute similarities to centroids
        sim_to_0 = np.dot(embeddings_array, centroid_0) / (np.linalg.norm(embeddings_array, axis=1) * np.linalg.norm(centroid_0))
        sim_to_1 = np.dot(embeddings_array, centroid_1) / (np.linalg.norm(embeddings_array, axis=1) * np.linalg.norm(centroid_1))
        
        # Predict based on higher similarity
        predictions = (sim_to_1 > sim_to_0).astype(int)
        confidence_scores = sim_to_1 - sim_to_0  # Difference as confidence
        
        # Compute overall metrics
        accuracy = accuracy_score(labels_array, predictions)
        precision = precision_score(labels_array, predictions, zero_division=0)
        recall = recall_score(labels_array, predictions, zero_division=0)
        f1 = f1_score(labels_array, predictions, zero_division=0)
        mcc = matthews_corrcoef(labels_array, predictions)
        
        # Compute per-class metrics
        precision_per_class = precision_score(labels_array, predictions, average=None, zero_division=0)
        recall_per_class = recall_score(labels_array, predictions, average=None, zero_division=0)
        f1_per_class = f1_score(labels_array, predictions, average=None, zero_division=0)
        
        # Extract benign (class 0) and malicious (class 1) metrics
        benign_precision = precision_per_class[0] if len(precision_per_class) > 0 else 0.0
        benign_recall = recall_per_class[0] if len(recall_per_class) > 0 else 0.0
        benign_f1 = f1_per_class[0] if len(f1_per_class) > 0 else 0.0
        
        malicious_precision = precision_per_class[1] if len(precision_per_class) > 1 else 0.0
        malicious_recall = recall_per_class[1] if len(recall_per_class) > 1 else 0.0
        malicious_f1 = f1_per_class[1] if len(f1_per_class) > 1 else 0.0
        
        # Compute per-class accuracy
        benign_predictions = predictions[labels_array == 0]
        benign_labels = labels_array[labels_array == 0]
        benign_accuracy = accuracy_score(benign_labels, benign_predictions) if len(benign_labels) > 0 else 0.0
        
        malicious_predictions = predictions[labels_array == 1]
        malicious_labels = labels_array[labels_array == 1]
        malicious_accuracy = accuracy_score(malicious_labels, malicious_predictions) if len(malicious_labels) > 0 else 0.0
        
        # Compute AUC if we have both classes
        try:
            auc = roc_auc_score(labels_array, confidence_scores)
        except:
            auc = 0.0
        
        # Compute ROC curve data at 0.05 threshold increments
        # Normalize confidence scores to [0, 1] range for ROC curve computation
        roc_data = None
        try:
            if len(np.unique(labels_array)) > 1:  # Need at least 2 classes
                # Normalize confidence scores to probability-like range [0, 1]
                min_conf = confidence_scores.min()
                max_conf = confidence_scores.max()
                if max_conf > min_conf:
                    normalized_scores = (confidence_scores - min_conf) / (max_conf - min_conf)
                else:
                    normalized_scores = confidence_scores
                roc_data = compute_roc_curve_data(labels_array, normalized_scores, threshold_step=0.05)
        except Exception as e:
            print(f"Warning: Failed to compute ROC curve data: {e}")
            roc_data = None
    else:
        # Can't compute meaningful metrics without both classes
        accuracy = precision = recall = f1 = auc = mcc = 0.0
        benign_accuracy = benign_precision = benign_recall = benign_f1 = 0.0
        malicious_accuracy = malicious_precision = malicious_recall = malicious_f1 = 0.0
        predictions = np.zeros_like(labels_array)
        roc_data = None
    
    model.train()  # Return to training mode
    
    results = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'mcc': mcc,
        'benign_accuracy': benign_accuracy,
        'benign_precision': benign_precision,
        'benign_recall': benign_recall,
        'benign_f1': benign_f1,
        'malicious_accuracy': malicious_accuracy,
        'malicious_precision': malicious_precision,
        'malicious_recall': malicious_recall,
        'malicious_f1': malicious_f1,
        'num_samples': len(eval_labels),
        'class_distribution': {
            'class_0': int(np.sum(labels_array == 0)),
            'class_1': int(np.sum(labels_array == 1))
        }
    }
    
    # Add ROC curve data if computed
    if roc_data is not None:
        results['roc_curve'] = roc_data
    
    return results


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


def evaluate_classification_model(model, tokenizer, repo_names, labels, indices, max_length, device, use_mixed_precision=True, batch_size=32):
    """
    Evaluate classification model performance on a dataset.
    
    Args:
        model: The classification model to evaluate
        tokenizer: The tokenizer
        repo_names: List of repository names
        labels: List of true labels (0/1)
        indices: Indices of samples to evaluate
        max_length: Maximum sequence length
        device: Device to run evaluation on
        use_mixed_precision: Whether to use mixed precision
        batch_size: Batch size for evaluation
    
    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    
    # Prepare evaluation data
    eval_repo_names = [repo_names[i] for i in indices]
    eval_labels = [labels[i] for i in indices]
    
    # Get predictions for all samples
    all_predictions = []
    all_probabilities = []
    
    with torch.no_grad():
        for i in range(0, len(eval_repo_names), batch_size):
            batch_repo_names = eval_repo_names[i:i+batch_size]
            
            # Tokenize batch
            inputs = tokenizer(batch_repo_names, return_tensors="pt", truncation=True,
                             max_length=max_length, padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Get predictions with mixed precision
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_mixed_precision):
                logits = model(inputs['input_ids'], inputs['attention_mask'])
                probabilities = F.softmax(logits, dim=-1)
                predictions = torch.argmax(logits, dim=-1)
            
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
    
    # Convert to numpy arrays
    predictions_array = np.array(all_predictions)
    probabilities_array = np.array(all_probabilities)
    labels_array = np.array(eval_labels)
    
    # Compute overall metrics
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
    # Use probability of positive class (class 1) for AUC and ROC curve
    positive_probs = probabilities_array[:, 1] if probabilities_array.shape[1] > 1 else probabilities_array[:, 0]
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
    
    model.train()  # Return to training mode
    
    results = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'mcc': mcc,
        'benign_accuracy': benign_accuracy,
        'benign_precision': benign_precision,
        'benign_recall': benign_recall,
        'benign_f1': benign_f1,
        'malicious_accuracy': malicious_accuracy,
        'malicious_precision': malicious_precision,
        'malicious_recall': malicious_recall,
        'malicious_f1': malicious_f1,
        'num_samples': len(eval_labels),
        'class_distribution': {
            'class_0': int(np.sum(labels_array == 0)),
            'class_1': int(np.sum(labels_array == 1))
        }
    }
    
    # Add ROC curve data if computed
    if roc_data is not None:
        results['roc_curve'] = roc_data
    
    return results




def get_nlp_features_transformer(config, repo_names, exp_name, class_obj, y=None, train_idx=None, test_idx=None, pred=False):
    """
    Get NLP features for the given dataset and class object using transformer-based embeddings
    with either contrastive learning or standard classification fine-tuning.
    
    Args:
        config: Configuration dictionary
        repo_names: List of repository names
        class_obj: Class object to process ('repo', 'actor', 'commit')
        y: Series of true/false labels for each repo_name (for training)
        train_idx: Indices of training samples
        test_idx: Indices of test samples
    
    Returns:
        DataFrame with NLP features
    """
    
    # Load hyperparameters from config
    transformer_config = config.get('transformer', {})
    model_name = transformer_config.get('model_name', 'answerdotai/ModernBERT-base')
    max_length = transformer_config.get('max_length', 512)
    embedding_dim = transformer_config.get('embedding_dim', 768)
    
    # New parameter to choose training method
    training_method = transformer_config.get('training_method', 'contrastive')  # 'contrastive' or 'classification'
    
    # Training method specific parameters
    if training_method == 'contrastive':
        projection_dim = transformer_config.get('projection_dim', 128)
    else:  # classification
        projection_dim = transformer_config.get('projection_dim', 128)  # Add projection_dim for classification too
        num_classes = transformer_config.get('num_classes', 2)
        dropout_rate = transformer_config.get('dropout_rate', 0.1)
    
    training_config = transformer_config.get('training', {})
    batch_size = training_config.get('batch_size', 32)
    inference_batch_size = 128
    num_workers = training_config.get('num_workers', 32)
    learning_rate = float(training_config.get('learning_rate', 2e-5))
    num_epochs = training_config.get('num_epochs', 3)
    use_mixed_precision = training_config.get('use_mixed_precision', True)
    pin_memory = training_config.get('pin_memory', True)
    persistent_workers = training_config.get('persistent_workers', True)
    prefetch_factor = training_config.get('prefetch_factor', 2)
    fused_optimizer = training_config.get('fused_optimizer', True)
        
    # Try to load cached fine-tuned model first
    if exp_name is not None:
        cached_model, _ = load_cached_transformer_model(config, exp_name, class_obj, model_name)
        if cached_model is not None:
            print(f"Using cached fine-tuned {training_method} model")
            base_model = cached_model
        else:
            print("No cached model found, will fine-tune from scratch")
            if training_config.get("use_pretrained", False):
                print("Using pre-trained model as base")
                base_model, _ = load_cached_transformer_model(config, 'pretrained_mlm', class_obj, model_name)
                if base_model is None:
                    raise ValueError(f"Pre-trained model {model_name} not found in cache. Please pretrain first.")
            else:
                base_model = AutoModel.from_pretrained(model_name)
    else:
        print("No training data provided, using pre-trained model")
        base_model = AutoModel.from_pretrained(model_name)

    
    # Use the same model_name from config to load the matching tokenizer
    tokenizer = get_tokenizer(base_model, model_name=model_name)

    # Convert repo_names to list if it's a pandas Series
    if hasattr(repo_names, 'tolist'):
        repo_names_list = repo_names.tolist()
    else:
        repo_names_list = list(repo_names)
    
    # Convert y to list if it's a pandas Series
    if hasattr(y, 'tolist'):
        y_list = y.tolist()
    else:
        y_list = list(y) if y is not None else [0] * len(repo_names_list)
    
    # Fine-tune with chosen method if we have training data and no cached model
    if train_idx is not None and y is not None and len(train_idx) > 0 and exp_name is not None:
        # Check if we already loaded a cached model
        cached_model, _ = load_cached_transformer_model(config, exp_name, class_obj, model_name)
        if cached_model is None:
            print(f"Fine-tuning model with {training_method} learning...")
            
            from model.models.ClassificationModel import ClassificationModel
            model = ClassificationModel(base_model, embedding_dim, num_classes, dropout_rate, projection_dim)
            
            model.train()
            
            # Prepare training data
            train_repo_names = [repo_names_list[i] for i in train_idx]
            train_labels = [y_list[i] for i in train_idx]
            
            # Print class distribution and weighting info
            class_counts = np.bincount(train_labels)
            print(f"Training data class distribution:")
            print(f"  Benign (class 0): {class_counts[0]} samples")
            print(f"  Malicious (class 1): {class_counts[1]} samples")
            print(f"  Class ratio (malicious/benign): {class_counts[1]/class_counts[0]:.3f}")
            
            train_dataset = RepoNameDataset(train_repo_names, tokenizer, max_length, labels=train_labels)

            train_loader = DataLoader(
                train_dataset, 
                batch_size=batch_size, 
                shuffle=True, 
                num_workers=num_workers, 
                pin_memory=pin_memory, 
                persistent_workers=persistent_workers, 
                prefetch_factor=prefetch_factor
            )

            # Setup optimizer with L2 weight decay (AdamW)
            # Don't decay biases/LayerNorm (common transformer practice)
            decay, no_decay = [], []
            for n, p in model.named_parameters():
                if p.requires_grad:
                    if n.endswith("bias") or "LayerNorm" in n or "layer_norm" in n:
                        no_decay.append(p)
                    else:
                        decay.append(p)
            optimizer = AdamW(
                [
                    {"params": decay, "weight_decay": 0.01},
                    {"params": no_decay, "weight_decay": 0.0}
                ],
                lr=learning_rate,
                fused=fused_optimizer
            )
            scaler = torch.amp.GradScaler(enabled=use_mixed_precision)
            
            # Setup loss function for classification
            class_counts = np.bincount(train_labels)
            total_samples = len(train_labels)
            class_weights = total_samples / (len(class_counts) * class_counts)
            class_weights_tensor = torch.FloatTensor(class_weights)
            criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

            # Prepare evaluation data
            eval_repo_names = repo_names_list
            eval_labels = y_list
            eval_batch_size = batch_size * 4
            
            # Create metrics output directory and file
            output_dir = Path(config.get('output_dir', '.'))
            metrics_dir = output_dir / 'training_metrics' / exp_name / class_obj
            metrics_dir.mkdir(parents=True, exist_ok=True)
            metrics_file = metrics_dir / 'epoch_metrics.jsonl'
            
            print(f"Saving training metrics to: {metrics_file}")

            # Training loop
            device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
            model.to(device)
            if training_method == 'classification':
                criterion = criterion.to(device)
            
            for epoch in range(num_epochs):
                # Training phase
                model.train()
                total_loss = 0
                train_loader_with_progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}")
                
                for batch_idx, batch in enumerate(train_loader_with_progress):
                    optimizer.zero_grad(set_to_none=True)
                    
                    # Move classification batch to device
                    input_ids = batch['input_ids'].to(device)
                    attention_mask = batch['attention_mask'].to(device)
                    batch_labels = batch['labels'].to(device)
                    # Get labels for this batch from train_labels
                    batch_start = batch_idx * batch_size
                    batch_end = min(batch_start + batch_size, len(train_labels))
                    
                    # Use mixed precision for forward pass
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_mixed_precision):
                        logits = model(input_ids, attention_mask)
                        loss = criterion(logits, batch_labels)
                
                    # Backward pass with mixed precision
                    if use_mixed_precision and scaler:
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        optimizer.step()
                        
                    total_loss += loss.item()
                
                avg_loss = total_loss / len(train_loader)
                
                # Evaluation phase
                print(f"Evaluating epoch {epoch + 1}...")
                
                # Choose appropriate evaluation function
                eval_func = evaluate_classification_model
                
                # Evaluate on training set
                train_metrics = eval_func(
                    model, tokenizer, eval_repo_names, eval_labels, 
                    train_idx, max_length, device, use_mixed_precision, eval_batch_size
                )
                
                # Evaluate on test/validation set if provided
                eval_metrics = None
                if test_idx is not None and len(test_idx) > 0:
                    eval_metrics = eval_func(
                        model, tokenizer, eval_repo_names, eval_labels, 
                        test_idx, max_length, device, use_mixed_precision, eval_batch_size
                    )
                
                # Log metrics
                epoch_data = {
                    'epoch': epoch + 1,
                    'train_loss': avg_loss,
                    'train_metrics': train_metrics,
                    'eval_metrics': eval_metrics,
                    'config': {
                        'learning_rate': learning_rate,
                        'batch_size': batch_size,
                    }
                }
                
                epoch_data['config'].update({
                    'num_classes': num_classes,
                    'dropout_rate': dropout_rate
                })
            
                # Save metrics to file
                with open(metrics_file, 'a') as f:
                    f.write(json.dumps(epoch_data) + '\n')
                
                # Print summary
                print(f"Epoch {epoch + 1}/{num_epochs}:")
                print(f"  Train Loss: {avg_loss:.4f}")
                print(f"  Train Metrics - Acc: {train_metrics['accuracy']:.4f}, F1: {train_metrics['f1']:.4f}, AUC: {train_metrics['auc']:.4f}, MCC: {train_metrics['mcc']:.4f}")
                print(f"    Benign   - Acc: {train_metrics['benign_accuracy']:.4f}, Prec: {train_metrics['benign_precision']:.4f}, Rec: {train_metrics['benign_recall']:.4f}, F1: {train_metrics['benign_f1']:.4f}")
                print(f"    Malicious- Acc: {train_metrics['malicious_accuracy']:.4f}, Prec: {train_metrics['malicious_precision']:.4f}, Rec: {train_metrics['malicious_recall']:.4f}, F1: {train_metrics['malicious_f1']:.4f}")
                if eval_metrics:
                    print(f"  Eval Metrics  - Acc: {eval_metrics['accuracy']:.4f}, F1: {eval_metrics['f1']:.4f}, AUC: {eval_metrics['auc']:.4f}, MCC: {eval_metrics['mcc']:.4f}")
                    print(f"    Benign   - Acc: {eval_metrics['benign_accuracy']:.4f}, Prec: {eval_metrics['benign_precision']:.4f}, Rec: {eval_metrics['benign_recall']:.4f}, F1: {eval_metrics['benign_f1']:.4f}")
                    print(f"    Malicious- Acc: {eval_metrics['malicious_accuracy']:.4f}, Prec: {eval_metrics['malicious_precision']:.4f}, Rec: {eval_metrics['malicious_recall']:.4f}, F1: {eval_metrics['malicious_f1']:.4f}")
                print()
            
            print(f"Training complete. Metrics saved to: {metrics_file}")
            
            # Cache the fine-tuned model
            write_cached_transformer_model(config, exp_name, class_obj, model, model_name=model_name)
            
            # Update base_model to be the trained model for inference
            base_model = model
        else:
            print("Using cached fine-tuned model, skipping training")
    
    # Set model to evaluation mode
    base_model.eval()
    
    # Extract embeddings for all repository names with batching
    embeddings = []
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    base_model.to(device)
    
    all_preds = []
    all_logits = []

    with torch.inference_mode():
        for i in tqdm(range(0, len(repo_names_list), inference_batch_size), desc="Extracting embeddings"):
            # Get batch of repository names
            batch_repo_names = repo_names_list[i:i+inference_batch_size]

            # Tokenize the batch of repository names
            inputs = tokenizer(batch_repo_names, return_tensors="pt", truncation=True,
                             max_length=max_length, padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}

            # Get model outputs with mixed precision
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_mixed_precision):
                embeddings_batch = base_model.get_embeddings(inputs['input_ids'], inputs['attention_mask'])
                # if training_method == 'classification' and hasattr(base_model, 'get_embeddings'):
                #     # For classification model, use get_embeddings method to get embeddings without classification head
                    
                # else:
                #     # For contrastive model or pre-trained model, use forward method
                #     embeddings_batch = base_model(inputs['input_ids'], inputs['attention_mask'])
                embeddings_np = embeddings_batch.cpu().numpy()
                embeddings.extend(embeddings_np)

                # If pred=True, also compute predictions for this batch
                if pred:
                    logits = base_model(inputs['input_ids'], inputs['attention_mask'])
                    preds = torch.argmax(logits, dim=-1)
                    all_preds.extend(preds.cpu().numpy())
                    all_logits.extend(F.softmax(logits, dim=-1)[:, 1].cpu().numpy())
    
    # Convert to DataFrame - determine the actual number of dimensions from the data
    if embeddings:
        actual_dims = len(embeddings[0])
        feature_columns = [f'codebert_dim_{i}' for i in range(actual_dims)]
    else:
        feature_columns = [f'codebert_dim_{i}' for i in range(32)]  # fallback
    
    nlp_df = pd.DataFrame(embeddings, columns=feature_columns)
    
    # Add repository names as index for reference
    nlp_df["repo_name"] = repo_names_list
    
    # If pred=True, add y_pred column for train and test sets
    if pred:
        nlp_df['y_pred'] = all_preds
        nlp_df["y_prob"] = all_logits
    return nlp_df.drop_duplicates()


def eval_nlp_features_cached_transformer(config, repo_names, exp_name, class_obj, return_embeddings=False):
    """
    Extract NLP features using only a cached fine-tuned transformer model.
    This function skips training and only performs inference.
    
    Args:
        config: Configuration dictionary
        repo_names: List of repository names
        exp_name: Experiment name for cached model lookup
        class_obj: Class object to process ('repo', 'actor', 'commit')
        return_embeddings: If True, return both 32-dim embeddings and 2-class logits
    
    Returns:
        DataFrame with NLP features, or None if no cached model is found
        If return_embeddings=True, includes both embedding_0..embedding_31 and codebert_dim_0, codebert_dim_1
    """
    
    # Load hyperparameters from config
    transformer_config = config.get('transformer', {})
    config_model_name = transformer_config.get('model_name', 'answerdotai/ModernBERT-base')
    max_length = transformer_config.get('max_length', 128)
    embedding_dim = transformer_config.get('embedding_dim', 768)
    
    training_config = transformer_config.get('training', {})
    # Increase batch size significantly for inference - use 8x larger batches
    inference_batch_size = training_config.get('inference_batch_size', 128)
    
    
    
    base_model, model_metadata = load_cached_transformer_model(config, exp_name, class_obj, config_model_name)
    if base_model is None:
        print(f"No cached model found for experiment '{exp_name}', class '{class_obj}', model '{config_model_name}'")
        return None
    
    # Use model_name from metadata if available (to match the tokenizer used during training),
    # otherwise fall back to config (for backward compatibility with old cached models)
    model_name = model_metadata.get('model_name', config_model_name) if model_metadata else config_model_name
    if model_name != config_model_name:
        print(f"[Eval] Using model_name from cached metadata: {model_name} (config had: {config_model_name})")
    # Use the model_name from metadata to load the matching tokenizer
    tokenizer = get_tokenizer(base_model, model_name=model_name)

    use_mixed_precision = training_config.get('use_mixed_precision', True)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision('medium')

    print(f"Using cached fine-tuned model for inference with batch size {inference_batch_size}")
    
    # Convert repo_names to list if it's a pandas Series
    if hasattr(repo_names, 'tolist'):
        repo_names_list = repo_names.tolist()
    else:
        repo_names_list = list(repo_names)
    
    # Set model to evaluation mode
    base_model.eval()
    
    # Extract embeddings for all repository names with batching
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    if 'base_model' in locals() and hasattr(base_model, 'to'):
        base_model.to(device)
    
    print(f"Processing {len(repo_names_list)} repositories with max_length={max_length}")
    
    base_model = torch.compile(base_model, mode='reduce-overhead')

    with torch.inference_mode():

        all_inputs = tokenizer(
            repo_names_list, 
            return_tensors="pt", 
            truncation=True,
            max_length=max_length, 
            padding=True,
            return_attention_mask=True,
            add_special_tokens=True
        )

        all_embeddings = []
        all_logits = []

        for i in tqdm(range(0, len(repo_names_list), inference_batch_size), desc="Extracting embeddings"):
            inputs = {k: v[i:i+inference_batch_size].to(device, non_blocking=True) for k, v in all_inputs.items()}

            with torch.amp.autocast("cuda", enabled=use_mixed_precision):
                if hasattr(base_model, 'get_embeddings') and hasattr(base_model, 'classifier'):
                    # Classification model - extract both embeddings and logits
                    projected_embeddings = base_model.get_embeddings(inputs['input_ids'], inputs['attention_mask'])
                    logits = base_model(inputs['input_ids'], inputs['attention_mask'])
                    
                    # Convert to CPU and add to lists
                    batch_embeddings = projected_embeddings.cpu().numpy()
                    batch_logits = logits.cpu().numpy()
                    all_embeddings.extend(batch_embeddings)
                    all_logits.extend(batch_logits)
                    
                elif hasattr(base_model, 'projection_head'):
                    # Contrastive model - only projected embeddings available
                    projected_embeddings = base_model(inputs['input_ids'], inputs['attention_mask'])
                    batch_embeddings = projected_embeddings.cpu().numpy()
                    all_embeddings.extend(batch_embeddings)
                    
                    # For contrastive models, we don't have classification logits
                    # Use the embeddings as features for downstream classification
                    all_logits.extend([[0.0, 0.0]] * len(batch_embeddings))
                else:
                    # Direct model output 
                    outputs = base_model(inputs['input_ids'], inputs['attention_mask'])
                    if hasattr(outputs, 'last_hidden_state'):
                        # Use CLS token embedding
                        embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                    else:
                        embeddings = outputs.cpu().numpy()
                    
                    all_embeddings.extend(embeddings)
                    all_logits.extend([[0.0, 0.0]] * len(embeddings))
    
    torch.cuda.empty_cache()
    
    # Create DataFrame with appropriate columns based on return_embeddings flag
    if return_embeddings and all_embeddings and len(all_embeddings[0]) > 2:
        # Include both 32-dim embeddings and 2-class logits
        embedding_columns = [f'embedding_{i}' for i in range(len(all_embeddings[0]))]
        logit_columns = ['codebert_dim_0', 'codebert_dim_1']
        
        # Create DataFrame with embeddings
        nlp_df = pd.DataFrame(all_embeddings, columns=embedding_columns)
        
        # Add logits if available
        if all_logits and len(all_logits[0]) == 2:
            logits_df = pd.DataFrame(all_logits, columns=logit_columns)
            nlp_df = pd.concat([nlp_df, logits_df], axis=1)
        else:
            # If no logits available, create placeholder columns
            nlp_df['codebert_dim_0'] = 0.0
            nlp_df['codebert_dim_1'] = 0.0
            
    else:
        # Original behavior - only return final output (logits for classification, embeddings for contrastive)
        if all_logits and len(all_logits[0]) == 2:
            # Use logits as features
            feature_columns = ['codebert_dim_0', 'codebert_dim_1']
            nlp_df = pd.DataFrame(all_logits, columns=feature_columns)
        else:
            # Use embeddings as features
            feature_columns = [f'codebert_dim_{i}' for i in range(len(all_embeddings[0]))]
            nlp_df = pd.DataFrame(all_embeddings, columns=feature_columns)
    
    nlp_df["repo_name"] = repo_names_list
    
    return nlp_df.drop_duplicates()
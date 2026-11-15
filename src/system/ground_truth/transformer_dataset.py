"""
Dataset classes for transformer-based contrastive learning.
"""

import torch
import random
from torch.utils.data import Dataset

def _format_repo_name(repo_name):
    """
    Format repository name with [USER] and [REPO] tokens.
    
    Args:
        repo_name: Repository name in "user/repo" format or just "repo"
        
    Returns:
        Formatted string with special tokens
    """
    if "/" in repo_name:
        # Split user/repo format
        parts = repo_name.split("/")
        if len(parts) >= 2:
            user = parts[0]
            repo = "/".join(parts[1:])  # Handle cases with multiple slashes
            return f"[USER] {user} [REPO] {repo}"
        else:
            # Fallback if split doesn't work as expected
            return f"[REPO] {repo_name}"
    else:
        # Just repository name
        return f"[REPO] {repo_name}"


class ContrastiveDataset(Dataset):
    """Dataset for contrastive learning with repository names and labels."""
    
    def __init__(self, repo_names, labels, tokenizer, max_length=512):
        self.repo_names = repo_names
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.repo_names)
        
    def __getitem__(self, idx):
        repo_name = self.repo_names[idx]
        label = self.labels[idx]
        repo_name = _format_repo_name(repo_name)
        # Tokenize the repository name
        encoding = self.tokenizer(
            repo_name,
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )
        
        # Create positive and negative pairs
        positive_idx = self._get_positive_pair(idx)
        negative_idx = self._get_negative_pair(idx)
        
        positive_encoding = self.tokenizer(
            self.repo_names[positive_idx],
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )
        
        negative_encoding = self.tokenizer(
            self.repo_names[negative_idx],
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )
        
        return {
            'anchor_input_ids': encoding['input_ids'].flatten(),
            'anchor_attention_mask': encoding['attention_mask'].flatten(),
            'positive_input_ids': positive_encoding['input_ids'].flatten(),
            'positive_attention_mask': positive_encoding['attention_mask'].flatten(),
            'negative_input_ids': negative_encoding['input_ids'].flatten(),
            'negative_attention_mask': negative_encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long),
            'anchor_labels': torch.tensor(label, dtype=torch.long)  # Add anchor labels for loss weighting
        }
        
    def _get_positive_pair(self, idx):
        """Get a positive pair (same label) for contrastive learning."""
        current_label = self.labels[idx]
        positive_indices = [i for i, label in enumerate(self.labels) if label == current_label and i != idx]
        if positive_indices:
            return random.choice(positive_indices)
        else:
            return idx  # Return self if no other positive examples
            
    def _get_negative_pair(self, idx):
        """Get a negative pair (different label) for contrastive learning."""
        current_label = self.labels[idx]
        negative_indices = [i for i, label in enumerate(self.labels) if label != current_label]
        if negative_indices:
            return random.choice(negative_indices)
        else:
            # Fallback: return a random different index
            return (idx + 1) % len(self.labels)


class RepoNameDataset(Dataset):
    """Dataset for inference with repository names only (no contrastive pairs)."""
    
    def __init__(self, repo_names, tokenizer, max_length=512, format_repo_names=True, labels=None):
        """
        Initialize dataset for inference.
        
        Args:
            repo_names: List of repository names
            tokenizer: Tokenizer to use for encoding
            max_length: Maximum sequence length
            format_repo_names: Whether to format repo names with [USER] and [REPO] tokens
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.format_repo_names = format_repo_names
        self.labels = labels
        
        # Format repository names if requested
        if format_repo_names:
            self.repo_names = [_format_repo_name(name) for name in repo_names]
        else:
            self.repo_names = list(repo_names)
        
    
    def __len__(self):
        return len(self.repo_names)
        
    def __getitem__(self, idx):
        repo_name = self.repo_names[idx]
        
        # Tokenize the repository name
        encoding = self.tokenizer(
            repo_name,
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )
        
        output = {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'repo_name': repo_name  # Keep original for reference
        }
        if self.labels is not None:
            output['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return output
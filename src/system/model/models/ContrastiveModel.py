"""
Model classes for transformer-based contrastive learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveModel(nn.Module):
    """Model wrapper for contrastive learning."""
    
    def __init__(self, base_model, embedding_dim=768, projection_dim=128):
        super().__init__()
        self.base_model = base_model
        self.projection_head = nn.Sequential(
            nn.Linear(embedding_dim, projection_dim),
            nn.ReLU(),
            nn.Linear(projection_dim, projection_dim)
        )
        self._init_weights()

    def _init_weights(self):
        for module in self.projection_head:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

        
    def forward(self, input_ids, attention_mask):
        outputs = self.base_model(input_ids=input_ids, attention_mask=attention_mask)
        cls_embedding = outputs.last_hidden_state[:, 0, :]  # [CLS] token
        projected = self.projection_head(cls_embedding)
        return F.normalize(projected, p=2, dim=1)  # L2 normalize


def weighted_contrastive_loss_for_imbalanced(anchor, positive, negative, anchor_labels, 
                                           temperature=0.1, fp_weight=10000.0, fn_weight=1.0):
    """
    Compute contrastive loss with class-specific weighting to handle imbalanced datasets.
    
    This loss function allows different weights for different classes in contrastive learning.
    To reduce false positives, give higher weight to benign samples (fp_weight).
    To reduce false negatives, give higher weight to malicious samples (fn_weight).
    
    Args:
        anchor: Anchor embeddings tensor
        positive: Positive pair embeddings tensor  
        negative: Negative pair embeddings tensor
        anchor_labels: Labels for anchor samples (0 for benign, 1 for malicious)
        temperature: Temperature parameter for scaling similarities
        fp_weight: Weight for benign samples (higher = less false positives, default 10000x)
        fn_weight: Weight for malicious samples (higher = less false negatives, default 1x)
        
    Returns:
        Computed weighted contrastive loss
    """
    # Convert labels to tensor if needed
    if not isinstance(anchor_labels, torch.Tensor):
        anchor_labels = torch.tensor(anchor_labels, device=anchor.device)
    
    # Compute similarities
    pos_sim = (anchor * positive).sum(dim=1) / temperature
    neg_sim = (anchor * negative).sum(dim=1) / temperature
    
    # More numerically stable computation
    max_val = torch.maximum(pos_sim, neg_sim)
    numerator = torch.exp(pos_sim - max_val)
    denominator = numerator + torch.exp(neg_sim - max_val)
    
    # Compute base loss for each sample
    sample_losses = -(pos_sim - max_val - torch.log(denominator))
    
    # Apply class-specific weighting
    # For malicious samples (label=1): use malicious_weight 
    # For benign samples (label=0): use benign_weight
    # To avoid false positives (benign classified as malicious), give higher weight to benign samples
    weights = torch.where(anchor_labels == 0, fp_weight, fn_weight).to(anchor.device)
    
    # Apply weights and return weighted average
    weighted_losses = sample_losses * weights
    return weighted_losses.sum() / weights.sum()


def contrastive_loss(anchor, positive, negative, temperature=0.1, class_weights=None, anchor_labels=None):
    """
    Compute contrastive loss with optional class weighting.
    
    Args:
        anchor: Anchor embeddings tensor
        positive: Positive pair embeddings tensor  
        negative: Negative pair embeddings tensor
        temperature: Temperature parameter for scaling similarities
        class_weights: Dict with weights for each class {0: weight_negative, 1: weight_positive}
                     If None, uses uniform weighting
        anchor_labels: Labels for anchor samples (0 for negative, 1 for positive class)
                      Required when class_weights is provided
        
    Returns:
        Computed contrastive loss
    """
    # Compute all similarities in one go
    # If inputs are already L2-normalized, cosine sim == dot product
    pos_sim = (anchor * positive).sum(dim=1) / temperature
    neg_sim = (anchor * negative).sum(dim=1) / temperature

    # More numerically stable computation
    max_val = torch.maximum(pos_sim, neg_sim)
    numerator = torch.exp(pos_sim - max_val)
    denominator = numerator + torch.exp(neg_sim - max_val)
    
    # Compute base loss for each sample
    sample_losses = -(pos_sim - max_val - torch.log(denominator))
    
    # Apply class weighting if provided
    if class_weights is not None and anchor_labels is not None:
        # Convert labels to tensor if needed
        if not isinstance(anchor_labels, torch.Tensor):
            anchor_labels = torch.tensor(anchor_labels, device=anchor.device)
        
        # Create weight tensor for each sample based on its class
        weights = torch.zeros_like(anchor_labels, dtype=torch.float, device=anchor.device)
        for class_idx, weight in class_weights.items():
            weights[anchor_labels == class_idx] = weight
        
        # Apply weights to losses
        weighted_losses = sample_losses * weights
        return weighted_losses.sum() / weights.sum()  # Weighted average
    else:
        return sample_losses.mean()


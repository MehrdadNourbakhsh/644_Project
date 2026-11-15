"""
Model classes for transformer-based contrastive learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassificationModel(nn.Module):
    """
    Classification model that uses standard CrossEntropy loss instead of contrastive learning.
    """
    def __init__(self, base_model, embedding_dim, num_classes=2, dropout_rate=0.1, projection_dim=128):
        super(ClassificationModel, self).__init__()
        self.base_model = base_model
        self.dropout = nn.Dropout(dropout_rate)
        
        # Add projection head similar to ContrastiveModel for consistency
        self.projection_head = nn.Sequential(
            nn.Linear(embedding_dim, projection_dim),
            nn.ReLU(),
            nn.Linear(projection_dim, projection_dim)
        )
        
        self.classifier = nn.Linear(projection_dim, num_classes)
        self._init_weights()
    
    def _init_weights(self):
        for module in self.projection_head:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        
        # Initialize classifier
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)
        
    def forward(self, input_ids, attention_mask):
        # Get base model outputs
        outputs = self.base_model(input_ids=input_ids, attention_mask=attention_mask)
        
        # Use pooled output or mean of last hidden states
        if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            embeddings = outputs.pooler_output
        else:
            # Use mean pooling of last hidden states
            last_hidden_states = outputs.last_hidden_state
            embeddings = torch.mean(last_hidden_states, dim=1)
        
        # Apply dropout, projection head, then classification layer
        embeddings = self.dropout(embeddings)
        projected = self.projection_head(embeddings)
        logits = self.classifier(projected)
        
        return logits
    
    def get_embeddings(self, input_ids, attention_mask):
        """Get projected embeddings without classification head for feature extraction."""
        with torch.no_grad():
            outputs = self.base_model(input_ids=input_ids, attention_mask=attention_mask)
            
            if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
                embeddings = outputs.pooler_output
            else:
                last_hidden_states = outputs.last_hidden_state
                embeddings = torch.mean(last_hidden_states, dim=1)
            
            # Apply dropout and projection head
            embeddings = self.dropout(embeddings)
            projected = self.projection_head(embeddings)
            return projected

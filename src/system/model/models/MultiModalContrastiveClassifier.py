import torch
import torch.nn as nn
import torch.nn.functional as F

from model.models.GNNModel import HeteroSAGE
from transformers import AutoModel


class LowRankBilinear(nn.Module):
    """Low-rank bilinear fusion layer for two feature vectors."""
    def __init__(self, d_a, d_b, r=16, out=128):
        super().__init__()
        self.Ua = nn.Linear(d_a, r, bias=False)
        self.Ub = nn.Linear(d_b, r, bias=False)
        self.proj = nn.Linear(r, out)
    
    def forward(self, a, b):
        # (B,r) ⊙ (B,r) -> (B,r)
        return self.proj(self.Ua(a) * self.Ub(b))


class Gate(nn.Module):
    """Lightweight attention gate for modality selection."""
    def __init__(self, d):
        super().__init__()
        self.w = nn.Linear(d, 1)
    
    def forward(self, x):  # x: (B, d)
        return torch.sigmoid(self.w(x))  # (B, 1)


class MultiModalContrastiveClassifier(nn.Module):
    """
    Multi-modal model with contrastive learning support.
    Supports two-stage training: (1) contrastive learning for embeddings, (2) classifier head training.
    """
    def __init__(self, 
                 # GNN parameters
                 gnn_node_types, gnn_edge_types, nlp_base_model,
                 # GNN parameters with defaults
                 gnn_hidden=64, gnn_layers=2,
                 # NLP parameters  
                 nlp_embedding_dim=128, nlp_projection_dim=64,
                 # File-contents transformer (optional)
                 file_enabled=False, file_model_name="microsoft/codebert-base", file_projection_dim=64,
                 file_embedding_dim=768,  # Embedding dimension for file model
                 # Statistical features parameters
                 statistical_dim=0,
                 # Fusion parameters
                 fusion_hidden=64, num_classes=2, dropout=0.5,
                 fusion_type='concat',  # 'concat' or 'bilinear'
                 bilinear_rank=32,  # rank for bilinear fusion
                 # Contrastive parameters
                 contrastive_projection_dim=128):  # Dimension for contrastive embeddings
        super().__init__()
        
        self.statistical_dim = statistical_dim
        self.fusion_type = fusion_type
        self.gnn_hidden = gnn_hidden
        self.nlp_projection_dim = nlp_projection_dim
        self.contrastive_projection_dim = contrastive_projection_dim
        self.fusion_hidden = fusion_hidden
        self.dropout = dropout
        self.num_classes = num_classes
        
        # Use provided nlp_base_model or create a default one
        if nlp_base_model is not None:
            self.nlp_encoder = nlp_base_model
        else:
            # Default fallback - but this should ideally be provided
            self.nlp_encoder = AutoModel.from_pretrained("microsoft/codebert-base")
        for param in self.nlp_encoder.parameters():
            param.requires_grad = False

        # Get NLP embedding dimension dynamically
        if hasattr(self.nlp_encoder, 'config'):
            nlp_actual_embedding_dim = self.nlp_encoder.config.hidden_size
        else:
            nlp_actual_embedding_dim = nlp_embedding_dim  # Fallback to parameter

        # Optional file-contents transformer encoder (frozen)
        self.file_enabled = file_enabled
        self.file_model_name = file_model_name  # Store for metadata
        if self.file_enabled:
            self.file_encoder = AutoModel.from_pretrained(file_model_name)
            for param in self.file_encoder.parameters():
                param.requires_grad = False
            # Get file embedding dimension dynamically
            if hasattr(self.file_encoder, 'config'):
                file_actual_embedding_dim = self.file_encoder.config.hidden_size
            else:
                file_actual_embedding_dim = file_embedding_dim  # Use provided or fallback
        else:
            file_actual_embedding_dim = file_embedding_dim

        # GNN branch for graph structure
        self.gnn = HeteroSAGE(
            node_types=gnn_node_types, 
            edge_types=gnn_edge_types,
            hidden=gnn_hidden, 
            out_dim=gnn_hidden,
            num_layers=gnn_layers
        )
        
        # Statistical features projection (if provided)
        if statistical_dim > 0:
            self.statistical_projection = nn.Sequential(
                nn.Linear(statistical_dim, 32),
                nn.GELU()
            )
            statistical_output_dim = 32
        else:
            self.statistical_projection = None
            statistical_output_dim = 0

        self.nlp_projection = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(nlp_actual_embedding_dim, nlp_projection_dim),
        )

        # Projection for file-contents transformer (if enabled)
        if self.file_enabled:
            self.file_projection = nn.Sequential(
                nn.Dropout(0.1),
                nn.Linear(file_actual_embedding_dim, file_projection_dim),
            )
            file_output_dim = file_projection_dim
        else:
            file_output_dim = 0

        nlp_output_dim = nlp_projection_dim

        # Store output dimensions for dynamic fusion layer creation
        self.gnn_output_dim = gnn_hidden
        self.nlp_output_dim = nlp_output_dim
        self.file_output_dim = file_output_dim
        self.statistical_output_dim = statistical_output_dim
        
        # Fusion layer will be created dynamically on first forward pass
        self.fusion = None
        self.bilinear_rank = bilinear_rank
        
        # Initialize bilinear components if needed (will be used if fusion_type is bilinear)
        if fusion_type == 'bilinear':
            self.bilinear_gt = LowRankBilinear(gnn_hidden, nlp_output_dim, r=bilinear_rank, out=fusion_hidden)
            self.gate_gt = Gate(fusion_hidden)
            
            if statistical_dim > 0:
                self.bilinear_ts = LowRankBilinear(nlp_output_dim, statistical_output_dim, r=bilinear_rank, out=fusion_hidden)
                self.bilinear_gs = LowRankBilinear(gnn_hidden, statistical_output_dim, r=bilinear_rank, out=fusion_hidden)
                self.gate_ts = Gate(fusion_hidden)
                self.gate_gs = Gate(fusion_hidden)
            if self.file_output_dim > 0:
                self.bilinear_gf = LowRankBilinear(gnn_hidden, self.file_output_dim, r=bilinear_rank, out=fusion_hidden)
                self.gate_gf = Gate(fusion_hidden)
                self.bilinear_tf = LowRankBilinear(nlp_output_dim, self.file_output_dim, r=bilinear_rank, out=fusion_hidden)
                self.gate_tf = Gate(fusion_hidden)

        # Contrastive projection head (for Stage 1: contrastive learning)
        self.contrastive_projection = None
        
        # Classifier head (for Stage 2: classification)
        self.classifier = None
        
        # Track training stage
        self.training_stage = 'contrastive'  # 'contrastive' or 'classification'

    def _create_fusion_layer(self, has_graph, has_nlp, has_statistical, has_file=False):
        """Dynamically create fusion layer based on available modalities."""
        if self.fusion is not None:
            return  # Already created
            
        device = next(self.parameters()).device
        
        features_to_concat = []
        if has_graph:
            features_to_concat.append(self.gnn_output_dim)
        if has_nlp:
            features_to_concat.append(self.nlp_output_dim)
        if has_file:
            features_to_concat.append(self.file_output_dim)
        if has_statistical:
            features_to_concat.append(self.statistical_output_dim)
            
        fusion_input_dim = sum(features_to_concat)
        print("Fusion input dim:", fusion_input_dim)
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, self.fusion_hidden),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.fusion_hidden, self.fusion_hidden // 2),
        ).to(device)
        
        fusion_output_dim = self.fusion_hidden // 2
        
        # Create contrastive projection head if not exists
        if self.contrastive_projection is None:
            self.contrastive_projection = nn.Sequential(
                nn.Linear(fusion_output_dim, self.contrastive_projection_dim),
                nn.ReLU(),
                nn.Linear(self.contrastive_projection_dim, self.contrastive_projection_dim)
            ).to(device)
            
        # Create classifier head if not exists
        if self.classifier is None:
            self.classifier = nn.Linear(fusion_output_dim, self.num_classes).to(device)

    def _get_combined_features(self, graph_data, input_ids, attention_mask, repo_indices=None, 
                              statistical_features=None, file_input_ids=None, file_attention_mask=None):
        """Internal method to extract and combine features from all modalities."""
        has_graph = repo_indices is not None and graph_data is not None
        has_nlp = input_ids is not None and attention_mask is not None
        has_statistical = (statistical_features is not None and 
                          self.statistical_dim > 0 and 
                          self.statistical_projection is not None)
        has_file = self.file_enabled and (file_input_ids is not None and file_attention_mask is not None)

        # Create fusion layer dynamically on first forward pass
        self._create_fusion_layer(has_graph, has_nlp, has_statistical, has_file=has_file)
        
        # Initialize feature variables
        batch_gnn_features = None
        nlp_features = None
        stat_features = None
        file_features = None
        
        # GNN forward pass
        if has_graph:
            gnn_output, x_dict = self.gnn(graph_data.x_dict, graph_data.edge_index_dict)
            repo_embeddings = x_dict['repo']
            batch_gnn_features = repo_embeddings[repo_indices]
        
        # NLP forward pass
        if has_nlp:
            encoder_output = self.nlp_encoder(input_ids=input_ids, attention_mask=attention_mask)
            pooled = encoder_output.last_hidden_state[:, 0, :]
            nlp_features = self.nlp_projection(pooled)

        # FILE forward pass
        if has_file:
            file_encoder_output = self.file_encoder(input_ids=file_input_ids, attention_mask=file_attention_mask)
            pooled_file = file_encoder_output.last_hidden_state[:, 0, :]
            file_features = self.file_projection(pooled_file)

        # Statistical features processing
        if has_statistical and statistical_features is not None:
            stat_features = self.statistical_projection(statistical_features)
        
        # Combine features based on fusion type
        if self.fusion_type == 'bilinear' and has_graph and (has_nlp or (file_features is not None)):
            if has_nlp and (file_features is not None):
                h_gt = self.bilinear_gt(batch_gnn_features, nlp_features)
                h_gf = self.bilinear_gf(batch_gnn_features, file_features)
                h_tf = self.bilinear_tf(nlp_features, file_features)
                g_gt = self.gate_gt(h_gt)
                g_gf = self.gate_gf(h_gf)
                g_tf = self.gate_tf(h_tf)
                h_pair = torch.cat([g_gt*h_gt, g_gf*h_gf, g_tf*h_tf], dim=-1)
                phi = torch.cat([
                    h_pair,
                    torch.abs(h_gt - h_gf), torch.abs(h_gt - h_tf), torch.abs(h_gf - h_tf),
                    h_gt*h_gf, h_gt*h_tf, h_gf*h_tf
                ], dim=-1)
                combined_features = phi
            elif has_nlp and not (file_features is not None):
                h_gt = self.bilinear_gt(batch_gnn_features, nlp_features)
                g_gt = self.gate_gt(h_gt)
                combined_features = g_gt * h_gt
            elif (file_features is not None) and not has_nlp:
                h_gf = self.bilinear_gf(batch_gnn_features, file_features)
                g_gf = self.gate_gf(h_gf)
                combined_features = g_gf * h_gf
            else:
                features_to_combine = []
                if has_graph and batch_gnn_features is not None:
                    features_to_combine.append(batch_gnn_features)
                if has_nlp and nlp_features is not None:
                    features_to_combine.append(nlp_features)
                if file_features is not None:
                    features_to_combine.append(file_features)
                if has_statistical and stat_features is not None:
                    features_to_combine.append(stat_features)
                combined_features = torch.cat(features_to_combine, dim=1) if features_to_combine else None
        else:  # concat fusion
            features_to_combine = []
            if has_graph and batch_gnn_features is not None:
                features_to_combine.append(batch_gnn_features)
            if has_nlp and nlp_features is not None:
                features_to_combine.append(nlp_features)
            if has_file and file_features is not None:
                features_to_combine.append(file_features)
            if has_statistical and stat_features is not None:
                features_to_combine.append(stat_features)
            combined_features = torch.cat(features_to_combine, dim=1) if features_to_combine else None
        
        if combined_features is None:
            raise ValueError("No features available for fusion")
            
        return combined_features

    def forward(self, graph_data, input_ids, attention_mask, repo_indices=None, 
                statistical_features=None, file_input_ids=None, file_attention_mask=None):
        """
        Forward pass for contrastive learning (Stage 1).
        Returns L2-normalized embeddings for contrastive loss.
        
        Args:
            graph_data: HeteroData object with graph structure
            input_ids: Tokenized repository names [batch_size, seq_len]
            attention_mask: Attention mask for repository names [batch_size, seq_len]
            repo_indices: Indices mapping batch repos to graph nodes [batch_size]
            statistical_features: Statistical features tensor [batch_size, statistical_dim]
            file_input_ids: Tokenized file contents [batch_size, seq_len]
            file_attention_mask: Attention mask for file contents [batch_size, seq_len]
        
        Returns:
            L2-normalized embeddings [batch_size, contrastive_projection_dim]
        """
        combined_features = self._get_combined_features(
            graph_data, input_ids, attention_mask, repo_indices,
            statistical_features, file_input_ids, file_attention_mask
        )
        
        # Apply fusion
        fused_features = self.fusion(combined_features)
        
        # Apply contrastive projection and normalize
        contrastive_embeddings = self.contrastive_projection(fused_features)
        return F.normalize(contrastive_embeddings, p=2, dim=1)

    def forward_classifier(self, graph_data, input_ids, attention_mask, repo_indices=None,
                          statistical_features=None, file_input_ids=None, file_attention_mask=None):
        """
        Forward pass for classification (Stage 2).
        Returns logits from classifier head.
        
        Args:
            Same as forward()
        
        Returns:
            Logits [batch_size, num_classes]
        """
        combined_features = self._get_combined_features(
            graph_data, input_ids, attention_mask, repo_indices,
            statistical_features, file_input_ids, file_attention_mask
        )
        
        # Apply fusion
        fused_features = self.fusion(combined_features)
        
        # Apply classifier
        logits = self.classifier(fused_features)
        return logits

    def get_embeddings(self, graph_data, input_ids, attention_mask, repo_indices=None,
                      statistical_features=None, file_input_ids=None, file_attention_mask=None):
        """
        Get fused embeddings without contrastive projection or classifier.
        Useful for evaluation and analysis.
        
        Args:
            Same as forward()
        
        Returns:
            Fused embeddings [batch_size, fusion_hidden // 2]
        """
        combined_features = self._get_combined_features(
            graph_data, input_ids, attention_mask, repo_indices,
            statistical_features, file_input_ids, file_attention_mask
        )
        
        # Apply fusion only
        fused_features = self.fusion(combined_features)
        return fused_features

    def freeze_embeddings(self):
        """
        Freeze all embedding layers (GNN, NLP encoder, file encoder, projections, fusion).
        Only classifier head remains trainable.
        """
        # Freeze NLP encoder
        for param in self.nlp_encoder.parameters():
            param.requires_grad = False
        
        # Freeze file encoder if enabled
        if self.file_enabled:
            for param in self.file_encoder.parameters():
                param.requires_grad = False
        
        # Freeze GNN
        for param in self.gnn.parameters():
            param.requires_grad = False
        
        # Freeze projections
        for param in self.nlp_projection.parameters():
            param.requires_grad = False
        
        if self.file_enabled:
            for param in self.file_projection.parameters():
                param.requires_grad = False
        
        if self.statistical_projection is not None:
            for param in self.statistical_projection.parameters():
                param.requires_grad = False
        
        # Freeze fusion
        if self.fusion is not None:
            for param in self.fusion.parameters():
                param.requires_grad = False
        
        # Freeze contrastive projection
        if self.contrastive_projection is not None:
            for param in self.contrastive_projection.parameters():
                param.requires_grad = False
        
        # Unfreeze classifier
        if self.classifier is not None:
            for param in self.classifier.parameters():
                param.requires_grad = True
        
        # Update training stage
        self.training_stage = 'classification'
        print("Embeddings frozen, only classifier head is trainable")

    def unfreeze_all(self):
        """Unfreeze all parameters (useful if needed to fine-tune everything)."""
        for param in self.parameters():
            param.requires_grad = True
        print("All parameters unfrozen")

    def extract_embeddings(self, graph_data, input_ids, attention_mask, repo_indices=None,
                          statistical_features=None, file_input_ids=None, file_attention_mask=None):
        """
        Extract embeddings for each modality and the post-fusion vector.
        Similar to MultiModalModelFileContents.extract_embeddings() for compatibility.
        
        Returns:
            Dictionary containing embeddings for each modality and post-fusion vector
        """
        has_graph = repo_indices is not None and graph_data is not None
        has_nlp = input_ids is not None and attention_mask is not None
        has_statistical = (statistical_features is not None and 
                          self.statistical_dim > 0 and 
                          self.statistical_projection is not None)
        has_file = self.file_enabled and (file_input_ids is not None and file_attention_mask is not None)
        
        self._create_fusion_layer(has_graph, has_nlp, has_statistical, has_file=has_file)
        
        batch_gnn_features = None
        nlp_features = None
        stat_features = None
        file_features = None
        
        # GNN forward pass
        if has_graph:
            gnn_output, x_dict = self.gnn(graph_data.x_dict, graph_data.edge_index_dict)
            repo_embeddings = x_dict['repo']
            batch_gnn_features = repo_embeddings[repo_indices]
        
        # NLP forward pass
        if has_nlp:
            encoder_output = self.nlp_encoder(input_ids=input_ids, attention_mask=attention_mask)
            pooled = encoder_output.last_hidden_state[:, 0, :]
            nlp_features = self.nlp_projection(pooled)

        # FILE forward pass
        if has_file:
            file_encoder_output = self.file_encoder(input_ids=file_input_ids, attention_mask=file_attention_mask)
            pooled_file = file_encoder_output.last_hidden_state[:, 0, :]
            file_features = self.file_projection(pooled_file)

        # Statistical features processing
        if has_statistical and statistical_features is not None:
            stat_features = self.statistical_projection(statistical_features)
        
        # Get post-fusion embeddings
        combined_features = self._get_combined_features(
            graph_data, input_ids, attention_mask, repo_indices,
            statistical_features, file_input_ids, file_attention_mask
        )
        post_fusion_embeddings = self.fusion(combined_features)
        
        return {
            'gnn_embeddings': batch_gnn_features,
            'nlp_embeddings': nlp_features,
            'statistical_embeddings': stat_features,
            'file_embeddings': file_features,
            'post_fusion_embeddings': post_fusion_embeddings
        }



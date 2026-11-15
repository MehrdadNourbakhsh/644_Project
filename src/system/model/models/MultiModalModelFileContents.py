import torch
import torch.nn as nn

from model.models.GNNModel import HeteroSAGE
from model.models.ContrastiveModel import ContrastiveModel
from model.models.ClassificationModel import ClassificationModel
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


class MultiModalModelFileContents(nn.Module):
    """
    Multi-modal model combining GNN, NLP and statistical features for repository classification.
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
                 fusion_num_layers=1,  # number of fusion layers (1 or 2)
                 # Feedforward parameters
                 feedforward_depth=1,  # number of layers in content/repo feedforward
                 # Model type
                 model_type='classification'):  # 'classification' or 'contrastive'
        super().__init__()
        
        self.model_type = model_type
        self.statistical_dim = statistical_dim
        self.fusion_type = fusion_type
        self.gnn_hidden = gnn_hidden
        self.nlp_projection_dim = nlp_projection_dim
        self.fusion_num_layers = fusion_num_layers
        self.feedforward_depth = feedforward_depth
        
        # Use provided nlp_base_model or create a default one
        if nlp_base_model is not None:
            self.nlp_encoder = nlp_base_model
        else:
            # Default fallback - but this should ideally be provided
            self.nlp_encoder = AutoModel.from_pretrained("answerdotai/ModernBERT-base")
        for param in self.nlp_encoder.parameters():
            param.requires_grad = False

        # Get NLP embedding dimension dynamically
        if hasattr(self.nlp_encoder, 'config'):
            nlp_actual_embedding_dim = self.nlp_encoder.config.hidden_size
        else:
            nlp_actual_embedding_dim = nlp_embedding_dim  # Fallback to parameter

        # Optional file-contents transformer encoder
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
            out_dim=gnn_hidden,  # Keep consistent with fusion
            num_layers=gnn_layers
        )
        
        # Statistical features projection (if provided)
        if statistical_dim > 0:
            self.statistical_projection = nn.Sequential(
                nn.Linear(statistical_dim, 32),
                # nn.GELU(),
                # nn.Linear(128, 128),
                nn.GELU()
            )
            statistical_output_dim = 32
        else:
            self.statistical_projection = None
            statistical_output_dim = 0

        # Create NLP projection with configurable depth
        nlp_proj_layers = [nn.Dropout(0.1)]
        if feedforward_depth == 1:
            nlp_proj_layers.append(nn.Linear(nlp_actual_embedding_dim, nlp_projection_dim))
        else:
            # For depth > 1, create intermediate layers that progressively reduce dimension
            # but always end at nlp_projection_dim
            dims = [nlp_actual_embedding_dim]
            # Create intermediate dimensions (progressively smaller, but not below projection_dim)
            for i in range(feedforward_depth - 1):
                # Calculate next dimension (step down but ensure we don't go below target)
                if i == feedforward_depth - 2:
                    # Last intermediate layer, go directly to projection_dim
                    dims.append(nlp_projection_dim)
                else:
                    # Intermediate layer: reduce by factor but stay above projection_dim
                    next_dim = max(nlp_projection_dim, (dims[-1] + nlp_projection_dim) // 2)
                    dims.append(next_dim)
            
            for i in range(len(dims) - 1):
                nlp_proj_layers.append(nn.Linear(dims[i], dims[i+1]))
                if i < len(dims) - 2:  # Add activation/dropout between layers, not after last
                    nlp_proj_layers.extend([nn.GELU(), nn.Dropout(0.1)])
        self.nlp_projection = nn.Sequential(*nlp_proj_layers)

        # Projection for file-contents transformer (if enabled)
        if self.file_enabled:
            # Create file projection with configurable depth
            file_proj_layers = [nn.Dropout(0.1)]
            if feedforward_depth == 1:
                file_proj_layers.append(nn.Linear(file_actual_embedding_dim, file_projection_dim))
            else:
                # For depth > 1, create intermediate layers that progressively reduce dimension
                # but always end at file_projection_dim
                dims = [file_actual_embedding_dim]
                for i in range(feedforward_depth - 1):
                    if i == feedforward_depth - 2:
                        dims.append(file_projection_dim)
                    else:
                        next_dim = max(file_projection_dim, (dims[-1] + file_projection_dim) // 2)
                        dims.append(next_dim)
                
                for i in range(len(dims) - 1):
                    file_proj_layers.append(nn.Linear(dims[i], dims[i+1]))
                    if i < len(dims) - 2:
                        file_proj_layers.extend([nn.GELU(), nn.Dropout(0.1)])
            self.file_projection = nn.Sequential(*file_proj_layers)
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
        self.fusion_hidden = fusion_hidden
        self.dropout = dropout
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
            # Optionally create bilinear modules for file interactions (if file modality will be used)
            if self.file_output_dim > 0:
                # gnn-file and nlp-file interactions
                self.bilinear_gf = LowRankBilinear(gnn_hidden, self.file_output_dim, r=bilinear_rank, out=fusion_hidden)
                self.gate_gf = Gate(fusion_hidden)
                self.bilinear_tf = LowRankBilinear(nlp_output_dim, self.file_output_dim, r=bilinear_rank, out=fusion_hidden)
                self.gate_tf = Gate(fusion_hidden)
            

        # Output layer - also needs to be created dynamically
        self.classifier = None
        self.projector = None
        self.num_classes = num_classes

    def _create_fusion_layer(self, has_graph, has_nlp, has_statistical, has_file=False):
        """Dynamically create fusion layer based on available modalities."""
        if self.fusion is not None:
            return  # Already created
            
        device = next(self.parameters()).device
        
        # if self.fusion_type == 'bilinear':
        #     # if has_graph and has_nlp and has_statistical:
        #     #     # All three modalities - enhanced fusion with all pairwise interactions
        #     #     phi_dim = self.fusion_hidden * 3 + self.fusion_hidden * 3 + self.fusion_hidden * 3  # 1152
                
        #     #     self.fusion = nn.Sequential(
        #     #         nn.Linear(phi_dim, 256), 
        #     #         nn.ReLU(), 
        #     #         nn.Dropout(0.2),
        #     #         nn.LayerNorm(256),
        #     #         nn.Linear(256, 64), 
        #     #         nn.ReLU(), 
        #     #         nn.Dropout(0.2)
        #     #     ).to(device)
        #     #     fusion_output_dim = 64
                
        #     # elif has_graph and has_nlp:
        #     #     # Only GNN-NLP bilinear interaction
        #     #     self.fusion = nn.Sequential(
        #     #         nn.Linear(self.fusion_hidden, self.fusion_hidden),
        #     #         nn.ReLU(),
        #     #         nn.Dropout(self.dropout),
        #     #         nn.Linear(self.fusion_hidden, self.fusion_hidden // 2),
        #     #         nn.ReLU(),
        #     #         nn.Dropout(self.dropout)
        #     #     ).to(device)
        #     #     fusion_output_dim = self.fusion_hidden // 2                
        # else:  # concat fusion        features_to_concat = []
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
        
        # Create fusion layers based on fusion_num_layers
        fusion_layers = []
        if self.fusion_num_layers == 1:
            fusion_layers.extend([
                nn.Linear(fusion_input_dim, self.fusion_hidden),
                nn.GELU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.fusion_hidden, self.fusion_hidden // 2),
            ])
            fusion_output_dim = self.fusion_hidden // 2
        elif self.fusion_num_layers == 2:
            fusion_layers.extend([
                nn.Linear(fusion_input_dim, self.fusion_hidden),
                nn.GELU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.fusion_hidden, self.fusion_hidden),
                nn.GELU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.fusion_hidden, self.fusion_hidden // 2),
            ])
            fusion_output_dim = self.fusion_hidden // 2
        else:
            raise ValueError(f"fusion_num_layers must be 1 or 2, got {self.fusion_num_layers}")
        
        self.fusion = nn.Sequential(*fusion_layers).to(device)
        
        self.classifier = nn.Linear(fusion_output_dim, self.num_classes).to(device)
    
    def forward(self, graph_data, input_ids, attention_mask, repo_indices=None, statistical_features=None, file_input_ids=None, file_attention_mask=None):
        """
        Args:
            graph_data: HeteroData object with graph structure (can be full graph or subgraph)
            input_ids: Tokenized repository names [batch_size, seq_len]
            attention_mask: Attention mask for repository names [batch_size, seq_len]
            repo_indices: Indices mapping batch repos to graph nodes [batch_size]
            statistical_features: Statistical features tensor [batch_size, statistical_dim]

        """
        # # Determine which modalities are available
        has_graph = repo_indices is not None and graph_data is not None
        has_nlp = input_ids is not None and attention_mask is not None
        has_statistical = (statistical_features is not None and 
                          self.statistical_dim > 0 and 
                          self.statistical_projection is not None)
        has_file = self.file_enabled and (file_input_ids is not None and file_attention_mask is not None)

        # Create fusion layer dynamically on first forward pass (include file flag)
        self._create_fusion_layer(has_graph, has_nlp, has_statistical, has_file=has_file)
        
        # # Initialize feature variables
        batch_gnn_features = None
        nlp_features = None
        stat_features = None
        
        # GNN forward pass - works with both full graphs and subgraphs
        if has_graph:
            gnn_output, x_dict = self.gnn(graph_data.x_dict, graph_data.edge_index_dict)
            repo_embeddings = x_dict['repo']  # [num_repo_nodes_in_batch, gnn_hidden]
            batch_gnn_features = repo_embeddings[repo_indices]
        
        # NLP forward pass
        if has_nlp:
            encoder_output = self.nlp_encoder(input_ids=input_ids, attention_mask=attention_mask)
            pooled = encoder_output.last_hidden_state[:, 0, :]  # Use [CLS] token
            nlp_features = self.nlp_projection(pooled)  # [batch_size, nlp_projection_dim]

        # FILE forward pass
        file_features = None
        if has_file:
            file_encoder_output = self.file_encoder(input_ids=file_input_ids, attention_mask=file_attention_mask)
            pooled_file = file_encoder_output.last_hidden_state[:, 0, :]
            file_features = self.file_projection(pooled_file)

        # Statistical features processing
        if has_statistical and statistical_features is not None:
            # Normalize and project statistical features
            stat_features = self.statistical_projection(statistical_features)
        
        # if at least 2/3 features are enabled, do fusion:
        if self.fusion_type == 'bilinear' and has_graph and (has_nlp or (file_features is not None)):
            # Several bilinear cases depending on which modalities exist.
            # GNN-NLP base
            if has_nlp and (file_features is not None):
                # All three modalities: gnn, nlp, file -> pairwise interactions g-n, g-f, n-f
                h_gt = self.bilinear_gt(batch_gnn_features, nlp_features)
                h_gf = self.bilinear_gf(batch_gnn_features, file_features)
                h_tf = self.bilinear_tf(nlp_features, file_features)

                # Gates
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
                # Original gnn-nlp case
                h_gt = self.bilinear_gt(batch_gnn_features, nlp_features)
                g_gt = self.gate_gt(h_gt)
                combined_features = g_gt * h_gt
            elif (file_features is not None) and not has_nlp:
                # gnn-file only
                h_gf = self.bilinear_gf(batch_gnn_features, file_features)
                g_gf = self.gate_gf(h_gf)
                combined_features = g_gf * h_gf
            else:
                # Fallback to concat if we don't have proper bilinear modules
                features_to_combine = []
                if has_graph and batch_gnn_features is not None:
                    features_to_combine.append(batch_gnn_features)
                if has_nlp and nlp_features is not None:
                    features_to_combine.append(nlp_features)
                if file_features is not None:
                    features_to_combine.append(file_features)
                if has_statistical and stat_features is not None:
                    features_to_combine.append(stat_features)
                if has_file and file_features is not None:
                    features_to_combine.append(file_features)
                if features_to_combine:
                    combined_features = torch.cat(features_to_combine, dim=1)
                else:
                    raise ValueError("No features available for fusion")
        else:  # concat fusion or fallback
            features_to_combine = []
            if has_graph and batch_gnn_features is not None:
                features_to_combine.append(batch_gnn_features)
            if has_nlp and nlp_features is not None:
                features_to_combine.append(nlp_features)
            if has_file and file_features is not None:
                features_to_combine.append(file_features)
            if has_statistical and stat_features is not None:
                features_to_combine.append(stat_features)

            if features_to_combine:
                combined_features = torch.cat(features_to_combine, dim=1)
            else:
                raise ValueError("No features available for fusion")
        
        fused_features = self.fusion(combined_features)
        return self.classifier(fused_features)
        
        
    
    def get_embeddings(self, graph_data, input_ids, attention_mask, repo_indices=None, statistical_features=None, file_input_ids=None, file_attention_mask=None):
        """Get fused embeddings without final classification layer"""
        # Determine which modalities are available
        has_graph = graph_data is not None and repo_indices is not None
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
        
        # GNN forward pass
        if has_graph:
            gnn_output, x_dict = self.gnn(graph_data.x_dict, graph_data.edge_index_dict)
            repo_embeddings = x_dict['repo']
            batch_gnn_features = repo_embeddings[repo_indices]
        
        # NLP forward pass
        if has_nlp:
            if self.model_type == 'contrastive':
                nlp_features = self.nlp(input_ids, attention_mask)
            else:
                encoder_output = self.nlp_encoder(input_ids=input_ids, attention_mask=attention_mask)
                pooled = encoder_output.last_hidden_state[:, 0]
                nlp_features = self.nlp_projection(pooled)

        # FILE forward pass
        file_features = None
        if has_file:
            file_encoder_output = self.file_encoder(input_ids=file_input_ids, attention_mask=file_attention_mask)
            pooled_file = file_encoder_output.last_hidden_state[:, 0, :]
            file_features = self.file_projection(pooled_file)
        
        # Statistical features processing
        if has_statistical:
            stat_features = self.statistical_projection(statistical_features)
        
        # Fusion based on fusion type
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
                if features_to_combine:
                    combined_features = torch.cat(features_to_combine, dim=1)
                else:
                    raise ValueError("No features available for fusion")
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

            if features_to_combine:
                combined_features = torch.cat(features_to_combine, dim=1)
            else:
                raise ValueError("No features available for fusion")

        return self.fusion(combined_features)

    def extract_embeddings(self, graph_data, input_ids, attention_mask, repo_indices=None, statistical_features=None, file_input_ids=None, file_attention_mask=None):
        """
        Extract embeddings for each modality and the post-fusion vector.
        
        Args:
            graph_data: HeteroData object with graph structure
            input_ids: Tokenized repository names [batch_size, seq_len]
            attention_mask: Attention mask for repository names [batch_size, seq_len]
            repo_indices: Indices mapping batch repos to graph nodes [batch_size]
            statistical_features: Statistical features tensor [batch_size, statistical_dim]
        
        Returns:
            Dictionary containing embeddings for each modality and post-fusion vector:
            {
                'gnn_embeddings': torch.Tensor or None,
                'nlp_embeddings': torch.Tensor or None, 
                'statistical_embeddings': torch.Tensor or None,
                'post_fusion_embeddings': torch.Tensor
            }
        """
        # Determine which modalities are available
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
        
        # GNN forward pass - works with both full graphs and subgraphs
        if has_graph:
            gnn_output, x_dict = self.gnn(graph_data.x_dict, graph_data.edge_index_dict)
            repo_embeddings = x_dict['repo']  # [num_repo_nodes_in_batch, gnn_hidden]
            batch_gnn_features = repo_embeddings[repo_indices]
        
        # NLP forward pass
        if has_nlp:
            encoder_output = self.nlp_encoder(input_ids=input_ids, attention_mask=attention_mask)
            pooled = encoder_output.last_hidden_state[:, 0, :]  # Use [CLS] token
            nlp_features = self.nlp_projection(pooled)  # [batch_size, nlp_projection_dim]

        # FILE forward pass
        file_features = None
        if has_file:
            file_encoder_output = self.file_encoder(input_ids=file_input_ids, attention_mask=file_attention_mask)
            pooled_file = file_encoder_output.last_hidden_state[:, 0, :]
            file_features = self.file_projection(pooled_file)

        # Statistical features processing
        if has_statistical and statistical_features is not None:
            # Normalize and project statistical features
            stat_features = self.statistical_projection(statistical_features)
        
        # Apply fusion to get post-fusion embeddings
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
                if features_to_combine:
                    combined_features = torch.cat(features_to_combine, dim=1)
                else:
                    raise ValueError("No features available for fusion")
        else:  # concat fusion or fallback
            features_to_combine = []
            if has_graph and batch_gnn_features is not None:
                features_to_combine.append(batch_gnn_features)
            if has_nlp and nlp_features is not None:
                features_to_combine.append(nlp_features)
            if has_file and file_features is not None:
                features_to_combine.append(file_features)
            if has_statistical and stat_features is not None:
                features_to_combine.append(stat_features)
            
            if features_to_combine:
                combined_features = torch.cat(features_to_combine, dim=1)
            else:
                raise ValueError("No features available for fusion")
        
        # Get post-fusion embeddings
        post_fusion_embeddings = self.fusion(combined_features)
        
        return {
            'gnn_embeddings': batch_gnn_features,
            'nlp_embeddings': nlp_features,
            'statistical_embeddings': stat_features,
            'file_embeddings': file_features,
            'post_fusion_embeddings': post_fusion_embeddings
        }
    
    def get_regularization_penalty(self, penalty_type='l2', penalty_weight=0.01):
        """
        Compute regularization penalty for model parameters.
        
        Args:
            penalty_type: Type of regularization ('l2', 'l1', or 'elastic')
            penalty_weight: Weight for the regularization penalty
        
        Returns:
            Regularization penalty tensor
        """
        if penalty_weight == 0.0:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        
        total_penalty = torch.tensor(0.0, device=next(self.parameters()).device)
        
        # Collect all trainable parameters (excluding frozen encoders)
        trainable_params = []
        for name, param in self.named_parameters():
            if param.requires_grad:
                trainable_params.append(param)
        
        if penalty_type == 'l2':
            # L2 regularization (weight decay)
            for param in trainable_params:
                total_penalty += penalty_weight * torch.sum(param ** 2)
        elif penalty_type == 'l1':
            # L1 regularization
            for param in trainable_params:
                total_penalty += penalty_weight * torch.sum(torch.abs(param))
        elif penalty_type == 'elastic':
            # Elastic net (combination of L1 and L2)
            l1_weight = penalty_weight * 0.5
            l2_weight = penalty_weight * 0.5
            for param in trainable_params:
                total_penalty += l1_weight * torch.sum(torch.abs(param))
                total_penalty += l2_weight * torch.sum(param ** 2)
        else:
            raise ValueError(f"Unknown penalty_type: {penalty_type}. Must be 'l2', 'l1', or 'elastic'")
        
        return total_penalty
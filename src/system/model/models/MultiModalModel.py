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


class MultiModalModel(nn.Module):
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
                 # Statistical features parameters
                 statistical_dim=0,
                 # Fusion parameters
                 fusion_hidden=64, num_classes=2, dropout=0.5,
                 fusion_type='concat',  # 'concat' or 'bilinear'
                 bilinear_rank=32,  # rank for bilinear fusion
                 # Model type
                 model_type='classification'):  # 'classification' or 'contrastive'
        super().__init__()
        
        self.model_type = model_type
        self.statistical_dim = statistical_dim
        self.fusion_type = fusion_type
        self.gnn_hidden = gnn_hidden
        self.nlp_projection_dim = nlp_projection_dim
        
        from transformers import RobertaTokenizer, RobertaModel
        self.nlp_encoder = RobertaModel.from_pretrained("microsoft/codebert-base")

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

        self.nlp_projection = nn.Sequential(
                nn.Dropout(0.1),
                nn.Linear(768, nlp_projection_dim),
                # nn.GELU(),
                # nn.Linear(128, 128),
                # nn.GELU()
            )

        nlp_output_dim = nlp_projection_dim

        # Store output dimensions for dynamic fusion layer creation
        self.gnn_output_dim = gnn_hidden
        self.nlp_output_dim = nlp_output_dim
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
            

        # Output layer - also needs to be created dynamically
        self.classifier = None
        self.projector = None
        self.num_classes = num_classes

    def _create_fusion_layer(self, has_graph, has_nlp, has_statistical):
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
        # else:  # concat fusion
        features_to_concat = []
        if has_graph:
            features_to_concat.append(self.gnn_output_dim)
        if has_nlp:
            features_to_concat.append(self.nlp_output_dim)
        if has_statistical:
            features_to_concat.append(self.statistical_output_dim)
            
        fusion_input_dim = sum(features_to_concat)
        self.fusion = nn.Sequential(
            # nn.Identity()
            nn.Linear(fusion_input_dim, self.fusion_hidden),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.fusion_hidden, self.fusion_hidden // 2),
            # # nn.LeakyReLU(),
            # # # nn.Dropout(self.dropout)
        ).to(device)
        fusion_output_dim = self.fusion_hidden // 2
        
        self.classifier = nn.Linear(fusion_output_dim, self.num_classes).to(device)
    
    def forward(self, graph_data, input_ids, attention_mask, repo_indices=None, statistical_features=None):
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
        
        # Create fusion layer dynamically on first forward pass
        self._create_fusion_layer(has_graph, has_nlp, has_statistical)
        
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

        # Statistical features processing
        if has_statistical and statistical_features is not None:
            # Normalize and project statistical features
            stat_features = self.statistical_projection(statistical_features)
        
        # if at least 2/3 features are enabled, do fusion:
        if self.fusion_type == 'bilinear' and has_graph and has_nlp:
            # Keep bilinear outputs: h_gt, h_ts, h_gs (each B x 128)
            h_gt = self.bilinear_gt(batch_gnn_features, nlp_features)
            
            if has_statistical:
                h_ts = self.bilinear_ts(nlp_features, stat_features)  
                h_gs = self.bilinear_gs(batch_gnn_features, stat_features)
                
                # (2) Per-pair gates using local evidence
                g_gt = self.gate_gt(h_gt)  # (B,1)
                g_ts = self.gate_ts(h_ts)  # (B,1)  
                g_gs = self.gate_gs(h_gs)  # (B,1)
                
                # Gated features
                h_pair = torch.cat([g_gt*h_gt, g_ts*h_ts, g_gs*h_gs], dim=-1)  # (B,384)
                
                # (3) Add simple multiplicative/abs interactions (cheap expressivity)
                phi = torch.cat([
                    h_pair,  # (384)
                    torch.abs(h_gt - h_ts), torch.abs(h_gt - h_gs), torch.abs(h_ts - h_gs),  # (3*128 = 384)
                    h_gt*h_ts, h_gt*h_gs, h_ts*h_gs                                          # (3*128 = 384)
                ], dim=-1)  # (B, 384 + 384 + 384) = (B, 1152)
                
                combined_features = phi
            else:
                # Only GNN-NLP case - apply gate but no multi-way interactions
                g_gt = self.gate_gt(h_gt)  # (B,1)
                combined_features = g_gt * h_gt  # (B, 128)
        else:  # concat fusion or fallback
            features_to_combine = []
            if has_graph and batch_gnn_features is not None:
                features_to_combine.append(batch_gnn_features)
            if has_nlp and nlp_features is not None:
                features_to_combine.append(nlp_features)
            if has_statistical and stat_features is not None:
                features_to_combine.append(stat_features)
            
            if features_to_combine:
                combined_features = torch.cat(features_to_combine, dim=1)
            else:
                raise ValueError("No features available for fusion")
        
        fused_features = self.fusion(combined_features)
        return self.classifier(fused_features)
        
        
    
    def get_embeddings(self, graph_data, input_ids, attention_mask, repo_indices=None, statistical_features=None):
        """Get fused embeddings without final classification layer"""
        # Determine which modalities are available
        has_graph = graph_data is not None and repo_indices is not None
        has_nlp = input_ids is not None and attention_mask is not None
        has_statistical = (statistical_features is not None and 
                          self.statistical_dim > 0 and 
                          self.statistical_projection is not None)
        
        # Create fusion layer dynamically on first forward pass
        self._create_fusion_layer(has_graph, has_nlp, has_statistical)
        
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
        
        # Statistical features processing
        if has_statistical:
            stat_features = self.statistical_projection(statistical_features)
        
        # Fusion based on fusion type
        if self.fusion_type == 'bilinear' and has_graph and has_nlp:
            h_gt = self.bilinear_gt(batch_gnn_features, nlp_features)
            
            if has_statistical:
                h_ts = self.bilinear_ts(nlp_features, stat_features)  
                h_gs = self.bilinear_gs(batch_gnn_features, stat_features)
                
                g_gt = self.gate_gt(h_gt)
                g_ts = self.gate_ts(h_ts)
                g_gs = self.gate_gs(h_gs)
                
                h_pair = torch.cat([g_gt*h_gt, g_ts*h_ts, g_gs*h_gs], dim=-1)
                
                phi = torch.cat([
                    h_pair,
                    torch.abs(h_gt - h_ts), torch.abs(h_gt - h_gs), torch.abs(h_ts - h_gs),
                    h_gt*h_ts, h_gt*h_gs, h_ts*h_gs
                ], dim=-1)
                
                combined_features = phi
            else:
                g_gt = self.gate_gt(h_gt)
                combined_features = g_gt * h_gt
        else:  # concat fusion or fallback
            features_to_combine = []
            if has_graph and batch_gnn_features is not None:
                features_to_combine.append(batch_gnn_features)
            if has_nlp and nlp_features is not None:
                features_to_combine.append(nlp_features)
            if has_statistical and stat_features is not None:
                features_to_combine.append(stat_features)
            
            if features_to_combine:
                combined_features = torch.cat(features_to_combine, dim=1)
            else:
                raise ValueError("No features available for fusion")
        
        return self.fusion(combined_features)

    def extract_embeddings(self, graph_data, input_ids, attention_mask, repo_indices=None, statistical_features=None):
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
        
        # Create fusion layer dynamically on first forward pass
        self._create_fusion_layer(has_graph, has_nlp, has_statistical)
        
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

        # Statistical features processing
        if has_statistical and statistical_features is not None:
            # Normalize and project statistical features
            stat_features = self.statistical_projection(statistical_features)
        
        # Apply fusion to get post-fusion embeddings
        if self.fusion_type == 'bilinear' and has_graph and has_nlp:
            # Keep bilinear outputs: h_gt, h_ts, h_gs (each B x 128)
            h_gt = self.bilinear_gt(batch_gnn_features, nlp_features)
            
            if has_statistical:
                h_ts = self.bilinear_ts(nlp_features, stat_features)  
                h_gs = self.bilinear_gs(batch_gnn_features, stat_features)
                
                # (2) Per-pair gates using local evidence
                g_gt = self.gate_gt(h_gt)  # (B,1)
                g_ts = self.gate_ts(h_ts)  # (B,1)  
                g_gs = self.gate_gs(h_gs)  # (B,1)
                
                # Gated features
                h_pair = torch.cat([g_gt*h_gt, g_ts*h_ts, g_gs*h_gs], dim=-1)  # (B,384)
                
                # (3) Add simple multiplicative/abs interactions (cheap expressivity)
                phi = torch.cat([
                    h_pair,  # (384)
                    torch.abs(h_gt - h_ts), torch.abs(h_gt - h_gs), torch.abs(h_ts - h_gs),  # (3*128 = 384)
                    h_gt*h_ts, h_gt*h_gs, h_ts*h_gs                                          # (3*128 = 384)
                ], dim=-1)  # (B, 384 + 384 + 384) = (B, 1152)
                
                combined_features = phi
            else:
                # Only GNN-NLP case - apply gate but no multi-way interactions
                g_gt = self.gate_gt(h_gt)  # (B,1)
                combined_features = g_gt * h_gt  # (B, 128)
        else:  # concat fusion or fallback
            features_to_combine = []
            if has_graph and batch_gnn_features is not None:
                features_to_combine.append(batch_gnn_features)
            if has_nlp and nlp_features is not None:
                features_to_combine.append(nlp_features)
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
            'post_fusion_embeddings': post_fusion_embeddings
        }

import torch
import torch.nn as nn
from typing import Dict, Iterable, List, Optional, Tuple
from torch_geometric.nn import HeteroConv, SAGEConv
import torch.nn.functional as F


class HeteroSAGE(nn.Module):
    """
    A heterogenous GraphSAGE that:
      - Accepts metadata or explicit edge types
      - Uses provided node features if present; otherwise learns per-node-type embeddings
      - Projects all node-type inputs to a common `hidden` dim before message passing
      - Stacks num_layers of HeteroConv(SAGEConv) with 'sum' aggregation
      - Optionally outputs logits for a target node type (e.g., 'repo')

    Forward signature matches PyG style:
        out, x_dict = model(data.x_dict, data.edge_index_dict)
    where:
        - out is logits for `target_node_type` if `out_dim` is set, else None
        - x_dict are the hidden representations per node type
    """

    def __init__(
        self,
        node_types: Iterable[str],
        edge_types: Iterable[Tuple[str, str, str]],
        hidden: int = 128,
        num_layers: int = 2,
        out_dim: Optional[int] = None,
        target_node_type: str = "repo",
        dropout: float = 0.0,
    ):
        super().__init__()

        self.node_types: List[str] = list(node_types)
        self.edge_types: List[Tuple[str, str, str]] = list(edge_types)
        self.hidden = hidden
        self.num_layers = num_layers
        self.out_dim = out_dim
        self.target_node_type = target_node_type
        self.dropout = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()

        # Per-type input projection to `hidden` (created lazily once we see real feature dims)
        # Start with Identity, will be replaced with Linear layers when we see actual input dims
        self.input_proj = nn.ModuleDict({nt: nn.Identity() for nt in self.node_types})
        self._input_dims = {}  # Track input dimensions per node type

        # Message passing stacks: after projection/embedding, all node reps are `hidden`-dim
        conv_layers = []
        for _ in range(num_layers):
            convs = {}
            for et in self.edge_types:
                # All node types emit/receive `hidden`-dim after projection
                convs[et] = SAGEConv((hidden, hidden), hidden)
            conv_layers.append(HeteroConv(convs, aggr="sum"))
        self.convs = nn.ModuleList(conv_layers)

        self.layer_norms = nn.ModuleDict({
            nt: nn.LayerNorm(hidden)
            for nt in node_types
        })

        # Optional prediction head for a specific node type
        if out_dim is not None:
            self.head = nn.Linear(hidden, out_dim)
        else:
            self.head = None

    # ---------- Convenience constructors ----------

    @classmethod
    def from_metadata(
        cls,
        metadata: Tuple[Iterable[str], Iterable[Tuple[str, str, str]]],
        **kwargs,
    ):
        node_types, edge_types = metadata
        return cls(node_types=node_types, edge_types=edge_types, **kwargs)

    # ---------- Forward ----------

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor],
        batch_dict: Optional[Dict[str, torch.Tensor]] = None,
    ):
        # Determine device from any available tensor in x_dict or edge_index_dict
        device = None
        for t in x_dict.values():
            if t is not None:
                device = t.device
                break
        if device is None:
            for t in edge_index_dict.values():
                device = t.device
                break
        if device is None:
            device = torch.device("cpu")

        # Build initial per-type features (all projected to `hidden`)
        h_dict: Dict[str, torch.Tensor] = {}
        for nt in self.node_types:
            x_nt = x_dict.get(nt, None)
            if x_nt is None:
                raise ValueError(f"x_dict is missing features for node type '{nt}'.")
            
            # Move to device if needed
            if x_nt.device != device:
                x_nt = x_nt.to(device)
            
            # Get input feature dimension
            input_dim = x_nt.size(1)
            
            # Create or update projection layer if needed (lazy initialization)
            if nt not in self._input_dims or self._input_dims[nt] != input_dim:
                # Need to create/update the projection layer
                if input_dim != self.hidden:
                    # Create new Linear layer and register it as a module
                    proj_layer = nn.Linear(input_dim, self.hidden).to(device)
                    self.input_proj[nt] = proj_layer
                else:
                    self.input_proj[nt] = nn.Identity()
                self._input_dims[nt] = input_dim
            
            # Project input features to hidden dimension
            h_dict[nt] = self.input_proj[nt](x_nt)

        # Message passing
        for layer in self.convs:
            # HeteroConv expects dict with tuple keys; we constructed module keys as strings,
            # but we call with tuple keys via the input dict:
            h_dict_new = layer(h_dict, edge_index_dict)
            
            # Ensure all node types are preserved - HeteroConv might drop node types
            # that don't receive messages
            for nt in self.node_types:
                if nt not in h_dict_new:
                    # If a node type wasn't updated, keep its previous representation
                    h_dict_new[nt] = h_dict[nt]
            
            # Debug: check for None values after message passing
            for nt in h_dict_new:
                if h_dict_new[nt] is None:
                    raise RuntimeError(f"Node type {nt} became None after message passing in layer {layer}")
            h_dict = h_dict_new
            # ReLU + dropout per type
            for nt in h_dict:
                h_dict[nt] = self.layer_norms[nt](h_dict[nt])   # <- uses pre-built module
                h_dict[nt] = F.gelu(h_dict[nt])
                h_dict[nt] = self.dropout(h_dict[nt])

        # Optional prediction head on a target node type (e.g., 'repo')
        out = None
        if self.head is not None:
            if self.target_node_type not in h_dict:
                raise KeyError(
                    f"Target node type '{self.target_node_type}' not found in node representations."
                )
            out = self.head(h_dict[self.target_node_type])

        return out, h_dict

import torch
import torch_geometric
import pyg_lib
import torch_sparse
import torch_scatter
import transformers

from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from transformers import ModernBertConfig, ModernBertModel

print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("CUDA available:", torch.cuda.is_available())

assert torch.cuda.is_available()

print("GPU:", torch.cuda.get_device_name(0))

# Test GPU computation
x = torch.randn(1000, 1000, device="cuda")
y = x @ x.T
torch.cuda.synchronize()

print("GPU computation: PASSED")

# Test graph neighbor sampling
data = Data(
    x=torch.randn(4, 8),
    edge_index=torch.tensor([
        [0, 1, 2, 3, 0, 2],
        [1, 2, 3, 0, 2, 0]
    ])
)

loader = NeighborLoader(
    data,
    num_neighbors=[2, 2],
    batch_size=2
)

batch = next(iter(loader)).to("cuda")

print("Graph neighbor sampling: PASSED")
print("Graph batch device:", batch.x.device)

# Test ModernBERT without downloading weights
config = ModernBertConfig(
    vocab_size=1000,
    pad_token_id=0,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4
)

config._attn_implementation = "eager"

model = ModernBertModel(config).to("cuda").eval()

with torch.no_grad():
    output = model(
        input_ids=torch.randint(
            0, 1000, (2, 32), device="cuda"
        ),
        attention_mask=torch.ones(
            2, 32, dtype=torch.long, device="cuda"
        )
    )

print("ModernBERT output:", output.last_hidden_state.shape)
print("ModernBERT GPU inference: PASSED")

print("\nALL ENVIRONMENT TESTS PASSED")

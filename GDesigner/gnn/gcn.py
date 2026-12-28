import torch
import torch.nn as nn
import torch.nn.functional as F

from GDesigner.gnn.vgae import (
    AsymmetricEdgeDecoder,
    DenseGCNLayer,
    GDesignerForwardOutput,
    GDesignerModel,
    RefinementDecoder,
    VGAEEncoder,
    normalize_adj_dense,
)

class GCN(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = DenseGCNLayer(in_channels, hidden_channels)
        self.conv2 = DenseGCNLayer(hidden_channels, out_channels)

    def reset_parameters(self):
        self.conv1.reset_parameters()
        self.conv2.reset_parameters()

    def forward(self, x: torch.Tensor, adj: torch.Tensor):
        norm_adj = normalize_adj_dense(adj)
        x = F.relu(self.conv1(x, norm_adj))
        x = F.dropout(x, p=0.5, training=self.training)
        return self.conv2(x, norm_adj)

class MLP(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor):
        return self.fc2(self.relu(self.fc1(x)))

__all__ = [
    "GCN",
    "MLP",
    "DenseGCNLayer",
    "VGAEEncoder",
    "AsymmetricEdgeDecoder",
    "RefinementDecoder",
    "GDesignerModel",
    "GDesignerForwardOutput",
    "normalize_adj_dense",
]

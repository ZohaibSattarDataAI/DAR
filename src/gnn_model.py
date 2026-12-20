"""GraphSAGE network used to produce series embeddings in notebook 04."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class GraphSAGE(nn.Module):
    """Two-layer mean-aggregation GraphSAGE classifier and embedding model."""

    def __init__(self, in_dim: int, hid_dim: int, emb_dim: int, n_classes: int, dropout: float = 0.2):
        super().__init__()
        self.lin_self1 = nn.Linear(in_dim, hid_dim)
        self.lin_neigh1 = nn.Linear(in_dim, hid_dim)
        self.lin_self2 = nn.Linear(hid_dim, emb_dim)
        self.lin_neigh2 = nn.Linear(hid_dim, emb_dim)
        self.cls_head = nn.Linear(emb_dim, n_classes)
        self.dropout = float(dropout)

    @staticmethod
    def _aggregate(x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        agg = torch.zeros_like(x)
        agg.index_add_(0, dst, x[src])
        degree = torch.zeros((x.size(0), 1), dtype=x.dtype, device=x.device)
        degree.index_add_(0, dst, torch.ones((src.numel(), 1), dtype=x.dtype, device=x.device))
        return agg / degree.clamp(min=1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        aggregate1 = self._aggregate(x, edge_index)
        hidden = F.relu(self.lin_self1(x) + self.lin_neigh1(aggregate1))
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        aggregate2 = self._aggregate(hidden, edge_index)
        embedding = self.lin_self2(hidden) + self.lin_neigh2(aggregate2)
        return self.cls_head(embedding), embedding

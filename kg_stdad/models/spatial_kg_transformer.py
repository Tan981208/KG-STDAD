from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialAttentionLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, edge_dim: int, dropout: float):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        self.d_model = d_model
        self.nhead = nhead
        self.d_head = d_model // nhead
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.edge_proj = nn.Linear(edge_dim, nhead, bias=False)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, depth_mask: torch.Tensor, edge_bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n_nodes, _ = x.shape
        q = self.q_proj(x).view(bsz, n_nodes, self.nhead, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(bsz, n_nodes, self.nhead, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(bsz, n_nodes, self.nhead, self.d_head).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.d_head ** 0.5)
        scores = scores * depth_mask.unsqueeze(0).unsqueeze(0)
        edge_term = self.edge_proj(edge_bias).permute(2, 0, 1).unsqueeze(0)
        scores = scores + edge_term
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, n_nodes, self.d_model)
        x = self.norm1(x + self.dropout(self.out_proj(out)))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x, attn


class KGEnhancedSpatialTransformer(nn.Module):
    def __init__(
        self,
        seq_len: int,
        num_nodes: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        num_communities: int,
        edge_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.node_proj = nn.Linear(seq_len, d_model)
        self.community_embed = nn.Embedding(max(num_communities, 1), d_model)
        self.layers = nn.ModuleList(
            [SpatialAttentionLayer(d_model=d_model, nhead=nhead, edge_dim=edge_dim, dropout=dropout) for _ in range(num_layers)]
        )
        self.predictor = nn.Linear(d_model, 1)

    def forward(
        self,
        x_window: torch.Tensor,
        community_ids: torch.Tensor,
        depth_mask: torch.Tensor,
        edge_bias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        node_tokens = self.node_proj(x_window.transpose(1, 2))
        node_tokens = node_tokens + self.community_embed(community_ids).unsqueeze(0)
        attn_map = None
        for layer in self.layers:
            node_tokens, attn_map = layer(node_tokens, depth_mask=depth_mask, edge_bias=edge_bias)
        pred = self.predictor(node_tokens).squeeze(-1)
        return pred, attn_map

    @staticmethod
    def loss_function(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(pred, target, reduction="mean")

"""Task-conditioned dual-branch AmesNet graph neural network in pure PyTorch."""

from __future__ import annotations

import torch
import torch.nn as nn

from backend.ml.features import ATOM_DIM, BOND_DIM, CONTEXT_DIM


class MessagePassingLayer(nn.Module):
    """Edge-conditioned message passing layer using index_add_."""

    def __init__(self, hidden_dim: int, bond_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.message_mlp = nn.Sequential(
            nn.Linear(hidden_dim + bond_dim, hidden_dim),
            nn.ReLU(),
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        agg = torch.zeros_like(h)
        if edge_index.numel() > 0:
            src = edge_index[0]
            dst = edge_index[1]
            msg_in = torch.cat([h[src], edge_attr], dim=-1)
            msg = self.message_mlp(msg_in)
            agg.index_add_(0, dst, msg)

        upd = self.update_mlp(torch.cat([h, agg], dim=-1))
        return h + self.dropout(upd)


class GraphEncoder(nn.Module):
    """Molecular graph encoder producing a 512-d graph embedding."""

    def __init__(
        self,
        atom_dim: int = ATOM_DIM,
        bond_dim: int = BOND_DIM,
        hidden_dim: int = 256,
        out_dim: int = 512,
        num_layers: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(atom_dim, hidden_dim),
            nn.ReLU(),
        )
        self.layers = nn.ModuleList(
            [MessagePassingLayer(hidden_dim, bond_dim, dropout=dropout) for _ in range(num_layers)]
        )
        self.out_proj = nn.Linear(hidden_dim, out_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        h = self.input_proj(x)
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)

        num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        summed = torch.zeros((num_graphs, h.size(-1)), dtype=h.dtype, device=h.device)
        summed.index_add_(0, batch, h)

        counts = torch.zeros((num_graphs, 1), dtype=h.dtype, device=h.device)
        ones = torch.ones((batch.size(0), 1), dtype=h.dtype, device=h.device)
        counts.index_add_(0, batch, ones)
        pooled = summed / counts.clamp(min=1.0)
        return self.out_proj(pooled)


class AmesNet(nn.Module):
    """Dual-branch task-conditioned mutagenicity predictor."""

    def __init__(
        self,
        atom_dim: int = ATOM_DIM,
        bond_dim: int = BOND_DIM,
        context_dim: int = CONTEXT_DIM,
        hidden_dim: int = 256,
        emb_dim: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = GraphEncoder(
            atom_dim=atom_dim,
            bond_dim=bond_dim,
            hidden_dim=hidden_dim,
            out_dim=emb_dim,
            num_layers=4,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(emb_dim + context_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def encode_graph(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        """Return the 512-d graph embedding."""
        return self.encoder(x, edge_index, edge_attr, batch)

    def predict_from_embedding(self, emb: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Predict raw logits from graph embedding (B, 512) and context (B, 9)."""
        joined = torch.cat([emb, context], dim=-1)
        return self.head(joined).squeeze(-1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        """Run full dual-branch forward pass returning raw logits (B,)."""
        emb = self.encode_graph(x, edge_index, edge_attr, batch)
        return self.predict_from_embedding(emb, context)

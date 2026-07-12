from __future__ import annotations

import math

import torch
from torch import nn


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 500) -> None:
        super().__init__()
        positions = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        encoding = torch.zeros(max_len, d_model)
        encoding[:, 0::2] = torch.sin(positions * div_term)
        encoding[:, 1::2] = torch.cos(positions * div_term)
        self.register_buffer("encoding", encoding.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.encoding[:, : x.size(1)]


class TemporalTransformerRUL(nn.Module):
    def __init__(
        self,
        input_dim: int,
        window_size: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.12,
    ) -> None:
        super().__init__()
        self.config = {
            "input_dim": input_dim,
            "window_size": window_size,
            "d_model": d_model,
            "nhead": nhead,
            "num_layers": num_layers,
            "dim_feedforward": dim_feedforward,
            "dropout": dropout,
        }
        self.input_projection = nn.Linear(input_dim, d_model)
        self.position = SinusoidalPositionalEncoding(d_model, max_len=window_size)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_projection(x)
        x = self.position(x)
        x = self.encoder(x)
        pooled = x.mean(dim=1)
        return self.head(pooled).squeeze(-1)

    def attention_rollout(self, x: torch.Tensor) -> torch.Tensor:
        """Approximate rollout over encoder self-attention matrices.

        PyTorch's stock TransformerEncoder does not expose attention weights
        during a normal forward pass, so this method queries each layer's
        MultiheadAttention module and propagates residual-adjusted attention.
        """
        hidden = self.position(self.input_projection(x))
        rollout = torch.eye(hidden.size(1), device=hidden.device).unsqueeze(0).repeat(hidden.size(0), 1, 1)

        for layer in self.encoder.layers:
            query = layer.norm1(hidden) if layer.norm_first else hidden
            attn_output, attn_weights = layer.self_attn(
                query,
                query,
                query,
                need_weights=True,
                average_attn_weights=False,
            )
            attn = attn_weights.mean(dim=1)
            identity = torch.eye(attn.size(-1), device=attn.device).unsqueeze(0)
            attn = (attn + identity) / 2.0
            attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            rollout = torch.bmm(attn, rollout)

            if layer.norm_first:
                hidden = hidden + layer.dropout1(attn_output)
                hidden = hidden + layer.dropout2(layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm2(hidden))))))
            else:
                hidden = layer.norm1(hidden + layer.dropout1(attn_output))
                hidden = layer.norm2(hidden + layer.dropout2(layer.linear2(layer.dropout(layer.activation(layer.linear1(hidden))))))

        return rollout


def build_transformer_from_config(config: dict) -> TemporalTransformerRUL:
    return TemporalTransformerRUL(**config)

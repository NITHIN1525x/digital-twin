from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class ConvAutoencoder1D(nn.Module):
    def __init__(self, input_dim: int, window_size: int, latent_channels: int = 32) -> None:
        super().__init__()
        self.config = {
            "input_dim": input_dim,
            "window_size": window_size,
            "latent_channels": latent_channels,
        }
        self.encoder = nn.Sequential(
            nn.Conv1d(input_dim, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(32, latent_channels, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(8),
        )
        self.decoder = nn.Sequential(
            nn.Upsample(size=window_size, mode="linear", align_corners=False),
            nn.ConvTranspose1d(latent_channels, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.ConvTranspose1d(32, input_dim, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input: batch, window, features. Conv1d expects batch, features, window.
        x_channels = x.transpose(1, 2)
        encoded = self.encoder(x_channels)
        decoded = self.decoder(encoded)
        if decoded.size(-1) != x.size(1):
            decoded = F.interpolate(decoded, size=x.size(1), mode="linear", align_corners=False)
        return decoded.transpose(1, 2)


def build_autoencoder_from_config(config: dict) -> ConvAutoencoder1D:
    return ConvAutoencoder1D(**config)

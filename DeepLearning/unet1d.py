from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class UNet1DConfig:
    input_channels: int
    base_channels: int = 64
    channel_multipliers: Sequence[int] = (1, 2, 4)
    kernel_size: int = 3
    dropout: float = 0.15
    embedding_dim: int = 128


class ConvBlock1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dropout: float):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding)
        self.norm1 = nn.GroupNorm(num_groups=_normalization_groups(out_channels), num_channels=out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding)
        self.norm2 = nn.GroupNorm(num_groups=_normalization_groups(out_channels), num_channels=out_channels)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()
        self.residual = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv1d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.residual(x)
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.conv2(x)
        x = self.norm2(x)
        x = x + residual
        return self.activation(x)


def _normalization_groups(channels: int) -> int:
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class ClinicalUNet1D(nn.Module):
    """U-Net style encoder-decoder for clinical time-window classification."""

    def __init__(self, config: UNet1DConfig):
        super().__init__()
        self.config = config

        encoder_channels = [
            config.base_channels * multiplier
            for multiplier in config.channel_multipliers
        ]
        if len(encoder_channels) < 2:
            raise ValueError("channel_multipliers must contain at least two levels")

        self.encoder_blocks = nn.ModuleList()
        in_channels = config.input_channels
        for out_channels in encoder_channels:
            self.encoder_blocks.append(
                ConvBlock1D(in_channels, out_channels, config.kernel_size, config.dropout)
            )
            in_channels = out_channels

        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        bottleneck_channels = encoder_channels[-1] * 2
        self.bottleneck = ConvBlock1D(
            encoder_channels[-1],
            bottleneck_channels,
            config.kernel_size,
            config.dropout,
        )

        self.up_projections = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()
        decoder_in_channels = bottleneck_channels
        for skip_channels in reversed(encoder_channels):
            self.up_projections.append(nn.Conv1d(decoder_in_channels, skip_channels, kernel_size=1))
            self.decoder_blocks.append(
                ConvBlock1D(
                    skip_channels + skip_channels,
                    skip_channels,
                    config.kernel_size,
                    config.dropout,
                )
            )
            decoder_in_channels = skip_channels

        self.embedding_projection = nn.Sequential(
            nn.Linear(bottleneck_channels * 2, config.embedding_dim),
            nn.LayerNorm(config.embedding_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )

        decoder_context_channels = encoder_channels[0]
        self.temporal_attention = nn.Sequential(
            nn.Conv1d(decoder_context_channels, decoder_context_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(decoder_context_channels, 1, kernel_size=1),
        )
        self.decision_projection = nn.Sequential(
            nn.Linear(decoder_context_channels + config.embedding_dim, config.embedding_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.output_layer = nn.Linear(config.embedding_dim, 1)

    def _to_channels_first(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected input with shape (batch, time, features), got {tuple(x.shape)}")
        return x.transpose(1, 2)

    def _bottleneck_embedding(self, bottleneck: torch.Tensor) -> torch.Tensor:
        avg_pool = torch.mean(bottleneck, dim=-1)
        max_pool = torch.amax(bottleneck, dim=-1)
        return self.embedding_projection(torch.cat([avg_pool, max_pool], dim=1))

    def forward(self, x: torch.Tensor, return_embedding: bool = False):
        x = self._to_channels_first(x)

        skips = []
        for block_idx, encoder_block in enumerate(self.encoder_blocks):
            x = encoder_block(x)
            skips.append(x)
            if block_idx < len(self.encoder_blocks) - 1 and x.shape[-1] > 1:
                x = self.pool(x)

        bottleneck = self.bottleneck(x)
        bottleneck_embedding = self._bottleneck_embedding(bottleneck)

        x = bottleneck
        for skip, up_projection, decoder_block in zip(
            reversed(skips),
            self.up_projections,
            self.decoder_blocks,
        ):
            x = F.interpolate(x, size=skip.shape[-1], mode="linear", align_corners=False)
            x = up_projection(x)
            x = torch.cat([x, skip], dim=1)
            x = decoder_block(x)

        attention_logits = self.temporal_attention(x)
        attention_weights = torch.softmax(attention_logits, dim=-1)
        decoder_context = torch.sum(x * attention_weights, dim=-1)

        decision_embedding = self.decision_projection(
            torch.cat([decoder_context, bottleneck_embedding], dim=1)
        )
        logits = self.output_layer(decision_embedding).squeeze(1)

        if return_embedding:
            return logits, decision_embedding
        return logits

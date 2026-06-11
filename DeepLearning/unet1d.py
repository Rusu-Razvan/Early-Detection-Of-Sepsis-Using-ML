from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dilation: int = 1,
        dropout: float = 0.0,
        use_residual: bool = False,
    ):
        super().__init__()
        padding = dilation
        self.use_residual = use_residual

        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=padding,
            dilation=dilation,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=padding,
            dilation=dilation,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.act = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        if use_residual:
            if in_channels != out_channels:
                self.residual = nn.Conv1d(in_channels, out_channels, kernel_size=1)
            else:
                self.residual = nn.Identity()
        else:
            self.residual = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.residual(x) if self.use_residual else None

        x = self.act(self.bn1(self.conv1(x)))
        x = self.act(self.bn2(self.conv2(x)))
        x = self.dropout(x)

        if residual is not None:
            x = x + residual
        return x


class UNet1DClassifier(nn.Module):
    def __init__(
        self,
        in_channels: int,
        base_channels: int = 32,
        depth: int = 3,
        dropout: float = 0.1,
        block_dropout: float = 0.0,
        use_residual: bool = False,
        dilation_growth: int = 1,
    ):
        super().__init__()
        if depth < 2:
            raise ValueError("depth must be >= 2 for a U-Net")
        if dilation_growth < 1:
            raise ValueError("dilation_growth must be >= 1")

        self.depth = depth
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()

        channels = [base_channels * (2 ** i) for i in range(depth)]
        dilations = [dilation_growth ** i for i in range(depth)]
        prev_channels = in_channels
        for out_channels, dilation in zip(channels, dilations):
            self.encoders.append(
                ConvBlock(
                    prev_channels,
                    out_channels,
                    dilation=dilation,
                    dropout=block_dropout,
                    use_residual=use_residual,
                )
            )
            self.pools.append(nn.MaxPool1d(kernel_size=2, stride=2, ceil_mode=True))
            prev_channels = out_channels

        bottleneck_dilation = max(1, dilation_growth ** depth)
        self.bottleneck = ConvBlock(
            prev_channels,
            prev_channels * 2,
            dilation=bottleneck_dilation,
            dropout=block_dropout,
            use_residual=use_residual,
        )
        bottleneck_channels = prev_channels * 2

        self.decoders = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        rev_channels = list(reversed(channels))
        decoder_in = bottleneck_channels
        for out_channels in rev_channels:
            self.upsamples.append(nn.Upsample(scale_factor=2, mode="nearest"))
            self.decoders.append(
                ConvBlock(
                    decoder_in + out_channels,
                    out_channels,
                    dropout=block_dropout,
                    use_residual=use_residual,
                )
            )
            decoder_in = out_channels

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(channels[0], 1)

    def _match_length(self, x: torch.Tensor, target_len: int) -> torch.Tensor:
        current_len = x.size(-1)
        if current_len == target_len:
            return x
        if current_len > target_len:
            return x[..., :target_len]
        pad_amount = target_len - current_len
        return F.pad(x, (0, pad_amount))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        skips: List[torch.Tensor] = []
        for encoder, pool in zip(self.encoders, self.pools):
            x = encoder(x)
            skips.append(x)
            x = pool(x)
        x = self.bottleneck(x)
        pooled = x.mean(dim=-1)
        return pooled

    def forward(self, x: torch.Tensor, return_embedding: bool = False) -> Tuple[torch.Tensor, torch.Tensor | None]:
        skips: List[torch.Tensor] = []
        for encoder, pool in zip(self.encoders, self.pools):
            x = encoder(x)
            skips.append(x)
            x = pool(x)

        x = self.bottleneck(x)
        embedding = x.mean(dim=-1)

        for upsample, decoder, skip in zip(self.upsamples, self.decoders, reversed(skips)):
            x = upsample(x)
            x = self._match_length(x, skip.size(-1))
            x = torch.cat([x, skip], dim=1)
            x = decoder(x)

        x = self.dropout(x)
        pooled = x.mean(dim=-1)
        logits = self.classifier(pooled).squeeze(-1)
        return (logits, embedding) if return_embedding else (logits, None)

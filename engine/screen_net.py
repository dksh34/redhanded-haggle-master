"""Custom from-scratch UI layout encoder."""

import torch
from torch import nn


class ConvNeXtBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.depthwise = nn.Conv2d(
            channels,
            channels,
            kernel_size=7,
            padding=3,
            groups=channels,
        )
        self.norm = nn.BatchNorm2d(channels)
        self.expand = nn.Conv2d(channels, channels * 2, kernel_size=1)
        self.project = nn.Conv2d(channels * 2, channels, kernel_size=1)
        self.activation = nn.GELU()

    def forward(self, x):
        residual = x
        x = self.depthwise(x)
        x = self.norm(x)
        x = self.expand(x)
        x = self.activation(x)
        x = self.project(x)
        return residual + x


class ScreenNet(nn.Module):
    def __init__(self, embed_dim=96):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(6, 24, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(24),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(
            ConvNeXtBlock(24),
            nn.Conv2d(24, 32, kernel_size=1),
        )
        self.strip_h = nn.Conv2d(32, 32, kernel_size=(1, 7), padding=(0, 3))
        self.strip_v = nn.Conv2d(32, 32, kernel_size=(7, 1), padding=(3, 0))
        self.stage2 = nn.Sequential(
            ConvNeXtBlock(32),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        self.stage3 = nn.Sequential(
            ConvNeXtBlock(48),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(64, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.GELU(),
        )

    def forward(self, frames):
        if frames.dim() != 4:
            raise ValueError("ScreenNet expects [N, 6, H, W] frames")
        rgb = frames[:, :3]
        delta = frames[:, 3:6]
        x = torch.cat([rgb, delta], dim=1)
        x = self.stem(x)
        x = self.stage1(x)
        x = x + self.strip_h(x) + self.strip_v(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters())

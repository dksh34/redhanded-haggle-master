"""Custom temporal flow network."""

import torch
from torch import nn
import torch.nn.functional as F


class ResidualDilatedBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        padding = dilation
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            dilation=dilation,
            padding=padding,
        )
        self.norm = nn.BatchNorm1d(channels)

    def forward(self, x):
        return x + F.gelu(self.norm(self.conv(x)))


class TemporalFlowNet(nn.Module):
    def __init__(self, screen_dim=96, scalar_dim=16, hidden_dim=96):
        super().__init__()
        input_dim = screen_dim + scalar_dim + 4
        self.input_projection = nn.Conv1d(input_dim, hidden_dim, kernel_size=1)
        self.residual_layers = nn.ModuleList(
            [
                ResidualDilatedBlock(hidden_dim, dilation)
                for dilation in (1, 2, 4, 8, 16)
            ]
        )
        self.attention = nn.MultiheadAttention(
            hidden_dim,
            num_heads=2,
            batch_first=True,
        )
        self.head = nn.Conv1d(hidden_dim, 1, kernel_size=1)

    def forward(self, screen_embeddings, scalars, temporal_features, mask=None):
        features = torch.cat(
            [screen_embeddings, scalars, temporal_features],
            dim=-1,
        )
        sequence = features.transpose(1, 2)
        sequence = self.input_projection(sequence)
        for layer in self.residual_layers:
            sequence = layer(sequence)
        sequence = sequence.transpose(1, 2)
        key_padding_mask = None
        if mask is not None:
            key_padding_mask = mask == 0
        sequence, _ = self.attention(
            sequence,
            sequence,
            sequence,
            key_padding_mask=key_padding_mask,
        )
        logits = self.head(sequence.transpose(1, 2)).squeeze(1)
        return logits


def focal_loss(logits, targets, alpha=0.25, gamma=2.0, mask=None):
    probabilities = torch.sigmoid(logits)
    focal = (
        -alpha * (1.0 - probabilities).pow(gamma) * targets * torch.log(probabilities.clamp_min(1e-6))
        - (1.0 - alpha) * probabilities.pow(gamma) * (1.0 - targets)
        * torch.log((1.0 - probabilities).clamp_min(1e-6))
    )
    if mask is not None:
        focal = focal * mask
        return focal.sum() / mask.sum().clamp_min(1.0)
    return focal.mean()


def soft_temporal_dice(logits, targets, mask=None, smooth=1.0):
    probabilities = torch.sigmoid(logits)
    if mask is not None:
        probabilities = probabilities * mask
        targets = targets * mask
    intersection = (probabilities * targets).sum()
    denominator = probabilities.sum() + targets.sum()
    dice = (2.0 * intersection + smooth) / (denominator + smooth)
    return 1.0 - dice


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters())

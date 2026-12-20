"""RedHandedNet: MobileNetV3-small feature extractor plus temporal neck."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

BACKBONE = "mobilenetv3_small_050.lamb_in1k"
HF_BACKBONE = "timm/mobilenetv3_small_050.lamb_in1k"
OUT_INDICES = (2, 3, 4)
FROZEN_PREFIXES = ("conv_stem", "bn1", "blocks.0", "blocks.1")
IMG_SIZE = 160
EMBED_DIM = 128
GRU_HIDDEN = 64
SMOOTH_WINDOW = 3
NORM_MEAN = (0.485, 0.456, 0.406)
NORM_STD = (0.229, 0.224, 0.225)


def create_backbone(pretrained=False):
    """Build the features-only MobileNetV3 backbone.

    The published model id is ``timm/mobilenetv3_small_050.lamb_in1k``.  Newer
    timm releases expose the same architecture through the built-in
    ``mobilenetv3_small_050.lamb_in1k`` registry name, which also works with
    ``pretrained=False`` and therefore never touches the network at inference.
    """
    return timm.create_model(
        BACKBONE,
        pretrained=pretrained,
        features_only=True,
        out_indices=OUT_INDICES,
    )


def parameter_counts(model):
    """Return total, frozen, and trainable parameter counts."""
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    return {
        "total": int(total),
        "frozen": int(total - trainable),
        "trainable": int(trainable),
    }


def _is_frozen_name(name):
    return any(
        name == prefix or name.startswith(prefix + ".") for prefix in FROZEN_PREFIXES
    )


class RedHandedNet(nn.Module):
    """Per-second slacking detector.

    Input:  float tensor [B, T, 3, 160, 160]
    Output: slacking logits [B, T]
    """

    def __init__(
        self,
        pretrained=False,
        freeze_early=True,
        freeze_backbone_bn=False,
        embed_dim=EMBED_DIM,
        gru_hidden=GRU_HIDDEN,
        dropout=0.2,
    ):
        super().__init__()
        self.backbone = create_backbone(pretrained=pretrained)
        self.feature_channels = [int(c) for c in self.backbone.feature_info.channels()]
        self.frozen_prefixes = FROZEN_PREFIXES
        self.freeze_backbone_bn = freeze_backbone_bn
        self.embed_dim = embed_dim
        self.gru_hidden = gru_hidden
        self.img_size = IMG_SIZE

        if freeze_early:
            for name, parameter in self.backbone.named_parameters():
                if _is_frozen_name(name):
                    parameter.requires_grad = False

        self.pool = nn.AdaptiveAvgPool2d(1)
        # Dropout is applied after the temporal statistics are computed, so
        # train-time cosine/L2 features use the same clean projection as eval.
        self.fusion = nn.Sequential(
            nn.Linear(sum(self.feature_channels), embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.embed_dropout = nn.Dropout(dropout)

        # 128 embedding + cos(t,t-1) + cos(t,t-3) + L2 delta + rel_pos + log1p(duration)
        temporal_dim = embed_dim + 5
        self.temporal_dim = temporal_dim
        self.input_proj = nn.Conv1d(temporal_dim, embed_dim, kernel_size=1)
        self.conv3 = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(embed_dim)
        self.conv5 = nn.Conv1d(embed_dim, embed_dim, kernel_size=5, padding=2)
        self.bn5 = nn.BatchNorm1d(embed_dim)
        self.gru = nn.GRU(
            embed_dim,
            gru_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(2 * gru_hidden, 1),
        )

    def train(self, mode=True):
        """Keep frozen BatchNorm modules in eval mode while training."""
        super().train(mode)
        if mode:
            for name, module in self.backbone.named_modules():
                if name and _is_frozen_name(name):
                    module.eval()
            if self.freeze_backbone_bn:
                for module in self.backbone.modules():
                    if isinstance(module, nn.modules.batchnorm._BatchNorm):
                        module.eval()
        return self

    def _temporal_features(self, embeddings, duration):
        """Build cosine/L2/position features from per-frame embeddings."""
        batch_size, steps, _ = embeddings.shape
        device = embeddings.device
        duration = duration.clamp(min=1e-3)
        cos_prev = torch.zeros(batch_size, steps, device=device)
        cos_prev3 = torch.zeros(batch_size, steps, device=device)
        l2_delta = torch.zeros(batch_size, steps, device=device)

        if steps > 1:
            cos_prev[:, 1:] = F.cosine_similarity(
                embeddings[:, 1:], embeddings[:, :-1], dim=-1
            )
            l2_delta[:, 1:] = torch.norm(
                embeddings[:, 1:] - embeddings[:, :-1], dim=-1
            )
        if steps > 3:
            cos_prev3[:, 3:] = F.cosine_similarity(
                embeddings[:, 3:], embeddings[:, :-3], dim=-1
            )

        positions = torch.arange(steps, device=device, dtype=embeddings.dtype)
        rel_pos = (positions.unsqueeze(0) / duration.unsqueeze(1)).clamp(0.0, 1.0)
        log_duration = torch.log1p(duration).unsqueeze(1).expand(batch_size, steps)

        return torch.cat(
            [
                embeddings,
                cos_prev.unsqueeze(-1),
                cos_prev3.unsqueeze(-1),
                l2_delta.unsqueeze(-1),
                rel_pos.unsqueeze(-1),
                log_duration.unsqueeze(-1),
            ],
            dim=-1,
        )

    def forward(self, frames, mask=None, duration=None):
        """Run the model on a padded video batch.

        Args:
            frames: [B, T, 3, H, W]
            mask: optional [B, T], 1 for real frames and 0 for padding
            duration: optional [B] metadata duration in seconds
        """
        if frames.dim() != 5:
            raise ValueError("frames must have shape [B, T, 3, H, W]")

        batch_size, steps = frames.shape[0], frames.shape[1]
        if duration is None:
            duration = torch.full(
                (batch_size,), float(steps), device=frames.device, dtype=frames.dtype
            )
        if mask is None:
            mask = torch.ones(
                (batch_size, steps), device=frames.device, dtype=frames.dtype
            )

        flat = frames.reshape(batch_size * steps, *frames.shape[2:])
        features = self.backbone(flat)
        pooled = [self.pool(feature).flatten(1) for feature in features]
        embeddings = self.fusion(torch.cat(pooled, dim=1))
        embeddings = embeddings.reshape(batch_size, steps, self.embed_dim)

        temporal = self._temporal_features(embeddings, duration)
        temporal = torch.cat(
            [
                self.embed_dropout(temporal[:, :, : self.embed_dim]),
                temporal[:, :, self.embed_dim :],
            ],
            dim=-1,
        )
        sequence = temporal.transpose(1, 2)
        sequence = self.input_proj(sequence)

        residual = F.gelu(self.bn3(self.conv3(sequence)))
        sequence = sequence + residual
        residual = F.gelu(self.bn5(self.conv5(sequence)))
        sequence = sequence + residual

        sequence = sequence.transpose(1, 2)
        lengths = mask.sum(dim=1).long().clamp(min=1)
        packed = nn.utils.rnn.pack_padded_sequence(
            sequence,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.gru(packed)
        gru_out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=steps
        )
        logits = self.head(gru_out).squeeze(-1)
        return logits

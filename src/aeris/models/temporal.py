"""Shared ResNet18 encoder for the E1 paired-input experiment."""

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from aeris.data.labels import DAMAGE_CLASS_NAMES


class SiameseDamage(nn.Module):
    def __init__(self, *, pretrained: bool = False) -> None:
        super().__init__()
        self.encoder = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        features = self.encoder.fc.in_features
        self.encoder.fc = nn.Identity()
        self.head = nn.Linear(3 * features, len(DAMAGE_CLASS_NAMES))

    def forward(self, pair: torch.Tensor) -> torch.Tensor:
        # Both views use the same encoder, including shared batch-normalization statistics.
        first, second = self.encoder(torch.cat((pair[:, 0], pair[:, 1]), dim=0)).chunk(2, dim=0)
        return self.head(torch.cat((first, second, second - first), dim=1))

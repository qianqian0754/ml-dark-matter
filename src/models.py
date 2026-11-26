"""Learned predictors for standardized BAHAMAS maps."""

import torch
from torch import nn
from torch.nn import functional as F


class ResidualCNN(nn.Sequential):
    """Five stride-one 3×3 convolutions with an 11×11 receptive field."""

    channels = (1, 32, 32, 32, 32, 1)
    receptive_field = 11

    def __init__(self):
        layers = []
        for input_width, output_width in zip(self.channels[:-2], self.channels[1:-1]):
            layers.extend((nn.Conv2d(input_width, output_width, 3, padding=1, padding_mode="reflect"),
                           nn.ReLU()))
        head = nn.Conv2d(32, 1, 3, padding=1, padding_mode="reflect")
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
        super().__init__(*layers, head)


def feature_block(input_width, output_width):
    return nn.Sequential(
        nn.Conv2d(input_width, output_width, 3, padding=1, padding_mode="reflect"), nn.ReLU(),
        nn.Conv2d(output_width, output_width, 3, padding=1, padding_mode="reflect"), nn.ReLU(),
    )


class CompactUNet(nn.Module):
    """Two-level U-Net with shared topology for direct and residual outputs."""

    channels = (16, 32, 64)
    # Maximum interior support over the four stride phases. See the report for its definition.
    receptive_field = 56

    def __init__(self, *, zero_head):
        super().__init__()
        self.encoder1 = feature_block(1, 16)
        self.encoder2 = feature_block(16, 32)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = feature_block(32, 64)
        self.up2 = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1, padding_mode="reflect"), nn.ReLU())
        self.decoder2 = feature_block(64, 32)
        self.up1 = nn.Sequential(nn.Conv2d(32, 16, 3, padding=1, padding_mode="reflect"), nn.ReLU())
        self.decoder1 = feature_block(32, 16)
        self.head = nn.Conv2d(16, 1, 1)
        if zero_head:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, x):
        skip1 = self.encoder1(x)
        skip2 = self.encoder2(self.pool(skip1))
        latent = self.bottleneck(self.pool(skip2))
        up2 = self.up2(F.interpolate(latent, size=skip2.shape[-2:], mode="bilinear", align_corners=False))
        decoded2 = self.decoder2(torch.cat((up2, skip2), dim=1))
        up1 = self.up1(F.interpolate(decoded2, size=skip1.shape[-2:], mode="bilinear", align_corners=False))
        decoded1 = self.decoder1(torch.cat((up1, skip1), dim=1))
        return self.head(decoded1)

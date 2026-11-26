"""Learned predictors for standardized BAHAMAS maps."""

from torch import nn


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

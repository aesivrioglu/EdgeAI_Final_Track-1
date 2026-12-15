"""The layer that replaces a convolution after its factorization."""

from __future__ import annotations

import torch
from torch import nn
from ultralytics.nn.modules.conv import Conv


class LowRankConv(nn.Module):
    """Two convolutions that stand for one.

    reduce: a convolution with the kernel size, stride and padding of the
        original layer and only `rank` output channels. No normalization and
        no activation follow it.
    expand: a 1 x 1 convolution from `rank` channels to the output channels of
        the original layer, followed by the batch normalization and the
        activation of the original layer.

    `expand` is the Ultralytics `Conv` module of the original layer with its
    convolution exchanged. Ultralytics therefore still finds it when it merges
    each batch normalization into its convolution for inference and export.
    """

    def __init__(self, reduce: nn.Conv2d, expand: Conv):
        super().__init__()
        self.reduce = reduce
        self.expand = expand

    @property
    def rank(self) -> int:
        return self.reduce.out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.expand(self.reduce(x))

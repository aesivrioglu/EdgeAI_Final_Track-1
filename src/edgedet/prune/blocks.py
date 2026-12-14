"""An equivalent form of the C3k2 block that Torch-Pruning can trace.

C3k2 runs one 1x1 convolution and cuts its output into two halves. The first
half goes straight to the output, the second half passes through the inner
blocks:

    a, b = cv1(x).chunk(2, 1)
    out = cv2(cat(a, b, m1(b), m2(m1(b)), ...))

Torch-Pruning 1.6.1 follows the channels through this cut with wrong
positions, and pruning stops with an index error. In `C3k2Split` each half has
its own convolution, so there is no cut:

    a, b = cv0(x), cv1(x)

A convolution, its batch normalization and its activation treat every output
channel on its own. Splitting the layer by output channels therefore gives
exactly the same numbers.
"""

from __future__ import annotations

import copy

import torch
from torch import nn
from ultralytics.nn.modules.block import C3k2
from ultralytics.nn.modules.conv import Conv

# parse_model of Ultralytics stores these on every layer: inputs, index, type name, parameter count.
LAYER_ATTRIBUTES = ("f", "i", "type", "np")


class C3k2Split(nn.Module):
    """C3k2 with the first convolution written as two convolutions, `cv0` and `cv1`."""

    def __init__(self, block: C3k2):
        super().__init__()
        self.c = block.c  # channels of one half
        self.cv0 = _output_channels(block.cv1, slice(0, block.c))
        self.cv1 = _output_channels(block.cv1, slice(block.c, 2 * block.c))
        self.m = block.m
        self.cv2 = block.cv2
        for name in LAYER_ATTRIBUTES:
            if hasattr(block, name):
                setattr(self, name, getattr(block, name))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = [self.cv0(x), self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


def split_c3k2(model: nn.Module) -> int:
    """Replace every C3k2 block of `model` by a C3k2Split, in place. Return the number of blocks."""
    count = 0
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, C3k2):
                setattr(parent, name, C3k2Split(child))
                count += 1
    return count


def _output_channels(layer: Conv, keep: slice) -> Conv:
    """Return a copy of a layer (convolution, batch normalization, activation) with only the output channels `keep`."""
    if not hasattr(layer, "bn"):
        raise ValueError("The convolution and its batch normalization are fused. Split the model before fusing it.")
    part = copy.deepcopy(layer)
    part.conv.weight = nn.Parameter(layer.conv.weight.detach()[keep].clone())
    part.conv.out_channels = part.conv.weight.shape[0]
    part.bn.weight = nn.Parameter(layer.bn.weight.detach()[keep].clone())
    part.bn.bias = nn.Parameter(layer.bn.bias.detach()[keep].clone())
    part.bn.running_mean = layer.bn.running_mean[keep].clone()
    part.bn.running_var = layer.bn.running_var[keep].clone()
    part.bn.num_features = part.conv.out_channels
    return part

"""Truncated SVD of convolution layers.

A convolution with C_out filters of size C_in x k x k is a matrix W with C_out
rows and C_in * k * k columns: one row per filter. If W has rank r, it is the
product of two smaller matrices, W = B A:

    A  r x (C_in * k * k)   a k x k convolution with r filters
    B  C_out x r            a 1 x 1 convolution

The two layers hold r * (C_in * k * k + C_out) weights, the original layer
C_out * C_in * k * k. A trained layer does not have a low rank exactly, but
its small singular values carry little. Cutting them off gives the best
approximation of that rank (Eckart and Young, 1936):

    W = U S V^T
    A = sqrt(S_r) V_r^T          the first r singular values and vectors
    B = U_r sqrt(S_r)

How many singular values are kept: the smallest r whose squared singular
values reach the share `energy` of the sum over all of them.

The two layers are smaller than the one only below a break-even rank. For a
1 x 1 convolution with as many inputs as outputs, r has to be below half of the
channel count. For a 3 x 3 convolution it has to be below 90 % of it. A layer
that does not save enough weights is left as it is (`min_saving`).
"""

from __future__ import annotations

import math

import torch
from torch import nn
from ultralytics.nn.modules.conv import Conv

from edgedet.lowrank.layers import LowRankConv
from edgedet.prune.blocks import LAYER_ATTRIBUTES
from edgedet.prune.channels import size


def weight_matrix(layer: Conv) -> torch.Tensor:
    """Return W: the filters of `layer` as the rows of a matrix, in double precision."""
    return layer.conv.weight.detach().double().flatten(1)


def choose_rank(singular_values: torch.Tensor, energy: float, round_to: int | None = None) -> int:
    """Return the smallest rank whose squared singular values reach the share `energy` of their total.

    round_to: 8 raises the rank to the next multiple of 8, like the channel
        counts of the rest of the model. The rank is never larger than the
        number of singular values.
    """
    squares = singular_values.double() ** 2
    share = torch.cumsum(squares, 0) / squares.sum()
    rank = int(torch.searchsorted(share, torch.tensor(energy - 1e-12, dtype=share.dtype))) + 1
    if round_to:
        rank = math.ceil(rank / round_to) * round_to
    return min(rank, len(singular_values))


def can_be_factorized(module: nn.Module) -> bool:
    """True for a dense 1 x 1 or 3 x 3 convolution that is followed by its batch normalization.

    Depthwise convolutions are left out. Each of their filters reads one
    channel, so there is nothing to share between filters. The last
    convolution of every prediction branch has no batch normalization and is
    left out as well.
    """
    if not isinstance(module, Conv) or not hasattr(module, "bn"):
        return False
    conv = module.conv
    return conv.groups == 1 and conv.dilation == (1, 1) and conv.kernel_size in ((1, 1), (3, 3))


def low_rank(layer: Conv, rank: int, usv: tuple[torch.Tensor, ...] | None = None) -> LowRankConv:
    """Return the two-layer form of `layer` with `rank` channels in between. `layer` becomes its second half.

    usv: the SVD of `weight_matrix(layer)`, if the caller has computed it already.
    """
    conv = layer.conv
    u, s, vh = usv or torch.linalg.svd(weight_matrix(layer), full_matrices=False)
    root = torch.sqrt(s[:rank])
    first = root[:, None] * vh[:rank]  # A
    second = u[:, :rank] * root  # B

    # Both layers get the device and the precision of the original layer before the weights are written.
    reduce = nn.Conv2d(conv.in_channels, rank, conv.kernel_size, conv.stride, conv.padding, bias=False).to(conv.weight)
    expand = nn.Conv2d(rank, conv.out_channels, 1, bias=False).to(conv.weight)
    with torch.no_grad():
        reduce.weight.copy_(first.reshape(rank, conv.in_channels, *conv.kernel_size))
        expand.weight.copy_(second.reshape(conv.out_channels, rank, 1, 1))
    layer.conv = expand
    return LowRankConv(reduce, layer)


def factorize_layer(
    layer: Conv, energy: float, round_to: int | None = None, min_saving: float = 0.0
) -> tuple[LowRankConv | None, dict]:
    """Factorize `layer` if that saves weights.

    min_saving: the share of its weights that the layer has to lose. With a
        smaller saving the layer is left as it is: two layers in a row cost
        time, and that would buy too little.

    Returns the new layer, or None if the layer was left, and a record of the choice.
    """
    conv = layer.conv
    u, s, vh = torch.linalg.svd(weight_matrix(layer), full_matrices=False)
    rank = choose_rank(s, energy, round_to)
    before = conv.weight.numel()
    after = rank * (conv.in_channels * conv.kernel_size[0] * conv.kernel_size[1] + conv.out_channels)
    record = {
        "kernel": conv.kernel_size[0],
        "in": conv.in_channels,
        "out": conv.out_channels,
        "full_rank": len(s),
        "rank": rank,
        "energy_kept": round(float((s[:rank] ** 2).sum() / (s**2).sum()), 5),
        "weights_before": before,
        "weights_after": after,
        "factorized": after < (1 - min_saving) * before,
    }
    if not record["factorized"]:
        return None, record
    return low_rank(layer, rank, (u, s, vh)), record


def factorize_model(
    model: nn.Module, energy: float, round_to: int | None = None, min_saving: float = 0.0, imgsz: int = 640
) -> dict:
    """Factorize every convolution of `model` for which that saves enough weights, in place.

    Returns the size of the model before and after, and one record per
    convolution that was looked at (see `factorize_layer`).
    """
    was_training = model.training
    before = size(model, imgsz)
    layers = {}
    for parent_name, parent in list(model.named_modules()):
        if isinstance(parent, LowRankConv):
            continue  # already factorized
        for name, child in list(parent.named_children()):
            if not can_be_factorized(child):
                continue
            new, record = factorize_layer(child, energy, round_to, min_saving)
            layers[f"{parent_name}.{name}" if parent_name else name] = record
            if new is not None:
                for attribute in LAYER_ATTRIBUTES:  # Ultralytics reads these from the layers of the model
                    if hasattr(child, attribute):
                        setattr(new, attribute, getattr(child, attribute))
                setattr(parent, name, new)
    model.train(was_training)
    return {
        "energy": energy,
        "round_to": round_to,
        "min_saving": min_saving,
        "gflops_imgsz": imgsz,
        "before": before,
        "after": size(model, imgsz),
        "factorized_layers": sum(record["factorized"] for record in layers.values()),
        "layers": layers,
    }

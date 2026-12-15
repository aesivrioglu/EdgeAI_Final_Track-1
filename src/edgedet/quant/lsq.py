"""Learned step size quantization (LSQ, Esser et al., ICLR 2020).

A quantizer replaces a value v by the nearest of a few levels that lie one step
s apart:

    q     = round(clip(v / s, low, high))    integer code
    v_hat = q * s                            value that the next operation sees

With b bits the codes run from low = -2^(b-1) to high = 2^(b-1) - 1. The step s
is a parameter of the model and is trained together with the weights. That is
the difference to a quantizer whose range is measured once and then kept.

Rounding has a gradient of zero almost everywhere. During training the
gradient is therefore passed through the rounding as if it were not there (the
straight-through estimator). For the step this gives the gradient of the paper:

    d v_hat / d s = round(v / s) - v / s    inside the range
                    low or high             where v / s is clipped

A layer has many values and one step, so the gradient of the step is the sum
over all of them and is much larger than the gradient of one weight. The paper
multiplies it by g = 1 / sqrt(N * high), where N is the number of values that
share the step. The step and the weights then change at a similar relative
speed.

Both ranges are centred on zero and have no offset, because TensorRT accepts
only such ranges. Weights have one step for each output channel, activations
have one step for the whole tensor.
"""

from __future__ import annotations

import math

import torch
from torch import nn

SMALLEST_STEP = 1e-8


class RoundWithStep(torch.autograd.Function):
    """v_hat = round(clip(v / s, low, high)) * s, with the gradients of the paper.

    The same result can be written with ordinary tensor operations, and
    PyTorch then derives the gradients by itself. It keeps the result of every
    operation for that, which is five tensors of the size of the input for
    each quantizer. At 960 px the training did not fit into the 15 GB of a T4
    that way (15 Dec 2026). Here only the input and the step are kept, and the
    two gradients are written out:

        d v_hat / d v = 1                      inside the range, else 0
        d v_hat / d s = round(v / s) - v / s   inside the range, else low or high
    """

    @staticmethod
    def forward(ctx, values, step, low, high, scale):
        ctx.save_for_backward(values, step)
        ctx.low, ctx.high, ctx.scale = low, high, scale
        return (values / step).clamp_(low, high).round_().mul_(step)

    @staticmethod
    def backward(ctx, gradient):
        values, step = ctx.saved_tensors
        ratio = values / step
        inside = (ratio > ctx.low) & (ratio < ctx.high)
        for_step = torch.where(inside, ratio.round() - ratio, ratio.clamp(ctx.low, ctx.high))
        # Summed in single precision over all values that share a step, then scaled by g.
        for_step = (gradient * for_step).float().sum_to_size(step.shape) * ctx.scale
        return gradient * inside, for_step.to(step.dtype), None, None, None


class Quantizer(nn.Module):
    """Quantize a tensor with a learned step.

    bits: number of bits of the integer code.
    channels: None gives one step for the whole tensor, as used for
        activations. A number gives one step for each slice along the first
        dimension, as used for the output channels of a weight.
    symmetric: True leaves out the lowest code, so that the codes run from
        -high to high. Used for weights. Folding a batch normalization into the
        convolution can flip the sign of a channel, and a range that mirrors
        exactly keeps the codes the same.
    """

    def __init__(self, bits: int, channels: int | None = None, symmetric: bool = False):
        super().__init__()
        self.bits = bits
        self.high = 2 ** (bits - 1) - 1
        self.low = -self.high if symmetric else -self.high - 1
        self.per_channel = channels is not None
        # One dimension, so that the optimizer treats the steps like biases and
        # batch-normalization weights and not like a weight matrix.
        self.step = nn.Parameter(torch.ones(channels or 1))
        # False passes the input on unchanged. Used while the first steps are measured.
        self.enabled = True

    def initialize(self, largest: torch.Tensor, magnitude: torch.Tensor | None = None) -> None:
        """Set the first step from the values that the quantizer will see.

        largest: the largest |v| over the values that share a step. One number,
            or one number for each channel.
        magnitude: the mean of |v| over the same values, or None.

        Without `magnitude` the step is largest / high. The range then just
        reaches the largest value and nothing is clipped. Used for weights:
        on the COCO weights of YOLO26n, clipping the largest weights of a
        channel cost far more accuracy than a coarser step (15 Dec 2026).

        With `magnitude` the step is the start value of the paper,
        2 * mean(|v|) / sqrt(high), if that is smaller. Used for activations,
        where a few very large values would otherwise set the step for all
        others. The value of the paper alone is made for few levels. With 8
        bits it puts the end of the range at 22 times the mean magnitude, and
        most codes would stay unused.
        """
        step = largest.detach().float() / self.high
        if magnitude is not None:
            step = torch.minimum(step, 2 * magnitude.detach().float() / math.sqrt(self.high))
        self.step.data.copy_(step.clamp(min=SMALLEST_STEP).reshape(self.step.shape))

    @property
    def amax(self) -> torch.Tensor:
        """The largest value that the quantizer can represent, high * step.

        Ultralytics folds a batch normalization into its convolution before
        validation and export (ultralytics.utils.torch_utils.fuse_conv_and_bn).
        That multiplies channel c of the weight by a factor k_c. The codes stay
        the same if the step of the channel is multiplied by |k_c|:

            round(k w / (|k| s)) = sign(k) round(w / s)

        Ultralytics does this for a weight quantizer that has an attribute
        `amax`, which is why the range is offered under this name.
        """
        return self.step.detach() * self.high

    @amax.setter
    def amax(self, value: torch.Tensor) -> None:
        self.step.data.copy_(value.to(self.step) / self.high)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        step = self.step.clamp(min=SMALLEST_STEP)
        if self.per_channel:
            step = step.view(-1, *[1] * (x.dim() - 1))

        if self.training:
            # N is the number of values that share one step: the weights of one
            # output channel, or the activations of one image. With mixed
            # precision the activations arrive in half precision and stay so.
            scale = 1 / math.sqrt(x[0].numel() * self.high)
            return RoundWithStep.apply(x, step.to(x.dtype), self.low, self.high, scale)

        # Outside training the same values come from the PyTorch function that
        # the ONNX export writes as a QuantizeLinear and a DequantizeLinear
        # node. It works in single precision and has no gradient for the step.
        # Its codes always start at -high - 1. A symmetric quantizer therefore
        # clips to its own range first.
        dtype = x.dtype
        x, step = x.float(), step.detach().float()
        if self.low == -self.high:
            x = torch.minimum(torch.maximum(x, -self.high * step), self.high * step)
        zero = torch.zeros_like(self.step, dtype=torch.int32)
        if self.per_channel:
            x = torch.fake_quantize_per_channel_affine(x, step.flatten(), zero, 0, -self.high - 1, self.high)
        else:
            x = torch.fake_quantize_per_tensor_affine(x, step, zero, -self.high - 1, self.high)
        return x.to(dtype)

    def extra_repr(self) -> str:
        return f"bits={self.bits}, steps={self.step.numel()}, codes={self.low}..{self.high}"


class QuantConv2d(nn.Conv2d):
    """A convolution that quantizes its input and its weight.

    It takes the place of an `nn.Conv2d` and keeps its weight and bias. The
    output is not quantized here. It is the input of the next convolution and
    is quantized there.

    The attribute names `input_quantizer` and `weight_quantizer` are the ones
    that Ultralytics looks for when it folds a batch normalization (see
    `Quantizer.amax`).
    """

    def __init__(self, conv: nn.Conv2d, weight_bits: int, activation_bits: int):
        super().__init__(
            conv.in_channels,
            conv.out_channels,
            conv.kernel_size,
            conv.stride,
            conv.padding,
            conv.dilation,
            conv.groups,
            conv.bias is not None,
            conv.padding_mode,
        )
        self.weight, self.bias = conv.weight, conv.bias
        self.input_quantizer = Quantizer(activation_bits)
        self.weight_quantizer = Quantizer(weight_bits, channels=conv.out_channels, symmetric=True)
        self.weight_quantizer.initialize(conv.weight.detach().abs().amax(dim=(1, 2, 3)))
        self.to(conv.weight.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._conv_forward(self.input_quantizer(x), self.weight_quantizer(self.weight), self.bias)

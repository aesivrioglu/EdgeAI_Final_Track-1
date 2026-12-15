"""Put LSQ quantizers into a detector.

Every convolution of the model becomes a `QuantConv2d`, which quantizes its
input and its weight (edgedet.quant.lsq). The batch normalizations and the
activations are left as they are. A batch normalization is folded into its
convolution when the model is validated or exported, and the steps of the
weight follow it (see `Quantizer.amax`).

Two groups of layers always get 8 bits, also in a 4-bit model:

- the first convolution, which reads the image,
- the twelve final prediction convolutions, which write the box coordinates
  and the class scores.

Both are small and their errors go straight into the input and the output of
the detector. Keeping them at 8 bits is the usual practice for low bit widths
(for example in the LSQ paper).
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn

from edgedet.quant.lsq import QuantConv2d

EDGE_BITS = 8


def edge_layers(model: nn.Module) -> list[nn.Module]:
    """Return the first convolution and the final prediction convolutions of an unquantized detector."""
    convolutions = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    head = model.model[-1]
    last = [sequence[-1] for branch in (head.cv2, head.cv3, head.one2one_cv2, head.one2one_cv3) for sequence in branch]
    return [convolutions[0], *last]


def quantize_model(
    model: nn.Module,
    weight_bits: int,
    activation_bits: int,
    batches: Iterable[torch.Tensor],
) -> dict:
    """Replace every convolution of `model` by a quantized one, in place, and set the first steps.

    weight_bits, activation_bits: for example 8 and 8 (W8A8) or 4 and 8 (W4A8).
    batches: image tensors as the model sees them in training, shape
        (N, 3, H, W), values in 0..1. The first activation steps are measured
        on them.

    The step of a weight channel starts from the largest weight of that
    channel. The step of an input starts from the activations that the
    unquantized model has at that place (see `Quantizer.initialize`).

    Returns the bit widths and the number of layers and weights at each width.
    """
    edges = {id(layer) for layer in edge_layers(model)}
    record = {"weight_bits": weight_bits, "activation_bits": activation_bits, "edge_bits": EDGE_BITS, "layers": {}}
    for name, layer in list(model.named_modules()):
        if type(layer) is not nn.Conv2d:
            continue
        w, a = (EDGE_BITS, EDGE_BITS) if id(layer) in edges else (weight_bits, activation_bits)
        parent_name, _, attribute = name.rpartition(".")
        setattr(model.get_submodule(parent_name), attribute, QuantConv2d(layer, w, a))
        record["layers"][name] = {"weight_bits": w, "activation_bits": a, "weights": layer.weight.numel()}

    record["calibration_images"] = measure_activation_steps(model, batches)
    record["quantized_layers"] = len(record["layers"])
    record["weights_at_bits"] = {}
    for layer in record["layers"].values():
        bits = str(layer["weight_bits"])
        record["weights_at_bits"][bits] = record["weights_at_bits"].get(bits, 0) + layer["weights"]
    return record


def quantized_layers(model: nn.Module) -> list[QuantConv2d]:
    """Return the quantized convolutions of `model`."""
    return [m for m in model.modules() if isinstance(m, QuantConv2d)]


def measure_activation_steps(model: nn.Module, batches: Iterable[torch.Tensor]) -> int:
    """Set the step of every input quantizer from the activations of the unquantized model.

    The quantizers are switched off while the images run through the model, so
    every layer sees the values that it saw before. The step is then set from
    the mean and the largest magnitude of the input, as for the weights.

    Returns the number of images that were used.
    """
    layers = quantized_layers(model)
    magnitudes = {layer: [] for layer in layers}
    largest = {layer: [] for layer in layers}

    def record(layer, inputs):
        values = inputs[0].detach().float().abs()
        magnitudes[layer].append(values.mean())
        largest[layer].append(values.max())

    hooks = [layer.register_forward_pre_hook(record) for layer in layers]
    set_enabled(model, False)
    parameter = next(model.parameters())
    was_training = model.training
    images = 0
    model.eval()
    with torch.no_grad():
        for batch in batches:
            model(batch.to(device=parameter.device, dtype=parameter.dtype))
            images += len(batch)
    model.train(was_training)
    set_enabled(model, True)
    for hook in hooks:
        hook.remove()

    if images == 0:
        raise ValueError("No images were given, so the activation steps cannot be measured.")
    for layer in layers:
        layer.input_quantizer.initialize(torch.stack(largest[layer]).max(), torch.stack(magnitudes[layer]).mean())
    return images


def set_enabled(model: nn.Module, enabled: bool) -> None:
    """Switch every quantizer of `model` on or off."""
    for layer in quantized_layers(model):
        layer.input_quantizer.enabled = enabled
        layer.weight_quantizer.enabled = enabled

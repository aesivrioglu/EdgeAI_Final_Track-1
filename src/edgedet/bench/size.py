"""Size of a model: parameters, operations and storage.

Two forms of the same model are counted.

As trained: both detection heads and every batch normalization as a layer of
its own. The training records of notebooks 04 to 06 use this form.

As deployed: one detection head, and every batch normalization folded into
its convolution. This is what an exported file holds and what a runtime
executes.
"""

from __future__ import annotations

import copy
from pathlib import Path

from torch import nn

from edgedet.quant.model import quantized_layers

MEGABYTE = 1e6


def deployed(model: nn.Module, one_to_one: bool) -> nn.Module:
    """Return a copy of `model` in the form that is run for inference.

    one_to_one: True keeps the head that needs no non-maximum suppression,
        False keeps the head that is followed by it.
    """
    net = copy.deepcopy(model).float().eval()
    net.end2end = one_to_one
    return net.fuse(verbose=False)


def count(model: nn.Module, imgsz: int) -> dict:
    """Return the parameter count and the GFLOPs of `model` at `imgsz`, as Ultralytics reports them.

    A quantized convolution counts like the convolution it replaces. The
    counter does not know that its operations are integer operations.
    """
    from ultralytics.utils.torch_utils import get_flops

    return {"parameters": sum(p.numel() for p in model.parameters()), "gflops": round(get_flops(model, imgsz), 2)}


def storage_megabytes(model: nn.Module) -> float:
    """Return the megabytes that the parameters of `model` need at their bit widths.

    A weight of a quantized convolution takes the bits of its quantizer. Every
    other value takes 32 bits: the biases, the steps of the quantizers and all
    parameters of an unquantized model.
    """
    bits, quantized = 0, set()
    for layer in quantized_layers(model):
        bits += layer.weight.numel() * layer.weight_quantizer.bits
        quantized.add(id(layer.weight))
    bits += sum(32 * p.numel() for p in model.parameters() if id(p) not in quantized)
    return round(bits / 8 / MEGABYTE, 3)


def describe(weights: Path, imgsz: int, one_to_one: bool) -> dict:
    """Return the sizes of the model stored in `weights`.

    imgsz: image size of the benchmark. The GFLOPs are given at this size and
        at 640 px, the size at which model tables usually quote them.
    """
    from ultralytics import YOLO

    model = YOLO(weights).model.float()
    net = deployed(model, one_to_one)
    layers = quantized_layers(net)
    return {
        "as_trained": {**count(model, 640), "gflops_imgsz": 640},
        "deployed": {
            "one_to_one_head": one_to_one,
            "parameters": sum(p.numel() for p in net.parameters()),
            "gflops_640": count(net, 640)["gflops"],
            f"gflops_{imgsz}": count(net, imgsz)["gflops"],
            "megabytes": storage_megabytes(net),
        },
        "weight_bits": sorted({layer.weight_quantizer.bits for layer in layers}) or [32],
        "activation_bits": sorted({layer.input_quantizer.bits for layer in layers}) or [32],
        "checkpoint_megabytes": round(Path(weights).stat().st_size / MEGABYTE, 3),
    }

"""Remove whole channels from a YOLO26 detector with Torch-Pruning.

A channel cannot be removed from one layer alone. The next layer loses the
matching input channel, and layers that are added together or concatenated
have to lose the same channels. Torch-Pruning follows these links through the
model (its dependency graph) and removes each group of linked channels as one.

Two kinds of layers keep all their channels:

- the attention blocks (C2PSA, and the PSABlock inside the last C3k2). Their
  channel count is tied to the number of attention heads.
- the last convolution of every prediction branch. Its outputs are the box
  coordinates and the class scores.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch_pruning as tp
from torch import nn
from ultralytics.nn.modules.block import C2PSA, PSABlock
from ultralytics.utils.torch_utils import get_flops

from edgedet.prune.blocks import split_c3k2

# How the importance of a channel is measured. Inside a group of linked
# channels the values of all layers are averaged, and the least important
# channels are removed.
MEASURES = {
    # L2 norm of the convolution weights and the batch-normalization scales of the channel.
    "weight_l2": lambda: tp.importance.GroupMagnitudeImportance(p=2),
    # Absolute value of the batch-normalization scale alone (network slimming, Liu et al. 2017).
    "bn_scale": lambda: tp.importance.BNScaleImportance(),
}


def protected_layers(model: nn.Module) -> list[nn.Module]:
    """Return the layers that keep all their channels."""
    layers = [m for m in model.modules() if isinstance(m, (C2PSA, PSABlock))]
    head = model.model[-1]
    for branch in (head.cv2, head.cv3, head.one2one_cv2, head.one2one_cv3):
        layers += [sequence[-1] for sequence in branch]
    return layers


def raw_predictions(output) -> list[torch.Tensor]:
    """Return the box and score tensors of both heads. Torch-Pruning starts its trace from them."""
    heads = output[1] if isinstance(output, tuple) else output
    return [heads[head][kind] for head in ("one2many", "one2one") for kind in ("boxes", "scores")]


def size(model: nn.Module, imgsz: int) -> dict[str, float]:
    """Return the parameter count and the GFLOPs of `model`, as Ultralytics reports them."""
    return {"parameters": sum(p.numel() for p in model.parameters()), "gflops": round(get_flops(model, imgsz), 2)}


def build_pruner(
    model: nn.Module,
    levels: float | Sequence[float],
    measure: str = "weight_l2",
    imgsz: int = 640,
    round_to: int | None = None,
) -> tp.pruner.BasePruner:
    """Trace `model` and return the Torch-Pruning object that removes channels from every group.

    levels: the share of its channels that every group loses, counted from the
        model as it is now. One value means one call of `step()`. A rising
        list means one call per value: the first call goes to the first value,
        the next call to the second, and so on.

    The C3k2 blocks are replaced by their traceable form first. The model is
    left in evaluation mode: in training mode the one-to-one head is cut off
    from the neck, and the trace would not see that it uses the same channels.
    """
    levels = [levels] if isinstance(levels, (int, float)) else list(levels)

    def ratio_after_each_step(ratio: float, steps: int) -> list[float]:
        # Torch-Pruning asks this twice: for the channels, and with ratio 0 for the attention heads.
        return [0.0, *levels] if ratio else [0.0] * (steps + 1)

    split_c3k2(model)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(True)  # the trace follows the gradient graph
    example = next(model.parameters())
    return tp.pruner.BasePruner(
        model,
        torch.zeros(1, 3, imgsz, imgsz, dtype=example.dtype, device=example.device),
        importance=MEASURES[measure](),
        pruning_ratio=levels[-1],
        iterative_steps=len(levels),
        iterative_pruning_ratio_scheduler=ratio_after_each_step,
        ignored_layers=protected_layers(model),
        output_transform=raw_predictions,
        round_to=round_to,
    )


def prune_channels(
    model: nn.Module, ratio: float, measure: str = "weight_l2", imgsz: int = 640, round_to: int | None = None
) -> dict:
    """Remove the share `ratio` of the channels of every group in one step, in place.

    measure: a key of MEASURES.
    round_to: 8 keeps every channel count a multiple of 8.

    Returns the size of the model before and after.
    """
    was_training = model.training
    pruner = build_pruner(model, ratio, measure, imgsz, round_to)
    before = size(model, imgsz)
    pruner.step()
    model.zero_grad(set_to_none=True)
    model.train(was_training)
    return {"ratio": ratio, "measure": measure, "round_to": round_to, "before": before, "after": size(model, imgsz)}


def prune_step(
    model: nn.Module,
    trained: nn.Module | None,
    levels: Sequence[float],
    index: int,
    measure: str = "weight_l2",
    imgsz: int = 640,
) -> dict:
    """Bring `model` to `levels[index]`, in place. This is one step of a pruning in several steps.

    model: the original model, before any pruning.
    trained: the fine-tuned model of the level before, `levels[index - 1]`.
        None for the first step, which starts from the weights of `model`.

    Torch-Pruning counts the channels of a group from the model it was built
    on. It is therefore built on the original model and stepped forward to the
    level before. These first steps only give the layers their sizes. Then the
    weights of `trained` are copied in, and the last step removes the channels
    that are least important in the trained weights.

    Counting from the original model has one effect that the paper uses: at a
    level every group has int((1 - level) * original) channels, the same layer
    sizes that `prune_channels` gives at that ratio in one step.

    Returns the size of the original model, of the model before this step and
    of the model after it.
    """
    if (trained is None) != (index == 0):
        raise ValueError("The first step needs no trained model. Every later step needs the model of the level before.")
    was_training = model.training
    pruner = build_pruner(model, levels, measure, imgsz)
    original = size(model, imgsz)
    for _ in range(index):
        pruner.step()
    if trained is not None:
        model.load_state_dict(trained.state_dict())  # stops with an error if a layer has another size
    before = size(model, imgsz)
    pruner.step()
    model.zero_grad(set_to_none=True)
    model.train(was_training)
    return {
        "level": levels[index],
        "measure": measure,
        "gflops_imgsz": imgsz,
        "original": original,
        "before": before,
        "after": size(model, imgsz),
    }

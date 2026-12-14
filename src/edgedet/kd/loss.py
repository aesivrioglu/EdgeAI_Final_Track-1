"""The distillation loss of Ultralytics 8.4.236, written out step by step.

The training itself uses the implementation inside Ultralytics
(ultralytics/nn/distill_model.py). This module repeats it in plain steps so
that the paper can state the loss exactly. tests/test_kd.py checks that both
give the same number.

The loss compares feature maps, not predictions. YOLO26 passes three feature
maps from its neck to the detection head, one per stride (8, 16 and 32). For
one batch of N images and one of these levels l:

    T_l    teacher feature map, shape (N, C_l, H_l, W_l)
    S_l    student feature map, shape (N, D_l, H_l, W_l), with D_l < C_l
    g_l    projector that maps D_l to C_l channels: 1x1 convolution, ReLU,
           1x1 convolution. It is trained with the student and dropped afterwards.
    w_l    one weight per image and position, shape (N, 1, H_l * W_l)

The weight is the highest class probability that the teacher predicts at this
position. The teacher has two heads, and their class logits z are averaged
before the sigmoid:

    w_l[n, p] = max over classes c of sigmoid((z_one2many[n, c, p] + z_one2one[n, c, p]) / 2)

A position where the teacher sees an object therefore counts more than
background. The loss of one level is the weighted mean of the squared error:

    L_l = sum over n, c, p of  w_l[n, p] * (g_l(S_l)[n, c, p] - T_l[n, c, p])^2
          ----------------------------------------------------------------------
                          C_l * sum over n, p of w_l[n, p]

    L_dis = dis * (L_1 + L_2 + L_3)

`dis` is the weight from configs/kd.yaml. The student is trained on
L_det + L_dis, where L_det is the usual detection loss. The teacher is frozen
and runs in evaluation mode.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn


def feature_loss(student: torch.Tensor, teacher: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Return L_l, the weighted squared error between two feature maps of one level.

    student: projected student features g_l(S_l), shape (N, C, H, W).
    teacher: teacher features T_l, shape (N, C, H, W).
    weight: w_l, shape (N, 1, H * W).
    """
    images, channels = teacher.shape[:2]
    error = (student - teacher).pow(2).reshape(images, channels, -1)
    return (weight * error).sum() / (channels * weight.sum() + 1e-9)


def position_weights(head_output, positions: list[int]) -> list[torch.Tensor]:
    """Return w_l for every level from the output of the teacher's detection head.

    positions: H_l * W_l of every level, in the order of the levels.
    """
    # In evaluation mode the head returns the decoded boxes first and its raw outputs second.
    raw = head_output[1] if isinstance(head_output, tuple) else head_output
    logits = (raw["one2many"]["scores"] + raw["one2one"]["scores"]) / 2  # (N, classes, positions of all levels)
    return [part.sigmoid().amax(dim=1, keepdim=True) for part in logits.split(positions, dim=-1)]


def neck_features(model: nn.Module, images: torch.Tensor) -> tuple[list[torch.Tensor], object]:
    """Run `model` on `images`. Return the feature maps that enter its detection head, and the head output."""
    head = model.model[-1]
    kept: dict[int, torch.Tensor] = {}

    def keep(layer: int):
        def hook(module, inputs, output):
            kept[layer] = output

        return hook

    hooks = [model.model[layer].register_forward_hook(keep(layer)) for layer in head.f]
    try:
        output = model(images)
    finally:
        for hook in hooks:
            hook.remove()
    return [kept[layer] for layer in head.f], output


def distillation_loss(
    teacher: nn.Module, student: nn.Module, projectors: Iterable[nn.Module], images: torch.Tensor, dis: float
) -> torch.Tensor:
    """Return L_dis for one batch.

    teacher and student are Ultralytics detection models. The teacher has to be
    in evaluation mode. `projectors` holds g_l for the three levels.
    """
    with torch.no_grad():
        teacher_maps, head_output = neck_features(teacher, images)
    student_maps, _ = neck_features(student, images)
    weights = position_weights(head_output, [m.shape[-2] * m.shape[-1] for m in teacher_maps])
    levels = [feature_loss(g(s), t, w) for g, s, t, w in zip(projectors, student_maps, teacher_maps, weights)]
    return dis * sum(levels)

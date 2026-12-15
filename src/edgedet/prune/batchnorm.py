"""Measure the batch-normalization statistics again after pruning.

In evaluation mode a batch normalization does not look at its input. It uses
the mean and the variance that it recorded during training. When channels are
removed, the layers after them receive other inputs, and the recorded values
no longer fit. On the COCO weights of YOLO26s this alone took the mAP@0.5 of a
model with 10 % of its channels removed to 0.000. With new statistics the same
weights gave 0.304 (coco128, 14 Dec 2026).

The fix needs no training: run some images through the model in training mode,
where every batch normalization records what it sees. No weight changes. This
is the "adaptive batch normalization" of Li et al., EagleEye, ECCV 2020.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Iterator
from pathlib import Path

import torch
from torch import nn


def recalibrate_batchnorm(model: nn.Module, batches: Iterable[torch.Tensor]) -> int:
    """Replace the recorded mean and variance of every batch normalization by the average over `batches`.

    batches: image tensors as the model sees them in training, shape (N, 3, H, W), values in 0..1.
    Returns the number of images that were used.
    """
    layers = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    momenta = [layer.momentum for layer in layers]
    was_training = model.training
    for layer in layers:
        layer.reset_running_stats()
        layer.momentum = None  # None makes PyTorch record the plain average over all batches

    parameter = next(model.parameters())
    images = 0
    model.train()
    with torch.no_grad():
        for batch in batches:
            model(batch.to(device=parameter.device, dtype=parameter.dtype))
            images += len(batch)

    for layer, momentum in zip(layers, momenta):
        layer.momentum = momentum
    model.train(was_training)
    if images == 0:
        raise ValueError("No images were given, so the statistics are empty.")
    return images


def calibration_batches(
    data_yaml: Path | str, imgsz: int, images: int = 256, batch: int = 16, seed: int = 0
) -> Iterator[torch.Tensor]:
    """Yield `images` training images in batches, as `recalibrate_batchnorm` expects them.

    The images are drawn at random, so that both sources of the dataset are
    seen. Each image is scaled to fit into imgsz x imgsz and padded with grey,
    like in validation. No augmentation is applied: the statistics are for the
    evaluation mode, which sees plain images.
    """
    import cv2
    import numpy as np
    from ultralytics.data.augment import LetterBox
    from ultralytics.data.utils import check_det_dataset

    folder = Path(check_det_dataset(str(data_yaml))["train"])
    files = sorted(folder.rglob("*.jpg"))
    files = random.Random(seed).sample(files, min(images, len(files)))
    resize = LetterBox(new_shape=(imgsz, imgsz))
    for first in range(0, len(files), batch):
        pictures = [resize(image=cv2.imread(str(file))) for file in files[first : first + batch]]
        pictures = [picture[:, :, ::-1] for picture in pictures]  # OpenCV reads BGR, the model expects RGB
        yield torch.from_numpy(np.stack(pictures)).permute(0, 3, 1, 2).float() / 255

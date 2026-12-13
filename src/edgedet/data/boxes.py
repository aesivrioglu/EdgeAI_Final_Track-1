"""Box helpers shared by the two data sources.

Inside this package a box is (x1, y1, x2, y2) in pixels and an image holds an
array of shape (n, 4) with one class ID per row.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def overlap_share(boxes: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Return the share of each box that lies inside each other box, shape (n, m).

    This is the intersection divided by the area of the first box, not the IoU.
    A rider that sits inside the box of a motorcycle gets a value near 1 even
    when the motorcycle box is much larger.
    """
    top_left = np.maximum(boxes[:, None, :2], others[None, :, :2])
    bottom_right = np.minimum(boxes[:, None, 2:], others[None, :, 2:])
    intersection = np.clip(bottom_right - top_left, 0, None).prod(axis=2)
    area = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    return intersection / np.maximum(area[:, None], 1e-9)


def to_yolo(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    """Clip the boxes to the image and return normalized (cx, cy, w, h)."""
    size = np.array([width, height, width, height], dtype=float)
    boxes = np.clip(boxes.astype(float), 0, size) / size
    center = (boxes[:, :2] + boxes[:, 2:]) / 2
    return np.concatenate([center, boxes[:, 2:] - boxes[:, :2]], axis=1)


def write_labels(path: Path, classes: np.ndarray, boxes: np.ndarray, width: int, height: int) -> int:
    """Write one YOLO label file and return the number of boxes in it.

    Boxes that are thinner than one pixel after clipping are dropped.
    """
    rows = to_yolo(boxes, width, height)
    keep = (rows[:, 2] * width >= 1) & (rows[:, 3] * height >= 1)
    lines = [f"{int(c)} " + " ".join(f"{v:.6f}" for v in row) for c, row in zip(classes[keep], rows[keep])]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8", newline="\n")
    return len(lines)


def read_labels(path: Path) -> np.ndarray:
    """Return the rows (class, cx, cy, w, h) of a YOLO label file, shape (n, 5).

    Some Roboflow exports mix polygons into a detection set. A polygon is
    replaced by the box around it.
    """
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        values = [float(v) for v in line.split()]
        if not values:
            continue
        if len(values) > 5:
            points = np.array(values[1:]).reshape(-1, 2)
            low, high = points.min(axis=0), points.max(axis=0)
            values = [values[0], *((low + high) / 2), *(high - low)]
        rows.append(values)
    return np.array(rows, dtype=float).reshape(-1, 5)

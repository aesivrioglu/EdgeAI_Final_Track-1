"""Box helpers of the post-processing.

A box is (x1, y1, x2, y2) in pixels of the original frame, and a frame holds an
array of shape (n, 4), as in edgedet.data.boxes.
"""

from __future__ import annotations

import numpy as np


def centers(boxes: np.ndarray) -> np.ndarray:
    """Return the centre of each box, shape (n, 2)."""
    return (boxes[:, :2] + boxes[:, 2:]) / 2


def sizes(boxes: np.ndarray) -> np.ndarray:
    """Return the size of each box as the square root of its area, shape (n,).

    Shifts are measured in this unit, so a threshold means the same for a car
    seen from 30 m and from 100 m.
    """
    return np.sqrt(np.clip(boxes[:, 2:] - boxes[:, :2], 1e-6, None).prod(axis=1))


def touches_edge(boxes: np.ndarray, width: int, height: int, margin: float) -> np.ndarray:
    """Return True for each box that comes within `margin` pixels of the image border.

    Such a box is cut by the frame: a part of the object lies outside the image.
    """
    return (
        (boxes[:, 0] <= margin)
        | (boxes[:, 1] <= margin)
        | (boxes[:, 2] >= width - margin)
        | (boxes[:, 3] >= height - margin)
    )


def warp_points(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Move points (n, 2) with a 3x3 homography.

    (x', y') = (h11 x + h12 y + h13, h21 x + h22 y + h23) / (h31 x + h32 y + h33)
    """
    ones = np.ones((len(points), 1))
    moved = np.concatenate([points, ones], axis=1) @ homography.T
    return moved[:, :2] / moved[:, 2:]


def warp_boxes(homography: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Move boxes (n, 4) with a homography and return the boxes around their four moved corners."""
    x1, y1, x2, y2 = boxes.T
    corners = np.stack([x1, y1, x2, y1, x2, y2, x1, y2], axis=1).reshape(-1, 2)
    moved = warp_points(homography, corners).reshape(-1, 4, 2)
    return np.concatenate([moved.min(axis=1), moved.max(axis=1)], axis=1)

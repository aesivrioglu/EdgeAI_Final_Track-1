"""Landing state of the UAP and UAI areas of one frame.

Rule of the specification (p. 13 to 15, docs/mission1_rules.md): an area is
suitable for landing only if the whole disc is inside the frame and nothing is
on it. An object beside the disc that looks as if it were on it also makes the
area unsuitable.

Both conditions are read from the boxes of the detector:

1. The whole disc is in the frame if the box of the area does not reach the
   image border.
2. The disc is taken as the ellipse inside the box of the area. A vehicle or a
   person is on it if its box reaches into this ellipse. The ellipse is made a
   little larger, so that an object right beside the disc counts as well.

The detector knows vehicles and people only. An object of no class on the disc,
such as the coat in Figure 10 of the specification, is not seen by this rule.
"""

from __future__ import annotations

import numpy as np

from edgedet.post import HUMAN, NO_STATE, SUITABLE, UAI, UAP, UNSUITABLE, VEHICLE
from edgedet.post.geometry import touches_edge


def on_disc(area: np.ndarray, boxes: np.ndarray, grow: float) -> np.ndarray:
    """Return True for each box that reaches into the disc of one landing area.

    area: the box of the landing area, shape (4,).
    boxes: the boxes of the vehicles and people of the frame, shape (m, 4).
    grow: share by which the two radii of the ellipse are made larger.

    A box reaches into an ellipse if the point of the box that is nearest to
    the centre of the ellipse lies inside the ellipse:

        ((x - cx) / rx)^2 + ((y - cy) / ry)^2 <= 1
    """
    center = (area[:2] + area[2:]) / 2
    radii = (area[2:] - area[:2]) / 2 * (1 + grow)
    nearest = np.clip(center, boxes[:, :2], boxes[:, 2:])
    return (((nearest - center) / radii) ** 2).sum(axis=1) <= 1


def landing_status(boxes: np.ndarray, classes: np.ndarray, width: int, height: int, config: dict) -> np.ndarray:
    """Return the landing state of each box of one frame, shape (n,).

    1 for a suitable area, 0 for an unsuitable area, -1 for a vehicle or a person.
    `config` is the part `landing` of configs/post.yaml.
    """
    status = np.full(len(boxes), NO_STATE)
    objects = boxes[np.isin(classes, (VEHICLE, HUMAN))]
    cut = touches_edge(boxes, width, height, config["edge_margin"] * max(width, height))
    for i in np.flatnonzero(np.isin(classes, (UAP, UAI))):
        occupied = on_disc(boxes[i], objects, config["grow"]).any()
        status[i] = UNSUITABLE if cut[i] or occupied else SUITABLE
    return status

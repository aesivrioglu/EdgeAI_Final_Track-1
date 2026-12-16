"""Both states for the frames of a video, and the result format of the specification.

FrameStates takes the frames in their order, each with the boxes of the
detector, and returns the landing state and the motion state of every box:

    states = FrameStates(load_config(ws))
    for image, boxes, classes in video:
        landing, motion = states.update(image, boxes, classes)

The landing state needs only the boxes of the frame. The motion state needs the
frame before, so the object remembers the background points of the last frame
and the tracks of the vehicles.
"""

from __future__ import annotations

import cv2
import numpy as np
import yaml

from edgedet.post import HUMAN, MOVING, NO_STATE, SUITABLE, UAP, VEHICLE, camera
from edgedet.post.landing import landing_status
from edgedet.post.motion import MotionTracker
from edgedet.utils.paths import Workspace


def load_config(ws: Workspace) -> dict:
    """Read configs/post.yaml."""
    return yaml.safe_load((ws.repo / "configs" / "post.yaml").read_text(encoding="utf-8"))


class FrameStates:
    """Adds the landing state and the motion state to the detections of a video."""

    def __init__(self, config: dict):
        self.config = config
        self.tracker = MotionTracker(config["motion"])
        self.previous: camera.Landmarks | None = None
        self.shape: tuple[int, int] | None = None

    def update(self, image: np.ndarray, boxes: np.ndarray, classes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Take the next frame and return (landing states, motion states), each of shape (n,).

        image: the frame as OpenCV reads it, (height, width, 3) in BGR.
        boxes: (n, 4) as (x1, y1, x2, y2) in pixels of this frame.
        classes: (n,) class IDs of the specification.
        """
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
        classes = np.asarray(classes).astype(int)
        height, width = image.shape[:2]
        landing = landing_status(boxes, classes, width, height, self.config["landing"])

        # Camera motion since the last frame, from the background of both frames.
        gray, scale = camera.shrink(image, self.config["camera"]["long_side"])
        movers = boxes[np.isin(classes, (VEHICLE, HUMAN))]
        current = camera.landmarks(gray, movers * scale, self.config["camera"])
        homography = None
        if self.previous is not None and self.shape == gray.shape:
            small = camera.estimate(self.previous, current, self.config["camera"])
            homography = None if small is None else camera.to_original(small, scale)
        self.previous, self.shape = current, gray.shape

        vehicles = classes == VEHICLE
        motion = np.full(len(boxes), NO_STATE)
        motion[vehicles] = self.tracker.update(boxes[vehicles], homography, width, height)
        return landing, motion


def detected_objects(boxes: np.ndarray, classes: np.ndarray, landing: np.ndarray, motion: np.ndarray) -> list[dict]:
    """Return the objects of one frame as the list `detected_objects` of the specification.

    The field names are those of Figure 17 (p. 26 and 27). The specification
    calls this format a draft and announces the final one for the competition.
    The class and the two states are written as text, as in its examples.
    """
    return [
        {
            "cls": str(int(cls)),
            "landing_status": str(int(landing_state)),
            "motion_status": str(int(motion_state)),
            "top_left_x": round(float(box[0]), 1),
            "top_left_y": round(float(box[1]), 1),
            "bottom_right_x": round(float(box[2]), 1),
            "bottom_right_y": round(float(box[3]), 1),
        }
        for box, cls, landing_state, motion_state in zip(boxes, classes, landing, motion)
    ]


# Colours of the drawn boxes, in BGR.
GREEN, RED, YELLOW, WHITE = (60, 200, 60), (50, 50, 230), (0, 210, 255), (240, 240, 240)


def draw(image: np.ndarray, boxes: np.ndarray, classes: np.ndarray, landing: np.ndarray, motion: np.ndarray) -> np.ndarray:
    """Return a copy of the frame with the boxes and their states drawn in.

    Moving vehicles and unsuitable areas are red, stationary vehicles yellow,
    suitable areas green and people white. A landing area and a moving vehicle
    get their state as text. The other boxes stay without text, so that a
    crowded frame remains readable.
    """
    picture = image.copy()
    thickness = max(2, round(max(image.shape[:2]) / 600))
    for box, cls, landing_state, motion_state in zip(boxes, classes, landing, motion):
        if cls == VEHICLE:
            text, colour = ("moving", RED) if motion_state == MOVING else ("", YELLOW)
        elif cls == HUMAN:
            text, colour = "", WHITE
        else:
            name = "UAP" if cls == UAP else "UAI"
            text, colour = (f"{name} suitable", GREEN) if landing_state == SUITABLE else (f"{name} not suitable", RED)
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        cv2.rectangle(picture, (x1, y1), (x2, y2), colour, thickness)
        origin = (x1, max(y1 - 2 * thickness, 12 * thickness))
        cv2.putText(picture, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.4 * thickness, colour, thickness)
    return picture

"""Motion of the camera between two frames.

The aircraft moves, so every object changes its place in the image, also a
parked car. To tell a moving vehicle from a parked one, the motion of the
camera has to be removed first (specification, p. 11).

The camera looks down at 70 to 90 degrees, and from its height the ground is
close to a plane. Two images of a plane are related by a homography, a 3x3
matrix H. A ground point at (x, y) in the previous frame appears at

    (x', y') = (h11 x + h12 y + h13, h21 x + h22 y + h23) / (h31 x + h32 y + h33)

in the current frame. H covers a shift, a rotation, a change of height and a
tilt of the camera.

H is fitted in three steps:

1. ORB picks corner points in each frame and describes the image patch around
   each of them with 256 bits. Points inside the boxes of vehicles and people
   are left out, because these may move on their own.
2. Each point of the previous frame is paired with the point of the current
   frame whose bits differ the least. A pair is kept only if the choice is the
   same in the other direction.
3. RANSAC fits H to the pairs. Pairs that do not follow the common motion, for
   example on an object that the detector missed, are left out.

Matching descriptors does not depend on how far a point has moved. Following
points with the Lucas-Kanade optical flow was tried first and lost the points
when the image moved by more than about a tenth of its width between frames.

Both frames are compared in gray and at a reduced size. This is faster, and
the result is brought back to the pixels of the original frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Landmarks:
    """The background points of one frame.

    points: their positions in working pixels, shape (n, 2).
    descriptors: one row of 32 bytes for each point.
    """

    points: np.ndarray
    descriptors: np.ndarray | None


def shrink(image: np.ndarray, long_side: int) -> tuple[np.ndarray, float]:
    """Return the frame in gray at the working size, and the factor from original to working pixels.

    image: a frame as OpenCV reads it, (height, width, 3) in BGR, or already gray.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    scale = min(1.0, long_side / max(gray.shape))
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return gray, scale


def landmarks(gray: np.ndarray, movers: np.ndarray, config: dict) -> Landmarks:
    """Pick and describe the background points of one frame.

    gray: the frame from `shrink`.
    movers: boxes of the vehicles and people of this frame, in working pixels, shape (n, 4).
    config: the part `camera` of configs/post.yaml.
    """
    mask = np.full(gray.shape, 255, dtype=np.uint8)
    for x1, y1, x2, y2 in np.clip(movers, 0, None).round().astype(int):
        mask[y1:y2, x1:x2] = 0
    keypoints, descriptors = cv2.ORB_create(config["max_points"]).detectAndCompute(gray, mask)
    points = np.array([k.pt for k in keypoints], dtype=np.float32).reshape(-1, 2)
    return Landmarks(points, descriptors)


def estimate(previous: Landmarks, current: Landmarks, config: dict) -> np.ndarray | None:
    """Return the homography from the previous to the current frame in working pixels.

    None means that the two frames do not share enough points, for example
    because a frame is lost or shows something else.
    """
    if min(len(previous.points), len(current.points)) < config["min_points"]:
        return None
    # crossCheck keeps a pair only if each point is the best partner of the other.
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    pairs = matcher.match(previous.descriptors, current.descriptors)
    if len(pairs) < config["min_points"]:
        return None
    start = previous.points[[pair.queryIdx for pair in pairs]]
    end = current.points[[pair.trainIdx for pair in pairs]]
    homography, inliers = cv2.findHomography(start, end, cv2.RANSAC, config["ransac_px"])
    if homography is None or inliers.sum() < config["min_points"]:
        return None
    return homography


def to_original(homography: np.ndarray, scale: float) -> np.ndarray:
    """Return the homography in pixels of the original frame.

    A point is first reduced by `scale`, moved, and enlarged again.
    """
    reduce = np.diag([scale, scale, 1.0])
    return np.linalg.inv(reduce) @ homography @ reduce

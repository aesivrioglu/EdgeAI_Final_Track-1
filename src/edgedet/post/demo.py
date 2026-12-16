"""Small examples of the state outputs, for notebook 09 and the tests.

Two kinds of frames are used:

- Frames of one video of the built dataset, with the boxes of a trained
  detector. They show the landing state on real images.
- A synthetic flight: the frames are windows of one large random picture, the
  "ground". Moving the window moves the camera. A vehicle is a patch that is
  painted on the ground before the window is cut out. One vehicle is parked and
  one drives, so the right motion state of both is known. Our real data has no
  video with moving vehicles at the frame rate of the competition.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import cv2
import numpy as np
import yaml

from edgedet.post import VEHICLE
from edgedet.post.frames import FrameStates, draw

WIDTH, HEIGHT = 640, 480  # size of a synthetic frame
VEHICLE_SIZE = (40, 20)  # width and height of a synthetic vehicle in pixels

Detection = tuple[np.ndarray, np.ndarray, np.ndarray]  # image, boxes, classes


def ground(seed: int = 0) -> np.ndarray:
    """Return a picture of 1400 x 1000 pixels with many corners: random gray rectangles."""
    random = np.random.default_rng(seed)
    picture = np.full((1000, 1400, 3), 120, dtype=np.uint8)
    for _ in range(900):
        x, y = int(random.integers(0, 1400)), int(random.integers(0, 1000))
        w, h = (int(v) for v in random.integers(8, 60, size=2))
        cv2.rectangle(picture, (x, y), (x + w, y + h), [int(random.integers(0, 256))] * 3, -1)
    return picture


def view(ground: np.ndarray, corner: tuple[int, int], vehicles: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Cut the frame whose top left corner is at `corner` of the ground.

    vehicles: top left corner of each vehicle on the ground.
    Returns the frame and the vehicle boxes in it, shape (n, 4).
    """
    width, height = VEHICLE_SIZE
    picture = ground.copy()
    for x, y in vehicles:
        cv2.rectangle(picture, (x, y), (x + width, y + height), (255, 255, 255), -1)
        cv2.rectangle(picture, (x + 8, y + 5), (x + 20, y + 15), (0, 0, 0), -1)
    left, top = corner
    frame = picture[top : top + HEIGHT, left : left + WIDTH]
    boxes = np.array([[x - left, y - top, x - left + width, y - top + height] for x, y in vehicles], dtype=float)
    return frame, boxes.reshape(-1, 4)


def flight(frames: int = 8, speed: int = 6, camera_step: tuple[int, int] = (12, 5)) -> Iterator[Detection]:
    """Yield the frames of a synthetic flight with a parked vehicle and a driving one.

    The camera moves by `camera_step` pixels a frame. The first vehicle stays
    where it is on the ground. The second one drives by `speed` pixels a frame.
    """
    picture = ground()
    for t in range(frames):
        corner = (100 + camera_step[0] * t, 60 + camera_step[1] * t)
        frame, boxes = view(picture, corner, [(500, 300), (300 + speed * t, 380)])
        yield frame, boxes, np.array([VEHICLE, VEHICLE])


def video_frames(data_yaml: Path, split: str, video: str) -> list[Path]:
    """Return the frames of one landing-area video of the built dataset, in their order."""
    data = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    return sorted((Path(data["path"]) / data[split]).glob(f"landing_{video}_*.jpg"))


def yolo_detector(weights: Path, imgsz: int, confidence: float) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Return a function that gives the boxes and classes of one frame, from the one-to-one head of a trained model."""
    from ultralytics import YOLO

    model = YOLO(weights)

    def detect(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        found = model.predict(image, imgsz=imgsz, conf=confidence, nms=False, verbose=False)[0].boxes
        return found.xyxy.cpu().numpy().astype(float), found.cls.cpu().numpy().astype(int)

    return detect


def detections(detect: Callable, images: Iterable[Path]) -> Iterator[Detection]:
    """Read each image file and yield it with the boxes and classes of the detector."""
    for path in images:
        image = cv2.imread(str(path))
        yield (image, *detect(image))


def with_states(sequence: Iterable[Detection], config: dict) -> Iterator[tuple]:
    """Add the two states to the frames of one video.

    sequence: (image, boxes, classes) for each frame, in the order of the video.
    config: the content of configs/post.yaml.
    Yields (image, boxes, classes, landing states, motion states).
    """
    states = FrameStates(config)
    for image, boxes, classes in sequence:
        yield (image, boxes, classes, *states.update(image, boxes, classes))


def contact_sheet(frames: list[tuple], columns: int = 2, width: int = 640) -> np.ndarray:
    """Draw the states into the given frames and put the pictures side by side, `columns` in a row.

    Each frame is reduced to `width` pixels first and drawn then, so that the
    text keeps a readable size.
    """
    pictures = []
    for image, boxes, classes, landing, motion in frames:
        scale = width / image.shape[1]
        small = cv2.resize(image, (width, round(scale * image.shape[0])), interpolation=cv2.INTER_AREA)
        pictures.append(draw(small, np.asarray(boxes, dtype=float) * scale, classes, landing, motion))
    height = max(picture.shape[0] for picture in pictures)
    blank = np.full((height, width, 3), 255, dtype=np.uint8)
    rows = []
    for start in range(0, len(pictures), columns):
        row = [cv2.copyMakeBorder(p, 0, height - p.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for p in pictures[start : start + columns]]
        rows.append(np.hstack(row + [blank] * (columns - len(row))))
    return np.vstack(rows)

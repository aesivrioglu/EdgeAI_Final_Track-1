"""VisDrone2019-DET converted to the mission classes.

VisDrone labels a motorcycle and its rider as two boxes. The mission rules
treat them as one Vehicle (docs/mission1_rules.md). The conversion therefore
finds the riders, extends the vehicle box so that it covers them, and drops the
separate person box.

Which person is a rider follows from the VisDrone classes. "pedestrian" is a
person who stands or walks, "people" is a person in any other pose. Crops of
the validation images show that "people" boxes which overlap a two-wheeler
belong to its riders, while "pedestrian" boxes belong to persons beside it.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from edgedet.data.boxes import overlap_share, write_labels
from edgedet.utils.fetch import fetch

# Class IDs of the annotation files. 0 marks ignored regions and 11 marks "others".
CLASSES = {
    1: "pedestrian",
    2: "people",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motor",
}
ARCHIVES = {
    "train": "VisDrone2019-DET-train",
    "val": "VisDrone2019-DET-val",
    "test": "VisDrone2019-DET-test-dev",
}
URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/{name}.zip"


@dataclass(frozen=True)
class Annotations:
    """Boxes of one image with their VisDrone class names."""

    names: np.ndarray
    boxes: np.ndarray


def download(folder: Path, split: str) -> Path:
    """Download and unpack one split. Return the folder that holds images/ and annotations/."""
    name = ARCHIVES[split]
    target = folder / name
    if not (target / "annotations").is_dir():
        archive = fetch(URL.format(name=name), folder / f"{name}.zip")
        with zipfile.ZipFile(archive) as content:
            content.extractall(folder)
        archive.unlink()
    return target


def read_annotations(path: Path) -> Annotations:
    """Read one annotation file and skip the rows that the benchmark ignores.

    A row is x, y, width, height, score, class, truncation, occlusion. Score 0
    marks ignored regions and the class "others".
    """
    rows = [[int(v) for v in line.split(",")[:6]] for line in path.read_text().splitlines() if line.strip()]
    data = np.array(rows, dtype=int).reshape(-1, 6)
    data = data[(data[:, 4] != 0) & np.isin(data[:, 5], list(CLASSES))]
    boxes = np.concatenate([data[:, :2], data[:, :2] + data[:, 2:4]], axis=1).astype(float)
    return Annotations(np.array([CLASSES[c] for c in data[:, 5]], dtype=object), boxes)


def merge_riders(
    annotations: Annotations, person: str, vehicles: list[str], min_overlap: float
) -> tuple[Annotations, int]:
    """Join each rider with the vehicle it sits on. Return the new boxes and the number of riders.

    A box of class `person` is a rider when at least `min_overlap` of its area
    lies inside a box of one of the `vehicles` classes. If several vehicles
    qualify, the one with the largest share wins.
    """
    names, boxes = annotations.names, annotations.boxes.copy()
    people = np.flatnonzero(names == person)
    ridden = np.flatnonzero(np.isin(names, vehicles))
    if not len(people) or not len(ridden):
        return annotations, 0

    share = overlap_share(annotations.boxes[people], annotations.boxes[ridden])
    best = share.argmax(axis=1)
    is_rider = share.max(axis=1) >= min_overlap
    for rider, vehicle in zip(people[is_rider], ridden[best[is_rider]]):
        boxes[vehicle, :2] = np.minimum(boxes[vehicle, :2], annotations.boxes[rider, :2])
        boxes[vehicle, 2:] = np.maximum(boxes[vehicle, 2:], annotations.boxes[rider, 2:])

    keep = np.ones(len(names), dtype=bool)
    keep[people[is_rider]] = False
    return Annotations(names[keep], boxes[keep]), int(is_rider.sum())


def convert(source: Path, output: Path, split: str, config: dict, class_ids: dict[str, int]) -> dict[str, int]:
    """Convert one VisDrone split into `output`/images/`split` and `output`/labels/`split`.

    The images are moved, not copied, because the Kaggle disk is small.
    """
    counts = {"images": 0, "boxes": 0, "riders": 0}
    images = output / "images" / split
    images.mkdir(parents=True, exist_ok=True)
    for path in sorted((source / "annotations").glob("*.txt")):
        name = f"visdrone_{path.stem}"
        original, target = source / "images" / f"{path.stem}.jpg", images / f"{name}.jpg"
        if original.is_file():
            original.replace(target)
        height, width = cv2.imread(str(target)).shape[:2]
        annotations, riders = merge_riders(read_annotations(path), **config["rider"])
        classes = np.array([class_ids[config["classes"][n]] for n in annotations.names], dtype=int)
        label = output / "labels" / split / f"{name}.txt"
        counts["images"] += 1
        counts["boxes"] += write_labels(label, classes, annotations.boxes, width, height)
        counts["riders"] += riders
    return counts

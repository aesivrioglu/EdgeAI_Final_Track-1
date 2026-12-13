"""The UAP and UAI landing-area images.

The images are frames of a few drone videos. Neighbouring frames are almost
identical, so a random split would put copies of the training images into the
validation set and the two landing classes would look solved. This module
splits by video instead. Videos of the same place always share a split. The
assignment is written in configs/dataset.yaml.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from edgedet.data.boxes import read_labels, write_labels


@dataclass(frozen=True)
class Frame:
    """One video frame of the export."""

    video: str
    number: int
    image: Path

    @property
    def label(self) -> Path:
        return self.image.parent.parent / "labels" / f"{self.image.stem}.txt"

    @property
    def name(self) -> str:
        return f"landing_{self.video}_{self.number:06d}"


def parse_frame(image: Path) -> Frame:
    """Read the video name and the frame number from a Roboflow file name.

    Example: "13sbt-DJI_0112-106_jpg.rf.<hash>.jpg" is frame 106 of the video
    "13sbt-DJI_0112".
    """
    stem = image.name.split(".rf.")[0]
    match = re.fullmatch(r"(.+?)[-_]?(\d+)[-_]*_(?:jpg|jpeg|png)", stem, flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"Unexpected file name: {image.name}")
    return Frame(match.group(1), int(match.group(2)), image)


def list_frames(export: Path) -> dict[str, list[Frame]]:
    """Group all frames of the export by video, in time order.

    The split folders of the export are ignored. A frame that the export holds
    twice is kept once.
    """
    videos: dict[str, dict[int, Frame]] = {}
    for image in sorted(export.glob("*/images/*")):
        frame = parse_frame(image)
        videos.setdefault(frame.video, {}).setdefault(frame.number, frame)
    return {video: [frames[n] for n in sorted(frames)] for video, frames in sorted(videos.items())}


def thin_out(frames: list[Frame], limit: int) -> list[Frame]:
    """Keep at most `limit` frames, spread evenly over the video."""
    if len(frames) <= limit:
        return frames
    return [frames[i] for i in np.linspace(0, len(frames) - 1, limit).round().astype(int)]


def split_of(video: str, config: dict) -> str | None:
    """Return the split of a video, or None if the video is left out."""
    if video in config["skip_videos"]:
        return None
    for split, videos in config["held_out"].items():
        if video in videos:
            return split
    return "train"


def convert(export: Path, output: Path, config: dict, class_ids: dict[str, int]) -> dict[str, dict[str, int]]:
    """Write the frames into `output` and return the counts per split."""
    import yaml

    names = yaml.safe_load((export / "data.yaml").read_text(encoding="utf-8"))["names"]
    remap = np.array([class_ids[config["classes"][name]] for name in names])
    videos = list_frames(export)
    listed = set(config["skip_videos"]).union(*config["held_out"].values())
    if unknown := listed - set(videos):
        raise ValueError(f"The config names videos that the export does not hold: {sorted(unknown)}")

    skip = {(video, number) for video, numbers in config["skip_frames"].items() for number in numbers}
    counts: dict[str, dict[str, int]] = {}
    for video, frames in videos.items():
        split = split_of(video, config)
        if split is None:
            continue
        frames = [f for f in frames if (f.video, f.number) not in skip]
        count = counts.setdefault(split, {"images": 0, "boxes": 0, "videos": 0})
        count["videos"] += 1
        for frame in thin_out(frames, config["max_frames_per_video"]):
            width, height = _write_image(frame, output / "images" / split, config["max_side"])
            rows = read_labels(frame.label)
            size = np.array([width, height, width, height])
            boxes = np.concatenate([rows[:, 1:3] - rows[:, 3:5] / 2, rows[:, 1:3] + rows[:, 3:5] / 2], axis=1) * size
            label = output / "labels" / split / f"{frame.name}.txt"
            count["images"] += 1
            count["boxes"] += write_labels(label, remap[rows[:, 0].astype(int)], boxes, width, height)
    return counts


def _write_image(frame: Frame, folder: Path, max_side: int) -> tuple[int, int]:
    """Save the frame with its longer side limited to `max_side`. Return width and height.

    The 4K frames are reduced because the detector never sees more than 960
    pixels, and decoding 4K files would slow the training down.
    """
    image = cv2.imread(str(frame.image))
    height, width = image.shape[:2]
    scale = max_side / max(height, width)
    if scale < 1:
        width, height = round(width * scale), round(height * scale)
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / f"{frame.name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return width, height

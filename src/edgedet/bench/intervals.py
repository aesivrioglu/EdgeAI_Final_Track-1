"""Confidence intervals of the accuracy, from a bootstrap over the images of a split.

A model is validated once. For every image the validator keeps its detections
(confidence, class, and whether each one matches a labelled object at an IoU of
0.5) and the classes of its labelled objects. A resample draws as many images
as the split has, with replacement, and the mAP@0.5 is computed again from the
kept detections. No image goes through the model a second time.

The resamples are the same for every model: same seed, same order of the
images. Two models can therefore be compared on each resample, and the
interval of their difference is taken from these differences. It is narrower
than the two single intervals suggest, because both models find the same
images easy or hard.

Images are drawn within each source, so every resample has as many VisDrone
images and as many landing-area images as the split.

What an interval covers: the choice of the test images. It does not cover a
second training run with another seed. Frames of one landing video are alike,
so the images are less independent than the bootstrap assumes, and the
intervals are rather too narrow for the two landing classes.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml

from edgedet.bench.accuracy import MAX_DETECTIONS, _write_subset
from edgedet.bench.run import find_weights, load_config
from edgedet.train import load_settings
from edgedet.utils.env import git_commit
from edgedet.utils.paths import Workspace
from edgedet.utils.records import read_json

HEADS = {"with_nms": {}, "one_to_one": {"nms": False}}  # options for Ultralytics, as in edgedet.bench.accuracy.both_heads
RECALL_POINTS = np.linspace(0, 1, 101)  # the recall values at which Ultralytics reads the precision


@dataclass
class Detections:
    """What one validation run found, in a form that can be resampled.

    names: file name of every image, sorted. The part before the first "_" is its source.
    image: for every detection, the position of its image in `names`.
    confidence, label: confidence and class of every detection.
    correct: True for a detection that matches a labelled object of its class at an IoU of 0.5.
    targets: targets[i, c] is the number of labelled objects of class c in image i.
    """

    names: list[str]
    image: np.ndarray
    confidence: np.ndarray
    label: np.ndarray
    correct: np.ndarray
    targets: np.ndarray

    def sources(self) -> np.ndarray:
        """Return the source of every image, for example "visdrone" or "landing"."""
        return np.array([name.split("_", 1)[0] for name in self.names])


def validate(weights: Path, data_yaml: Path, ws: Workspace, split: str, **options) -> Detections:
    """Validate `weights` on all images of `split` and return the detections of every image.

    `options` go to Ultralytics, for example imgsz=960, or nms=False for the one-to-one head.
    """
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.utils.metrics import DetMetrics

    class ImageMetrics(DetMetrics):
        """The detection metrics of Ultralytics. They also keep what was found in each image."""

        def __init__(self) -> None:
            super().__init__()
            self.images = []

        def update_stats(self, stat: dict) -> None:
            super().update_stats(stat)
            # stat["tp"] has one column for each IoU threshold from 0.5 to 0.95. The first one is kept.
            kept = {"name": Path(stat["im_name"]).name, "correct": stat["tp"][:, 0], "confidence": stat["conf"]}
            self.images.append({**kept, "label": stat["pred_cls"], "target": stat["target_cls"]})

    class ImageValidator(DetectionValidator):
        """The detection validator of Ultralytics with the metrics above."""

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.metrics = ImageMetrics()

    subset = _write_subset(data_yaml, split, "all", "", ws.runs / "subsets")
    classes = len(yaml.safe_load(data_yaml.read_text(encoding="utf-8"))["names"])
    metrics = YOLO(weights).val(
        validator=ImageValidator,
        data=str(subset),
        split="val",
        device=0 if torch.cuda.is_available() else "cpu",
        plots=False,
        project=str(ws.runs / "val"),
        name=f"{split}_images",
        exist_ok=True,
        **{"max_det": MAX_DETECTIONS, **options},
    )
    # The images are numbered by their sorted names, which are the same for every model. The detections stay
    # in the order of the validator, so detections of equal confidence are ranked as Ultralytics ranks them.
    images = metrics.images
    names = sorted(image["name"] for image in images)
    number = {name: index for index, name in enumerate(names)}
    targets = np.zeros((len(names), classes), dtype=np.int64)
    for image in images:
        targets[number[image["name"]]] = np.bincount(np.asarray(image["target"], dtype=int).ravel(), minlength=classes)
    found = Detections(
        names=names,
        image=np.concatenate([np.full(len(image["confidence"]), number[image["name"]]) for image in images]),
        confidence=np.concatenate([image["confidence"] for image in images]).astype(np.float64),
        label=np.concatenate([image["label"] for image in images]).astype(int),
        correct=np.concatenate([image["correct"] for image in images]).astype(bool),
        targets=targets,
    )
    # The same arithmetic as below has to give the value that Ultralytics reports.
    reported, ours = float(metrics.box.map50), map50(found, np.ones(len(names)))
    if abs(reported - ours) > 1e-6:
        raise RuntimeError(f"mAP@0.5 from the kept detections is {ours:.6f}, but Ultralytics reports {reported:.6f}.")
    return found


def average_precision(correct: np.ndarray, times: np.ndarray, targets: float) -> float:
    """Return the AP of one class, read at 101 recall values as Ultralytics does.

    correct: for each detection of the class, in descending order of confidence, whether it is right.
    times: how often each detection counts, which is how often its image was drawn.
    targets: number of labelled objects of the class, counted with the same weights.
    """
    drawn = times > 0
    correct, times = correct[drawn], times[drawn]
    hits = np.cumsum(correct * times)
    recall, precision = hits / targets, hits / np.cumsum(times)
    # The precision at a recall is the best precision at this recall or a higher one.
    envelope = np.concatenate(([1.0], precision, [0.0, 0.0]))
    np.maximum.accumulate(envelope[::-1], out=envelope[::-1])
    # For each recall value the first detection that reaches it. Past the highest recall the precision is 0.
    return float(envelope[1 + np.searchsorted(recall, RECALL_POINTS)].mean())


def map50(found: Detections, times: np.ndarray) -> float:
    """Return the mAP@0.5 if image i counts times[i] times. Classes without a labelled object are left out."""
    return float(np.mean(_class_values(_by_class(found), found.targets, times)))


def bootstrap(found: Detections, times: np.ndarray, source: str | None = None) -> tuple[float, np.ndarray]:
    """Return the mAP@0.5 of the split and its value in every resample.

    times: the result of `resamples`, one row for each resample.
    source: count only the images of this source, for example "visdrone". None counts all images.
    """
    counted = np.ones(len(found.names)) if source is None else (found.sources() == source).astype(float)
    classes = _by_class(found)
    value = float(np.mean(_class_values(classes, found.targets, counted)))
    values = [float(np.mean(_class_values(classes, found.targets, row * counted))) for row in times]
    return value, np.array(values)


def _by_class(found: Detections) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Return for each class its number, and the image and the correctness of its detections in descending order of confidence."""
    classes = []
    for number in range(found.targets.shape[1]):
        chosen = np.flatnonzero(found.label == number)
        chosen = chosen[np.argsort(-found.confidence[chosen], kind="stable")]
        classes.append((number, found.image[chosen], found.correct[chosen]))
    return classes


def _class_values(classes: list, targets: np.ndarray, times: np.ndarray) -> list[float]:
    """Return the AP of every class that has a labelled object, with image i counted times[i] times."""
    objects = times @ targets
    return [average_precision(correct, times[image], objects[number]) for number, image, correct in classes if objects[number] > 0]


def resamples(names: list[str], count: int, seed: int) -> np.ndarray:
    """Return how often each image is drawn in each resample, as an array with `count` rows.

    A resample draws, within each source, as many images as the source has, with replacement.
    The result depends only on the names, the count and the seed.
    """
    generator = np.random.default_rng(seed)
    sources = np.array([name.split("_", 1)[0] for name in names])
    times = np.zeros((count, len(names)), dtype=np.int64)
    for source in np.unique(sources):
        members = np.flatnonzero(sources == source)
        for row in range(count):
            drawn = generator.integers(0, len(members), size=len(members))
            times[row, members] = np.bincount(drawn, minlength=len(members))
    return times


def interval(values: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Return the limits between which the middle `level` of the values lies (percentile interval)."""
    low, high = np.quantile(values, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)


def write_results(path: Path, results: dict) -> Path:
    """Write the result file of the intervals.

    It holds a thousand values for each model, head and part. A list of
    numbers is therefore written on one line and not with one number on each.
    """
    text = json.dumps(results, indent=1, ensure_ascii=False)
    text = re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda found: "[" + re.sub(r"\s+", " ", found.group(1)) + "]", text)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    return path


def settings_of(ws: Workspace) -> dict:
    """Return the settings of the intervals from configs/bench.yaml: split, number of resamples and seed."""
    config = load_config(ws)["intervals"]
    return {key: config[key] for key in ("split", "resamples", "seed")}


def load_results(ws: Workspace) -> dict:
    """Return the result file of the intervals: the one of this session, else the one of the repository, else a new one.

    The values do not depend on the machine, so a model that the repository
    already holds is not measured again. Delete results/bench/intervals.json
    in the clone to measure everything again.
    """
    for path in (ws.results / "bench" / "intervals.json", ws.repo / "results" / "bench" / "intervals.json"):
        results = read_json(path)
        if results:
            break
    else:
        results = {"settings": settings_of(ws), "models": {}}
    if results["settings"] != settings_of(ws):
        raise ValueError("The stored intervals were measured with other settings. Move the file away to measure again.")
    return results


def measure(name: str, data_yaml: Path, ws: Workspace, results: dict) -> dict | None:
    """Validate the run `name` through both heads, resample and store the values in `results["models"][name]`.

    For each head the record holds, for all images and for each source, the
    mAP@0.5 of the split and its value in every resample.

    Returns the record, or None if the weights of the run are not available.
    A run that `results` already holds is not measured again.
    """
    if name in results["models"]:
        return results["models"][name]
    weights = find_weights(name, ws)
    if weights is None:
        return None
    settings = results["settings"]
    record = {"measured": {"platform": ws.platform, "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": git_commit(ws.repo)}}
    for head, options in HEADS.items():
        found = validate(weights, data_yaml, ws, settings["split"], imgsz=load_settings(ws)["imgsz"], **options)
        images = {"count": len(found.names), "sha256": hashlib.sha256("\n".join(found.names).encode()).hexdigest()}
        if results.setdefault("images", images) != images:
            raise ValueError(f"{name} was validated on other images than the models before it.")
        times = resamples(found.names, settings["resamples"], settings["seed"])
        record[head] = {}
        for part, source in (("all", None), *((source, source) for source in sorted(set(found.sources())))):
            value, values = bootstrap(found, times, source)
            record[head][part] = {"map50": round(value, 5), "resamples": [round(float(v), 4) for v in values]}
    results["models"][name] = record
    write_results(ws.results / "bench" / "intervals.json", results)
    return record


def compare(results: dict, first: str, second: str, head: str = "with_nms", part: str = "all") -> dict:
    """Compare two measured runs on the same resamples.

    Returns the two values, their difference (first minus second), the 95 %
    interval of the difference and the share of resamples in which the first
    run is ahead.
    """
    a, b = (results["models"][name][head][part] for name in (first, second))
    differences = np.array(a["resamples"]) - np.array(b["resamples"])
    low, high = interval(differences)
    return {
        "first": a["map50"],
        "second": b["map50"],
        "difference": round(a["map50"] - b["map50"], 5),
        "low": round(low, 4),
        "high": round(high, 4),
        "first_ahead": round(float(np.mean(differences > 0)), 3),
    }


def table(results: dict, pairs: list[tuple[str, str]], head: str = "with_nms", part: str = "all") -> str:
    """Return the comparisons of `pairs` as text, one line for each pair that was measured."""
    lines = [f"{'first':<32}{'second':<32}{'first':>8}{'second':>8}{'diff':>9}{'95 % interval':>20}{'ahead':>8}"]
    for first, second in pairs:
        if first in results["models"] and second in results["models"]:
            c = compare(results, first, second, head, part)
            between = f"{c['low']:+.3f} to {c['high']:+.3f}"
            lines.append(f"{first:<32}{second:<32}{c['first']:>8.3f}{c['second']:>8.3f}{c['difference']:>+9.3f}{between:>20}{c['first_ahead']:>8.1%}")
    return "\n".join(lines)

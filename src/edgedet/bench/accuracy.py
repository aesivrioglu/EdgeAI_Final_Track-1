"""Detection accuracy on one split, in total and per image source."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import torch
import yaml

from edgedet.utils.paths import Workspace

GROUPS = {"all": "", "visdrone": "visdrone_", "landing": "landing_"}
# The most crowded validation and test images hold 317 and 461 objects. With its
# default limit of 300 Ultralytics raises the limit to a value that depends on
# the images, so the limit is fixed here for every run.
MAX_DETECTIONS = 500


def evaluate(
    weights: Path, data_yaml: Path, ws: Workspace, split: str = "val", groups: Iterable[str] = tuple(GROUPS), **options
) -> dict[str, dict]:
    """Validate `weights` on all images of `split` and on each source alone.

    The landing-area images are close-up and the VisDrone images are crowded.
    One value over both hides which of them a compression step hurts.

    groups: the image sets to validate on. ("all",) leaves the two sources
        out and takes half the time.
    `options` go to Ultralytics, for example imgsz=960, or nms=False for the
    one-to-one head.
    """
    from ultralytics import YOLO

    results = {}
    for group in groups:
        prefix = GROUPS[group]
        subset = _write_subset(data_yaml, split, group, prefix, ws.runs / "subsets")
        if subset is None:
            continue
        metrics = YOLO(weights).val(
            data=str(subset),
            split="val",
            device=0 if torch.cuda.is_available() else "cpu",
            plots=False,
            project=str(ws.runs / "val"),
            name=f"{split}_{group}",
            exist_ok=True,
            **{"max_det": MAX_DETECTIONS, **options},
        )
        results[group] = _summary(metrics)
    return results


def both_heads(weights: Path, data_yaml: Path, ws: Workspace, split: str = "val", **options) -> dict[str, dict]:
    """Validate `weights` through both detection heads of YOLO26.

    with_nms: the one-to-many head, followed by non-maximum suppression.
    one_to_one: the head that gives one box per object and needs no suppression.
    """
    return {
        "with_nms": evaluate(weights, data_yaml, ws, split, **options),
        "one_to_one": evaluate(weights, data_yaml, ws, split, nms=False, **options),
    }


def table(accuracy: dict[str, dict], names: Iterable[str]) -> str:
    """Return the results of several runs as text, one line per run, head and image source.

    accuracy: {run: {head: result of `evaluate`}}.
    names: class names, one column of AP@0.5 each.
    """
    names = list(names)
    width = max(12, *(len(run) + 2 for run in accuracy)) if accuracy else 12
    lines = [f"{'run':<{width}}{'head':<15}{'images':<10}{'mAP50':>8}{'mAP50-95':>10}" + "".join(f"{n:>10}" for n in names)]
    for run, heads in accuracy.items():
        for head, groups in heads.items():
            for group, r in groups.items():
                classes = "".join(
                    f"{r['classes'][n]['ap50']:>10.3f}" if n in r["classes"] else f"{'-':>10}" for n in names
                )
                lines.append(f"{run:<{width}}{head:<15}{group:<10}{r['map50']:>8.3f}{r['map50_95']:>10.3f}{classes}")
    return "\n".join(lines)


def _write_subset(data_yaml: Path, split: str, group: str, prefix: str, folder: Path) -> Path | None:
    """Write a dataset file that lists only the images of one source. Return None if there are none."""
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    images = sorted((Path(data["path"]) / data[split]).glob(f"{prefix}*.jpg"))
    if not images:
        return None
    folder.mkdir(parents=True, exist_ok=True)
    listing = folder / f"{split}_{group}.txt"
    listing.write_text("".join(f"{path.as_posix()}\n" for path in images), encoding="utf-8", newline="\n")
    path = folder / f"{split}_{group}.yaml"
    path.write_text(yaml.safe_dump({"train": str(listing), "val": str(listing), "names": data["names"]}), "utf-8")
    return path


def _summary(metrics) -> dict:
    """Return the AP values, in total and per class. Classes without a labelled object are left out."""
    box = metrics.box
    return {
        "map50": round(float(box.map50), 5),
        "map50_95": round(float(box.map), 5),
        "precision": round(float(box.mp), 5),
        "recall": round(float(box.mr), 5),
        "classes": {
            metrics.names[int(c)]: {"ap50": round(float(box.ap50[i]), 5), "ap50_95": round(float(box.ap[i]), 5)}
            for i, c in enumerate(box.ap_class_index)
        },
    }

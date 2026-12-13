"""Detection accuracy on one split, in total and per image source."""

from __future__ import annotations

from pathlib import Path

import torch
import yaml

from edgedet.utils.paths import Workspace

GROUPS = {"all": "", "visdrone": "visdrone_", "landing": "landing_"}
# The most crowded validation and test images hold 317 and 461 objects. With its
# default limit of 300 Ultralytics raises the limit to a value that depends on
# the images, so the limit is fixed here for every run.
MAX_DETECTIONS = 500


def evaluate(weights: Path, data_yaml: Path, ws: Workspace, split: str = "val", **options) -> dict[str, dict]:
    """Validate `weights` on all images of `split` and on each source alone.

    The landing-area images are close-up and the VisDrone images are crowded.
    One value over both hides which of them a compression step hurts.

    `options` go to Ultralytics, for example imgsz=960, or nms=False for the
    one-to-one head.
    """
    from ultralytics import YOLO

    results = {}
    for group, prefix in GROUPS.items():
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

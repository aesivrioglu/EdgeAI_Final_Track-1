"""Build the four-class dataset from VisDrone and the landing-area set.

The result is a plain YOLO dataset:

    <data>/mission4/
        data.yaml
        images/{train,val,test}/visdrone_*.jpg and landing_*.jpg
        labels/{train,val,test}/*.txt

The prefix of a file name tells its source, so the evaluation can report both
sources separately.
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import yaml

from edgedet.data import landing, roboflow, visdrone
from edgedet.utils.paths import Workspace
from edgedet.utils.records import read_json, write_json

SPLITS = ("train", "val", "test")


def load_config(ws: Workspace) -> dict:
    """Read configs/dataset.yaml."""
    return yaml.safe_load((ws.repo / "configs" / "dataset.yaml").read_text(encoding="utf-8"))


def class_ids(config: dict) -> dict[str, int]:
    """Return the ID of each mission class, for example {"vehicle": 0, ...}."""
    return {name: int(i) for i, name in config["names"].items()}


def build(ws: Workspace, splits: tuple[str, ...] = SPLITS, rebuild: bool = False) -> Path:
    """Build the dataset and return the path of its data.yaml.

    A dataset that was built from the same config is reused. It is looked up in
    the data folder first and then in an archive written by `pack`.
    """
    config = load_config(ws)
    output = ws.data / config["name"]
    if not rebuild:
        if not (output / "build.json").is_file() and (archive := find_archive(ws, config["name"])):
            with zipfile.ZipFile(archive) as content:
                content.extractall(output)
        record = read_json(output / "build.json")
        if record.get("config") == _plain(config) and set(splits) <= set(record["splits"]):
            return _write_data_yaml(output, config, splits)

    shutil.rmtree(output, ignore_errors=True)
    ids = class_ids(config)
    counts = {"visdrone": {}, "landing": {}}

    for split in splits:
        source = visdrone.download(ws.data / "raw", split)
        counts["visdrone"][split] = visdrone.convert(source, output, split, config["visdrone"], ids)
        shutil.rmtree(source)  # its images have been moved

    export = roboflow.download(config["landing"]["project"], config["landing"]["version"], ws.data / "raw")
    counts["landing"] = landing.convert(export, output, config["landing"], ids)

    write_json(output / "build.json", {"config": _plain(config), "splits": list(splits), "counts": counts})
    return _write_data_yaml(output, config, splits)


def _write_data_yaml(output: Path, config: dict, splits: tuple[str, ...]) -> Path:
    """Write the dataset description for Ultralytics. It holds an absolute path, so it is written on each machine."""
    data = {"path": str(output), **{s: f"images/{s}" for s in splits}, "names": config["names"]}
    path = output / "data.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def pack(ws: Workspace, data_yaml: Path) -> Path:
    """Store the dataset as one zip file in the folder that outlives the session.

    The training notebooks unpack it in about a minute instead of downloading
    and converting everything again. JPEG files do not shrink, so they are
    stored without compression.
    """
    root = data_yaml.parent
    archive = ws.runs.parent / f"{root.name}.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as content:
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix != ".cache":
                content.write(path, path.relative_to(root))
    return archive


def find_archive(ws: Workspace, name: str) -> Path | None:
    """Return the archive of `pack` from this workspace or from an attached Kaggle notebook output."""
    candidates = [ws.runs.parent / f"{name}.zip", *roboflow.KAGGLE_INPUT.rglob(f"{name}.zip")]
    return next((path for path in candidates if path.is_file()), None)


def _plain(config: dict) -> dict:
    """Return the config as it looks after a round trip through JSON, where every key is a string."""
    if isinstance(config, dict):
        return {str(k): _plain(v) for k, v in config.items()}
    return config

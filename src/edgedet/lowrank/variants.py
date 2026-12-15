"""The factorized models of notebook 05, one for each energy threshold.

configs/svd.yaml names the model that is factorized and the thresholds, for
example 0.99, 0.95 and 0.90. Each threshold gives one variant and one training
run, named after its start and its threshold in percent:

    yolo26s_p40 -> yolo26s_p40_svd99, yolo26s_p40_svd95, yolo26s_p40_svd90

Unlike the pruning stages the variants do not build on each other. All of them
start from the same model, so they can run in any order and in separate
sessions.

The files of a variant are kept in its run folder, runs/train/<name>/:

    start.pt             the factorized model before fine-tuning
    factorization.json   its size, the rank of every layer and its accuracy before fine-tuning
    weights/             the fine-tuned model
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from edgedet import stage, train
from edgedet.lowrank.factorize import factorize_model
from edgedet.utils.paths import Workspace
from edgedet.utils.records import read_json, write_json


@dataclass(frozen=True)
class Variant:
    """One factorized model.

    energy: share of the squared singular values that every layer keeps.
    name: name of the training run of this variant.
    start: name of the run whose weights are factorized.
    options: training options that differ from configs/train.yaml.
    """

    energy: float
    name: str
    start: str
    options: dict


def load_config(ws: Workspace) -> dict:
    """Read configs/svd.yaml."""
    return yaml.safe_load((ws.repo / "configs" / "svd.yaml").read_text(encoding="utf-8"))


def load_variants(ws: Workspace) -> list[Variant]:
    """Return the variants that configs/svd.yaml describes."""
    config = load_config(ws)
    options = {**config["options"], "dis": config["dis"]}
    start = config["start"]
    return [Variant(energy, f"{start}_svd{round(100 * energy)}", start, options) for energy in config["energies"]]


def factorize(variant: Variant, data_yaml: Path, ws: Workspace) -> dict:
    """Write start.pt and factorization.json of `variant` and return the content of factorization.json.

    Nothing is done if both files exist.
    """
    from ultralytics import YOLO

    train.restore(variant.name, ws)
    record_path = ws.runs / "train" / variant.name / "factorization.json"
    if stage.start_weights(variant.name, ws).is_file() and record_path.is_file():
        return read_json(record_path)

    config = load_config(ws)
    model = YOLO(train.finished_weights(variant.start, ws))
    record = factorize_model(model.model, variant.energy, config["round_to"], config["min_saving"])
    record.update(stage.save_start(model, variant.name, data_yaml, ws, config["calibration_images"]))
    write_json(record_path, record)
    return record


def fine_tune(variant: Variant, data_yaml: Path, ws: Workspace, deadline: float | None = None) -> dict:
    """Train the factorized model of `variant` and return the record of the run (see edgedet.train.train)."""
    parameters = read_json(ws.runs / "train" / variant.name / "factorization.json")["after"]["parameters"]
    teacher = load_config(ws)["teacher"]
    return stage.fine_tune(variant.name, variant.options, teacher, parameters, data_yaml, ws, deadline)


def summary(variants: list[Variant], ws: Workspace) -> dict:
    """Collect factorization.json of every variant that has one and write results/svd/<platform>_variants.json."""
    records = {}
    for variant in variants:
        record = read_json(ws.runs / "train" / variant.name / "factorization.json")
        if record:
            records[variant.name] = {"start": variant.start, **record}
    write_json(ws.results / "svd" / f"{ws.platform}_variants.json", records)
    return records

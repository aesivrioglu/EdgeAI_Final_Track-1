"""Prune in steps, with a fine-tuning after every step (notebook 04).

configs/prune.yaml lists the levels, for example 10, 20, ..., 60 percent of the
channels. Every level is one stage and one training run:

    yolo26s_kd -> yolo26s_p10 -> yolo26s_p20 -> ... -> yolo26s_p60

A stage takes the fine-tuned weights of the stage before it, removes the next
share of channels, measures the batch-normalization statistics again and
fine-tunes with the distillation loss of notebook 03.

Why in steps: on the COCO weights of YOLO26s, removing 20 % of the channels at
once left an mAP@0.5 of 0.033 before fine-tuning, and removing 10 % left 0.304
(coco128, 14 Dec 2026). After a small step the model is damaged but still
trained. The fine-tuning can be short, and the next channels are chosen on
weights that have adapted to the loss of the earlier ones.

The files of a stage are kept in its run folder, runs/train/<name>/:

    start.pt       the pruned model before fine-tuning
    pruning.json   its size and its accuracy before fine-tuning
    weights/       the fine-tuned model

A stage that has these files is not repeated, so the chain can be continued in
a new session.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml

from edgedet import train
from edgedet.bench.accuracy import evaluate
from edgedet.prune.batchnorm import calibration_batches, recalibrate_batchnorm
from edgedet.prune.channels import prune_step
from edgedet.utils.paths import Workspace
from edgedet.utils.records import read_json, write_json


@dataclass(frozen=True)
class Stage:
    """One level of the chain.

    index: position in the list of levels, starting at 0.
    level: percent of the original channels that are removed after this stage.
    name: name of the training run of this stage.
    before: name of the run whose weights this stage prunes.
    reported: True for the levels that enter the tables of the paper. They are trained longer.
    options: training options that differ from configs/train.yaml.
    """

    index: int
    level: int
    name: str
    before: str
    reported: bool
    options: dict


def load_config(ws: Workspace) -> dict:
    """Read configs/prune.yaml."""
    return yaml.safe_load((ws.repo / "configs" / "prune.yaml").read_text(encoding="utf-8"))


def load_stages(ws: Workspace) -> list[Stage]:
    """Return the stages that configs/prune.yaml describes, in the order in which they run."""
    config = load_config(ws)
    stages, before = [], config["start"]
    for index, level in enumerate(config["levels"]):
        reported = level in config["reported"]
        length = config["finetune"]["reported" if reported else "between"]
        name = f"{config['name']}_p{level}"
        options = {**config["options"], **length, "dis": config["dis"]}
        stages.append(Stage(index, level, name, before, reported, options))
        before = name
    return stages


def prune(stage: Stage, data_yaml: Path, ws: Workspace) -> dict:
    """Write start.pt and pruning.json of `stage` and return the content of pruning.json.

    The steps are:
    1. remove the channels (edgedet.prune.channels.prune_step),
    2. measure the batch-normalization statistics again on training images,
    3. measure the accuracy on the validation split, to see what the step cost before any training.
    """
    from ultralytics import YOLO

    train.restore(stage.name, ws)
    folder = ws.runs / "train" / stage.name
    if (folder / "start.pt").is_file() and (folder / "pruning.json").is_file():
        return read_json(folder / "pruning.json")

    config = load_config(ws)
    imgsz = train.load_settings(ws)["imgsz"]
    levels = [level / 100 for level in config["levels"]]
    model = YOLO(train.finished_weights(config["start"], ws))
    trained = YOLO(train.finished_weights(stage.before, ws)).model if stage.index else None
    record = prune_step(model.model, trained, levels, stage.index, config["measure"], round_to=config["round_to"])

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    batches = calibration_batches(data_yaml, imgsz, config["calibration_images"])
    record["calibration_images"] = recalibrate_batchnorm(model.model.to(device), batches)
    model.model.cpu()

    folder.mkdir(parents=True, exist_ok=True)
    model.save(folder / "start.pt")
    record["accuracy_before_training"] = evaluate(folder / "start.pt", data_yaml, ws, imgsz=imgsz)
    write_json(folder / "pruning.json", record)
    return record


def fine_tune(stage: Stage, data_yaml: Path, ws: Workspace, deadline: float | None = None) -> dict:
    """Train the pruned model of `stage` and return the record of the run (see edgedet.train.train).

    The run can stop before `deadline` and continue in the next session, like every other run.
    """
    start = ws.runs / "train" / stage.name / "start.pt"
    run = train.Run(stage.name, str(start), stage.options, teacher=load_config(ws)["teacher"], keep_model=True)
    release_gpu_memory()
    record = train.train(run, data_yaml, ws, deadline)
    if record["finished"]:
        check_size(stage, ws)
    return record


def check_size(stage: Stage, ws: Workspace) -> None:
    """Stop if the trained model does not have the size of the pruned model.

    A training that builds a new model from the YAML description returns a
    model of the original size without an error (see edgedet.prune.trainer).
    The parameter count would show it.
    """
    from ultralytics import YOLO

    expected = read_json(ws.runs / "train" / stage.name / "pruning.json")["after"]["parameters"]
    found = sum(p.numel() for p in YOLO(train.best_weights(stage.name, ws)).model.parameters())
    if found != expected:
        raise RuntimeError(f"{stage.name} has {found} parameters after training, but the pruned model had {expected}.")


def summary(stages: list[Stage], ws: Workspace) -> dict:
    """Collect pruning.json of every stage that has one and write results/prune/<platform>_steps.json."""
    records = {}
    for stage in stages:
        record = read_json(ws.runs / "train" / stage.name / "pruning.json")
        if record:
            records[stage.name] = {"before": stage.before, "reported": stage.reported, **record}
    write_json(ws.results / "prune" / f"{ws.platform}_steps.json", records)
    return records


def release_gpu_memory() -> None:
    """Give back the GPU memory that this process holds.

    The statistics and the accuracy are measured in this process. A training
    on two GPUs runs in two other processes, and they need the memory.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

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

`control` trains one stage a second time without the teacher. The chain uses
the distillation loss in every fine-tuning, so only such a run shows what the
teacher adds.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

from edgedet import stage as shared
from edgedet import train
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

    Steps 2 and 3 are the same after a factorization (edgedet.stage.save_start).
    """
    from ultralytics import YOLO

    train.restore(stage.name, ws)
    record_path = ws.runs / "train" / stage.name / "pruning.json"
    if shared.start_weights(stage.name, ws).is_file() and record_path.is_file():
        return read_json(record_path)

    config = load_config(ws)
    levels = [level / 100 for level in config["levels"]]
    model = YOLO(train.finished_weights(config["start"], ws))
    trained = YOLO(train.finished_weights(stage.before, ws)).model if stage.index else None
    record = prune_step(model.model, trained, levels, stage.index, config["measure"], round_to=config["round_to"])
    record.update(shared.save_start(model, stage.name, data_yaml, ws, config["calibration_images"]))
    write_json(record_path, record)
    return record


def fine_tune(stage: Stage, data_yaml: Path, ws: Workspace, deadline: float | None = None) -> dict:
    """Train the pruned model of `stage` and return the record of the run (see edgedet.train.train).

    The run can stop before `deadline` and continue in the next session, like every other run.
    """
    parameters = read_json(ws.runs / "train" / stage.name / "pruning.json")["after"]["parameters"]
    teacher = load_config(ws)["teacher"]
    return shared.fine_tune(stage.name, stage.options, teacher, parameters, data_yaml, ws, deadline)


def control(data_yaml: Path, ws: Workspace, deadline: float | None = None) -> tuple[Stage, dict]:
    """Train one level again without the teacher. Return its stage and the record of the run.

    configs/prune.yaml names the level and the tag of the run under `control`.
    The run starts from start.pt of the stage with that level and has its
    options, so the two runs differ only in the teacher. The weight of the
    distillation loss is left out of the options, because there is no such loss.
    """
    config = load_config(ws)
    twin = next(stage for stage in load_stages(ws) if stage.level == config["control"]["level"])
    pruning = prune(twin, data_yaml, ws)  # start.pt of the stage: found in its run folder, or written again
    options = {key: value for key, value in twin.options.items() if key != "dis"}
    stage = replace(twin, name=f"{twin.name}_{config['control']['tag']}", options=options)

    start = shared.start_weights(stage.name, ws)
    if not start.is_file():
        start.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(shared.start_weights(twin.name, ws), start)
    record = shared.fine_tune(stage.name, stage.options, None, pruning["after"]["parameters"], data_yaml, ws, deadline)
    return stage, record


def summary(stages: list[Stage], ws: Workspace) -> dict:
    """Collect pruning.json of every stage that has one and write results/prune/<platform>_steps.json."""
    records = {}
    for stage in stages:
        record = read_json(ws.runs / "train" / stage.name / "pruning.json")
        if record:
            records[stage.name] = {"reported": stage.reported, **record}
    write_json(ws.results / "prune" / f"{ws.platform}_steps.json", records)
    return records

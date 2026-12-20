"""Train a detector in one or several sessions.

A Kaggle session ends after 12 hours and a Colab session can end at any time.
A run therefore keeps a checkpoint that can be continued, stops in time before
the session ends, and picks up at the next epoch when the same cell is run
again.

Ultralytics removes the optimizer state from last.pt when a training call
returns, also when it was stopped early. A copy named resume.pt is kept for
this reason.
"""

from __future__ import annotations

import csv
import shutil
import time
import urllib.error
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import yaml

from edgedet.utils.env import describe_machine
from edgedet.utils.fetch import fetch
from edgedet.utils.paths import Workspace
from edgedet.utils.records import read_json, write_json

KAGGLE_INPUT = Path("/kaggle/input")


@dataclass(frozen=True)
class Run:
    """One model to train.

    name: folder and file name of the run.
    weights: starting weights.
    options: arguments for Ultralytics that differ from configs/train.yaml.
    teacher: name of a finished run. Its best weights guide this run through
        knowledge distillation (see edgedet.kd). None trains without a teacher.
    keep_model: train the model object stored in `weights` as it is. Needed
        after pruning or factorization. Ultralytics otherwise builds a new
        model from the YAML description, which no longer fits (see
        edgedet.prune.trainer).
    """

    name: str
    weights: str
    options: dict = field(default_factory=dict)
    teacher: str | None = None
    keep_model: bool = False


@dataclass
class SessionLimit:
    """Stops the training after the epoch that is the last one to fit before `deadline`."""

    deadline: float
    reserve: float = 900.0  # seconds for the final validation and for saving the notebook output

    def __call__(self, trainer) -> None:
        if time.time() + 1.2 * (trainer.epoch_time or 0) + self.reserve > self.deadline:
            trainer.stop = True


def keep_resume_copy(trainer) -> None:
    """Copy last.pt while it still holds the optimizer state."""
    shutil.copyfile(trainer.last, trainer.wdir / "resume.pt")


def load_settings(ws: Workspace) -> dict:
    """Read the options that all runs share from configs/train.yaml."""
    return yaml.safe_load((ws.repo / "configs" / "train.yaml").read_text(encoding="utf-8"))


def train(run: Run, data_yaml: Path, ws: Workspace, deadline: float | None = None) -> dict:
    """Train `run` until it is finished or until `deadline` (a value of time.time()).

    Returns the record of the run, which is also written to
    results/train/<name>.json. Calling this again for a finished run does nothing.
    """
    from ultralytics import YOLO

    folder = ws.runs / "train" / run.name
    record_path = ws.results / "train" / f"{run.name}.json"
    restore(run.name, ws)

    options = {**load_settings(ws), **run.options}
    record = read_json(record_path) or {"run": asdict(run), "options": options, "sessions": []}
    if record.get("finished"):
        return record
    if record["options"] != options:
        raise ValueError(f"{run.name} was started with other options. Use a new name or delete {folder}.")

    # These arguments depend on the machine. They are given again in every
    # session and are not part of the record.
    gpus = torch.cuda.device_count()
    machine = {"device": list(range(gpus)) if gpus > 1 else (0 if gpus else "cpu")}
    if run.teacher:
        machine["distill_model"] = str(finished_weights(run.teacher, ws))
    if run.keep_model:
        from edgedet.prune.trainer import KeepModelTrainer

        machine["trainer"] = KeepModelTrainer

    checkpoint = folder / "weights" / "resume.pt"
    first_epoch = _epochs_done(folder) + 1
    start = time.time()
    if checkpoint.is_file():
        model = YOLO(shutil.copyfile(checkpoint, checkpoint.with_name("last.pt")))
        arguments = {"resume": True, **machine}
    else:
        model = YOLO(run.weights)
        arguments = {**options, **machine, "project": str(folder.parent), "name": run.name, "exist_ok": True}
    model.add_callback("on_model_save", keep_resume_copy)
    if deadline:
        model.add_callback("on_fit_epoch_end", SessionLimit(deadline))
    model.train(data=str(data_yaml), **arguments)

    done = _epochs_done(folder)
    record["sessions"].append(
        {
            "first_epoch": first_epoch,
            "last_epoch": done,
            "hours": round((time.time() - start) / 3600, 3),
            "machine": describe_machine(ws),
        }
    )
    record["epochs_done"] = done
    record["finished"] = done >= options["epochs"]
    record["curve"] = _read_curve(folder)
    if record["finished"]:
        checkpoint.unlink(missing_ok=True)
    write_json(record_path, record)
    return record


def best_weights(run_name: str, ws: Workspace) -> Path:
    """Return the weights with the best validation score of a run."""
    return ws.runs / "train" / run_name / "weights" / "best.pt"


def finished_weights(name: str, ws: Workspace) -> Path:
    """Return the best weights of the finished run `name`, which another run builds on.

    A distillation run needs the weights of its teacher, and a pruning stage
    needs the weights of the stage before it. They are taken from the run
    folder of this session or from an attached Kaggle notebook output. If
    neither holds them, the published weights of the run are downloaded, so a
    stage can be started without training the stages before it.
    """
    restore(name, ws)
    weights = best_weights(name, ws)
    if weights.is_file():
        return weights
    released = released_weights(name, ws)
    if released is None:
        raise FileNotFoundError(
            f"The run {name} has no weights at {weights}, and the release does not hold them. "
            "Train it with its notebook, or attach the notebook output that holds it."
        )
    print(f"{name}: not trained in this session, its published weights are used ({released})")
    return released


def released_weights(name: str, ws: Workspace) -> Path | None:
    """Return the published weights of the run `name`, downloaded if needed, or None if there are none.

    The address of the release is `release` in configs/bench.yaml.
    """
    release = yaml.safe_load((ws.repo / "configs" / "bench.yaml").read_text(encoding="utf-8")).get("release")
    if not release:
        return None
    try:
        return fetch(f"{release}/{name}.pt", ws.runs / "release" / f"{name}.pt")
    except urllib.error.HTTPError:  # the release has no file of this name
        return None


def restore(name: str, ws: Workspace) -> None:
    """Copy the run `name` from an attached Kaggle notebook output if this session does not hold it yet."""
    folder = ws.runs / "train" / name
    record_path = ws.results / "train" / f"{name}.json"
    if folder.is_dir() or not KAGGLE_INPUT.is_dir():
        return
    for old in KAGGLE_INPUT.rglob(f"runs/train/{name}"):
        shutil.copytree(old, folder)
        old_record = old.parents[2] / "results" / "train" / record_path.name
        if old_record.is_file():
            record_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(old_record, record_path)
        return


def _read_curve(folder: Path) -> list[dict[str, float]]:
    """Return results.csv as one dict per epoch."""
    path = folder / "results.csv"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as file:
        return [{k.strip(): float(v) for k, v in row.items()} for row in csv.DictReader(file)]


def _epochs_done(folder: Path) -> int:
    curve = _read_curve(folder)
    return int(curve[-1]["epoch"]) if curve else 0

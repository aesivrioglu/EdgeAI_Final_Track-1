"""What a compression stage does after it has changed the layers of a model.

Pruning and factorization both leave a model that its YAML description no
longer fits. From there the steps are the same:

1. measure the batch-normalization statistics again, on plain training images,
2. save the model as the start of a training run,
3. measure the accuracy before any training, to see what the change cost,
4. fine-tune with the distillation loss,
5. check that the trained model still has the changed layers.

`save_start` does 1 to 3, `fine_tune` does 4 and `check_size` does 5. The start weights are
kept in the run folder, runs/train/<name>/start.pt, next to the record that the
stage writes. A later session finds both there and does not repeat the stage.
"""

from __future__ import annotations

import gc
from pathlib import Path

import torch

from edgedet import train
from edgedet.bench.accuracy import evaluate
from edgedet.prune.batchnorm import calibration_batches, recalibrate_batchnorm
from edgedet.utils.paths import Workspace


def start_weights(name: str, ws: Workspace) -> Path:
    """Return the path of the changed model that the run `name` starts from."""
    return ws.runs / "train" / name / "start.pt"


def save_start(model, name: str, data_yaml: Path, ws: Workspace, calibration_images: int) -> dict:
    """Measure the statistics of `model` again, save it as the start of the run `name` and measure its accuracy.

    model: the Ultralytics `YOLO` object that holds the changed network.

    Returns the number of images used for the statistics and the accuracy on
    the validation split, through the head with NMS.
    """
    imgsz = train.load_settings(ws)["imgsz"]
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    batches = calibration_batches(data_yaml, imgsz, calibration_images)
    images = recalibrate_batchnorm(model.model.to(device), batches)
    model.model.cpu()

    path = start_weights(name, ws)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    return {"calibration_images": images, "accuracy_before_training": evaluate(path, data_yaml, ws, imgsz=imgsz)}


def fine_tune(
    name: str,
    options: dict,
    teacher: str | None,
    parameters: int,
    data_yaml: Path,
    ws: Workspace,
    deadline: float | None = None,
) -> dict:
    """Train the changed model of the run `name` with `teacher` and return the record of the run.

    teacher: name of the finished run that guides the training. None trains without a teacher.
    parameters: the parameter count of the changed model, for `check_size` after the last epoch.

    The run can stop before `deadline` and continue in the next session, like every other run.
    """
    run = train.Run(name, str(start_weights(name, ws)), options, teacher=teacher, keep_model=True)
    release_gpu_memory()
    record = train.train(run, data_yaml, ws, deadline)
    if record["finished"]:
        check_size(name, parameters, ws)
    return record


def check_size(name: str, parameters: int, ws: Workspace) -> None:
    """Stop if the trained model of the run `name` does not have `parameters` parameters.

    A training that builds a new model from the YAML description returns a
    model of the original size without an error (see edgedet.prune.trainer).
    The parameter count would show it.
    """
    from ultralytics import YOLO

    found = sum(p.numel() for p in YOLO(train.best_weights(name, ws)).model.parameters())
    if found != parameters:
        raise RuntimeError(f"{name} has {found} parameters after training, but its start model had {parameters}.")


def release_gpu_memory() -> None:
    """Give back the GPU memory that this process holds.

    The statistics and the accuracy are measured in this process. A training
    on two GPUs runs in two other processes, and they need the memory.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

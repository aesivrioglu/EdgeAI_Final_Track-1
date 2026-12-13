"""Measure how long one training epoch takes on this machine.

The numbers decide the input resolution and the model pair, so each run copies
the real training setup: mosaic stays on, the optimizer is the one Ultralytics
picks for long runs, and the images come from VisDrone. Validation after each
epoch is not included in the estimate.

Call `configure_ultralytics` before importing this module.
"""

from __future__ import annotations

import gc
import statistics
import time
import traceback
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import RANK

from edgedet.utils.env import GIB
from edgedet.utils.paths import Workspace
from edgedet.utils.records import read_json, write_json

VISDRONE_TRAIN_IMAGES = 6471


@dataclass(frozen=True)
class TimingCase:
    """One training setup to time. `batch` is the batch size per GPU."""

    model: str
    imgsz: int
    batch: int
    teacher: str | None = None
    gpus: int = 1

    @property
    def name(self) -> str:
        teacher = f"_kd-{self.teacher}" if self.teacher else ""
        return f"{self.model}{teacher}_{self.imgsz}px_b{self.batch}_gpu{self.gpus}"


def default_cases(gpus: int) -> list[TimingCase]:
    """Return the setups to compare on a GPU machine.

    The distillation cases matter most: the distillation loss is reused in
    every later fine-tuning stage, so most runs of the project cost this much.
    """
    single = [
        TimingCase("yolo26s", 640, 16),
        TimingCase("yolo26m", 640, 16),
        TimingCase("yolo26s", 960, 8),
        TimingCase("yolo26m", 960, 8),
        TimingCase("yolo26s", 640, 16, teacher="yolo26m"),
        TimingCase("yolo26s", 960, 8, teacher="yolo26m"),
    ]
    if gpus < 2:
        return single
    # With two GPUs, also time two single-GPU cases. They show whether one run on
    # both GPUs is faster than two separate runs side by side.
    return [replace(case, gpus=gpus) for case in single] + [single[4], single[5]]


class TimingTrainer(DetectionTrainer):
    """Detection trainer that runs one short epoch without validation or checkpoints."""

    def validate(self):
        return {}, 0.0

    def save_model(self):
        return False

    def final_eval(self):
        pass


class BatchClock:
    """Trainer callbacks that split each batch into data loading and computation."""

    def __init__(self, output: Path, skip: int):
        self.output = output
        self.skip = skip
        self.wait: list[float] = []
        self.step: list[float] = []
        self.mark = 0.0

    def epoch_start(self, trainer) -> None:
        # Ultralytics restarts the epoch with a smaller batch after an out-of-memory
        # error, so earlier measurements are dropped here.
        self.wait, self.step = [], []
        self.mark = time.perf_counter()

    def batch_start(self, trainer) -> None:
        now = time.perf_counter()
        self.wait.append(now - self.mark)
        self.mark = now

    def batch_end(self, trainer) -> None:
        if trainer.device.type == "cuda":
            torch.cuda.synchronize()
        now = time.perf_counter()
        self.step.append(now - self.mark)
        self.mark = now

    def epoch_end(self, trainer) -> None:
        if RANK not in {-1, 0}:
            return
        result = summarize(self.wait, self.step, self.skip, trainer.batch_size)
        if trainer.device.type == "cuda":
            result["peak_vram_gib"] = round(torch.cuda.max_memory_reserved() / GIB, 2)
        write_json(self.output, result)


def summarize(wait: list[float], step: list[float], skip: int, batch: int) -> dict[str, float]:
    """Turn per-batch times in seconds into throughput numbers.

    The first `skip` batches are left out because they include GPU warm-up and
    the start of the data loader workers. `batch` is the total over all GPUs.

    The throughput comes from the total time and not from the medians. The
    optimizer runs only once every few batches, and the orthogonalization step
    of MuSGD is slow, so a median batch would hide its cost.
    """
    wait, step = wait[skip:], step[skip:]
    total = sum(wait) + sum(step)
    return {
        "batch_total": batch,
        "measured_batches": len(step),
        "median_step_ms": round(1000 * statistics.median(step), 1),
        "median_wait_ms": round(1000 * statistics.median(wait), 1),
        "wait_share": round(sum(wait) / total, 3),
        "images_per_second": round(batch * len(step) / total, 2),
    }


def time_case(
    case: TimingCase,
    ws: Workspace,
    data: str = "VisDrone.yaml",
    measured: int = 100,
    skip: int = 20,
    train_images: int = VISDRONE_TRAIN_IMAGES,
) -> dict[str, object]:
    """Train `case` for `skip + measured` batches and return its timing summary."""
    batch = case.batch * case.gpus
    output = ws.runs / "timing" / f"{case.name}.json"
    output.unlink(missing_ok=True)
    clock = BatchClock(output, skip)

    if not torch.cuda.is_available():
        device = "cpu"
    else:
        device = ",".join(str(index) for index in range(case.gpus))

    trainer = TimingTrainer(
        overrides={
            "model": str(ws.weights / f"{case.model}.pt"),
            "distill_model": str(ws.weights / f"{case.teacher}.pt") if case.teacher else None,
            "data": data,
            "imgsz": case.imgsz,
            "batch": batch,
            "fraction": (skip + measured) * batch,  # an integer above 1 is an image count
            "epochs": 1,
            "close_mosaic": 0,  # the default would switch mosaic off in the last 10 epochs
            "optimizer": "MuSGD",  # what optimizer=auto picks above 10,000 iterations
            "device": device,
            "plots": False,
            "project": str(ws.runs / "timing"),
            "name": case.name,
            "exist_ok": True,
        }
    )
    trainer.add_callback("on_train_epoch_start", clock.epoch_start)
    trainer.add_callback("on_train_batch_start", clock.batch_start)
    trainer.add_callback("on_train_batch_end", clock.batch_end)
    trainer.add_callback("on_train_epoch_end", clock.epoch_end)
    trainer.train()  # with several GPUs this starts worker processes that write `output`

    result = read_json(output)
    epoch_minutes = train_images / result["images_per_second"] / 60
    return {**asdict(case), **result, "epoch_minutes": round(epoch_minutes, 2)}


def run_timings(cases: list[TimingCase], record_path: Path, ws: Workspace, **options) -> dict[str, dict]:
    """Time every case and store the results under "timing" in the record at `record_path`.

    The record is saved after each case and finished cases are skipped, so the
    function can be called again after a lost session. A case that fails is
    stored with its error, tried again on the next call, and does not stop the others.
    """
    record = read_json(record_path)
    timing = record.setdefault("timing", {})
    for case in cases:
        if "error" not in timing.get(case.name, {"error": "not measured yet"}):
            print(f"{case.name}: already measured")
            continue
        try:
            timing[case.name] = time_case(case, ws, **options)
        except Exception as error:
            traceback.print_exc()
            timing[case.name] = {**asdict(case), "error": f"{type(error).__name__}: {error}"}
        write_json(record_path, record)
        gc.collect()
        torch.cuda.empty_cache()
    return timing

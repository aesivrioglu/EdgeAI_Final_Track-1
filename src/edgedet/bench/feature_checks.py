"""Short runs that show which Ultralytics features work on this machine.

The project depends on the built-in distillation, the built-in INT8 QAT, the
two detection heads of YOLO26 and the TensorRT export. Each check uses coco8,
a dataset of eight images, so the accuracy values mean nothing here.

Call `configure_ultralytics` before importing this module.
"""

from __future__ import annotations

import csv
import time
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import onnx
import torch
from ultralytics import YOLO
from ultralytics.nn.modules.block import SPPF
from ultralytics.utils.torch_utils import is_qat

from edgedet.utils.paths import Workspace

DATA = "coco8.yaml"


def attempt(check: Callable[..., dict], *args, **kwargs) -> dict[str, object]:
    """Run one check. A crash is recorded as an error so that the other checks still run."""
    start = time.perf_counter()
    try:
        result = {"ok": True, **check(*args, **kwargs)}
    except Exception as error:
        traceback.print_exc()
        result = {"ok": False, "error": f"{type(error).__name__}: {error}"}
    result["seconds"] = round(time.perf_counter() - start, 1)
    return result


def _train_options(ws: Workspace, name: str, imgsz: int) -> dict[str, object]:
    return {
        "data": DATA,
        "epochs": 1,
        "imgsz": imgsz,
        "batch": 2,
        "device": 0 if torch.cuda.is_available() else "cpu",
        "plots": False,
        "project": str(ws.runs / "checks"),
        "name": name,
        "exist_ok": True,
    }


def _last_row(results_csv: Path) -> dict[str, str]:
    with results_csv.open(encoding="utf-8") as file:
        return {key.strip(): value.strip() for key, value in list(csv.DictReader(file))[-1].items()}


def check_distillation(ws: Workspace, imgsz: int = 320) -> dict[str, object]:
    """Train YOLO26n for one epoch with YOLO26s as the teacher and report the distillation loss."""
    student = YOLO(ws.weights / "yolo26n.pt")
    student.train(distill_model=str(ws.weights / "yolo26s.pt"), **_train_options(ws, "distillation", imgsz))
    row = _last_row(Path(student.trainer.save_dir) / "results.csv")
    loss = float(row["train/dis_loss"])
    if not loss > 0:
        raise RuntimeError(f"distillation loss is {loss}, expected a positive value")
    return {"distillation_loss": loss}


@contextmanager
def _same_pooling_on_cpu() -> Iterator[None]:
    """Make SPPF call its max-pooling module on a CPU, as it does on a GPU.

    On a CPU, Ultralytics replaces that module with a faster function. ModelOpt
    then never calibrates the quantizer in front of it, and the ONNX export
    stops with "Quantizer has not been calibrated".
    """
    before = SPPF.export
    SPPF.export = True
    try:
        yield
    finally:
        SPPF.export = before


def check_qat(ws: Workspace, imgsz: int = 320) -> dict[str, object]:
    """Train YOLO26n for one epoch with INT8 fake quantization and export it to ONNX."""
    model = YOLO(ws.weights / "yolo26n.pt")
    with _same_pooling_on_cpu():
        model.train(quantize=8, **_train_options(ws, "qat", imgsz))
    if not is_qat(model.model):
        raise RuntimeError("the trained model carries no fake-quantization modules")
    graph = onnx.load(model.export(format="onnx", imgsz=imgsz)).graph
    operators = [node.op_type for node in graph.node]
    return {
        "quantize_nodes": operators.count("QuantizeLinear"),
        "dequantize_nodes": operators.count("DequantizeLinear"),
        "conv_nodes": operators.count("Conv"),
    }


def check_heads(ws: Workspace, imgsz: int = 320) -> dict[str, object]:
    """Validate YOLO26n through both heads and report which one runs by default.

    `nms=None` is the default setting. `nms=False` asks for the one-to-one head,
    which needs no NMS. Each call loads the model again because validation
    removes the unused head.
    """
    result = {}
    for label, nms in (("default", None), ("nms_free", False)):
        model = YOLO(ws.weights / "yolo26n.pt")
        validators = []
        model.add_callback("on_val_start", validators.append)
        metrics = model.val(
            data=DATA,
            imgsz=imgsz,
            batch=2,
            nms=nms,
            plots=False,
            device=0 if torch.cuda.is_available() else "cpu",
            project=str(ws.runs / "checks"),
            name=f"head_{label}",
            exist_ok=True,
        )
        result[label] = {
            "head": "one-to-one" if validators[-1].end2end else "one-to-many",
            "map50": round(float(metrics.box.map50), 4),
        }
    return result


def check_tensorrt(ws: Workspace, imgsz: int = 640) -> dict[str, object]:
    """Export YOLO26n to a TensorRT FP16 engine and run it once. Needs an NVIDIA GPU.

    Ultralytics installs the TensorRT package that fits the CUDA version if it is missing.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device")
    engine = YOLO(ws.weights / "yolo26n.pt").export(format="engine", imgsz=imgsz, quantize=16, device=0)
    import tensorrt

    blank = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    YOLO(engine, task="detect").predict(blank, imgsz=imgsz, device=0, verbose=False)
    return {"tensorrt": tensorrt.__version__, "engine_mib": round(Path(engine).stat().st_size / 1024**2, 1)}

"""Export a trained model for the runtimes of the benchmark.

ONNX: the export of Ultralytics, on the CPU, with a fixed input shape. A model
with LSQ quantizers needs nothing extra. Its quantizers call the PyTorch
function that the export writes as QuantizeLinear and DequantizeLinear nodes
(Q/DQ), with the learned steps as their scales.

TensorRT: the engine is built from the ONNX file by the helper that Ultralytics
uses for its own exports. It covers the differences between the TensorRT
versions. FP16 is requested for a model without quantizers. A Q/DQ graph is
built as INT8, and TensorRT takes the ranges from the graph, so no calibration
images are needed.
"""

from __future__ import annotations

import ast
import shutil
from pathlib import Path

from edgedet.quant.model import quantized_layers


def export_onnx(weights: Path, target: Path, imgsz: int, batch: int, one_to_one: bool) -> Path:
    """Write the model in `weights` to the ONNX file `target` and return `target`.

    one_to_one: True exports the head that needs no non-maximum suppression.
        The file then gives the final boxes. False exports the other head, and
        the suppression has to follow outside the file.

    Nothing is done if `target` exists.
    """
    from ultralytics import YOLO

    if target.is_file():
        return target
    model = YOLO(weights)
    bits = {q.bits for layer in quantized_layers(model.model) for q in (layer.weight_quantizer, layer.input_quantizer)}
    if bits - {8}:
        raise ValueError(
            f"{weights} has quantizers with {sorted(bits)} bits. Only 8-bit quantizers can be exported: "
            "the ONNX export of PyTorch writes 8-bit ranges, and the runtimes execute 8-bit codes."
        )
    written = model.export(format="onnx", imgsz=imgsz, batch=batch, nms=False if one_to_one else None, device="cpu")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(written, target)
    return target


def count_qdq(onnx_file: Path) -> int:
    """Return the number of QuantizeLinear nodes in an ONNX file. Zero means a floating-point model."""
    import onnx

    graph = onnx.load(str(onnx_file), load_external_data=False).graph
    return sum(node.op_type == "QuantizeLinear" for node in graph.node)


def read_metadata(onnx_file: Path) -> dict:
    """Return the description that the Ultralytics export stored in an ONNX file: class names, image size, head.

    The file holds every value as text. The values that are lists or dicts are
    turned back into Python objects, as Ultralytics does when it loads a model.
    """
    from ultralytics.nn.backends.base import BaseBackend

    metadata = BaseBackend.read_metadata(onnx_file)
    for key, value in metadata.items():
        if key in {"stride", "batch", "channels"}:
            metadata[key] = int(value)
        elif key in {"imgsz", "names", "args", "end2end"}:
            metadata[key] = ast.literal_eval(value)
    return metadata


def build_engine(onnx_file: Path, target: Path, imgsz: int, batch: int) -> Path:
    """Build a TensorRT engine from `onnx_file`, write it to `target` and return `target`.

    The precision follows the file: INT8 for a Q/DQ graph, FP16 otherwise. The
    engine carries the metadata of the ONNX file, so Ultralytics can validate
    it like any other exported model. Needs a GPU. Nothing is done if `target`
    exists.
    """
    from ultralytics.utils.export.engine import onnx2engine

    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    unfinished = target.with_name(target.name + ".part")
    onnx2engine(
        str(onnx_file),
        unfinished,
        quantize=8 if count_qdq(onnx_file) else 16,
        shape=(batch, 3, imgsz, imgsz),
        metadata=read_metadata(onnx_file),
    )
    unfinished.replace(target)
    return target

"""The quantized models of notebook 06, one for each pair of bit widths.

configs/quant.yaml names the model that is quantized and the bit widths of the
weights and of the activations. Each pair gives one variant and one training
run, named after its start and its bit widths:

    yolo26s_p20_svd80 -> yolo26s_p20_svd80_w8a8, ..._w4a8, ..._w4a4

A pair can also carry a `tag` and its own training `options`. Such a variant
is trained with other settings than the shared ones, and the tag is added to
its name, for example yolo26s_p20_svd80_w8a8_lowlr.

A pair can name its own `start` as well. This quantizes another model with the
same code, for example the directly trained YOLO26n: yolo26n_w8a8_lowlr.

The variants do not build on each other, so they can run in any order and in
separate sessions.

The files of a variant are kept in its run folder, runs/train/<name>/:

    start.pt            the model with its quantizers, before fine-tuning
    quantization.json   the bit widths of every layer and the accuracy before fine-tuning
    weights/            the fine-tuned model
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import yaml

from edgedet import stage, train
from edgedet.prune.batchnorm import calibration_batches
from edgedet.quant.model import quantize_model
from edgedet.utils.paths import Workspace
from edgedet.utils.records import read_json, write_json


@dataclass(frozen=True)
class Variant:
    """One quantized model.

    weight_bits, activation_bits: bit widths of all layers but the first and
        the last ones (see edgedet.quant.model).
    name: name of the training run of this variant.
    start: name of the run whose weights are quantized.
    options: training options that differ from configs/train.yaml.
    """

    weight_bits: int
    activation_bits: int
    name: str
    start: str
    options: dict


def load_config(ws: Workspace) -> dict:
    """Read configs/quant.yaml."""
    return yaml.safe_load((ws.repo / "configs" / "quant.yaml").read_text(encoding="utf-8"))


def load_variants(ws: Workspace) -> list[Variant]:
    """Return the variants that configs/quant.yaml describes.

    The options of a variant are the shared `options`, overwritten by the
    `options` of its own pair if it has any. A pair without a `start` of its
    own quantizes the shared `start`.
    """
    config = load_config(ws)
    variants = []
    for scheme in config["schemes"]:
        w, a = scheme["weights"], scheme["activations"]
        start = scheme.get("start", config["start"])
        name = f"{start}_w{w}a{a}"
        if scheme.get("tag"):
            name += f"_{scheme['tag']}"
        options = {**config["options"], **scheme.get("options", {}), "dis": config["dis"]}
        variants.append(Variant(w, a, name, start, options))
    names = [variant.name for variant in variants]
    if len(set(names)) != len(names):
        raise ValueError(f"configs/quant.yaml gives two variants the same name: {names}. Give one of them a tag.")
    return variants


def prepare(variant: Variant, data_yaml: Path, ws: Workspace) -> dict:
    """Write start.pt and quantization.json of `variant` and return the content of quantization.json.

    The steps are:
    1. replace every convolution by a quantized one and set the first steps
       (edgedet.quant.model.quantize_model),
    2. measure the batch-normalization statistics again on training images,
    3. measure the accuracy on the validation split, to see what the
       quantization costs before any training.

    Steps 2 and 3 are the same as after pruning and factorization
    (edgedet.stage.save_start). Nothing is done if both files exist.
    """
    from ultralytics import YOLO

    train.restore(variant.name, ws)
    record_path = ws.runs / "train" / variant.name / "quantization.json"
    if stage.start_weights(variant.name, ws).is_file() and record_path.is_file():
        return read_json(record_path)

    config = load_config(ws)
    imgsz = train.load_settings(ws)["imgsz"]
    model = YOLO(train.finished_weights(variant.start, ws))
    model.model.float().to("cuda:0" if torch.cuda.is_available() else "cpu")
    batches = calibration_batches(data_yaml, imgsz, config["calibration_images"])
    record = quantize_model(model.model, variant.weight_bits, variant.activation_bits, batches)
    record["parameters"] = sum(p.numel() for p in model.model.parameters())
    record.update(stage.save_start(model, variant.name, data_yaml, ws, config["calibration_images"]))
    write_json(record_path, record)
    return record


def fine_tune(variant: Variant, data_yaml: Path, ws: Workspace, deadline: float | None = None) -> dict:
    """Train the quantized model of `variant` and return the record of the run (see edgedet.train.train).

    The weights and the steps of the quantizers are trained together, with the
    distillation loss of notebook 03.
    """
    parameters = read_json(ws.runs / "train" / variant.name / "quantization.json")["parameters"]
    teacher = load_config(ws)["teacher"]
    return stage.fine_tune(variant.name, variant.options, teacher, parameters, data_yaml, ws, deadline)


def summary(variants: list[Variant], ws: Workspace) -> dict:
    """Collect quantization.json of every variant that has one and write results/quant/<platform>_variants.json."""
    records = {}
    for variant in variants:
        record = read_json(ws.runs / "train" / variant.name / "quantization.json")
        if record:
            records[variant.name] = {"start": variant.start, **record}
    write_json(ws.results / "quant" / f"{ws.platform}_variants.json", records)
    return records

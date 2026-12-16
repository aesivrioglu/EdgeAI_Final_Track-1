"""The benchmark of notebook 07: every model of configs/bench.yaml in every runtime that can run it.

    model without quantizers   PyTorch FP32 and TensorRT FP16 on the GPU, ONNX Runtime FP32 on the CPU
    8-bit LSQ model            TensorRT INT8 on the GPU, ONNX Runtime INT8 on the CPU
    4-bit LSQ model            sizes only, no runtime executes its codes

Each measurement runs in a process of its own (edgedet.bench.measure) and is
written to results/bench/<platform>.json as soon as it is done. A measurement
that is in the file is not repeated, so the notebook can be run again after an
interrupted session.
"""

from __future__ import annotations

import subprocess
import sys
import urllib.error
from pathlib import Path

import torch
import yaml

from edgedet import train
from edgedet.bench import export, size
from edgedet.bench.latency import RUNTIMES
from edgedet.utils.env import describe_machine
from edgedet.utils.fetch import fetch
from edgedet.utils.paths import Workspace
from edgedet.utils.records import read_json, write_json


def load_config(ws: Workspace) -> dict:
    """Read configs/bench.yaml."""
    return yaml.safe_load((ws.repo / "configs" / "bench.yaml").read_text(encoding="utf-8"))


def find_weights(name: str, ws: Workspace) -> Path | None:
    """Return the best weights of the run `name`, or None if they are nowhere to be found.

    They are looked for in this order: the run folder of this session, an
    attached Kaggle notebook output, <name>.pt in the weights folder, and the
    release named in configs/bench.yaml.
    """
    train.restore(name, ws)
    best = train.best_weights(name, ws)
    if best.is_file():
        return best
    stored = ws.weights / f"{name}.pt"
    if stored.is_file() and has_our_classes(stored, ws):
        return stored
    release = load_config(ws).get("release")
    if release:
        try:
            return fetch(f"{release}/{name}.pt", ws.runs / "release" / f"{name}.pt")
        except urllib.error.HTTPError:
            return None
    return None


def has_our_classes(weights: Path, ws: Workspace) -> bool:
    """Return True if `weights` holds a model with the classes of this project.

    The weights folder is also where Ultralytics keeps the COCO weights that it
    downloads, and yolo26n.pt is the name of such a file and of a run. A COCO
    file must not be measured as if it were the trained run.
    """
    from ultralytics import YOLO

    names = yaml.safe_load((ws.repo / "configs" / "dataset.yaml").read_text(encoding="utf-8"))["names"]
    return dict(YOLO(weights).names) == names


def runtimes_for(sizes: dict) -> list[str]:
    """Return the runtimes that can run a model with the bit widths in `sizes` on this machine."""
    bits = set(sizes["weight_bits"]) | set(sizes["activation_bits"])
    if bits == {32}:
        names = ["pytorch_fp32", "tensorrt_fp16", "onnxruntime_fp32"]
    elif bits == {8}:
        names = ["tensorrt_int8", "onnxruntime_int8"]
    else:
        names = []
    return [name for name in names if RUNTIMES[name][0] == "cpu" or torch.cuda.is_available()]


def measure_in_new_process(runtime: str, file: Path, output: Path, config: dict) -> dict:
    """Start edgedet.bench.measure and return its record, or the end of its error text."""
    settings = config["gpu" if RUNTIMES[runtime][0] == "gpu" else "cpu"]
    command = [sys.executable, "-m", "edgedet.bench.measure", "--runtime", runtime, "--file", str(file)]
    command += ["--output", str(output), "--imgsz", str(config["imgsz"]), "--batch", str(config["batch"])]
    command += ["--head", config["head"], "--threads", str(config["threads"])]
    for key in ("warmup", "iterations", "seconds"):
        command += [f"--{key}", str(settings[key])]
    output.unlink(missing_ok=True)
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0 or not output.is_file():
        return {"runtime": runtime, "error": done.stderr.strip().splitlines()[-8:]}
    return read_json(output)


def benchmark(name: str, ws: Workspace, results: dict, folder: str = "bench") -> dict | None:
    """Measure the model of the run `name` and store its record in `results["models"][name]`.

    results: the content of the result file. Measurements that it already
        holds are kept, failed ones are tried again.
    folder: the folder of the result file below results/. Notebook 09 measures
        a few models again and keeps them apart from the benchmark.

    Returns the record, or None if the weights of the run are not available.
    """
    config = load_config(ws)
    weights = find_weights(name, ws)
    if weights is None:
        return None
    one_to_one = config["head"] == "one_to_one"
    files = ws.runs / "bench" / name
    record = results["models"].setdefault(name, {"runtimes": {}})
    record["size"] = size.describe(weights, config["imgsz"], one_to_one)

    onnx_file = files / f"{name}.onnx"
    for runtime in runtimes_for(record["size"]):
        if "error" not in record["runtimes"].get(runtime, {"error": None}):
            continue
        if RUNTIMES[runtime][1] == "weights":
            file = weights
        else:
            file = export.export_onnx(weights, onnx_file, config["imgsz"], config["batch"], one_to_one)
            record["size"]["onnx_megabytes"] = round(file.stat().st_size / size.MEGABYTE, 3)
        record["runtimes"][runtime] = measure_in_new_process(runtime, file, files / f"{runtime}.json", config)
        write_json(result_path(ws, folder), results)
    write_json(result_path(ws, folder), results)
    return record


def result_path(ws: Workspace, folder: str = "bench") -> Path:
    """Return the result file of this platform."""
    return ws.results / folder / f"{ws.platform}.json"


def load_results(ws: Workspace, folder: str = "bench") -> dict:
    """Return the result file of this platform, or a new one with the description of this machine."""
    config = load_config(ws)
    settings = {key: config[key] for key in ("imgsz", "batch", "head", "threads", "gpu", "cpu")}
    path = result_path(ws, folder)
    results = read_json(path) or {"machine": describe_machine(ws), "settings": settings, "models": {}}
    if results["settings"] != settings:
        raise ValueError(f"{path} was measured with other settings. Move it away to measure again.")
    return results


def table(results: dict) -> str:
    """Return the measurements as text, one line for each model and runtime."""
    header = f"{'model':<26}{'runtime':<18}{'median ms':>10}{'p95 ms':>9}{'img/s':>8}{'GPU MiB':>9}{'W':>7}{'J/img':>8}"
    # GPU MiB is the memory that the measurement added to the idle GPU.
    lines = [header]
    for name, record in results["models"].items():
        for runtime, r in record["runtimes"].items():
            if "error" in r:
                lines.append(f"{name:<26}{runtime:<18}  failed: {r['error'][-1] if r['error'] else 'no message'}")
                continue
            gpu = f"{r['gpu_memory_added_mib']:>9.0f}{r['gpu_watts']:>7.1f}{r['joules_per_image']:>8.3f}" if "gpu_watts" in r else ""
            latency = r["latency_ms"]
            lines.append(f"{name:<26}{runtime:<18}{latency['median']:>10.2f}{latency['p95']:>9.2f}{r['images_per_second']:>8.1f}{gpu}")
    return "\n".join(lines)


def size_table(results: dict) -> str:
    """Return the sizes of the measured models as text, one line for each model."""
    lines = [f"{'model':<26}{'parameters':>12}{'GFLOPs 640':>12}{'megabytes':>11}{'bits W/A':>10}"]
    for name, record in results["models"].items():
        s = record["size"]
        bits = f"{'/'.join(map(str, s['weight_bits']))} {'/'.join(map(str, s['activation_bits']))}"
        d = s["deployed"]
        lines.append(f"{name:<26}{d['parameters']:>12,}{d['gflops_640']:>12.2f}{d['megabytes']:>11.2f}{bits:>10}")
    return "\n".join(lines)

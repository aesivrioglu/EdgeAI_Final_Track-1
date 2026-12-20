"""The benchmark: sizes, the timed loop, the GPU readings and one measurement on the CPU."""

import dataclasses
import shutil
import time

import pytest
import torch
import yaml

from edgedet import train
from edgedet.bench import latency, run, size
from edgedet.quant.model import quantize_model

IMGSZ = 64


def test_summary_of_the_times():
    times = [0.010] * 19 + [0.030]
    summary = latency.summarize(times, batch=2)
    assert summary["calls"] == 20
    assert summary["latency_ms"] == {"median": 10.0, "p95": 10.0, "mean": 11.0, "min": 10.0}
    assert summary["images_per_second"] == pytest.approx(2 / 0.011, abs=0.01)
    assert latency.summarize([0.001 * i for i in range(1, 101)], batch=1)["latency_ms"]["p95"] == 95.0


def test_the_timed_loop_ends_after_enough_calls_and_enough_time():
    calls = []
    run_once = lambda: (calls.append(1), time.sleep(0.002))

    start = time.perf_counter()
    times = latency.time_calls(run_once, iterations=3, seconds=0.05)
    assert time.perf_counter() - start >= 0.05 and len(times) == len(calls) > 3  # the time decides
    assert all(t >= 0.002 for t in times)

    assert len(latency.time_calls(run_once, iterations=5, seconds=0.0)) == 5  # the number of calls decides


def test_the_gpu_meter_reads_in_the_background(monkeypatch):
    """Without a GPU the driver library is replaced by one that counts its calls."""
    import pynvml

    readings = iter(range(1, 10_000))
    monkeypatch.setattr(pynvml, "nvmlInit", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetHandleByIndex", lambda index: index)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetPowerUsage", lambda handle: 1000 * next(readings))  # milliwatts
    used = type("Memory", (), {"used": 3 * latency.MEBIBYTE})
    monkeypatch.setattr(pynvml, "nvmlDeviceGetMemoryInfo", lambda handle: used)

    meter = latency.GpuMeter(interval=0.005)
    with meter:
        time.sleep(0.05)
    assert len(meter.watts) >= 3 and meter.watts == sorted(meter.watts) and set(meter.megabytes) == {3.0}
    count = len(meter.watts)
    time.sleep(0.02)
    assert len(meter.watts) == count  # the thread has stopped

    idle = meter.idle(0.03)
    assert idle["memory_mib"] == 3.0 and idle["watts"] > count


def test_the_sizes_of_a_model(tmp_path):
    from ultralytics import YOLO

    model = YOLO("yolo26n.yaml")
    model.save(tmp_path / "plain.pt")
    plain = size.describe(tmp_path / "plain.pt", IMGSZ, one_to_one=True)
    assert plain["weight_bits"] == plain["activation_bits"] == [32]
    trained, deployed = plain["as_trained"], plain["deployed"]
    assert deployed["parameters"] < trained["parameters"]  # one head, no batch normalization
    assert deployed["megabytes"] == pytest.approx(4 * deployed["parameters"] / 1e6, abs=1e-3)
    assert 0 < deployed[f"gflops_{IMGSZ}"] < deployed["gflops_640"] < trained["gflops"]
    with_nms = size.describe(tmp_path / "plain.pt", IMGSZ, one_to_one=False)["deployed"]
    assert with_nms["parameters"] == deployed["parameters"]  # both heads have the same layers

    quantize_model(model.model, 4, 8, [torch.rand(2, 3, IMGSZ, IMGSZ)])
    model.save(tmp_path / "quantized.pt")
    quantized = size.describe(tmp_path / "quantized.pt", IMGSZ, one_to_one=True)
    assert quantized["weight_bits"] == [4, 8] and quantized["activation_bits"] == [8]
    assert quantized["deployed"]["gflops_640"] == deployed["gflops_640"]
    assert quantized["deployed"]["megabytes"] < 0.3 * deployed["megabytes"]


def test_the_runtimes_follow_the_bit_widths(monkeypatch):
    plain = {"weight_bits": [32], "activation_bits": [32]}
    eight = {"weight_bits": [8], "activation_bits": [8]}
    four = {"weight_bits": [4, 8], "activation_bits": [8]}

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert run.runtimes_for(plain) == ["onnxruntime_fp32"]
    assert run.runtimes_for(eight) == ["onnxruntime_int8"]
    assert run.runtimes_for(four) == []

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert run.runtimes_for(plain) == ["pytorch_fp32", "tensorrt_fp16", "onnxruntime_fp32"]
    assert run.runtimes_for(eight) == ["tensorrt_int8", "onnxruntime_int8"]


def test_a_coco_file_in_the_weights_folder_is_not_taken_for_a_run(ws, tmp_path):
    """Ultralytics keeps downloaded COCO weights in the weights folder, under names that runs have too."""
    from ultralytics import YOLO

    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "bench.yaml").write_text(yaml.safe_dump({"release": None}))
    shutil.copyfile(ws.repo / "configs" / "dataset.yaml", tmp_path / "configs" / "dataset.yaml")
    ws = dataclasses.replace(ws, repo=tmp_path, runs=tmp_path / "runs", results=tmp_path / "results")
    ws.weights.mkdir(parents=True)

    model = YOLO("yolo26n.yaml")
    model.save(ws.weights / "coco_like.pt")
    model.model.names = {0: "vehicle", 1: "human", 2: "uap", 3: "uai"}
    model.save(ws.weights / "ours.pt")
    assert run.find_weights("coco_like", ws) is None
    assert run.find_weights("ours", ws) == ws.weights / "ours.pt"
    assert run.find_weights("nothing", ws) is None


def test_a_model_is_exported_and_measured_on_the_cpu(ws, tmp_path, monkeypatch):
    """Two models through the whole benchmark, with ONNX Runtime as the only runtime of this machine."""
    from ultralytics import YOLO

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    configs = tmp_path / "configs"
    configs.mkdir()
    config = {
        "imgsz": IMGSZ,
        "batch": 1,
        "head": "one_to_one",
        "threads": 1,
        "gpu": {"warmup": 1, "iterations": 2, "seconds": 0},
        "cpu": {"warmup": 1, "iterations": 5, "seconds": 0},
        "release": None,
        "models": ["bench_plain", "bench_w8a8", "bench_w4a8", "bench_missing"],
    }
    (configs / "bench.yaml").write_text(yaml.safe_dump(config))
    ws = dataclasses.replace(ws, repo=tmp_path, runs=tmp_path / "runs", results=tmp_path / "results")

    for name, bits in (("bench_plain", None), ("bench_w8a8", 8), ("bench_w4a8", 4)):
        model = YOLO("yolo26n.yaml")
        if bits:
            quantize_model(model.model, bits, 8, [torch.rand(2, 3, IMGSZ, IMGSZ)])
        target = train.best_weights(name, ws)
        target.parent.mkdir(parents=True)
        model.save(target)

    results = run.load_results(ws)
    records = {name: run.benchmark(name, ws, results) for name in config["models"]}
    assert records["bench_missing"] is None and "bench_missing" not in results["models"]
    assert records["bench_w4a8"]["runtimes"] == {}  # sizes only
    assert records["bench_w4a8"]["size"]["deployed"]["megabytes"] < records["bench_w8a8"]["size"]["deployed"]["megabytes"]

    for name, runtime in (("bench_plain", "onnxruntime_fp32"), ("bench_w8a8", "onnxruntime_int8")):
        record = records[name]
        assert list(record["runtimes"]) == [runtime]
        measured = record["runtimes"][runtime]
        assert "error" not in measured, measured
        assert measured["calls"] == 5 and measured["threads"] == 1 and measured["imgsz"] == IMGSZ
        assert 0 < measured["latency_ms"]["min"] <= measured["latency_ms"]["median"] <= measured["latency_ms"]["p95"]
        assert measured["images_per_second"] > 0 and measured["process_memory_mib"] > 0
        assert record["size"]["onnx_megabytes"] == measured["file_megabytes"]

    # The file is complete, and a second run measures nothing again.
    stored = run.load_results(ws)
    assert stored["models"] == results["models"] and stored["machine"]["platform"] == ws.platform
    onnx_file = ws.runs / "bench" / "bench_plain" / "bench_plain.onnx"
    shutil.copyfile(onnx_file, onnx_file.with_suffix(".copy"))
    onnx_file.unlink()
    again = run.benchmark("bench_plain", ws, stored)
    assert again["runtimes"] == records["bench_plain"]["runtimes"] and not onnx_file.exists()

    text = run.table(stored)
    assert "bench_plain" in text and "onnxruntime_int8" in text
    assert "bench_w4a8" in run.size_table(stored)

    config["threads"] = 2
    (configs / "bench.yaml").write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="other settings"):
        run.load_results(ws)


def test_a_stage_takes_published_weights_if_the_session_has_none(ws, tmp_path, monkeypatch, capsys):
    """The download is replaced by a function that knows one published run."""
    import urllib.error

    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "bench.yaml").write_text(yaml.safe_dump({"release": "https://example.org/weights"}))
    ws = dataclasses.replace(ws, repo=tmp_path, runs=tmp_path / "runs", results=tmp_path / "results")
    asked = []

    def fetch(url, path):
        asked.append(url)
        if not url.endswith("/published.pt"):
            raise urllib.error.HTTPError(url, 404, "Not Found", None, None)
        return path

    monkeypatch.setattr(train, "fetch", fetch)
    assert train.finished_weights("published", ws) == ws.runs / "release" / "published.pt"
    assert asked == ["https://example.org/weights/published.pt"]
    assert "its published weights are used" in capsys.readouterr().out
    with pytest.raises(FileNotFoundError, match="the release does not hold them"):
        train.finished_weights("never_trained", ws)

    # Weights that this session has trained come first, without a look at the release.
    best = train.best_weights("published", ws)
    best.parent.mkdir(parents=True)
    best.write_bytes(b"weights")
    asked.clear()
    assert train.finished_weights("published", ws) == best and asked == []

    (tmp_path / "configs" / "bench.yaml").write_text(yaml.safe_dump({"release": None}))
    assert train.released_weights("published", ws) is None

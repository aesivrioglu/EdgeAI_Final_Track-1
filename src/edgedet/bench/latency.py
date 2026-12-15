"""Latency, throughput, memory and power of one model in one runtime.

A measurement has four parts:

1. `load` builds a function that runs the model once on a fixed random input
   and returns when the result is there.
2. A warm-up calls it a number of times. The first calls are slower, because
   memory is allocated and kernels are chosen.
3. The timed loop calls it again and again and records the time of every call.
4. On a GPU a second thread reads the power and the used memory from the
   driver (NVML). The memory peak covers the warm-up too, the power only the
   timed loop.

Only the model runs inside the timed call. Reading and resizing an image and
the non-maximum suppression are not part of it. Model tables for edge devices,
such as the Raspberry Pi table of Ultralytics, quote the same quantity.

The random input is fine for the time: a convolution takes as long for noise
as for a photograph. With the one-to-one head the model also has no step whose
time depends on the number of objects.
"""

from __future__ import annotations

import statistics
import threading
import time
from collections.abc import Callable
from pathlib import Path

import torch

MEBIBYTE = 1024**2
RUNTIMES = {
    # name: (device, kind of file that is run)
    "pytorch_fp32": ("gpu", "weights"),
    "tensorrt_fp16": ("gpu", "engine"),
    "tensorrt_int8": ("gpu", "engine"),
    "onnxruntime_fp32": ("cpu", "onnx"),
    "onnxruntime_int8": ("cpu", "onnx"),
}


class GpuMeter:
    """Read the power and the used memory of one GPU in the background.

    The values come from NVML, the library behind nvidia-smi. The memory is
    that of the whole device, so the process should be the only one on it. It
    includes the CUDA context of the process, a few hundred megabytes that
    every GPU program needs.
    """

    def __init__(self, index: int = 0, interval: float = 0.05):
        import pynvml

        pynvml.nvmlInit()
        self.nvml = pynvml
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        self.interval = interval
        self.watts: list[float] = []
        self.megabytes: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def read(self) -> tuple[float, float]:
        """Return the power in watts and the used memory in MiB at this moment."""
        watts = self.nvml.nvmlDeviceGetPowerUsage(self.handle) / 1000
        megabytes = self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used / MEBIBYTE
        return watts, megabytes

    def _loop(self) -> None:
        while not self._stop.is_set():
            watts, megabytes = self.read()
            self.watts.append(watts)
            self.megabytes.append(megabytes)
            self._stop.wait(self.interval)

    def __enter__(self) -> GpuMeter:
        self.watts, self.megabytes = [], []
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *error) -> None:
        self._stop.set()
        self._thread.join()

    def idle(self, seconds: float) -> dict:
        """Watch the GPU for `seconds` while nothing runs and return its mean power and its used memory."""
        with self:
            time.sleep(seconds)
        return {"watts": round(statistics.fmean(self.watts), 2), "memory_mib": round(max(self.megabytes), 1)}


def load(runtime: str, file: Path, imgsz: int, batch: int, one_to_one: bool, threads: int) -> Callable[[], None]:
    """Return a function that runs the model in `file` once and waits for the result.

    runtime: a key of RUNTIMES.
    file: the weights (.pt), the engine (.engine) or the ONNX file (.onnx) that the runtime needs.
    threads: number of CPU threads of ONNX Runtime.
    """
    shape = (batch, 3, imgsz, imgsz)
    if runtime == "pytorch_fp32":
        from ultralytics import YOLO

        from edgedet.bench.size import deployed

        model = deployed(YOLO(file).model, one_to_one).cuda()
        images = torch.rand(shape, device="cuda")

        def run() -> None:
            with torch.inference_mode():
                model(images)
            torch.cuda.synchronize()

    elif runtime.startswith("tensorrt"):
        from ultralytics.nn.backends.tensorrt import TensorRTBackend

        engine = TensorRTBackend(str(file), torch.device("cuda:0"))
        images = torch.rand(shape, device="cuda", dtype=torch.float16 if engine.fp16 else torch.float32)

        def run() -> None:
            engine.forward(images)
            torch.cuda.synchronize()

    elif runtime.startswith("onnxruntime"):
        import numpy as np
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        session = onnxruntime.InferenceSession(str(file), options, providers=["CPUExecutionProvider"])
        feed = {session.get_inputs()[0].name: np.random.default_rng(0).random(shape, dtype=np.float32)}

        def run() -> None:
            session.run(None, feed)

    else:
        raise ValueError(f"Unknown runtime {runtime}. Known: {', '.join(RUNTIMES)}.")
    return run


def time_calls(run: Callable[[], None], iterations: int, seconds: float) -> list[float]:
    """Call `run` again and again and return the seconds of every call.

    The loop ends when it has made `iterations` calls and has run for
    `seconds`, whichever comes later. A slow model on a CPU then still gives
    enough calls, and a fast model on a GPU runs long enough for the power
    readings.
    """
    times: list[float] = []
    start = time.perf_counter()
    while len(times) < iterations or time.perf_counter() - start < seconds:
        before = time.perf_counter()
        run()
        times.append(time.perf_counter() - before)
    return times


def summarize(times: list[float], batch: int) -> dict:
    """Return the median, the 95th percentile and the mean of `times` in milliseconds, and the images per second."""
    ordered = sorted(times)
    mean = statistics.fmean(ordered)
    return {
        "calls": len(ordered),
        "latency_ms": {
            "median": round(1000 * statistics.median(ordered), 3),
            "p95": round(1000 * ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))], 3),
            "mean": round(1000 * mean, 3),
            "min": round(1000 * ordered[0], 3),
        },
        "images_per_second": round(batch / mean, 2),
    }


def measure(
    runtime: str,
    file: Path,
    imgsz: int,
    batch: int = 1,
    one_to_one: bool = True,
    threads: int = 2,
    warmup: int = 50,
    iterations: int = 200,
    seconds: float = 10.0,
    idle_seconds: float = 3.0,
) -> dict:
    """Measure the model in `file` in `runtime` and return the record of the measurement.

    Call this in a process of its own (edgedet.bench.measure). The memory of an
    earlier model would otherwise count for this one.

    GPU runtimes add the peak of the used GPU memory, the mean power during the
    timed loop and the energy per image. The energy is the mean power times the
    mean time of a call, divided by the batch size. The power and the memory of
    the idle GPU, read before the model is loaded, are kept next to them.
    `gpu_memory_added_mib` is the peak minus the idle memory: what this model
    in this runtime needs, including the CUDA context of the process.

    CPU runtimes add the memory of the process. The Colab and Kaggle machines
    give no power reading for the CPU.
    """
    import psutil

    on_gpu = RUNTIMES[runtime][0] == "gpu"
    record = {"runtime": runtime, "file": Path(file).name, "imgsz": imgsz, "batch": batch, "one_to_one_head": one_to_one}
    meter = GpuMeter() if on_gpu else None
    if meter:
        record["gpu_idle"] = meter.idle(idle_seconds)
    else:
        record["threads"] = threads

    run = load(runtime, file, imgsz, batch, one_to_one, threads)
    if meter:
        with meter:
            for _ in range(warmup):
                run()
            first = len(meter.watts)  # the readings from here on belong to the timed loop
            times = time_calls(run, iterations, seconds)
        watts = statistics.fmean(meter.watts[first:] or meter.watts[-1:])
        record.update(summarize(times, batch))
        record["gpu_memory_peak_mib"] = round(max(meter.megabytes), 1)
        record["gpu_memory_added_mib"] = round(max(meter.megabytes) - record["gpu_idle"]["memory_mib"], 1)
        record["gpu_watts"] = round(watts, 2)
        record["joules_per_image"] = round(watts * statistics.fmean(times) / batch, 4)
        record["torch_memory_peak_mib"] = round(torch.cuda.max_memory_allocated() / MEBIBYTE, 1)
    else:
        for _ in range(warmup):
            run()
        record.update(summarize(time_calls(run, iterations, seconds), batch))
        record["process_memory_mib"] = round(psutil.Process().memory_info().rss / MEBIBYTE, 1)
    return record

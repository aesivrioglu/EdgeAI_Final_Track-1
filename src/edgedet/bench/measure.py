"""One measurement in a process of its own.

    python -m edgedet.bench.measure --runtime tensorrt_fp16 --file model.onnx --imgsz 960 --output record.json

edgedet.bench.run starts this module once for every model and runtime. A new
process starts with an empty GPU, so the memory peak belongs to this model
alone, and a runtime that fails cannot take the other measurements with it.

For a TensorRT runtime `--file` is the ONNX file. The engine is built here, in
the same process, and kept next to the ONNX file for the next run.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from edgedet.bench.latency import RUNTIMES, measure
from edgedet.utils.records import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runtime", required=True, choices=sorted(RUNTIMES))
    parser.add_argument("--file", required=True, type=Path, help="weights (.pt) for PyTorch, ONNX file otherwise")
    parser.add_argument("--output", required=True, type=Path, help="JSON file for the record")
    parser.add_argument("--imgsz", required=True, type=int)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--head", choices=("one_to_one", "with_nms"), default="one_to_one")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args()

    file, build_seconds = args.file, None
    if args.runtime.startswith("tensorrt"):
        from edgedet.bench.export import build_engine

        engine = file.with_name(f"{file.stem}_{args.runtime.split('_')[1]}.engine")
        start = time.time()
        built = not engine.is_file()
        file = build_engine(file, engine, args.imgsz, args.batch)
        build_seconds = round(time.time() - start, 1) if built else None

    record = measure(
        args.runtime,
        file,
        args.imgsz,
        args.batch,
        args.head == "one_to_one",
        args.threads,
        args.warmup,
        args.iterations,
        args.seconds,
    )
    record["file_megabytes"] = round(file.stat().st_size / 1e6, 3)
    if args.runtime.startswith("tensorrt"):
        import tensorrt

        # TensorRT is installed by the first build, after the machine was described.
        record["tensorrt_version"] = tensorrt.__version__
    if build_seconds is not None:
        record["engine_build_seconds"] = build_seconds
    write_json(args.output, record)


if __name__ == "__main__":
    main()

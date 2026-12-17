"""The tables of the paper.

Each function reads the results and returns one Table. A Table can be written
as Markdown for the notebook, as LaTeX for the paper and as CSV.

Unless a column says otherwise, an accuracy is the mAP@0.5 over all images of
the split with the NMS head. "1:1" marks the one-to-one head, which needs no
non-maximum suppression and is the head that the benchmark exports and times.
"""

from __future__ import annotations

from dataclasses import dataclass

from edgedet.bench.intervals import compare
from edgedet.report.results import CLASSES, Results

MISSING = "-"
RUNTIME_NAMES = {
    "pytorch_fp32": "PyTorch FP32",
    "tensorrt_fp16": "TensorRT FP16",
    "tensorrt_int8": "TensorRT INT8",
    "onnxruntime_fp32": "ONNX Runtime FP32",
    "onnxruntime_int8": "ONNX Runtime INT8",
}


@dataclass
class Table:
    """One table: a file name, a caption, the column titles and the rows as text."""

    name: str
    caption: str
    columns: list[str]
    rows: list[list[str]]

    def markdown(self) -> str:
        """Return the table for a notebook or a README. The first column is left-aligned, the others right-aligned."""
        lines = ["| " + " | ".join(self.columns) + " |", "|:---|" + "---:|" * (len(self.columns) - 1)]
        lines += ["| " + " | ".join(row) + " |" for row in self.rows]
        return "\n".join(lines)

    def latex(self) -> str:
        """Return the table as a LaTeX float. The document needs the package booktabs.

        The paper has two columns. A table with more than five columns is
        written as table*, which spans both of them.
        """
        float_name = "table*" if len(self.columns) > 5 else "table"
        lines = [
            rf"\begin{{{float_name}}}",
            r"\centering",
            rf"\caption{{{_latex(self.caption)}}}",
            rf"\label{{tab:{self.name}}}",
            rf"\begin{{tabular}}{{l{'r' * (len(self.columns) - 1)}}}",
            r"\toprule",
            " & ".join(_latex(title) for title in self.columns) + r" \\",
            r"\midrule",
            *(" & ".join(_latex(cell) for cell in row) + r" \\" for row in self.rows),
            r"\bottomrule",
            r"\end{tabular}",
            rf"\end{{{float_name}}}",
        ]
        return "\n".join(lines) + "\n"

    def csv(self) -> str:
        """Return the table as comma-separated text. A cell with a comma is put in quotes."""
        quote = lambda cell: f'"{cell}"' if "," in cell else cell  # noqa: E731
        return "".join(",".join(quote(cell) for cell in row) + "\n" for row in [self.columns, *self.rows])


def _latex(text: str) -> str:
    """Escape the characters that LaTeX reads as commands."""
    for character in "&%#_":
        text = text.replace(character, "\\" + character)
    return text


def score(value: float | None) -> str:
    """An accuracy with three decimals."""
    return MISSING if value is None else f"{value:.3f}"


def millions(count: int) -> str:
    return f"{count / 1e6:.2f}"


def label(run: str, config: dict) -> str:
    """Name of a run in a table. A step of the chain is named by what it adds."""
    for position, entry in enumerate(config["chain"]):
        if entry["run"] == run and position > 0:
            return entry["step"].replace("\n", " ")
    return config["labels"].get(run, run)


def accuracy(results: Results, config: dict, split: str) -> Table:
    """The main table: the chain and the models it is compared with, on one split."""
    rows = []
    for run in config["main_table"]:
        row = [label(run, config)]
        row += [score(results.value(run, split, key, head)) for head in ("with_nms", "one_to_one") for key in ("map50", "map50_95")]
        row += [score(results.class_ap(run, split, name)) for name in CLASSES]
        rows.append(row)
    columns = ["Model", "mAP@0.5", "mAP@0.5:0.95", "mAP@0.5 (1:1)", "mAP@0.5:0.95 (1:1)", "Vehicle", "Human", "UAP", "UAI"]
    caption = (
        f"Accuracy on the {split} split. Each row from + KD to + LSQ W8A8 adds one technique to the row above. "
        "1:1 is the one-to-one head. The class columns give the AP@0.5 with the NMS head."
    )
    return Table(f"accuracy_{split}", caption, columns, rows)


def sources(results: Results, config: dict, split: str) -> Table:
    """The same models on the two parts of a split: the VisDrone images and the landing-area images."""
    rows = []
    for run in config["main_table"]:
        cells = [score(results.value(run, split, "map50", head, part)) for part in ("visdrone", "landing") for head in ("with_nms", "one_to_one")]
        rows.append([label(run, config), *cells])
    columns = ["Model", "VisDrone", "VisDrone (1:1)", "Landing", "Landing (1:1)"]
    caption = (
        f"mAP@0.5 on the two image sources of the {split} split. The VisDrone part holds vehicles and people, "
        "the landing part all four classes."
    )
    return Table(f"sources_{split}", caption, columns, rows)


def pruning(results: Results, config: dict) -> Table:
    """The pruning-ratio ablation: every step of the chain, before and after its fine-tuning."""
    start = config["pruning_start"]
    first = next(iter(results.prune.values()))
    original = first["original"]
    rows = [["0 %", millions(original["parameters"]), f"{original['gflops']:.2f}", MISSING, MISSING,
             score(results.value(start, "val")), score(results.value(start, "test"))]]  # fmt: skip
    for run, step in results.prune.items():
        rows.append([
            f"{round(100 * step['level'])} %",
            millions(step["after"]["parameters"]),
            f"{step['after']['gflops']:.2f}",
            str(results.train[run]["epochs_done"]),
            score(step["accuracy_before_training"]["all"]["map50"]),
            score(results.value(run, "val")),
            score(results.value(run, "test")),
        ])  # fmt: skip
    columns = ["Channels removed", "Parameters (M)", "GFLOPs", "Epochs", "Val, after the step", "Val, fine-tuned", "Test, fine-tuned"]
    caption = (
        f"Channel pruning in steps of 10 % of the original channels. Start model: {config['labels'][start]}. "
        f"GFLOPs at {first['gflops_imgsz']} px. After the step: mAP@0.5 right after the channels were removed, "
        "with new batch-normalization statistics and before any training."
    )
    if any(results.value(run, "test") is None for run in results.prune):
        caption += " The test split was measured for the reported levels."
    return Table("pruning", caption, columns, rows)


def factorization(results: Results, config: dict) -> Table:
    """The SVD ablation: one row for each energy threshold."""
    first = next(iter(results.svd.values()))
    start = first["start"]
    before = first["before"]
    rows = [["none", MISSING, millions(before["parameters"]), f"{before['gflops']:.2f}", MISSING,
             score(results.value(start, "val")), score(results.value(start, "test"))]]  # fmt: skip
    for run, variant in results.svd.items():
        rows.append([
            f"{variant['energy']:.2f}",
            f"{variant['factorized_layers']} of {len(variant['layers'])}",
            millions(variant["after"]["parameters"]),
            f"{variant['after']['gflops']:.2f}",
            score(variant["accuracy_before_training"]["all"]["map50"]),
            score(results.value(run, "val")),
            score(results.value(run, "test")),
        ])  # fmt: skip
    columns = ["Energy kept", "Factorized layers", "Parameters (M)", "GFLOPs", "Val, after the step", "Val, fine-tuned", "Test, fine-tuned"]
    caption = (
        f"Low-rank factorization at {len(results.svd)} energy thresholds. Start model: {config['labels'][start]}. "
        f"GFLOPs at {first['gflops_imgsz']} px. "
        "After the step: mAP@0.5 right after the factorization, with new batch-normalization statistics and before any training."
    )
    return Table("factorization", caption, columns, rows)


def quantization(results: Results, config: dict) -> Table:
    """The bit-width ablation: every quantized variant below the model it starts from."""
    rows, shown = [], set()
    order = list(config["labels"])
    for run in sorted(results.quant, key=lambda name: (order.index(name) if name in order else len(order), name)):
        variant = results.quant[run]
        start = variant["start"]
        if start not in shown:
            shown.add(start)
            rows.append([config["labels"].get(start, start), "32 / 32", MISSING, MISSING, *_both_heads(results, start)])
        rows.append([
            config["labels"].get(run, run),
            f"{variant['weight_bits']} / {variant['activation_bits']}",
            f"{results.train[run]['options']['lr0']:g}",
            score(variant["accuracy_before_training"]["all"]["map50"]),
            *_both_heads(results, run),
        ])  # fmt: skip
    columns = ["Model", "Bits W / A", "lr0", "Val, after the step", "Val", "Val (1:1)", "Test", "Test (1:1)"]
    caption = (
        "LSQ quantization. A quantized model stands below the model it starts from. Bits of the weights and of the "
        "activations; the first convolution and the final prediction convolutions keep 8 bits. After the step: mAP@0.5 "
        "with the first quantizer steps and before any training."
    )
    return Table("quantization", caption, columns, rows)


def _both_heads(results: Results, run: str) -> list[str]:
    return [score(results.value(run, split, "map50", head)) for split in ("val", "test") for head in ("with_nms", "one_to_one")]


def training(results: Results, config: dict) -> Table:
    """Epochs and training time of every run."""
    rows, total_epochs, total_hours = [], 0, 0.0
    order = [run for run in config["labels"] if run in results.train]
    for run in order + sorted(set(results.train) - set(order)):
        record = results.train[run]
        hours = sum(session["hours"] for session in record["sessions"])
        gpus = record["sessions"][0]["machine"]["gpus"]
        rows.append([
            config["labels"].get(run, run),
            config["labels"].get(record["run"].get("teacher"), MISSING),
            str(record["epochs_done"]),
            f"{record['options']['lr0']:g}",
            f"{hours:.1f}",
            f"{len(gpus)} x {gpus[0]['name']}" if gpus else MISSING,
        ])  # fmt: skip
        total_epochs += record["epochs_done"]
        total_hours += hours
    rows.append(["Total", "", str(total_epochs), "", f"{total_hours:.1f}", ""])
    columns = ["Run", "Teacher", "Epochs", "lr0", "Hours", "GPUs"]
    caption = "Training runs: epochs, initial learning rate and training time on the GPUs of the session."
    return Table("training", caption, columns, rows)


def teacher(results: Results, config: dict) -> Table | None:
    """The control of the distillation loss: one pruning stage fine-tuned with and without the teacher.

    None before the control run is in the result files.
    """
    runs = config["teacher_control"]
    if any(run not in results.train or results.value(run, "test") is None for run in runs):
        return None
    rows = []
    for run in runs:
        record = results.train[run]
        rows.append([
            "with the teacher" if record["run"]["teacher"] else "without the teacher",
            str(record["epochs_done"]),
            f"{sum(session['hours'] for session in record['sessions']):.1f}",
            *_both_heads(results, run),
            score(results.value(run, "test", "map50_95")),
            score(results.value(run, "test", "map50_95", "one_to_one")),
            score(results.value(run, "test", part="visdrone")),
        ])  # fmt: skip
    columns = ["Fine-tuning", "Epochs", "Hours", "Val", "Val (1:1)", "Test", "Test (1:1)", "Test, mAP@0.5:0.95", "Test, mAP@0.5:0.95 (1:1)", "Test, VisDrone part"]
    caption = (
        f"What the teacher adds to the recovery after pruning. The stage {config['labels'][runs[0]]} was fine-tuned twice "
        "from the same pruned weights and with the same options: with the distillation loss of the YOLO26m teacher, as in "
        "the chain, and without it. mAP@0.5 unless a column says otherwise."
    )
    return Table("teacher", caption, columns, rows)


def dataset(results: Results) -> Table:
    """Images and boxes of the four-class dataset, for each split and source."""
    rows = []
    for split, summary in results.dataset["summary"].items():
        for source, images in summary["images"].items():
            boxes = summary["boxes"][source]
            rows.append([split, source, f"{images:,}", *(f"{boxes[name]:,}" for name in CLASSES)])
    columns = ["Split", "Source", "Images", "Vehicle", "Human", "UAP", "UAI"]
    return Table("dataset", "Images and boxes of the four-class dataset.", columns, rows)


def machine(results: Results) -> str:
    """Name the machine of the benchmark, for a caption."""
    described = results.bench.get("machine", {})
    gpus = described.get("gpus") or [{}]
    parts = [str(described.get("platform", results.bench_platform)).capitalize(), gpus[0].get("name"), (described.get("cpu") or {}).get("name")]
    return ", ".join(part for part in parts if part)


def sizes(results: Results, config: dict) -> Table | None:
    """Size of every benchmarked model as it is deployed. None before notebook 07 has run."""
    if not results.bench:
        return None
    imgsz = results.bench["settings"]["imgsz"]
    rows = []
    for run, record in results.bench["models"].items():
        size, deployed = record["size"], record["size"]["deployed"]
        bits = f"{'/'.join(map(str, size['weight_bits']))} / {'/'.join(map(str, size['activation_bits']))}"
        onnx = f"{size['onnx_megabytes']:.1f}" if "onnx_megabytes" in size else MISSING
        rows.append([
            config["labels"].get(run, run), bits, millions(deployed["parameters"]), f"{deployed['gflops_640']:.2f}",
            f"{deployed[f'gflops_{imgsz}']:.2f}", f"{deployed['megabytes']:.2f}", onnx,
        ])  # fmt: skip
    columns = ["Model", "Bits W / A", "Parameters (M)", "GFLOPs, 640 px", f"GFLOPs, {imgsz} px", "Weights (MB)", "ONNX file (MB)"]
    caption = (
        "Size of each model as it is deployed, with the head that the benchmark exports. Weights (MB): storage of the "
        "weights at their bit widths."
    )
    return Table("sizes", caption, columns, rows)


def benchmark(results: Results, config: dict) -> Table | None:
    """Latency, throughput, memory and energy of every model in every runtime. None before notebook 07 has run."""
    if not results.bench:
        return None
    rows = []
    for run, record in results.bench["models"].items():
        for runtime, measured in record["runtimes"].items():
            if "error" in measured:
                continue
            on_gpu = "gpu_watts" in measured
            rows.append([
                config["labels"].get(run, run),
                RUNTIME_NAMES.get(runtime, runtime),
                f"{measured['latency_ms']['median']:.2f}",
                f"{measured['latency_ms']['p95']:.2f}",
                f"{measured['images_per_second']:.1f}",
                f"{measured['gpu_memory_added_mib']:.0f}" if on_gpu else MISSING,
                f"{measured['gpu_watts']:.1f}" if on_gpu else MISSING,
                f"{measured['joules_per_image']:.3f}" if on_gpu else MISSING,
            ])  # fmt: skip
    settings = results.bench["settings"]
    columns = ["Model", "Runtime", "Median (ms)", "p95 (ms)", "Images/s", "GPU memory (MiB)", "Power (W)", "Energy (J/image)"]
    caption = (
        f"Benchmark at {settings['imgsz']} px and batch {settings['batch']}, measured on {machine(results)}. GPU memory: "
        f"what the measurement added to the idle GPU. The CPU runtimes use {settings['threads']} threads."
    )
    return Table("benchmark", caption, columns, rows)


def summary(results: Results, config: dict) -> Table | None:
    """One row for each benchmarked model: accuracy, size, and its measurements on the GPU and on the CPU.

    The other tables give the same numbers in full. None before notebook 07 has run.
    """
    if not results.bench:
        return None
    settings = results.bench["settings"]
    imgsz, split = settings["imgsz"], config["split"]
    rows = []
    for run, record in results.bench["models"].items():
        deployed, runtimes = record["size"]["deployed"], record["runtimes"]
        measured = lambda names: next((runtimes[n] for n in names if "error" not in runtimes.get(n, {"error": None})), None)  # noqa: E731
        gpu, cpu = measured(["tensorrt_fp16", "tensorrt_int8"]), measured(["onnxruntime_fp32", "onnxruntime_int8"])
        rows.append([
            config["labels"].get(run, run),
            score(results.value(run, split, "map50", "one_to_one")),
            f"{deployed['megabytes']:.2f}",
            f"{deployed[f'gflops_{imgsz}']:.1f}",
            f"{gpu['latency_ms']['median']:.2f}" if gpu else MISSING,
            f"{gpu['images_per_second']:.0f}" if gpu else MISSING,
            f"{gpu['gpu_memory_added_mib']:.0f}" if gpu else MISSING,
            f"{gpu['joules_per_image']:.3f}" if gpu else MISSING,
            f"{cpu['latency_ms']['median']:.0f}" if cpu else MISSING,
        ])  # fmt: skip
    columns = ["Model", "mAP@0.5 (1:1)", "Weights (MB)", "GFLOPs", "TensorRT (ms)", "Images/s", "GPU memory (MiB)", "Energy (J/image)", "CPU (ms)"]
    caption = (
        f"Every model at {imgsz} px and batch {settings['batch']}, measured on {machine(results)}. Accuracy on the {split} split "
        "through the one-to-one head, the head that is exported and timed. Weights: storage at their bit widths. GFLOPs of the "
        "deployed model. TensorRT: median latency, throughput, added GPU memory and energy of the FP16 engine, or of the INT8 "
        f"engine for an 8-bit model. CPU: median latency in ONNX Runtime with {settings['threads']} threads. A 4-bit model runs "
        "in none of these runtimes."
    )
    return Table("summary", caption, columns, rows)


def intervals(results: Results, config: dict, part: str) -> Table | None:
    """How sure the differences between pairs of runs are, or None before the intervals are measured.

    part: "all" for all images of the split, or the name of one source, for example "visdrone".
    """
    measured = results.intervals
    if not measured:
        return None
    rows = []
    for first, second in config["intervals"]:
        if first in measured["models"] and second in measured["models"]:
            row = [config["labels"].get(first, first), config["labels"].get(second, second)]
            for head in ("with_nms", "one_to_one"):
                compared = compare(measured, first, second, head, part)
                row += [f"{compared['difference']:+.3f}", f"{compared['low']:+.3f} to {compared['high']:+.3f}"]
            rows.append(row)
    settings = measured["settings"]
    images = "all images" if part == "all" else f"the {part} images"
    columns = ["First model", "Second model", "Difference", "95 % interval", "Difference (1:1)", "95 % interval (1:1)"]
    caption = (
        f"Difference in mAP@0.5 between two models on {images} of the {settings['split']} split, first minus second. "
        f"The interval holds 95 % of the differences when the images are drawn again {settings['resamples']:,} times "
        "with replacement, with the same draws for both models. An interval that includes zero means that these images "
        "do not separate the two models. The intervals cover the choice of the images, not a second training run."
    )
    return Table(f"intervals_{part}", caption, columns, rows)


def all_tables(results: Results, config: dict) -> list[Table]:
    """Return every table that the present result files allow."""
    split = config["split"]
    tables = [
        accuracy(results, config, split),
        accuracy(results, config, "val" if split == "test" else "test"),
        sources(results, config, split),
        pruning(results, config),
        factorization(results, config),
        quantization(results, config),
        teacher(results, config),
        training(results, config),
        dataset(results),
        summary(results, config),
        sizes(results, config),
        benchmark(results, config),
        intervals(results, config, "all"),
        intervals(results, config, "visdrone"),
    ]
    return [table for table in tables if table is not None]

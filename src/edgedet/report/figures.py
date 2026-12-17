"""The figures of the paper.

Each function reads the results and returns one Matplotlib figure. The look is
the one of edgedet.utils.plots: thin lines, a quiet grid, text in gray tones and
names written at the end of the lines.

Unless an axis says otherwise, an accuracy is the mAP@0.5 with the NMS head.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

from edgedet.bench.intervals import compare
from edgedet.report.results import CLASSES, Results
from edgedet.utils.plots import BASELINE, CONTEXT, GRID, INK, MUTED, SERIES, save, style

CLASS_NAMES = {"vehicle": "Vehicle", "human": "Human", "uap": "UAP", "uai": "UAI"}
HEADS = {"with_nms": "NMS head", "one_to_one": "One-to-one head"}
# A line with a dot at every value. The white edge keeps a dot readable where it crosses another line.
LINE = {"linewidth": 2, "marker": "o", "markersize": 6.5, "markeredgecolor": "white", "markeredgewidth": 1.5}
# A reference value: dashed and gray, so that it is not read as a series.
REFERENCE = {"color": MUTED, "linewidth": 1.2, "linestyle": (0, (6, 4))}
SMALL, TINY = 9, 8
# Widths in inches for the double-column page of the paper (elsarticle, option 5p): a figure
# spans the whole text, 522 pt, or one column, 252 pt. Drawn at its printed width, a figure
# keeps the font sizes above.
FULL, COLUMN = 7.25, 3.5
# Where a name can stand beside its point: the shift in points and the alignment of the text.
PLACES = (
    ((7, 0), "left", "center"),  # right of the point
    ((-7, 0), "right", "center"),  # left
    ((0, 7), "center", "bottom"),  # above
    ((0, -7), "center", "top"),  # below
    ((5, 5), "left", "bottom"),  # above and right
    ((5, -5), "left", "top"),  # below and right
    ((-5, 5), "right", "bottom"),  # above and left
    ((-5, -5), "right", "top"),  # below and left
    # The same places a little farther away, for points that lie in a crowd.
    ((16, 0), "left", "center"),
    ((-16, 0), "right", "center"),
    ((0, 16), "center", "bottom"),
    ((0, -16), "center", "top"),
    ((11, 11), "left", "bottom"),
    ((11, -11), "left", "top"),
    ((-11, 11), "right", "bottom"),
    ((-11, -11), "right", "top"),
)


def new_figure(width: float, height: float, columns: int = 1, sharey: bool = False) -> tuple[Figure, list]:
    """Return a figure with `columns` panels side by side, each with horizontal grid lines."""
    figure = Figure(figsize=(width, height), layout="constrained")
    axes = list(figure.subplots(1, columns, sharey=sharey, squeeze=False)[0])
    for axis in axes:
        style(axis)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
    return figure, axes


def write_names(axis, names: list[tuple[float, float, str, str]], lines: list[list[tuple[float, float]]] = ()) -> None:
    """Write a name beside each point, at the first place where it covers nothing.

    names: x, y, text and colour of each point. The first names get the first choice.
    lines: lines that a name must not lie on, each as a list of points.

    The places are tried in the order of PLACES. A place is free if the name
    stays inside the panel and touches no point, no line and no name that is
    already written. If a name finds no free place, all names are written
    again and this name gets the first choice. A name that still finds none is
    written to the right of its point on a white background, so that a line
    below it does not run through the letters. Call this after everything else
    is drawn, because the test works in pixels.
    """
    figure = axis.figure
    figure.draw_without_rendering()  # fixes the size of the panel and the limits of its axes
    to_pixels, pixels_per_point = axis.transData.transform, figure.dpi / 72
    # What a name must not touch: every point, and every line as a dense row of dots.
    points = to_pixels([(x, y) for x, y, _, _ in names])
    dots = [np.linspace(a, b, 200) for line in lines for a, b in zip(to_pixels(line)[:-1], to_pixels(line)[1:])]
    occupied = np.concatenate([points, *dots])
    # A point is a disc with a radius of 4 pt. For a line, 1.5 pt beside it are kept free.
    radius = np.concatenate([np.full(len(points), 4.0), np.full(len(occupied) - len(points), 1.5)]) * pixels_per_point

    def write(x, y, text, colour, place):
        shift, ha, va = place
        name = axis.annotate(text, (x, y), shift, textcoords="offset points", ha=ha, va=va, fontsize=TINY - 1, color=colour)
        name.set_in_layout(False)  # a name must not change the size of the panel that it was fitted to
        return name, name.get_window_extent()

    def free(box, boxes) -> bool:
        inside = axis.bbox.x0 <= box.x0 and box.x1 <= axis.bbox.x1 and axis.bbox.y0 <= box.y0 and box.y1 <= axis.bbox.y1
        touched = ((occupied[:, 0] > box.x0 - radius) & (occupied[:, 0] < box.x1 + radius)
                   & (occupied[:, 1] > box.y0 - radius) & (occupied[:, 1] < box.y1 + radius))  # fmt: skip
        return inside and not touched.any() and not any(box.overlaps(other) for other in boxes)

    def attempt(order, last: bool):
        """Write the names in this order. Return the first name without a free place, or None if all have one.

        last: True writes such a name to the right of its point and goes on.
        """
        written, boxes = [], []
        for item in order:
            for place in PLACES:
                name, box = write(*item, place)
                if free(box, boxes):
                    break
                name.remove()
            else:
                if not last:
                    for name in written:
                        name.remove()
                    return item
                name, box = write(*item, PLACES[0])
                name.set_bbox({"facecolor": "white", "edgecolor": "none", "pad": 1})
            written.append(name)
            boxes.append(box)
        return None

    order = list(names)
    for start in range(len(names) + 1):
        stuck = attempt(order, last=start == len(names))
        if stuck is None:
            break
        order.remove(stuck)
        order.insert(0, stuck)


def label_line_ends(axis, x: float, ends: list[tuple[float, str]], gap: float) -> None:
    """Write a name to the right of the last point of each line.

    ends: the last value and the name of each line.
    gap: smallest distance between two names, in units of the vertical axis.
        Names that would overlap are moved apart by this much.
    """
    height = None
    for value, text in sorted(ends):
        height = value if height is None else max(value, height + gap)
        axis.annotate(text, (x, value), (9, height), textcoords=("offset points", "data"), va="center", fontsize=TINY, color=INK)


def reference_line(axis, value: float, text: str, side: str = "right", below: bool = False) -> None:
    """Draw a dashed horizontal line with its name and value at one end, above or below the line."""
    axis.axhline(value, **REFERENCE)
    x, shift = (1, -4) if side == "right" else (0, 4)
    axis.annotate(f"{text} {value:.3f}", (x, value), (shift, -5 if below else 4), xycoords=("axes fraction", "data"),
                  textcoords="offset points", ha=side, va="top" if below else "bottom", fontsize=TINY, color=MUTED)  # fmt: skip


def signed(value: float) -> str:
    """A change with its sign, written with a real minus sign."""
    return f"{value:+.3f}".replace("-", "\N{MINUS SIGN}")


def chain_per_class(results: Results, config: dict, split: str) -> Figure:
    """What each step of the chain costs each class: the change of the AP@0.5 from the first model of the chain."""
    steps = config["chain"]
    figure, axes = new_figure(FULL, 3.0, columns=2, sharey=True)
    lowest, highest = 0.0, 0.0
    for axis, (head, title) in zip(axes, HEADS.items()):
        ends = []
        for colour, name in zip(SERIES, CLASSES):
            ap = [results.class_ap(step["run"], split, name, head) for step in steps]
            change = [value - ap[0] for value in ap]
            axis.plot(range(len(steps)), change, color=colour, **LINE)
            ends.append((change[-1], f"{CLASS_NAMES[name]} {signed(change[-1])}"))
            lowest, highest = min(lowest, *change), max(highest, *change)
        axis.axhline(0, color=BASELINE, linewidth=1)
        label_line_ends(axis, len(steps) - 1, ends, gap=0.0065)
        axis.set_xticks(range(len(steps)), [step["step"] for step in steps], fontsize=TINY)
        axis.set_title(title, fontsize=SMALL + 0.5, color=INK, loc="left")
    axes[0].set_ylim(lowest - 0.008, highest + 0.006)
    axes[0].set_ylabel(f"Change of AP@0.5, {split} split", color=MUTED, fontsize=SMALL)
    return figure


def pruning_recovery(results: Results, config: dict) -> Figure:
    """Accuracy of every pruning step right after the channels were removed and after its fine-tuning."""
    start = config["pruning_start"]
    levels = [round(100 * step["level"]) for step in results.prune.values()]
    removed = [step["accuracy_before_training"]["all"]["map50"] for step in results.prune.values()]
    tuned = [results.value(run, "val") for run in results.prune]

    figure, (axis,) = new_figure(COLUMN, 3.2)
    axis.vlines(levels, removed, tuned, color=BASELINE, linewidth=1)
    axis.plot(levels, removed, "o", color=CONTEXT, markersize=6, label="right after the channels were removed")
    axis.plot([0, *levels], [results.value(start, "val"), *tuned], color=SERIES[0], label="after the fine-tuning", **LINE)
    # The values of the start and of the reported levels are written out.
    written = [(0, results.value(start, "val")), *((level, value) for level, value, step in zip(levels, tuned, results.prune.values()) if step["reported"])]
    for level, value in written:
        axis.annotate(f"{value:.3f}", (level, value), (0, 8), textcoords="offset points", ha="center", fontsize=TINY, color=INK)
    small = config["small_model"]
    reference_line(axis, results.value(small, "val"), config["labels"][small], side="left", below=True)
    axis.set_ylim(-0.03, 0.95)
    axis.set_xticks([0, *levels])
    axis.set_xlabel("Channels removed (%)", color=MUTED, fontsize=SMALL)
    axis.set_ylabel("mAP@0.5, validation split", color=MUTED, fontsize=SMALL)
    figure.legend(*axis.get_legend_handles_labels(), loc="outside upper left", ncols=1, frameon=False, fontsize=TINY, labelcolor=INK)
    return figure


def accuracy_vs_gflops(results: Results, config: dict) -> Figure:
    """Accuracy against GFLOPs for the pruning levels and for the factorized variants of one of them.

    The split is the one of the main table if every model was measured on it,
    and the validation split otherwise.
    """
    first = next(iter(results.prune.values()))
    start = config["pruning_start"]
    runs = [start, config["small_model"], *results.prune, *results.svd]
    split = config["split"] if all(results.value(run, config["split"]) is not None for run in runs) else "val"
    name_of_split = {"val": "validation", "test": "test"}[split]
    pruned_x = [first["original"]["gflops"], *(step["after"]["gflops"] for step in results.prune.values())]
    pruned_y = [results.value(start, split), *(results.value(run, split) for run in results.prune)]
    names = ["0 %", *(f"{round(100 * step['level'])} %" for step in results.prune.values())]

    svd_start = next(iter(results.svd.values()))["start"]
    svd_x = [results.prune[svd_start]["after"]["gflops"], *(variant["after"]["gflops"] for variant in results.svd.values())]
    svd_y = [results.value(svd_start, split), *(results.value(run, split) for run in results.svd)]

    figure, (axis,) = new_figure(COLUMN, 3.3)
    axis.plot(pruned_x, pruned_y, color=SERIES[0], label="Pruning, share of the channels removed", **LINE)
    axis.plot(svd_x, svd_y, color=SERIES[1], label=f"{config['labels'][svd_start]} and SVD, energy kept", **LINE)
    small = config["small_model"]
    reference_line(axis, results.value(small, split), config["labels"][small])
    axis.set_xlabel(f"GFLOPs at {first['gflops_imgsz']} px", color=MUTED, fontsize=SMALL)
    axis.set_ylabel(f"mAP@0.5, {name_of_split} split", color=MUTED, fontsize=SMALL)
    axis.margins(x=0.08, y=0.16)
    figure.legend(*axis.get_legend_handles_labels(), loc="outside upper left", ncols=1, frameon=False, fontsize=TINY, labelcolor=INK)
    named = [(x, y, name, INK) for x, y, name in zip(pruned_x, pruned_y, names)]
    named += [(x, y, f"{variant['energy']:.2f}", INK) for x, y, variant in zip(svd_x[1:], svd_y[1:], results.svd.values())]
    reference = [(0, results.value(small, split)), (2 * max(pruned_x), results.value(small, split))]
    write_names(axis, named, lines=[list(zip(pruned_x, pruned_y)), list(zip(svd_x, svd_y)), reference])
    return figure


def learning_rate(results: Results, config: dict) -> Figure:
    """The two 8-bit runs that differ only in the learning rate: validation accuracy and training loss."""
    runs = config["learning_rate_pair"]
    panels = {"metrics/mAP50(B)": "mAP@0.5, validation split, during training", "train/box_loss": "Box loss on the training images"}
    figure, axes = new_figure(FULL, 2.9, columns=2)
    for axis, (key, title) in zip(axes, panels.items()):
        ends = []
        for colour, run in zip(SERIES, runs):
            curve = results.train[run]["curve"]
            values = [point[key] for point in curve]
            axis.plot([point["epoch"] for point in curve], values, color=colour, **LINE)
            ends.append((values[-1], f"lr0 {results.train[run]['options']['lr0']:g}"))
        low, high = axis.get_ylim()
        label_line_ends(axis, len(curve), ends, gap=(high - low) * 0.07)
        axis.set_xticks(range(1, len(curve) + 1, 2))
        axis.set_xlabel("Epoch", color=MUTED, fontsize=SMALL)
        axis.set_title(title, fontsize=SMALL + 0.5, color=INK, loc="left")
    before = results.quant[runs[0]]["accuracy_before_training"]["all"]["map50"]
    reference_line(axes[0], before, "before the training")
    return figure


def teacher(results: Results, config: dict) -> Figure:
    """The fine-tuning of one pruning stage with and without the teacher: validation accuracy after every epoch."""
    figure, (axis,) = new_figure(COLUMN, 2.8)
    ends = []
    for colour, run in zip(SERIES, config["teacher_control"]):
        record = results.train[run]
        values = [point["metrics/mAP50(B)"] for point in record["curve"]]
        axis.plot(range(1, len(values) + 1), values, color=colour, **LINE)
        ends.append((values[-1], "with the teacher" if record["run"]["teacher"] else "without the teacher"))
    low, high = axis.get_ylim()
    label_line_ends(axis, len(values), ends, gap=(high - low) * 0.09)
    axis.set_xticks(range(2, len(values) + 1, 4))
    axis.set_xlim(right=len(values) + 13)  # room for the names of the two lines
    axis.set_xlabel("Epoch", color=MUTED, fontsize=SMALL)
    axis.set_ylabel("mAP@0.5, validation split", color=MUTED, fontsize=SMALL)
    return figure


def chain_training(results: Results, config: dict) -> Figure:
    """Validation accuracy during all training runs that led to the last model of the chain."""
    after_step = {**results.prune, **results.svd, **results.quant}
    figure, (axis,) = new_figure(FULL, 3.1)
    offset, last, drawn = 0, None, False
    for entry in config["training_path"]:
        run = entry["run"]
        curve = results.train[run]["curve"]
        epochs = [offset + point["epoch"] for point in curve]
        values = [point["metrics/mAP50(B)"] for point in curve]
        if run in after_step:
            # The accuracy right after the compression step, before the first epoch of this run.
            dropped = after_step[run]["accuracy_before_training"]["all"]["map50"]
            axis.plot([offset, offset, epochs[0]], [last, dropped, values[0]], color=CONTEXT, linewidth=1)
            axis.plot(offset, dropped, "o", color=CONTEXT, markersize=6, markeredgecolor="white", markeredgewidth=1.5,
                      label=None if drawn else "right after a compression step, before its training")  # fmt: skip
            axis.axvline(offset, color=GRID, linewidth=0.8)
            drawn = True
        axis.plot(epochs, values, color=SERIES[0], linewidth=2, label="during the training" if offset == 0 else None)
        axis.annotate(entry["stage"], (offset + len(curve) / 2, 1.02), xycoords=("data", "axes fraction"),
                      ha="center", va="bottom", fontsize=TINY, color=INK)  # fmt: skip
        offset, last = offset + len(curve), values[-1]
    small = config["small_model"]
    reference_line(axis, results.value(small, "val"), config["labels"][small], below=True)
    axis.set_xlim(0, offset + 1)
    axis.set_ylim(bottom=axis.get_ylim()[0] - 0.03)
    axis.set_xlabel("Epoch, counted over all runs", color=MUTED, fontsize=SMALL)
    axis.set_ylabel("mAP@0.5, validation split", color=MUTED, fontsize=SMALL)
    axis.legend(loc="lower left", frameon=False, fontsize=TINY, labelcolor=INK)
    return figure


def latency(results: Results, config: dict) -> Figure:
    """Median latency of every benchmarked model, on the GPU and on the CPU."""
    models = [run for run, record in results.bench["models"].items() if any("error" not in r for r in record["runtimes"].values())]
    rows = {run: len(models) - 1 - index for index, run in enumerate(models)}
    panels = {
        "GPU": {"PyTorch FP32": ["pytorch_fp32"], "TensorRT, FP16 or INT8": ["tensorrt_fp16", "tensorrt_int8"]},
        "CPU": {"ONNX Runtime, FP32 or INT8": ["onnxruntime_fp32", "onnxruntime_int8"]},
    }
    colours = iter(SERIES)
    figure, axes = new_figure(FULL, 0.6 + 0.25 * len(models), columns=2, sharey=True)
    for axis, (device, series) in zip(axes, panels.items()):
        for name, runtimes in series.items():
            points = [(record["runtimes"][runtime]["latency_ms"]["median"], rows[run])
                      for run, record in results.bench["models"].items() if run in rows
                      for runtime in runtimes if "error" not in record["runtimes"].get(runtime, {"error": None})]  # fmt: skip
            axis.plot([x for x, _ in points], [y for _, y in points], "o", color=next(colours), markersize=7,
                      markeredgecolor="white", markeredgewidth=1.5, label=name)  # fmt: skip
            for x, y in points:
                axis.annotate(f"{x:.1f}", (x, y), (7, 0), textcoords="offset points", va="center", fontsize=TINY, color=INK)
        axis.set_xlim(left=0)
        axis.margins(x=0.12)
        axis.grid(axis="y", visible=False)
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        axis.set_xlabel("Median latency of one image (ms)", color=MUTED, fontsize=SMALL)
        axis.set_title(device, fontsize=SMALL + 0.5, color=INK, loc="left")
        axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.07), frameon=False, fontsize=TINY, labelcolor=INK, ncols=2)
    axes[0].set_yticks(list(rows.values()), [config["labels"].get(run, run) for run in rows])
    axes[0].tick_params(axis="y", labelcolor=INK)
    return figure


def pareto_front(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return the points that no other point beats, sorted by their cost.

    A point is (cost, accuracy). It is beaten if another point costs no more and is more accurate.
    """
    front = []
    for cost, accuracy in sorted(points, key=lambda point: (point[0], -point[1])):
        if not front or accuracy > front[-1][1]:
            front.append((cost, accuracy))
    return front


def trade_off(axis, cost: dict[str, float], results: Results, config: dict, split: str) -> tuple[list, list]:
    """Draw the accuracy of the exported head against a cost, with the Pareto front of all drawn models.

    cost: the cost of each run, for example its latency. A run without an accuracy is left out, and so is
        a run that was trained again with better settings (`trained_again` in configs/report.yaml).
    The cost axis is logarithmic, because the largest model costs several times as much as the others.

    Returns the names and the lines for `write_names`, which has to run when the figure is complete.
    """
    chain = [entry["run"] for entry in config["chain"]]
    references = [run for run in config["references"] if run not in chain]
    steps = {entry["run"]: entry["step"].replace("\n", " ") for entry in config["chain"]}
    measured = {run: (value, results.value(run, split, "map50", "one_to_one")) for run, value in cost.items()}
    measured = {run: point for run, point in measured.items() if point[1] is not None and run not in config["trained_again"]}
    others = [run for run in measured if run not in chain and run not in references]

    # The front as stairs: to the right a model has to be more accurate to be on it.
    front = pareto_front(list(measured.values()))
    stairs = [front[0], *(corner for (_, low), (right, high) in zip(front, front[1:]) for corner in ((right, low), (right, high)))]
    axis.plot(*zip(*stairs), color=MUTED, linewidth=1.1, linestyle=(0, (1.5, 2)), label="Pareto front", zorder=1)
    axis.plot([measured[r][0] for r in others], [measured[r][1] for r in others], "o", color=CONTEXT, markersize=6,
              markeredgecolor="white", markeredgewidth=1.5, label="other variants")  # fmt: skip
    for colour, name, runs in ((SERIES[0], "the chain", chain), (SERIES[1], "reference models", references)):
        runs = [run for run in runs if run in measured]
        connected = LINE if name == "the chain" else {**LINE, "linestyle": "none"}
        axis.plot([measured[r][0] for r in runs], [measured[r][1] for r in runs], color=colour, label=name, **connected)

    axis.set_xscale("log")
    axis.xaxis.set_major_locator(LogLocator(subs=(1, 2, 3, 5)))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.xaxis.set_minor_locator(NullLocator())
    axis.margins(x=0.3, y=0.12)
    # The names: the chain, then the reference models, then the other variants in gray.
    first = [run for run in [*chain, *references] if run in measured]
    names = [(*measured[run], steps.get(run, config["labels"].get(run, run)), INK) for run in first]
    names += [(*measured[run], config["labels"].get(run, run), MUTED) for run in others]
    return names, [[measured[run] for run in chain if run in measured], stairs]


def accuracy_vs_latency(results: Results, config: dict, split: str) -> Figure:
    """Accuracy of the exported head against the latency, with TensorRT on the GPU and ONNX Runtime on the CPU."""
    panels = {"TensorRT on the GPU": ["tensorrt_fp16", "tensorrt_int8"], "ONNX Runtime on the CPU": ["onnxruntime_fp32", "onnxruntime_int8"]}
    figure, axes = new_figure(FULL, 3.7, columns=2, sharey=True)
    named = []
    for axis, (title, runtimes) in zip(axes, panels.items()):
        latency = {}
        for run, record in results.bench["models"].items():
            times = [record["runtimes"][r]["latency_ms"]["median"] for r in runtimes if "error" not in record["runtimes"].get(r, {"error": None})]
            if times:
                latency[run] = times[0]
        named.append((axis, *trade_off(axis, latency, results, config, split)))
        axis.set_xlabel("Median latency of one image (ms, logarithmic scale)", color=MUTED, fontsize=SMALL)
        axis.set_title(title, fontsize=SMALL + 0.5, color=INK, loc="left")
    axes[0].set_ylabel(f"mAP@0.5, one-to-one head, {split} split", color=MUTED, fontsize=SMALL)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=4, frameon=False, fontsize=TINY, labelcolor=INK)
    for axis, names, lines in named:
        write_names(axis, names, lines=lines)
    return figure


def accuracy_vs_size(results: Results, config: dict, split: str) -> Figure:
    """Accuracy of the exported head against the two sizes of a model: the storage of its weights and its operations.

    The storage counts every weight at its bit width. The operations are those of the deployed model at the
    image size of the benchmark. The counter does not know integer operations, so a quantized model has the
    operations of the model it was made from. A quantized variant that the benchmark did not measure takes the
    size of the measured variant with the same start and bit widths.
    """
    imgsz = results.bench["settings"]["imgsz"]
    sizes = {run: record["size"]["deployed"] for run, record in results.bench["models"].items()}
    # A quantized variant that was trained again with other options has the layers and the bit widths of
    # the variant with the same start and bits, so the size that the benchmark measured for that one is its size.
    for run, variant in results.quant.items():
        same = [other for other, v in results.quant.items() if other in sizes
                and (v["start"], v["weight_bits"], v["activation_bits"]) == (variant["start"], variant["weight_bits"], variant["activation_bits"])]  # fmt: skip
        if run not in sizes and same:
            sizes[run] = sizes[same[0]]
    panels = {
        "Storage of the weights": ("megabytes", "MB"),
        "Operations for one image": (f"gflops_{imgsz}", f"GFLOPs at {imgsz} px"),
    }
    figure, axes = new_figure(FULL, 4.6, columns=2, sharey=True)
    named = []
    for axis, (title, (key, unit)) in zip(axes, panels.items()):
        named.append((axis, *trade_off(axis, {run: size[key] for run, size in sizes.items()}, results, config, split)))
        axis.set_xlabel(f"{unit} (logarithmic scale)", color=MUTED, fontsize=SMALL)
        axis.set_title(title, fontsize=SMALL + 0.5, color=INK, loc="left")
    axes[0].set_ylabel(f"mAP@0.5, one-to-one head, {split} split", color=MUTED, fontsize=SMALL)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=4, frameon=False, fontsize=TINY, labelcolor=INK)
    for axis, names, lines in named:
        write_names(axis, names, lines=lines)
    return figure


def differences(results: Results, config: dict) -> Figure:
    """The difference in mAP@0.5 between pairs of models with its 95 % interval, for both heads.

    A dot is the difference on the test split, first model minus second. The
    line through it holds 95 % of the differences when the test images are
    drawn again (edgedet.bench.intervals). A line that crosses zero means that
    these images do not separate the two models.
    """
    measured = results.intervals
    pairs = [pair for pair in config["intervals"] if all(run in measured["models"] for run in pair)]
    labels = config["labels"]
    panels = {"all": "All test images", "visdrone": "VisDrone part"}
    figure = Figure(figsize=(FULL, 0.9 + 0.3 * len(pairs)), layout="constrained")
    axes = list(figure.subplots(1, len(panels), sharex=True, sharey=True))
    for axis, (part, title) in zip(axes, panels.items()):
        style(axis)
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        axis.axvline(0, color=BASELINE, linewidth=1)
        for colour, (head, name), shift in zip(SERIES, HEADS.items(), (0.16, -0.16)):
            rows = [len(pairs) - 1 - index + shift for index in range(len(pairs))]
            compared = [compare(measured, first, second, head, part) for first, second in pairs]
            axis.hlines(rows, [c["low"] for c in compared], [c["high"] for c in compared], color=colour, linewidth=2)
            axis.plot([c["difference"] for c in compared], rows, "o", color=colour, markersize=6, markeredgecolor="white",
                      markeredgewidth=1.5, label=name)  # fmt: skip
        axis.set_title(title, fontsize=SMALL + 0.5, color=INK, loc="left")
        axis.set_xlabel("Difference in mAP@0.5", color=MUTED, fontsize=SMALL)
    names = [f"{labels.get(first, first)}  vs  {labels.get(second, second)}" for first, second in pairs]
    axes[0].set_yticks(range(len(pairs) - 1, -1, -1), names, fontsize=TINY)
    axes[0].tick_params(axis="y", labelcolor=INK)
    axes[0].set_ylim(-0.6, len(pairs) - 0.4)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False, fontsize=TINY, labelcolor=INK)
    return figure


def all_figures(results: Results, config: dict, folder: Path) -> list[Path]:
    """Write every figure that the present result files allow as PNG and PDF, and return the PNG files."""
    split = config["split"]
    figures = {
        "chain_per_class": chain_per_class(results, config, split),
        "chain_training": chain_training(results, config),
        "pruning_recovery": pruning_recovery(results, config),
        "accuracy_vs_gflops": accuracy_vs_gflops(results, config),
        "learning_rate": learning_rate(results, config),
    }
    if all(run in results.train for run in config["teacher_control"]):
        figures["teacher"] = teacher(results, config)
    if results.bench:
        figures["latency"] = latency(results, config)
        figures["accuracy_vs_latency"] = accuracy_vs_latency(results, config, split)
        figures["accuracy_vs_size"] = accuracy_vs_size(results, config, split)
    if results.intervals:
        figures["differences"] = differences(results, config)
    return [save(figure, folder / name, formats=("png", "pdf"))[0] for name, figure in figures.items()]

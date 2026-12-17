"""Measure a part of the results again and compare it with the committed files (notebook 09).

accuracy() validates the models of configs/reproduce.yaml through both
detection heads. latency() measures some of them again in the runtimes of the
benchmark. The two tables put the new values next to the values under
results/ of the repository.

The new values are written to results/reproduce/ of the session, apart from the
files of notebook 07. A finished measurement is kept, so the notebook can be
run again after an interrupted session.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from edgedet.bench import run
from edgedet.bench.accuracy import both_heads
from edgedet.report.results import Results
from edgedet.report.tables import MISSING, RUNTIME_NAMES, Table, score
from edgedet.utils.paths import Workspace
from edgedet.utils.records import read_json, write_json

FOLDER = "reproduce"
HEADS = {"with_nms": "NMS", "one_to_one": "1:1"}


def load_config(ws: Workspace) -> dict:
    """Read configs/reproduce.yaml."""
    return yaml.safe_load((ws.repo / "configs" / "reproduce.yaml").read_text(encoding="utf-8"))


def find_weights(ws: Workspace, config: dict) -> dict[str, Path | None]:
    """Return the weights of every run that the notebook uses, or None where they are not available."""
    names = dict.fromkeys([*config["accuracy"], *config["latency"], config["demo"]["model"]])
    return {name: run.find_weights(name, ws) for name in names}


def accuracy(ws: Workspace, config: dict, weights: dict[str, Path | None], data_yaml: Path, part: str = "all") -> dict:
    """Validate the runs of `accuracy` in the settings and return {run: {head: {part: values}}}.

    part: "all" for all images of the split, or "visdrone" for its VisDrone
        images only. Without a Roboflow key the dataset has no other images.
    """
    imgsz = run.load_config(ws)["imgsz"]
    path = ws.results / FOLDER / f"{ws.platform}_{config['split']}.json"
    measured = read_json(path)
    for name in config["accuracy"]:
        done = measured.get(name, {})
        if weights.get(name) is None or part in done.get("with_nms", {}):
            continue
        new = both_heads(weights[name], data_yaml, ws, config["split"], groups=(part,), imgsz=imgsz)
        measured[name] = {head: {**done.get(head, {}), **values} for head, values in new.items()}
        write_json(path, measured)
    return measured


def latency(ws: Workspace, config: dict) -> dict:
    """Measure the runs of `latency` in the settings and return the result file, in the form of the benchmark file."""
    results = run.load_results(ws, FOLDER)
    for name in config["latency"]:
        run.benchmark(name, ws, results, FOLDER)
    return results


def signed(value: float) -> str:
    return f"{value:+.3f}"


def accuracy_table(committed: Results, measured: dict, config: dict, labels: dict, part: str = "all") -> Table:
    """Put the accuracy measured in this session next to the accuracy in the repository.

    part: the images that were validated, "all" or "visdrone" (see `accuracy`).
    """
    split = config["split"]
    rows = []
    for name in config["accuracy"]:
        for head, head_name in HEADS.items():
            row = [labels.get(name, name), head_name]
            for key in ("map50", "map50_95"):
                stored = committed.value(name, split, key, head, part)
                new = measured.get(name, {}).get(head, {}).get(part, {}).get(key)
                difference = signed(new - stored) if None not in (stored, new) else MISSING
                row += [score(stored), score(new), difference]
            rows.append(row)
    columns = ["Model", "Head", "mAP@0.5, repository", "here", "difference", "mAP@0.5:0.95, repository", "here", "difference"]
    images = "all images" if part == "all" else f"the {part} images"
    caption = (
        f"Accuracy on {images} of the {split} split: the value in the result files of the repository and the value "
        "measured in this session from the released weights."
    )
    return Table(f"reproduced_accuracy_{split}", caption, columns, rows)


def latency_table(committed: Results, measured: dict, labels: dict) -> Table:
    """Put the latency measured in this session next to the latency of the benchmark in the repository.

    The two machines differ, so the values do too. The last column is the new
    value divided by the stored one.
    """
    rows = []
    for name, record in measured["models"].items():
        for runtime, new in record["runtimes"].items():
            if "error" in new:
                rows.append([labels.get(name, name), RUNTIME_NAMES.get(runtime, runtime), MISSING, "failed", MISSING])
                continue
            stored = committed.bench.get("models", {}).get(name, {}).get("runtimes", {}).get(runtime, {})
            old = stored.get("latency_ms", {}).get("median")
            here = new["latency_ms"]["median"]
            rows.append([
                labels.get(name, name),
                RUNTIME_NAMES.get(runtime, runtime),
                f"{old:.2f}" if old else MISSING,
                f"{here:.2f}",
                f"{here / old:.2f}" if old else MISSING,
            ])  # fmt: skip
    columns = ["Model", "Runtime", "Median (ms), repository", "here", "here / repository"]
    caption = (
        "Median latency of one image: the benchmark in the repository and this session. Latency depends on the "
        "machine, so the two columns agree only on the same hardware."
    )
    return Table("reproduced_latency", caption, columns, rows)

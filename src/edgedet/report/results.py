"""Read the result files of all stages into one object.

The files are described in results/README.md. Accuracy is stored in the same
form everywhere:

    accuracy[split][run][head][part] = {"map50": ..., "map50_95": ..., "classes": {...}}

    split  val or test
    run    name of the training run, for example yolo26s_p20
    head   with_nms or one_to_one
    part   all images of the split, or its visdrone or landing part

The stages wrote their accuracy on Kaggle right after the training. Notebook 07
measures every model again in one session. Where its files exist, they replace
the values of the stages. The accuracy does not depend on the machine, so the
accuracy files of every benchmark platform are read, and the preferred platform
wins where two of them measured the same model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from edgedet.utils.paths import Workspace
from edgedet.utils.records import read_json

STAGES = ("baselines", "kd", "prune", "svd", "quant")
SPLITS = ("val", "test")
CLASSES = ("vehicle", "human", "uap", "uai")


def load_config(ws: Workspace) -> dict:
    """Read configs/report.yaml."""
    return yaml.safe_load((ws.repo / "configs" / "report.yaml").read_text(encoding="utf-8"))


@dataclass
class Results:
    """Everything that the tables and figures read.

    accuracy: see the top of this file.
    source: source[split][run] is the file that the accuracy of a run came from.
    train: the training record of each run (results/train/<run>.json).
    prune, svd, quant: the record of each pruning step, factorized variant and quantized variant.
    dataset: results/data/dataset.json.
    bench: the benchmark file of notebook 07, or an empty dict if it has not run yet.
    bench_platform: the platform of that file, for example "colab", or None.
    intervals: results/bench/intervals.json, the resampled accuracy of some runs, or an empty dict.
    """

    accuracy: dict = field(default_factory=dict)
    source: dict = field(default_factory=dict)
    train: dict = field(default_factory=dict)
    prune: dict = field(default_factory=dict)
    svd: dict = field(default_factory=dict)
    quant: dict = field(default_factory=dict)
    dataset: dict = field(default_factory=dict)
    bench: dict = field(default_factory=dict)
    bench_platform: str | None = None
    intervals: dict = field(default_factory=dict)

    def value(self, run: str, split: str, key: str = "map50", head: str = "with_nms", part: str = "all") -> float | None:
        """Return one accuracy value of a run, or None if it was not measured."""
        try:
            return self.accuracy[split][run][head][part][key]
        except KeyError:
            return None

    def class_ap(self, run: str, split: str, name: str, head: str = "with_nms", key: str = "ap50") -> float | None:
        """Return the AP of one class over all images of the split, or None if it was not measured."""
        try:
            return self.accuracy[split][run][head]["all"]["classes"][name][key]
        except KeyError:
            return None


def load(folder: Path, bench_platforms: list[str]) -> Results:
    """Read all result files below `folder`, the results folder of the repository.

    bench_platforms: platforms whose benchmark may be used, the preferred one
        first. The first one with a file results/bench/<platform>.json gives the
        sizes and the latencies. The accuracy files of all of them are read.
    """
    results = Results()
    results.bench_platform = next((p for p in bench_platforms if (folder / "bench" / f"{p}.json").is_file()), None)
    for split in SPLITS:
        results.accuracy[split], results.source[split] = {}, {}
        files = [f for stage in STAGES for f in sorted((folder / stage).glob(f"*_{split}.json"))]
        # The benchmarks come last, so their values replace those of the stages. The preferred platform is read last.
        files += [folder / "bench" / f"{platform}_{split}.json" for platform in reversed(bench_platforms)]
        for file in files:
            for run, heads in read_json(file).items():
                results.accuracy[split][run] = heads
                results.source[split][run] = file.relative_to(folder).as_posix()

    for file in sorted((folder / "train").glob("*.json")):
        results.train[file.stem] = read_json(file)
    for file in sorted((folder / "prune").glob("*_steps.json")):
        results.prune.update(read_json(file))
    for file in sorted((folder / "svd").glob("*_variants.json")):
        results.svd.update(read_json(file))
    for file in sorted((folder / "quant").glob("*_variants.json")):
        results.quant.update(read_json(file))
    results.dataset = read_json(folder / "data" / "dataset.json")
    results.bench = read_json(folder / "bench" / f"{results.bench_platform}.json")
    results.intervals = read_json(folder / "bench" / "intervals.json")
    return results

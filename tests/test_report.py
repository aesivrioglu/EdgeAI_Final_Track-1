"""Tests of the tables and figures. They read the committed result files.

Most tests leave the benchmark of notebook 07 out, so that they hold before
and after its files are committed. The benchmark itself is tested with a
made-up file in a temporary folder. Its numbers mean nothing.
"""

import json
import shutil
from pathlib import Path

import pytest

from edgedet.report import figures, results, tables
from edgedet.report.build import build
from edgedet.report.tables import Table


NO_BENCHMARK = ["no_benchmark"]  # a platform name without files in results/bench/


@pytest.fixture(scope="module")
def config(ws) -> dict:
    return results.load_config(ws)


@pytest.fixture(scope="module")
def read(ws) -> results.Results:
    return results.load(ws.repo / "results", NO_BENCHMARK)


def test_a_table_is_written_in_three_forms():
    table = Table("demo", "Share of 5 % & more", ["Model", "mAP@0.5", "Images"], [["yolo_a", "0.800", "1,200"], ["+ KD", "0.810", "-"]])
    assert table.markdown().splitlines() == [
        "| Model | mAP@0.5 | Images |",
        "|:---|---:|---:|",
        "| yolo_a | 0.800 | 1,200 |",
        "| + KD | 0.810 | - |",
    ]
    latex = table.latex()
    assert r"\caption{Share of 5 \% \& more}" in latex and r"\label{tab:demo}" in latex
    assert r"\begin{tabular}{lrr}" in latex and r"yolo\_a & 0.800 & 1,200 \\" in latex
    assert table.csv() == 'Model,mAP@0.5,Images\nyolo_a,0.800,"1,200"\n+ KD,0.810,-\n'


def test_the_accuracy_is_read_from_the_stage_files(ws, read):
    stored = json.loads((ws.repo / "results" / "baselines" / "kaggle_test.json").read_text(encoding="utf-8"))
    assert read.value("yolo26n", "test") == stored["yolo26n"]["with_nms"]["all"]["map50"]
    assert read.value("yolo26n", "test", "map50_95", "one_to_one", "visdrone") == stored["yolo26n"]["one_to_one"]["visdrone"]["map50_95"]
    assert read.class_ap("yolo26n", "test", "human") == stored["yolo26n"]["with_nms"]["all"]["classes"]["human"]["ap50"]
    assert read.source["test"]["yolo26n"] == "baselines/kaggle_test.json"
    # A pruning step between two reported levels was not measured on the test split.
    assert read.value("yolo26s_p10", "val") is not None and read.value("yolo26s_p10", "test") is None


def test_every_run_of_the_settings_has_results(read, config):
    runs = {entry["run"] for entry in config["chain"]} | {entry["run"] for entry in config["training_path"]}
    runs |= set(config["main_table"]) | set(config["references"]) | set(config["learning_rate_pair"])
    runs |= {config["small_model"], config["pruning_start"]}
    for run in runs:
        assert run in config["labels"], run
        assert run in read.train, run
        assert read.value(run, "val") is not None, run


def test_the_tables_hold_the_numbers_of_the_files(read, config):
    made = {table.name: table for table in tables.all_tables(read, config)}
    assert list(made) == ["accuracy_test", "accuracy_val", "sources_test", "pruning", "factorization", "quantization", "teacher", "training", "dataset", "intervals_all", "intervals_visdrone"]
    for table in made.values():
        assert all(len(row) == len(table.columns) for row in table.rows), table.name

    main = {row[0]: row for row in made["accuracy_test"].rows}
    assert list(main) == ["YOLO26m", "YOLO26s", "+ KD", "+ pruning 20 %", "+ SVD 0.80", "+ LSQ W8A8", "YOLO26n", "YOLO26n + LSQ W8A8"]
    assert main["YOLO26n"][1] == f"{read.value('yolo26n', 'test'):.3f}"
    assert main["+ LSQ W8A8"][3] == f"{read.value('yolo26s_p20_svd80_w8a8_lowlr', 'test', 'map50', 'one_to_one'):.3f}"
    assert main["+ KD"][6] == f"{read.class_ap('yolo26s_kd', 'test', 'human'):.3f}"

    pruning = made["pruning"].rows
    assert [row[0] for row in pruning] == ["0 %", "10 %", "20 %", "30 %", "40 %", "50 %", "60 %"]
    assert pruning[2][1] == f"{read.prune['yolo26s_p20']['after']['parameters'] / 1e6:.2f}"
    assert pruning[1][6] == "-" and pruning[2][6] != "-"

    total = made["training"].rows[-1]
    assert total[0] == "Total" and int(total[2]) == sum(record["epochs_done"] for record in read.train.values())


def made_up_benchmark(folder: Path, read: results.Results) -> None:
    """Write a benchmark file and an accuracy file with invented numbers, in the form that notebook 07 writes."""

    def model(bits, runtimes, megabytes):
        size = {"deployed": {"parameters": 5_000_000, "gflops_640": 10.0, "gflops_960": 22.5, "megabytes": megabytes},
                "weight_bits": [bits], "activation_bits": [bits], "onnx_megabytes": 20.0}  # fmt: skip
        return {"size": size, "runtimes": runtimes}

    def gpu(ms):
        return {"latency_ms": {"median": ms, "p95": ms * 1.1}, "images_per_second": 1000 / ms,
                "gpu_memory_added_mib": 300.0, "gpu_watts": 60.0, "joules_per_image": 0.06 * ms}  # fmt: skip

    def cpu(ms):
        return {"latency_ms": {"median": ms, "p95": ms * 1.2}, "images_per_second": 1000 / ms, "threads": 2}

    floats = {"pytorch_fp32": gpu(30.0), "tensorrt_fp16": gpu(8.0), "onnxruntime_fp32": cpu(400.0)}
    models = {
        "yolo26s": model(32, floats, 40.0),
        "yolo26n": model(32, {**floats, "tensorrt_fp16": {"runtime": "tensorrt_fp16", "error": ["out of memory"]}}, 10.0),
        "yolo26s_p20_svd80_w8a8_lowlr": model(8, {"tensorrt_int8": gpu(6.0), "onnxruntime_int8": cpu(500.0)}, 5.0),
        "yolo26s_p20_svd80_w4a4": model(4, {}, 2.5),
    }
    settings = {"imgsz": 960, "batch": 1, "head": "one_to_one", "threads": 2}
    machine = {"platform": "colab", "gpus": [{"name": "Tesla T4"}], "cpu": {"name": "Some CPU", "logical_cores": 2}}
    (folder / "bench").mkdir()
    (folder / "bench" / "colab.json").write_text(json.dumps({"machine": machine, "settings": settings, "models": models}), encoding="utf-8")
    heads = json.loads(json.dumps(read.accuracy["test"]["yolo26n"]))
    heads["with_nms"]["all"]["map50"] = 0.5
    (folder / "bench" / "colab_test.json").write_text(json.dumps({"yolo26n": heads}), encoding="utf-8")


def test_the_benchmark_adds_its_tables_and_figures(ws, read, config, tmp_path):
    source = tmp_path / "results"
    shutil.copytree(ws.repo / "results", source, ignore=shutil.ignore_patterns("*.jpg", "*.png", "*.pdf", "figures", "tables", "bench"))
    made_up_benchmark(source, read)
    with_bench, made, pictures = build(source, tmp_path / "out", {**config, "bench_platforms": ["none", "colab"]})
    assert with_bench.bench_platform == "colab"

    # The accuracy of the benchmark replaces the value of the stage file, for the models it holds.
    assert with_bench.value("yolo26n", "test") == 0.5 and with_bench.source["test"]["yolo26n"] == "bench/colab_test.json"
    assert with_bench.value("yolo26s", "test") == read.value("yolo26s", "test")

    names = [table.name for table in made]
    assert names[-3:] == ["summary", "sizes", "benchmark"]
    summary, sizes, benchmark = made[-3:]
    # One row for each model. A failed runtime and a 4-bit model leave their columns empty.
    rows = {row[0]: row[1:] for row in summary.rows}
    assert rows["YOLO26s"][1:] == ["40.00", "22.5", "8.00", "125", "300", "0.480", "400"]
    assert rows["YOLO26n"] == ["0.747", "10.00", "22.5", "-", "-", "-", "-", "400"]
    assert rows["LSQ W8A8"][3:] == ["6.00", "167", "300", "0.360", "500"] and rows["LSQ W4A4, lr0 0.01"][3:] == ["-"] * 5
    assert summary.latex().startswith("\\begin{table*}") and summary.latex().rstrip().endswith("\\end{table*}")
    assert [row[0] for row in sizes.rows] == ["YOLO26s", "YOLO26n", "LSQ W8A8", "LSQ W4A4, lr0 0.01"]
    assert sizes.rows[2][1] == "8 / 8"
    # The failed measurement and the 4-bit model have no row.
    assert [(row[0], row[1]) for row in benchmark.rows] == [
        ("YOLO26s", "PyTorch FP32"), ("YOLO26s", "TensorRT FP16"), ("YOLO26s", "ONNX Runtime FP32"),
        ("YOLO26n", "PyTorch FP32"), ("YOLO26n", "ONNX Runtime FP32"),
        ("LSQ W8A8", "TensorRT INT8"), ("LSQ W8A8", "ONNX Runtime INT8"),
    ]  # fmt: skip
    assert benchmark.rows[0][2:] == ["30.00", "33.00", "33.3", "300", "60.0", "1.800"]
    assert benchmark.rows[2][5:] == ["-", "-", "-"]
    assert "measured on Colab, Tesla T4, Some CPU." in benchmark.caption
    assert [path.name for path in pictures][-3:] == ["latency.png", "accuracy_vs_latency.png", "accuracy_vs_size.png"]


def test_the_intervals_add_their_tables(ws, config, tmp_path):
    """A made-up file of resampled accuracies gives one table for all images and one for the VisDrone part."""
    source = tmp_path / "results"
    shutil.copytree(ws.repo / "results", source, ignore=shutil.ignore_patterns("*.jpg", "*.png", "*.pdf", "figures", "tables", "bench"))
    first, second = config["intervals"][0]
    values = lambda centre: {"map50": centre, "resamples": [centre - 0.01, centre, centre + 0.01, centre + 0.02]}  # noqa: E731
    record = lambda centre: {head: {"all": values(centre), "visdrone": values(centre - 0.2)} for head in ("with_nms", "one_to_one")}  # noqa: E731
    measured = {"settings": {"split": "test", "resamples": 4, "seed": 0}, "models": {first: record(0.77), second: record(0.75)}}
    (source / "bench").mkdir()
    (source / "bench" / "intervals.json").write_text(json.dumps(measured), encoding="utf-8")

    _, made, _ = build(source, tmp_path / "out", {**config, "bench_platforms": NO_BENCHMARK})
    assert [table.name for table in made][-2:] == ["intervals_all", "intervals_visdrone"]
    # Both runs move together in every draw, so their difference is the same in all of them. The other pairs are not measured.
    expected = [["LSQ W8A8", "YOLO26n + LSQ W8A8", "+0.020", "+0.020 to +0.020", "+0.020", "+0.020 to +0.020"]]
    assert made[-2].rows == made[-1].rows == expected
    assert "all images of the test split" in made[-2].caption and "the visdrone images of the test split" in made[-1].caption


def test_the_control_stands_next_to_the_run_with_the_teacher(read, config):
    table = tables.teacher(read, config)
    with_teacher, without = config["teacher_control"]
    assert [row[0] for row in table.rows] == ["with the teacher", "without the teacher"]
    assert read.train[with_teacher]["run"]["teacher"] == "yolo26m" and read.train[without]["run"]["teacher"] is None
    # The two runs differ in nothing else: the same options, apart from the weight of the distillation loss.
    options = lambda run: {key: value for key, value in read.train[run]["options"].items() if key != "dis"}  # noqa: E731
    assert options(with_teacher) == options(without)
    assert table.rows[1][5] == f"{read.value(without, 'test'):.3f}"


def test_the_committed_tables_are_up_to_date(ws, config, tmp_path):
    """results/tables/ holds what the committed result files give. Run notebook 08 again if this fails."""
    build(ws.repo / "results", tmp_path, config)
    committed = ws.repo / "results" / "tables"
    built = sorted(path.name for path in (tmp_path / "tables").iterdir())
    assert sorted(path.name for path in committed.iterdir()) == built
    for name in built:
        assert (committed / name).read_text(encoding="utf-8") == (tmp_path / "tables" / name).read_text(encoding="utf-8"), name


def test_everything_is_written(ws, config, tmp_path):
    read, made, pictures = build(ws.repo / "results", tmp_path, {**config, "bench_platforms": NO_BENCHMARK})
    assert not read.bench and read.bench_platform is None
    for table in made:
        assert (tmp_path / "tables" / f"{table.name}.tex").read_text(encoding="utf-8") == table.latex()
        assert (tmp_path / "tables" / f"{table.name}.csv").is_file()
    text = (tmp_path / "tables" / "tables.md").read_text(encoding="utf-8")
    assert all(f"## {table.name}\n" in text for table in made)
    assert [path.name for path in pictures] == [
        "chain_per_class.png", "chain_training.png", "pruning_recovery.png", "accuracy_vs_gflops.png", "learning_rate.png",
        "teacher.png", "differences.png",
    ]  # fmt: skip
    for path in pictures:
        assert path.stat().st_size > 10_000 and path.with_suffix(".pdf").stat().st_size > 5_000


def test_a_figure_names_its_lines(read, config):
    figure = figures.chain_per_class(read, config, "test")
    texts = [text.get_text() for axis in figure.axes for text in axis.texts]
    assert sum(text.startswith("Human ") for text in texts) == 2 and sum(text.startswith("UAP ") for text in texts) == 2
    change = read.class_ap("yolo26s_p20_svd80_w8a8_lowlr", "test", "human") - read.class_ap("yolo26s", "test", "human")
    assert f"Human {figures.signed(change)}" in texts


def test_the_pareto_front_keeps_the_models_that_none_beats():
    # cost and accuracy: (6.0, 0.74) is beaten by a cheaper and better model, (9.0, 0.76) by a cheaper one that is as good
    points = [(9.0, 0.76), (3.0, 0.70), (6.0, 0.74), (5.0, 0.75), (14.0, 0.80), (6.0, 0.76)]
    assert figures.pareto_front(points) == [(3.0, 0.70), (5.0, 0.75), (6.0, 0.76), (14.0, 0.80)]
    assert figures.pareto_front([(2.0, 0.5)]) == [(2.0, 0.5)]


def test_names_beside_points_do_not_cover_each_other():
    """Three points at almost the same place and a line: every name gets a place of its own."""
    figure, (axis,) = figures.new_figure(4, 3)
    points = [(1.0, 1.0), (1.001, 1.0), (1.0, 1.001), (1.6, 1.5)]
    axis.plot(*zip(*points), "o")
    axis.set_xlim(0.5, 2)
    axis.set_ylim(0.5, 2)
    line = [(1.0, 1.0), (1.6, 1.5)]
    figures.write_names(axis, [(x, y, f"model {index}", "black") for index, (x, y) in enumerate(points)], lines=[line])

    assert [text.get_text() for text in axis.texts] == ["model 0", "model 1", "model 2", "model 3"]
    boxes = [text.get_window_extent() for text in axis.texts]
    assert not any(a.overlaps(b) for index, a in enumerate(boxes) for b in boxes[index + 1 :])
    for x, y in axis.transData.transform(points + [(1.3, 1.25)]):  # the points and the middle of the line
        assert not any(box.contains(x, y) for box in boxes)


def test_a_reproduction_is_compared_with_the_repository(ws, read, config):
    from edgedet.report import reproduce

    settings = reproduce.load_config(ws)
    assert set(settings["latency"]) <= set(settings["accuracy"]) and settings["demo"]["model"] in settings["accuracy"]
    assert all(name in config["labels"] for name in settings["accuracy"])

    # A made-up session: one model was measured, 0.002 above and 0.001 below the stored values.
    stored = read.accuracy["test"]["yolo26n"]
    new = {head: {"all": {"map50": stored[head]["all"]["map50"] + 0.002, "map50_95": stored[head]["all"]["map50_95"] - 0.001}} for head in stored}
    table = reproduce.accuracy_table(read, {"yolo26n": new}, settings, config["labels"])
    assert len(table.rows) == 2 * len(settings["accuracy"]) and all(len(row) == len(table.columns) for row in table.rows)
    rows = {(row[0], row[1]): row for row in table.rows}
    assert rows[("YOLO26n", "NMS")][2:] == [
        f"{stored['with_nms']['all']['map50']:.3f}", f"{stored['with_nms']['all']['map50'] + 0.002:.3f}", "+0.002",
        f"{stored['with_nms']['all']['map50_95']:.3f}", f"{stored['with_nms']['all']['map50_95'] - 0.001:.3f}", "-0.001",
    ]  # fmt: skip
    # A model that was not measured here keeps its stored value and has no difference.
    assert rows[("YOLO26m", "1:1")][3:5] == ["-", "-"] and rows[("YOLO26m", "1:1")][2] != "-"

    # Without a Roboflow key the session measures the VisDrone images only and compares them with that part.
    part = {head: {"visdrone": {"map50": stored[head]["visdrone"]["map50"] + 0.001, "map50_95": stored[head]["visdrone"]["map50_95"]}} for head in stored}
    table = reproduce.accuracy_table(read, {"yolo26n": part}, settings, config["labels"], "visdrone")
    rows = {(row[0], row[1]): row for row in table.rows}
    assert rows[("YOLO26n", "NMS")][2] == f"{stored['with_nms']['visdrone']['map50']:.3f}" and rows[("YOLO26n", "NMS")][4] == "+0.001"
    assert "the visdrone images of the test split" in table.caption

    measured = {"models": {"yolo26n": {"runtimes": {
        "pytorch_fp32": {"latency_ms": {"median": 20.0, "p95": 22.0}},
        "tensorrt_fp16": {"runtime": "tensorrt_fp16", "error": ["no TensorRT"]},
    }}}}  # fmt: skip
    table = reproduce.latency_table(read, measured, config["labels"])
    assert table.rows == [["YOLO26n", "PyTorch FP32", "-", "20.00", "-"], ["YOLO26n", "TensorRT FP16", "-", "failed", "-"]]
    read.bench = {"models": {"yolo26n": {"runtimes": {"pytorch_fp32": {"latency_ms": {"median": 16.0}}}}}}
    try:
        assert reproduce.latency_table(read, measured, config["labels"]).rows[0] == ["YOLO26n", "PyTorch FP32", "16.00", "20.00", "1.25"]
    finally:
        read.bench = {}

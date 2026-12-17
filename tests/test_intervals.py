"""Confidence intervals of the accuracy: the arithmetic on made-up detections, and one validation run on coco8."""

import dataclasses
import shutil

import numpy as np
import pytest
import yaml

from edgedet import train
from edgedet.bench import intervals


def made_up(images: int = 40, per_image: int = 30, classes: int = 3, seed: int = 0) -> intervals.Detections:
    """Detections with random confidences, all different, in two sources."""
    generator = np.random.default_rng(seed)
    count = images * per_image
    return intervals.Detections(
        names=sorted([f"a_{i:03d}.jpg" for i in range(images // 2)] + [f"b_{i:03d}.jpg" for i in range(images - images // 2)]),
        image=np.repeat(np.arange(images), per_image),
        confidence=generator.permutation(count) / count,
        label=generator.integers(0, classes, count),
        correct=generator.random(count) < 0.3,
        targets=generator.integers(1, 9, (images, classes)),
    )


def test_the_average_precision_is_the_one_of_ultralytics():
    from ultralytics.utils.metrics import compute_ap

    # Three detections, two objects: the precision is 1, 1/2, 2/3 and the recall 1/2, 1/2, 1.
    # Up to a recall of 0.5 (51 values) the precision is 1, beyond it (50 values) 2/3.
    value = intervals.average_precision(np.array([True, False, True]), np.ones(3), targets=2)
    assert value == pytest.approx((51 + 50 * 2 / 3) / 101)

    generator = np.random.default_rng(1)
    for _ in range(20):
        correct = generator.random(200) < 0.4
        hits = np.cumsum(correct)
        expected = compute_ap(hits / 150, hits / np.arange(1, 201))[0]
        assert intervals.average_precision(correct, np.ones(200), targets=150) == pytest.approx(expected, abs=1e-12)
    assert intervals.average_precision(np.array([], dtype=bool), np.ones(0), targets=5) == 0.0


def test_counting_an_image_twice_equals_a_second_copy_of_it():
    found = made_up()
    times = np.ones(len(found.names))
    times[[3, 17]], times[5] = 2, 0

    # The same sample written out: image 5 is left out, images 3 and 17 appear twice.
    order = [i for i in range(len(found.names)) for _ in range(int(times[i]))]
    rows = [np.flatnonzero(found.image == i) for i in order]
    copied = intervals.Detections(
        names=[f"a_{position:03d}.jpg" for position in range(len(order))],
        image=np.concatenate([np.full(len(row), position) for position, row in enumerate(rows)]),
        confidence=np.concatenate([found.confidence[row] for row in rows]),
        label=np.concatenate([found.label[row] for row in rows]),
        correct=np.concatenate([found.correct[row] for row in rows]),
        targets=found.targets[order],
    )
    assert intervals.map50(found, times) == pytest.approx(intervals.map50(copied, np.ones(len(order))), abs=1e-12)
    assert intervals.map50(found, times) != pytest.approx(intervals.map50(found, np.ones(len(found.names))), abs=1e-6)


def test_resamples_draw_within_each_source_and_repeat_with_the_seed():
    names = made_up().names
    times = intervals.resamples(names, count=50, seed=0)
    sources = np.array([name.split("_", 1)[0] for name in names])
    assert times.shape == (50, len(names))
    for source in ("a", "b"):
        assert (times[:, sources == source].sum(axis=1) == (sources == source).sum()).all()
    assert times.max() >= 2 and (times == 0).any()
    assert (intervals.resamples(names, 50, 0) == times).all()
    assert (intervals.resamples(names, 50, 1) != times).any()


def test_the_bootstrap_spreads_around_the_value_of_the_split():
    found = made_up(images=80)
    times = intervals.resamples(found.names, count=200, seed=0)
    value, values = intervals.bootstrap(found, times)
    assert value == pytest.approx(intervals.map50(found, np.ones(80)))
    low, high = intervals.interval(values)
    assert low < value < high and 0.001 < high - low < 0.2

    # One source alone: only its images count, so the other half of the detections changes nothing.
    alone, _ = intervals.bootstrap(found, times, source="a")
    changed = dataclasses.replace(found, correct=np.where(found.image >= 40, ~found.correct, found.correct))
    assert intervals.bootstrap(changed, times, source="a")[0] == pytest.approx(alone)
    assert alone != pytest.approx(value, abs=1e-6)


def test_two_runs_are_compared_on_the_same_resamples():
    generator = np.random.default_rng(0)
    shared = generator.normal(0, 0.02, 1000)  # both runs find the same resamples easy or hard
    first = {"map50": 0.770, "resamples": list(0.770 + shared + generator.normal(0, 0.002, 1000))}
    second = {"map50": 0.750, "resamples": list(0.750 + shared + generator.normal(0, 0.002, 1000))}
    results = {"models": {"a": {"with_nms": {"all": first}}, "b": {"with_nms": {"all": second}}}}

    compared = intervals.compare(results, "a", "b")
    assert compared["difference"] == pytest.approx(0.02) and compared["first_ahead"] == 1.0
    assert 0.010 < compared["low"] < 0.02 < compared["high"] < 0.030
    # Each run alone moves by far more than their difference does.
    low, high = intervals.interval(np.array(first["resamples"]))
    assert high - low > 3 * (compared["high"] - compared["low"])
    assert "a" in intervals.table(results, [("a", "b"), ("a", "missing")]) and "missing" not in intervals.table(results, [("a", "missing")])


@pytest.mark.training
def test_a_model_is_validated_and_resampled(ws, tmp_path):
    """YOLO26n with its COCO weights on the four validation images of coco8."""
    from ultralytics import YOLO
    from ultralytics.data.utils import check_det_dataset

    names = check_det_dataset("coco8.yaml")["names"]
    data = tmp_path / "data.yaml"
    data.write_text(yaml.safe_dump({"path": str(ws.data / "coco8"), "train": "images/train", "val": "images/val", "names": names}))
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "train.yaml").write_text(yaml.safe_dump({"imgsz": 320}))
    settings = {"split": "val", "resamples": 20, "seed": 0}
    (configs / "bench.yaml").write_text(yaml.safe_dump({"release": None, "intervals": {**settings, "models": ["test_intervals"]}}))
    ws = dataclasses.replace(ws, repo=tmp_path, results=tmp_path / "results")
    target = train.best_weights("test_intervals", ws)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(YOLO("yolo26n.pt").ckpt_path, target)

    # validate() stops with an error if its own mAP@0.5 differs from the one that Ultralytics reports.
    found = intervals.validate(target, data, ws, "val", imgsz=320)
    assert len(found.names) == 4 and found.names == sorted(found.names) and found.targets.shape == (4, 80)
    assert len(found.image) == len(found.confidence) == len(found.label) == len(found.correct) > 0
    assert found.targets.sum() == 17  # labelled objects in the four images

    results = intervals.load_results(ws)
    assert results == {"settings": settings, "models": {}}
    record = intervals.measure("test_intervals", data, ws, results)
    assert intervals.measure("missing_run", data, ws, results) is None
    assert set(record) == {"measured", "with_nms", "one_to_one"}
    for head in ("with_nms", "one_to_one"):
        whole = record[head]["all"]
        assert 0 < whole["map50"] <= 1 and len(whole["resamples"]) == 20
    assert results["images"]["count"] == 4
    assert intervals.load_results(ws)["models"]["test_intervals"] == record  # the file of the session is found again
    assert intervals.measure("test_intervals", data, ws, results) is record  # and nothing is measured twice

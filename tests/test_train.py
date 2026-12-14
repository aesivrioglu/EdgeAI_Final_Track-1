"""Training in two sessions on coco8. Only the control flow is tested, not the accuracy."""

import shutil
import time

import pytest

from edgedet import train
from edgedet.bench.accuracy import evaluate, table

OPTIONS = {"epochs": 3, "imgsz": 64, "batch": 4, "close_mosaic": 0, "patience": 100}


def test_table_has_one_line_per_run_head_and_source():
    result = {"map50": 0.5, "map50_95": 0.25, "classes": {"vehicle": {"ap50": 0.75, "ap50_95": 0.5}}}
    accuracy = {"yolo26s_kd": {"with_nms": {"all": result, "visdrone": result}, "one_to_one": {"all": result}}}
    lines = table(accuracy, ["vehicle", "uap"]).splitlines()
    assert lines[0].split() == ["run", "head", "images", "mAP50", "mAP50-95", "vehicle", "uap"]
    assert [line.split() for line in lines[1:]] == [
        ["yolo26s_kd", "with_nms", "all", "0.500", "0.250", "0.750", "-"],
        ["yolo26s_kd", "with_nms", "visdrone", "0.500", "0.250", "0.750", "-"],
        ["yolo26s_kd", "one_to_one", "all", "0.500", "0.250", "0.750", "-"],
    ]


@pytest.mark.training
def test_a_stopped_run_continues_and_finishes(ws):
    from ultralytics.utils.checks import check_yaml

    run = train.Run("test_resume", "yolo26n.pt", OPTIONS)
    shutil.rmtree(ws.runs / "train" / run.name, ignore_errors=True)
    (ws.results / "train" / f"{run.name}.json").unlink(missing_ok=True)
    data = check_yaml("coco8.yaml")

    first = train.train(run, data, ws, deadline=time.time())  # no time left, so it stops after one epoch
    assert (first["epochs_done"], first["finished"]) == (1, False)

    second = train.train(run, data, ws)
    assert (second["epochs_done"], second["finished"]) == (3, True)
    assert [s["first_epoch"] for s in second["sessions"]] == [1, 2]
    assert [row["epoch"] for row in second["curve"]] == [1, 2, 3]
    assert second["curve"][0] == first["curve"][0]

    start = time.time()
    assert train.train(run, data, ws) == second  # a finished run is not repeated
    assert time.time() - start < 5
    with pytest.raises(ValueError, match="other options"):
        (ws.results / "train" / f"{run.name}.json").write_text('{"options": {}}')
        train.train(run, data, ws)
    assert train.best_weights(run.name, ws).is_file()


@pytest.mark.training
def test_accuracy_is_reported_per_source(ws, tmp_path):
    """Two coco8 images play the two sources."""
    import yaml
    from ultralytics.data.utils import check_det_dataset

    coco = check_det_dataset("coco8.yaml")
    root = tmp_path / "set"
    for kind in ("images", "labels"):
        (root / kind / "val").mkdir(parents=True)
    images = sorted(p for p in (ws.data / "coco8" / "images" / "val").glob("*.jpg"))[:2]
    for image, prefix in zip(images, ("visdrone", "landing")):
        shutil.copy(image, root / "images" / "val" / f"{prefix}_{image.name}")
        label = ws.data / "coco8" / "labels" / "val" / f"{image.stem}.txt"
        shutil.copy(label, root / "labels" / "val" / f"{prefix}_{image.stem}.txt")
    (root / "data.yaml").write_text(yaml.safe_dump({"path": str(root), "val": "images/val", "names": coco["names"]}))

    result = evaluate(ws.weights / "yolo26n.pt", root / "data.yaml", ws, imgsz=320)
    assert set(result) == {"all", "visdrone", "landing"}
    assert set(result["all"]["classes"]) == set(result["visdrone"]["classes"]) | set(result["landing"]["classes"])
    assert all(0 <= r["map50_95"] <= r["map50"] <= 1 for r in result.values())

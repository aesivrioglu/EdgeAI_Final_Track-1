"""Tests of the dataset conversion on small synthetic files."""

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from edgedet.data import landing, roboflow, visdrone
from edgedet.data.boxes import overlap_share, read_labels, to_yolo, write_labels
from edgedet.data.build import class_ids, load_config
from edgedet.data.stats import load_boxes, summarize


@pytest.fixture(scope="module")
def config(ws) -> dict:
    return load_config(ws)


def test_overlap_share_is_relative_to_the_first_box():
    person = np.array([[0, 0, 10, 10]], dtype=float)
    vehicle = np.array([[0, 5, 100, 100], [50, 50, 60, 60]], dtype=float)
    assert overlap_share(person, vehicle).tolist() == [[0.5, 0.0]]


def test_boxes_are_clipped_to_the_image(tmp_path):
    boxes = np.array([[-10, 0, 10, 20], [100, 100, 100, 120]], dtype=float)
    assert to_yolo(boxes[:1], 100, 100).tolist() == [[0.05, 0.1, 0.1, 0.2]]
    # The second box has no width and is dropped.
    assert write_labels(tmp_path / "a.txt", np.array([1, 1]), boxes, 100, 200) == 1


def test_a_polygon_becomes_its_box(tmp_path):
    (tmp_path / "a.txt").write_text("2 0.1 0.2 0.5 0.2 0.5 0.6 0.1 0.6\n\n1 0.5 0.5 0.2 0.2\n")
    assert np.allclose(read_labels(tmp_path / "a.txt"), [[2, 0.3, 0.4, 0.4, 0.4], [1, 0.5, 0.5, 0.2, 0.2]])


def _write_visdrone(folder: Path) -> Path:
    """One image with a ridden motorcycle, a pedestrian beside it, a car and an ignored region."""
    (folder / "images").mkdir(parents=True)
    (folder / "annotations").mkdir()
    cv2.imwrite(str(folder / "images" / "0001.jpg"), np.zeros((200, 400, 3), np.uint8))
    rows = ["100,60,20,40,1,10,0,0", "102,40,16,40,1,2,0,0", "112,50,12,50,1,1,0,0", "200,50,50,30,1,4,0,0,",
            "0,0,50,50,0,0,0,0", "300,0,50,50,0,11,0,0"]  # fmt: skip
    (folder / "annotations" / "0001.txt").write_text("\n".join(rows) + "\n")
    return folder


def test_rider_and_motorcycle_become_one_vehicle(tmp_path, config):
    source = _write_visdrone(tmp_path / "source")
    counts = visdrone.convert(source, tmp_path / "out", "val", config["visdrone"], class_ids(config))
    assert counts == {"images": 1, "boxes": 3, "riders": 1}
    rows = read_labels(tmp_path / "out" / "labels" / "val" / "visdrone_0001.txt")
    assert sorted(rows[:, 0]) == [0, 0, 1]
    # The motorcycle started at y = 60 and the rider at y = 40. The joined box covers 40 to 100.
    motorcycle = rows[(rows[:, 0] == 0) & (rows[:, 1] < 0.4)][0]
    assert np.allclose(motorcycle[1:] * [400, 200, 400, 200], [110, 70, 20, 60])


def test_every_class_has_a_mission_class(config):
    missions = set(config["names"].values())
    assert set(config["visdrone"]["classes"]) == set(visdrone.CLASSES.values())
    assert set(config["visdrone"]["classes"].values()) | set(config["landing"]["classes"].values()) == missions


@pytest.mark.parametrize(
    ("name", "video", "number"),
    [
        ("13sbt-DJI_0112-106_jpg.rf.abc.jpg", "13sbt-DJI_0112", 106),
        ("frame_000088_jpg.rf.abc.jpg", "frame", 88),
        ("frame_z1140_jpg.rf.abc.jpg", "frame_z", 1140),
        ("teknofest_2021_p-1035-_jpg.rf.abc.jpg", "teknofest_2021_p", 1035),
        ("DJI_0399-14-_JPG.rf.abc.jpg", "DJI_0399", 14),
    ],
)
def test_video_name_and_frame_number(name, video, number):
    frame = landing.parse_frame(Path(name))
    assert (frame.video, frame.number) == (video, number)


def test_thinning_keeps_the_ends_and_the_limit():
    frames = [landing.Frame("v", n, Path()) for n in range(1000)]
    kept = [f.number for f in landing.thin_out(frames, 200)]
    assert len(kept) == len(set(kept)) == 200
    assert (kept[0], kept[-1]) == (0, 999)


def test_landing_split_follows_the_video(tmp_path, config):
    """The random split folders of the export are ignored and each video stays in one split."""
    settings = config["landing"]
    listed = {*settings["held_out"]["val"], *settings["held_out"]["test"], *settings["skip_videos"]}
    for video in [*listed, "13sbt-DJI_0112"]:
        for number, folder in ((5, "train"), (6, "valid")):
            image = tmp_path / "export" / folder / "images" / f"{video}-{number}_jpg.rf.x.jpg"
            label = image.parent.parent / "labels" / f"{image.stem}.txt"
            for path in (image, label):
                path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(image), np.zeros((2160, 3840, 3), np.uint8))
            label.write_text("6 0.5 0.5 0.1 0.1\n")
    names = ["bus", "car", "motorcycle", "person", "truck", "uai", "uap"]
    (tmp_path / "export" / "data.yaml").write_text(yaml.safe_dump({"names": names}))

    out = tmp_path / "out"
    counts = landing.convert(tmp_path / "export", out, settings, class_ids(config))
    assert counts["train"] == {"images": 2, "boxes": 2, "videos": 1}
    assert counts["val"]["images"] == 2 * len(settings["held_out"]["val"])
    # One frame of the test videos is on the list of wrong labels.
    assert counts["test"]["images"] == 2 * len(settings["held_out"]["test"]) - 1
    assert cv2.imread(str(out / "images" / "train" / "landing_13sbt-DJI_0112_000005.jpg")).shape == (1080, 1920, 3)

    data = {"path": str(out), **{s: f"images/{s}" for s in ("train", "val", "test")}, "names": config["names"]}
    (out / "data.yaml").write_text(yaml.safe_dump(data))
    summary = summarize(load_boxes(out / "data.yaml"), config["names"])
    assert summary["train"]["boxes"]["landing"] == {"vehicle": 0, "human": 0, "uap": 2, "uai": 0}
    assert summary["train"]["box_size"]["960"]["uap"]["median_px"] == 72.0


def test_attached_copy_is_found_by_its_content(tmp_path):
    folder = tmp_path / "some-kaggle-name"
    folder.mkdir()
    origin = {"workspace": "deneme-sbiqr", "project": "uai-uap", "version": 2}
    (folder / "data.yaml").write_text(yaml.safe_dump({"roboflow": origin}))
    assert roboflow.attached_copy("deneme-sbiqr/uai-uap", 2, tmp_path) == folder
    assert roboflow.attached_copy("deneme-sbiqr/uai-uap", 1, tmp_path) is None
    assert roboflow.attached_copy("deneme-sbiqr/uai-uap", 2, tmp_path / "missing") is None


def test_the_export_is_available_with_a_copy_or_a_key(tmp_path, monkeypatch):
    monkeypatch.delenv(roboflow.SECRET, raising=False)
    monkeypatch.setattr(roboflow, "KEY_FILE", tmp_path / "no_key")
    monkeypatch.setattr(roboflow, "detect_platform", lambda: "local")
    assert not roboflow.available("deneme-sbiqr/uai-uap", 2, tmp_path)

    monkeypatch.setenv(roboflow.SECRET, "a-key")
    assert roboflow.available("deneme-sbiqr/uai-uap", 2, tmp_path)

    monkeypatch.delenv(roboflow.SECRET)
    copy = roboflow.local_copy("deneme-sbiqr/uai-uap", 2, tmp_path)
    copy.mkdir(parents=True)
    (copy / "data.yaml").write_text("names: []")
    assert roboflow.available("deneme-sbiqr/uai-uap", 2, tmp_path)  # downloaded earlier, no key needed


def test_the_dataset_is_built_without_the_landing_set(ws, tmp_path, monkeypatch):
    """The downloads are replaced by functions that only note that they were called."""
    import dataclasses

    from edgedet.data import build

    calls = []

    def visdrone_download(folder, split):
        calls.append(f"visdrone {split}")
        (folder / split).mkdir(parents=True)
        return folder / split

    def visdrone_convert(source, output, split, config, ids):
        output.mkdir(parents=True, exist_ok=True)
        return {"images": 3}

    monkeypatch.setattr(build.visdrone, "download", visdrone_download)
    monkeypatch.setattr(build.visdrone, "convert", visdrone_convert)
    monkeypatch.setattr(build.roboflow, "download", lambda project, version, folder: calls.append("landing"))
    monkeypatch.setattr(build.landing, "convert", lambda export, output, config, ids: {"test": {"images": 2}})
    monkeypatch.setattr(build.roboflow, "available", lambda project, version, folder: False)
    ws = dataclasses.replace(ws, data=tmp_path)

    assert build.available_sources(ws) == ("visdrone",)
    data_yaml = build.build(ws, splits=("test",), sources=("visdrone",))
    assert calls == ["visdrone test"]
    record = build.read_json(data_yaml.parent / "build.json")
    assert record["sources"] == ["visdrone"] and record["counts"]["landing"] == {}

    # The same request again reuses the folder. Asking for both sources builds it again, now with the landing set.
    build.build(ws, splits=("test",), sources=("visdrone",))
    assert calls == ["visdrone test"]
    build.build(ws, splits=("test",))
    assert calls == ["visdrone test", "visdrone test", "landing"]
    assert build.available_sources(ws) == build.SOURCES  # the built dataset holds the landing set, so no key is needed

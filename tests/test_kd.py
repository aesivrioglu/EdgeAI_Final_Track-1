"""Knowledge distillation: the written-out loss and a run with a teacher."""

import shutil
import time
from pathlib import Path

import pytest
import torch

from edgedet import train
from edgedet.kd import distill
from edgedet.kd.loss import distillation_loss, feature_loss, neck_features, position_weights


def test_feature_loss_by_hand():
    """Two channels and two positions with the weights 1 and 3."""
    weight = torch.tensor([[[1.0, 3.0]]])
    teacher = torch.zeros(1, 2, 1, 2)

    everywhere = torch.ones(1, 2, 1, 2)  # an error of 1 at every position
    assert feature_loss(everywhere, teacher, weight).item() == pytest.approx(1.0)

    heavy = torch.tensor([0.0, 2.0]).expand(1, 2, 1, 2)  # an error of 2 at the position with weight 3
    assert feature_loss(heavy, teacher, weight).item() == pytest.approx(3.0)  # 2 * 3 * 4 / (2 * 4)

    light = torch.tensor([2.0, 0.0]).expand(1, 2, 1, 2)  # the same error at the position with weight 1
    assert feature_loss(light, teacher, weight).item() == pytest.approx(1.0)  # 2 * 1 * 4 / (2 * 4)


def test_feature_loss_matches_ultralytics():
    from ultralytics.nn.distill_model import DistillationModel

    torch.manual_seed(0)
    student, teacher = torch.randn(3, 8, 5, 7), torch.randn(3, 8, 5, 7)
    weight = torch.rand(3, 1, 35)
    expected = DistillationModel.loss_sl2(None, student, teacher, feat_idx=0, teacher_scores=(weight,))
    assert feature_loss(student, teacher, weight).item() == pytest.approx(expected.item(), rel=1e-6)


def test_distillation_loss_matches_ultralytics():
    """The same batch through the Ultralytics wrapper and through the written-out steps."""
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.distill_model import DistillationModel
    from ultralytics.nn.tasks import DetectionModel

    torch.manual_seed(0)
    teacher = DetectionModel("yolo26s.yaml", nc=4, verbose=False)
    student = DetectionModel("yolo26n.yaml", nc=4, verbose=False)
    # A new head gives almost the same class score at every position. Random
    # values make the scores differ, as they do in a trained teacher.
    for parameter in teacher.model[-1].parameters():
        torch.nn.init.normal_(parameter, std=1.0)
    student.args = get_cfg(overrides={"imgsz": 64, "dis": 6.0})
    wrapper = DistillationModel(teacher_model=teacher, student_model=student).train()

    batch = {
        "img": torch.rand(2, 3, 64, 64),
        "cls": torch.tensor([[0.0], [3.0]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.4, 0.4], [0.3, 0.6, 0.2, 0.3]]),
        "batch_idx": torch.tensor([0.0, 1.0]),
    }
    _, items = wrapper.loss(batch)
    expected = items["dis_loss"].item()
    arguments = (wrapper.teacher_model, wrapper.student_model, wrapper.projector, batch["img"])
    assert expected > 0
    assert distillation_loss(*arguments, dis=6.0).item() == pytest.approx(expected, rel=1e-5)

    # The weights matter: with the same weight at every position the value is another one.
    with torch.no_grad():
        teacher_maps, head_output = neck_features(wrapper.teacher_model, batch["img"])
        student_maps, _ = neck_features(wrapper.student_model, batch["img"])
        weights = position_weights(head_output, [m.shape[-2] * m.shape[-1] for m in teacher_maps])
        unweighted = 6.0 * sum(
            feature_loss(g(s), t, torch.ones_like(w))
            for g, s, t, w in zip(wrapper.projector, student_maps, teacher_maps, weights)
        )
    assert unweighted.item() != pytest.approx(expected, rel=1e-2)


def test_the_run_comes_from_the_config(ws):
    run = distill.load_run(ws)
    assert (run.name, run.weights, run.teacher) == ("yolo26s_kd", "yolo26s.pt", "yolo26m")
    assert run.options == {"dis": 6.0}


@pytest.mark.training
def test_a_run_with_a_teacher_stops_and_continues(ws):
    """YOLO26s with its COCO weights plays the finished teacher run."""
    from ultralytics import YOLO
    from ultralytics.utils.checks import check_yaml

    teacher = ws.runs / "train" / "test_teacher" / "weights" / "best.pt"
    teacher.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(YOLO("yolo26s.pt").ckpt_path), teacher)

    options = {"epochs": 2, "imgsz": 64, "batch": 4, "close_mosaic": 0, "patience": 100, "dis": 6.0}
    run = train.Run("test_kd", "yolo26n.pt", options, teacher="test_teacher")
    shutil.rmtree(ws.runs / "train" / run.name, ignore_errors=True)
    (ws.results / "train" / f"{run.name}.json").unlink(missing_ok=True)
    data = check_yaml("coco8.yaml")

    first = train.train(run, data, ws, deadline=time.time())  # no time left, so it stops after one epoch
    assert (first["epochs_done"], first["finished"]) == (1, False)

    second = train.train(run, data, ws)
    assert (second["epochs_done"], second["finished"]) == (2, True)
    assert second["run"]["teacher"] == "test_teacher"
    assert all(row["train/dis_loss"] > 0 for row in second["curve"])

    # The saved weights hold the student alone, without the teacher and the projector.
    saved = YOLO(train.best_weights(run.name, ws)).model
    plain = YOLO("yolo26n.pt").model
    assert type(saved) is type(plain)
    assert sum(p.numel() for p in saved.parameters()) == sum(p.numel() for p in plain.parameters())

    orphan = train.Run("test_kd_orphan", "yolo26n.pt", options, teacher="no_such_run")
    with pytest.raises(FileNotFoundError, match="run no_such_run has no weights"):
        train.train(orphan, data, ws)

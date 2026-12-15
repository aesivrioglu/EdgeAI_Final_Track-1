"""Low-rank factorization: the rank rule, one layer, a whole model and the training of a factorized model."""

import copy
import shutil

import pytest
import torch
from torch import nn

from edgedet import train
from edgedet.lowrank import variants
from edgedet.lowrank.factorize import (
    can_be_factorized,
    choose_rank,
    factorize_layer,
    factorize_model,
    low_rank,
    weight_matrix,
)
from edgedet.lowrank.layers import LowRankConv
from edgedet.prune.channels import raw_predictions

IMGSZ = 64


def give_statistics(net: nn.Module) -> None:
    """A new batch normalization passes its input on unchanged. Give every one its own scale and shift."""
    for module in net.modules():
        if isinstance(module, nn.BatchNorm2d):
            nn.init.uniform_(module.weight, 0.5, 1.5)
            nn.init.normal_(module.bias, std=0.2)
            nn.init.normal_(module.running_mean, std=0.2)
            nn.init.uniform_(module.running_var, 0.5, 1.5)


def one_layer(c1: int = 12, c2: int = 20, k: int = 3, s: int = 2) -> nn.Module:
    from ultralytics.nn.modules.conv import Conv

    torch.manual_seed(0)
    layer = Conv(c1, c2, k, s)
    give_statistics(layer)
    return layer.double().eval()


@pytest.fixture
def model():
    """YOLO26n with random weights, in double precision so that two equal models agree to many digits."""
    from ultralytics.nn.tasks import DetectionModel

    torch.manual_seed(0)
    net = DetectionModel("yolo26n.yaml", nc=4, verbose=False)
    give_statistics(net)
    return net.double().eval()


def outputs(net: nn.Module, images: torch.Tensor) -> list[torch.Tensor]:
    with torch.no_grad():
        return raw_predictions(net(images))


def largest_difference(first: list[torch.Tensor], second: list[torch.Tensor]) -> float:
    return max(float((a - b).abs().max()) for a, b in zip(first, second))


def test_rank_is_the_smallest_that_reaches_the_energy():
    values = torch.tensor([3.0, 2.0, 1.0, 1.0])  # squares 9, 4, 1, 1: the shares are 0.6, 0.867, 0.933, 1
    assert [choose_rank(values, energy) for energy in (0.5, 0.6, 0.61, 0.9, 0.95, 1.0)] == [1, 1, 2, 3, 4, 4]
    assert choose_rank(values, 0.5, round_to=2) == 2
    assert choose_rank(values, 0.9, round_to=8) == 4  # never more than there are singular values
    assert choose_rank(torch.tensor([2.0, 1.0, 0.0, 0.0]), 1.0) == 2  # a matrix of rank 2 needs 2


@pytest.mark.parametrize(("k", "s"), [(1, 1), (3, 1), (3, 2)])
def test_full_rank_gives_the_same_output(k, s):
    layer = one_layer(k=k, s=s)
    images = torch.rand(2, 12, 16, 16, dtype=torch.double)
    with torch.no_grad():
        expected = layer(images)
    new = low_rank(layer, rank=min(20, 12 * k * k))

    assert (new.reduce.kernel_size, new.reduce.stride, new.expand.conv.kernel_size) == ((k, k), (s, s), (1, 1))
    with torch.no_grad():
        assert float((new(images) - expected).abs().max()) < 1e-9


def test_the_error_is_the_energy_that_was_cut_off():
    """The squared error of W, as a share of its squared size, is 1 minus the energy that was kept."""
    layer = one_layer()
    matrix = weight_matrix(layer)
    new, record = factorize_layer(layer, energy=0.8)

    assert record["factorized"] and record["rank"] == new.rank < record["full_rank"] == 20
    assert record["weights_after"] == sum(p.numel() for p in (new.reduce.weight, new.expand.conv.weight))
    product = new.expand.conv.weight.flatten(1) @ new.reduce.weight.flatten(1)
    lost = float(((matrix - product) ** 2).sum() / (matrix**2).sum())
    assert 0.8 <= record["energy_kept"] < 1
    assert lost == pytest.approx(1 - record["energy_kept"], abs=1e-5)


def test_a_layer_that_would_not_shrink_is_left():
    layer = one_layer()
    weight = layer.conv.weight.clone()
    new, record = factorize_layer(layer, energy=1.0)  # full rank: 20 * (108 + 20) weights in place of 20 * 108
    assert new is None and not record["factorized"]
    assert torch.equal(layer.conv.weight, weight)

    new, record = factorize_layer(layer, energy=0.8, min_saving=0.99)
    assert new is None and record["weights_after"] < record["weights_before"]


def test_a_model_is_factorized_in_place(model):
    images = torch.rand(2, 3, IMGSZ, IMGSZ, dtype=torch.double)
    original = outputs(model, images)
    head = model.model[-1]
    branches = [*head.cv2, *head.cv3, *head.one2one_cv2, *head.one2one_cv3]
    prediction_layers = [branch[-1] for branch in branches]
    grouped = [m for m in model.modules() if isinstance(m, nn.Conv2d) and m.groups > 1]
    kept = {id(m): m.weight.clone() for m in prediction_layers + grouped}

    report = factorize_model(model, energy=0.8, round_to=8, imgsz=IMGSZ)

    new_layers = [m for m in model.modules() if isinstance(m, LowRankConv)]
    assert len(new_layers) == report["factorized_layers"] > 50  # 1 x 1 and 3 x 3 layers, with stride 1 and 2
    assert all(layer.rank % 8 == 0 for layer in new_layers)
    assert report["after"]["parameters"] < report["before"]["parameters"]
    assert report["after"]["parameters"] == sum(p.numel() for p in model.parameters())
    assert report["after"]["gflops"] < report["before"]["gflops"]
    assert all(torch.equal(m.weight, kept[id(m)]) for m in prediction_layers + grouped)
    assert 1e-3 < largest_difference(outputs(model, images), original) < 10  # the model has changed, and not wildly

    assert all(can_be_factorized(layer.expand) for layer in new_layers)  # the second halves look like candidates
    again = factorize_model(copy.deepcopy(model), energy=0.8, round_to=8, imgsz=IMGSZ)
    assert again["after"] == again["before"] == report["after"]  # but a factorized layer is not factorized again

    model.train()
    sum(p.mean() for p in raw_predictions(model(images))).backward()
    assert all(layer.reduce.weight.grad is not None for layer in new_layers)


def test_batch_normalization_still_merges_into_the_factorized_layers(model):
    """Ultralytics merges each batch normalization into its convolution for inference and export.

    It also drops one detection head then. By default the head with NMS stays, so that head is compared.
    """

    def head_with_nms(net: nn.Module) -> list[torch.Tensor]:
        with torch.no_grad():
            heads = net(images)[1]
        head = heads.get("one2many", heads)  # after the merge only one head is left
        return [head["boxes"], head["scores"], *head["feats"]]

    images = torch.rand(2, 3, IMGSZ, IMGSZ, dtype=torch.double)
    report = factorize_model(model, energy=0.8, round_to=8, imgsz=IMGSZ)
    before = head_with_nms(model)

    merged = copy.deepcopy(model).fuse(verbose=False)
    assert not any(isinstance(m, nn.BatchNorm2d) for m in merged.modules())
    new_layers = [m for m in merged.modules() if isinstance(m, LowRankConv)]
    assert 0 < len(new_layers) <= report["factorized_layers"]  # the layers of the dropped head are gone
    assert all(layer.expand.conv.bias is not None and layer.reduce.bias is None for layer in new_layers)
    assert largest_difference(head_with_nms(merged), before) < 1e-9


@pytest.mark.training
def test_a_variant_is_factorized_trained_and_exported(ws, tmp_path):
    """YOLO26n on coco8 with YOLO26s as the teacher: factorize, train one epoch, export to ONNX."""
    import dataclasses

    import yaml
    from ultralytics import YOLO
    from ultralytics.data.utils import check_det_dataset

    names = check_det_dataset("coco8.yaml")["names"]
    folders = {"path": str(ws.data / "coco8"), "train": "images/train", "val": "images/val"}
    data = tmp_path / "data.yaml"
    data.write_text(yaml.safe_dump({**folders, "names": names}))
    configs = tmp_path / "configs"
    configs.mkdir()
    settings = {"imgsz": IMGSZ, "batch": 4, "epochs": 9, "patience": 100, "optimizer": "MuSGD", "lr0": 0.01}
    (configs / "train.yaml").write_text(yaml.safe_dump(settings))
    config = {
        "start": "test_svd_start",
        "teacher": "test_teacher",
        "dis": 6.0,
        "energies": [0.9],
        "round_to": 8,
        "min_saving": 0.1,
        "calibration_images": 4,
        "options": {"epochs": 1, "warmup_epochs": 0, "close_mosaic": 0},
    }
    (configs / "svd.yaml").write_text(yaml.safe_dump(config))
    ws = dataclasses.replace(ws, repo=tmp_path)

    for run, weights in (("test_svd_start", "yolo26n.pt"), ("test_teacher", "yolo26s.pt")):
        target = train.best_weights(run, ws)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(YOLO(weights).ckpt_path, target)
    (variant,) = variants.load_variants(ws)
    assert (variant.name, variant.start, variant.energy) == ("test_svd_start_svd90", "test_svd_start", 0.9)
    shutil.rmtree(ws.runs / "train" / variant.name, ignore_errors=True)
    (ws.results / "train" / f"{variant.name}.json").unlink(missing_ok=True)

    record = variants.factorize(variant, data, ws)
    assert variants.factorize(variant, data, ws) == record  # a second call reads the files of the first
    assert record["after"]["parameters"] < record["before"]["parameters"]
    assert record["calibration_images"] == 4
    assert 0 <= record["accuracy_before_training"]["all"]["map50"] <= 1
    factorized = [layer for layer in record["layers"].values() if layer["factorized"]]
    assert all(layer["weights_after"] < 0.9 * layer["weights_before"] for layer in factorized)  # min_saving 0.1

    training = variants.fine_tune(variant, data, ws)
    assert (training["epochs_done"], training["finished"]) == (1, True)
    trained = YOLO(train.best_weights(variant.name, ws))
    assert sum(p.numel() for p in trained.model.parameters()) == record["after"]["parameters"]
    assert sum(isinstance(m, LowRankConv) for m in trained.model.modules()) == record["factorized_layers"]
    assert list(variants.summary([variant], ws)) == [variant.name]

    exported = trained.export(format="onnx", imgsz=IMGSZ)
    assert str(exported).endswith(".onnx")

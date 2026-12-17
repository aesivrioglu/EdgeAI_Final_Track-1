"""Channel pruning: the traceable C3k2 block, the pruning itself and the training of a pruned model."""

import copy
import shutil
import time

import pytest
import torch
from torch import nn

from edgedet import train
from edgedet.prune import steps
from edgedet.prune.batchnorm import calibration_batches, recalibrate_batchnorm
from edgedet.prune.blocks import C3k2Split, split_c3k2
from edgedet.prune.channels import build_pruner, protected_layers, prune_channels, prune_step, raw_predictions
from edgedet.stage import check_size

IMGSZ = 64


@pytest.fixture
def model():
    """YOLO26n with random weights, in double precision so that two equal models agree to many digits."""
    from ultralytics.nn.tasks import DetectionModel

    torch.manual_seed(0)
    net = DetectionModel("yolo26n.yaml", nc=4, verbose=False)
    for module in net.modules():  # a new batch normalization passes its input on unchanged, so give it values
        if isinstance(module, nn.BatchNorm2d):
            nn.init.uniform_(module.weight, 0.5, 1.5)
            nn.init.normal_(module.bias, std=0.2)
            nn.init.normal_(module.running_mean, std=0.2)
            nn.init.uniform_(module.running_var, 0.5, 1.5)
    return net.double().eval()


def outputs(net: nn.Module, images: torch.Tensor) -> list[torch.Tensor]:
    with torch.no_grad():
        return raw_predictions(net(images))


def largest_difference(first: list[torch.Tensor], second: list[torch.Tensor]) -> float:
    return max(float((a - b).abs().max()) for a, b in zip(first, second))


def test_split_blocks_give_the_same_output(model):
    images = torch.rand(2, 3, IMGSZ, IMGSZ, dtype=torch.double)
    before = outputs(model, images)

    assert split_c3k2(model) == 8
    assert sum(isinstance(m, C3k2Split) for m in model.modules()) == 8
    assert largest_difference(before, outputs(model, images)) < 1e-9
    assert split_c3k2(model) == 0  # a second call finds nothing to replace


@pytest.mark.parametrize("levels", [[0.3], [0.15, 0.3]])
def test_removed_channels_are_the_ones_that_would_be_zeroed(model, levels):
    """A channel that gives zero adds nothing to the layers after it.

    The model with the chosen channels set to zero and the model with these
    channels removed must give the same output. A wrong position anywhere in a
    group of linked channels would show here. The second case tests a step
    that follows an earlier one.
    """
    images = torch.rand(2, 3, IMGSZ, IMGSZ, dtype=torch.double)
    pruner = build_pruner(model, levels, imgsz=IMGSZ)
    for _ in levels[:-1]:  # the earlier steps of a pruning in steps
        pruner.step()
    original = outputs(model, images)
    names = {module: name for name, module in model.named_modules()}
    groups = list(pruner.step(interactive=True))

    zeroed = copy.deepcopy(model)
    twins = dict(zeroed.named_modules())
    with torch.no_grad():
        for group in groups:
            for dependency, channels in group:
                layer = dependency.target.module
                if layer in names and pruner.DG.is_out_channel_pruning_fn(dependency.handler):
                    twin = twins[names[layer]]
                    if isinstance(twin, (nn.Conv2d, nn.BatchNorm2d)):
                        twin.weight[channels] = 0
                        if twin.bias is not None:
                            twin.bias[channels] = 0
    for group in groups:
        group.prune()

    assert largest_difference(outputs(zeroed, images), outputs(model, images)) < 1e-9
    assert largest_difference(outputs(zeroed, images), original) > 1e-3  # the removed channels were in use


@pytest.mark.parametrize("measure", ["weight_l2", "bn_scale"])
def test_pruning_shrinks_the_model_and_spares_the_protected_layers(model, measure):
    model = model.float()
    channels = {name: m.out_channels for name, m in model.named_modules() if isinstance(m, nn.Conv2d)}
    report = prune_channels(model, ratio=0.25, measure=measure, imgsz=IMGSZ)

    assert report["after"]["parameters"] < 0.7 * report["before"]["parameters"]
    assert report["after"]["gflops"] < report["before"]["gflops"]

    protected = {m for layer in protected_layers(model) for m in layer.modules()}
    kept, smaller = 0, 0
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d) and name in channels:  # the split convolutions have new names
            if module in protected:
                assert module.out_channels == channels[name], name
                kept += 1
            else:
                smaller += module.out_channels < channels[name]
    assert kept == 24  # 7 in C2PSA, 5 in the attention block of the last C3k2, 12 prediction convolutions
    assert smaller > 60

    model.train()
    predictions = model(torch.rand(2, 3, IMGSZ, IMGSZ))
    sum(p.mean() for p in raw_predictions(predictions)).backward()


def test_rounding_keeps_the_nearest_multiple_of_eight(model):
    model = model.float()
    split_c3k2(model)
    before = {name: m.out_channels for name, m in model.named_modules() if isinstance(m, nn.Conv2d)}
    prune_channels(model, ratio=0.3, imgsz=IMGSZ, round_to=8)
    protected = {m for layer in protected_layers(model) for m in layer.modules()}
    convolutions = [(name, m) for name, m in model.named_modules() if isinstance(m, nn.Conv2d) and m not in protected]

    # 70 % of 16 channels are 11, which is nearer to 8 than to 16. A layer never drops below 8.
    # Two layers of 128 channels are linked to a protected attention block and keep all their channels.
    changes = {(before[name], m.out_channels) for name, m in convolutions}
    assert changes == {(8, 8), (16, 8), (32, 24), (64, 48), (128, 88), (128, 128), (256, 176)}


@pytest.mark.parametrize("round_to", [None, 8])
def test_steps_give_the_layer_sizes_of_one_shot_pruning(model, round_to):
    """Two steps to 40 % and one step to 40 % differ in the channels they keep, not in the layer sizes."""
    shapes = lambda net: {name: tuple(p.shape) for name, p in net.named_parameters()}
    levels = [0.2, 0.4]
    one_shot = copy.deepcopy(model)
    prune_channels(one_shot, 0.4, imgsz=IMGSZ, round_to=round_to)

    first = copy.deepcopy(model)
    report = prune_step(first, None, levels, 0, imgsz=IMGSZ, round_to=round_to)
    assert report["before"] == report["original"]
    trained = copy.deepcopy(first)
    with torch.no_grad():
        for parameter in trained.parameters():  # stands for a fine-tuning: every weight has changed
            parameter.mul_(1.5)

    second = copy.deepcopy(model)
    report = prune_step(second, trained, levels, 1, imgsz=IMGSZ, round_to=round_to)
    assert shapes(second) == shapes(one_shot)
    assert report["original"]["parameters"] > report["before"]["parameters"] > report["after"]["parameters"]
    assert report["before"]["parameters"] == sum(p.numel() for p in trained.parameters())

    # The kept filters of the first convolution are filters of the trained model, not of the original one.
    kept = second.model[0].conv.weight
    assert all(any(torch.equal(row, other) for other in trained.model[0].conv.weight) for row in kept)

    with pytest.raises(ValueError, match="first step"):
        prune_step(copy.deepcopy(model), None, levels, 1, imgsz=IMGSZ)


def test_statistics_are_measured_again_without_changing_a_weight(model):
    images = torch.rand(8, 3, IMGSZ, IMGSZ, dtype=torch.double)
    prune_channels(model, ratio=0.3, imgsz=IMGSZ)
    weights = copy.deepcopy(model.state_dict())
    first = model.model[0]
    momentum = first.bn.momentum

    assert recalibrate_batchnorm(model, images.split(4)) == 8
    assert not model.training
    assert first.bn.momentum == momentum
    for name, parameter in model.named_parameters():
        assert torch.equal(parameter, weights[name]), name

    # The first batch normalization holds the average of the two batches it has seen.
    with torch.no_grad():
        seen = [first.conv(batch) for batch in images.split(4)]
    mean = torch.stack([s.mean((0, 2, 3)) for s in seen]).mean(0)
    variance = torch.stack([s.var((0, 2, 3)) for s in seen]).mean(0)
    assert torch.allclose(first.bn.running_mean, mean, atol=1e-12)
    assert torch.allclose(first.bn.running_var, variance, atol=1e-12)

    with pytest.raises(ValueError, match="No images"):
        recalibrate_batchnorm(model, [])


@pytest.mark.training
def test_a_pruned_model_keeps_its_layers_through_training(ws):
    """Pruned YOLO26n, trained in two sessions with YOLO26s as the teacher."""
    from ultralytics import YOLO
    from ultralytics.utils.checks import check_yaml

    teacher = ws.runs / "train" / "test_teacher" / "weights" / "best.pt"
    teacher.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(YOLO("yolo26s.pt").ckpt_path, teacher)

    start = YOLO("yolo26n.pt")
    report = prune_channels(start.model, ratio=0.2, imgsz=IMGSZ)
    pruned = ws.runs / "prune" / "test_pruned.pt"
    pruned.parent.mkdir(parents=True, exist_ok=True)
    start.save(pruned)
    shapes = {name: tuple(p.shape) for name, p in start.model.named_parameters()}

    options = {"epochs": 2, "imgsz": IMGSZ, "batch": 4, "close_mosaic": 0, "patience": 100, "dis": 6.0}
    run = train.Run("test_pruned", str(pruned), options, teacher="test_teacher", keep_model=True)
    shutil.rmtree(ws.runs / "train" / run.name, ignore_errors=True)
    (ws.results / "train" / f"{run.name}.json").unlink(missing_ok=True)
    data = check_yaml("coco8.yaml")

    first = train.train(run, data, ws, deadline=time.time())  # no time left, so it stops after one epoch
    assert (first["epochs_done"], first["finished"]) == (1, False)
    second = train.train(run, data, ws)
    assert (second["epochs_done"], second["finished"]) == (2, True)
    assert all(row["train/dis_loss"] > 0 for row in second["curve"])

    trained = YOLO(train.best_weights(run.name, ws)).model
    assert {name: tuple(p.shape) for name, p in trained.named_parameters()} == shapes
    assert sum(p.numel() for p in trained.parameters()) == report["after"]["parameters"]


@pytest.mark.training
def test_calibration_images_are_plain_training_images(ws):
    from ultralytics.utils.checks import check_yaml

    batches = list(calibration_batches(check_yaml("coco8.yaml"), imgsz=IMGSZ, images=3, batch=2))
    assert [tuple(batch.shape) for batch in batches] == [(2, 3, IMGSZ, IMGSZ), (1, 3, IMGSZ, IMGSZ)]
    assert all(0 <= float(batch.min()) and float(batch.max()) <= 1 for batch in batches)
    again = list(calibration_batches(check_yaml("coco8.yaml"), imgsz=IMGSZ, images=3, batch=2))
    assert all(torch.equal(a, b) for a, b in zip(batches, again))  # the same images in every session


@pytest.mark.training
def test_the_chain_prunes_and_trains_stage_after_stage(ws, tmp_path):
    """Two stages on coco8: YOLO26n pruned to 10 % and then to 20 %, with YOLO26s as the teacher."""
    import dataclasses

    import yaml
    from ultralytics import YOLO
    from ultralytics.data.utils import check_det_dataset

    names = check_det_dataset("coco8.yaml")["names"]
    data = tmp_path / "data.yaml"
    folders = {"path": str(ws.data / "coco8"), "train": "images/train", "val": "images/val"}
    data.write_text(yaml.safe_dump({**folders, "names": names}))
    configs = tmp_path / "configs"
    configs.mkdir()
    settings = {"imgsz": IMGSZ, "batch": 4, "epochs": 9, "patience": 100, "optimizer": "MuSGD", "lr0": 0.01}
    (configs / "train.yaml").write_text(yaml.safe_dump(settings))
    config = {
        "name": "test_chain",
        "start": "test_chain_start",
        "teacher": "test_teacher",
        "dis": 6.0,
        "measure": "weight_l2",
        "levels": [10, 20],
        "reported": [20],
        "round_to": 8,
        "calibration_images": 4,
        "options": {"warmup_epochs": 0},
        "finetune": {"between": {"epochs": 1, "close_mosaic": 0}, "reported": {"epochs": 2, "close_mosaic": 1}},
        "control": {"level": 20, "tag": "noteacher"},
    }
    (configs / "prune.yaml").write_text(yaml.safe_dump(config))
    ws = dataclasses.replace(ws, repo=tmp_path)

    for run, weights in (("test_chain_start", "yolo26n.pt"), ("test_teacher", "yolo26s.pt")):
        target = train.best_weights(run, ws)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(YOLO(weights).ckpt_path, target)
    stages = steps.load_stages(ws)
    assert [(s.name, s.before, s.reported, s.options["epochs"]) for s in stages] == [
        ("test_chain_p10", "test_chain_start", False, 1),
        ("test_chain_p20", "test_chain_p10", True, 2),
    ]
    for name in [stage.name for stage in stages] + ["test_chain_p20_noteacher"]:
        shutil.rmtree(ws.runs / "train" / name, ignore_errors=True)
        (ws.results / "train" / f"{name}.json").unlink(missing_ok=True)

    sizes = []
    for stage in stages:
        pruning = steps.prune(stage, data, ws)
        assert steps.prune(stage, data, ws) == pruning  # a second call reads the files of the first
        assert pruning["calibration_images"] == 4
        assert 0 <= pruning["accuracy_before_training"]["all"]["map50"] <= 1
        record = steps.fine_tune(stage, data, ws)
        assert (record["epochs_done"], record["finished"]) == (stage.options["epochs"], True)
        assert record["run"]["keep_model"] and record["run"]["teacher"] == "test_teacher"
        sizes.append(pruning)

    assert sizes[0]["original"] == sizes[0]["before"] == sizes[1]["original"]
    assert sizes[0]["after"] == sizes[1]["before"]  # the second stage starts from the trained model of the first
    assert sizes[1]["after"]["parameters"] < sizes[1]["before"]["parameters"]

    one_shot = YOLO("yolo26n.pt").model
    prune_channels(one_shot, 0.2, round_to=8)
    final = YOLO(train.best_weights("test_chain_p20", ws)).model
    shapes = lambda net: {name: tuple(p.shape) for name, p in net.named_parameters()}
    assert shapes(final) == shapes(one_shot)

    assert list(steps.summary(stages, ws)) == ["test_chain_p10", "test_chain_p20"]

    # The control trains the start weights of the 20 % stage again, with the same options and no teacher.
    control, record = steps.control(data, ws)
    assert control.name == "test_chain_p20_noteacher"
    assert control.options == {key: value for key, value in stages[1].options.items() if key != "dis"}
    assert (record["epochs_done"], record["finished"]) == (2, True)
    assert record["run"]["keep_model"] and record["run"]["teacher"] is None
    start = lambda name: (ws.runs / "train" / name / "start.pt").read_bytes()
    assert start(control.name) == start("test_chain_p20")
    assert shapes(YOLO(train.best_weights(control.name, ws)).model) == shapes(one_shot)

    with pytest.raises(RuntimeError, match="parameters after training"):
        shutil.copyfile(YOLO("yolo26n.pt").ckpt_path, train.best_weights("test_chain_p20", ws))
        check_size("test_chain_p20", sizes[1]["after"]["parameters"], ws)

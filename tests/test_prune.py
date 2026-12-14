"""Channel pruning: the traceable C3k2 block, the pruning itself and the training of a pruned model."""

import copy
import shutil
import time

import pytest
import torch
from torch import nn

from edgedet import train
from edgedet.prune.batchnorm import recalibrate_batchnorm
from edgedet.prune.blocks import C3k2Split, split_c3k2
from edgedet.prune.channels import build_pruner, protected_layers, prune_channels, raw_predictions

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


def test_removed_channels_are_the_ones_that_would_be_zeroed(model):
    """A channel that gives zero adds nothing to the layers after it.

    The model with the chosen channels set to zero and the model with these
    channels removed must give the same output. A wrong position anywhere in a
    group of linked channels would show here.
    """
    images = torch.rand(2, 3, IMGSZ, IMGSZ, dtype=torch.double)
    pruner = build_pruner(model, ratio=0.3, imgsz=IMGSZ)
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


def test_rounding_keeps_multiples_of_eight(model):
    prune_channels(model.float(), ratio=0.25, imgsz=IMGSZ, round_to=8)
    protected = {m for layer in protected_layers(model) for m in layer.modules()}
    counts = [m.out_channels for m in model.modules() if isinstance(m, nn.Conv2d) and m not in protected]
    assert all(count % 8 == 0 for count in counts)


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

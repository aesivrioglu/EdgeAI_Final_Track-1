"""LSQ quantization: the quantizer, one layer, a whole model and the training of a quantized model."""

import copy
import json
import math
import shutil

import pytest
import torch
from torch import nn

from edgedet import train
from edgedet.bench import export
from edgedet.quant import variants
from edgedet.quant.lsq import QuantConv2d, Quantizer
from edgedet.quant.model import EDGE_BITS, edge_layers, quantize_model, quantized_layers, set_enabled

IMGSZ = 64


def give_statistics(net: nn.Module) -> None:
    """A new batch normalization passes its input on unchanged. Give every one its own scale and shift."""
    for module in net.modules():
        if isinstance(module, nn.BatchNorm2d):
            nn.init.uniform_(module.weight, 0.5, 1.5)
            nn.init.normal_(module.bias, std=0.2)
            nn.init.normal_(module.running_mean, std=0.2)
            nn.init.uniform_(module.running_var, 0.5, 1.5)


def new_model() -> nn.Module:
    """YOLO26n with random weights, in evaluation mode."""
    from ultralytics import YOLO

    torch.manual_seed(0)
    model = YOLO("yolo26n.yaml").model
    give_statistics(model)
    return model.eval()


def images(count: int = 2) -> list[torch.Tensor]:
    torch.manual_seed(1)
    return [torch.rand(2, 3, IMGSZ, IMGSZ) for _ in range(count)]


@pytest.mark.parametrize(("bits", "channels", "symmetric"), [(8, None, False), (4, None, False), (8, 6, True), (4, 6, True)])
def test_a_quantizer_keeps_its_codes_in_the_range_and_both_paths_agree(bits, channels, symmetric):
    torch.manual_seed(0)
    quantizer = Quantizer(bits, channels, symmetric)
    values = 3 * torch.randn(6, 5, 3, 3)
    quantizer.step.data.fill_(0.9 if bits == 4 else 0.05)
    step = quantizer.step.view(-1, 1, 1, 1) if channels else quantizer.step

    training = quantizer.train()(values)
    evaluation = quantizer.eval()(values)
    assert torch.equal(training, evaluation)

    codes = training / step
    assert torch.allclose(codes, codes.round(), atol=1e-4)
    high = 2 ** (bits - 1) - 1
    assert codes.max().round() == high
    assert codes.min().round() == (-high if symmetric else -high - 1)


def test_the_step_gets_the_gradient_of_the_paper():
    quantizer = Quantizer(4).train()
    quantizer.step.data.fill_(0.5)
    values = torch.tensor([[-10.0, -1.3, 0.2, 0.6, 1.9, 10.0]], requires_grad=True)
    quantizer(values).sum().backward()

    ratio = values.detach() / 0.5
    inside = (ratio > quantizer.low) & (ratio < quantizer.high)
    expected = torch.where(inside, ratio.round() - ratio, ratio.clamp(quantizer.low, quantizer.high)).sum()
    scale = 1 / math.sqrt(values[0].numel() * quantizer.high)
    assert quantizer.step.grad.item() == pytest.approx(expected.item() * scale, rel=1e-5)
    # The rounding lets the gradient of a value through, the clipping stops it.
    assert values.grad.tolist() == [[0.0, 1.0, 1.0, 1.0, 1.0, 0.0]]


def test_half_precision_activations_stay_in_half_precision():
    """With mixed precision the activations arrive as 16-bit floats. The quantizer must not turn them into 32-bit ones."""
    torch.manual_seed(0)
    quantizer = Quantizer(8).train()
    quantizer.step.data.fill_(0.05)
    values = torch.randn(2, 4, 6, 6)
    half = values.half().requires_grad_()
    out = quantizer(half)
    assert out.dtype == torch.float16
    assert (out.float() - quantizer(values)).abs().max() <= 0.05 + 1e-3  # at most one step apart
    out.float().sum().backward()
    assert half.grad.dtype == torch.float16 and quantizer.step.grad.dtype == torch.float32
    assert torch.isfinite(quantizer.step.grad).all()


def test_the_first_step_covers_the_values():
    weights = Quantizer(8, channels=2, symmetric=True)
    weights.initialize(torch.tensor([1.27, 0.254]))
    assert weights.step.tolist() == pytest.approx([0.01, 0.002])

    # Activations: the value of the paper, 2 * mean / sqrt(high), unless the range of the values is smaller.
    activations = Quantizer(8)
    activations.initialize(largest=torch.tensor(100.0), magnitude=torch.tensor(0.5))
    assert activations.step.item() == pytest.approx(2 * 0.5 / math.sqrt(127))
    activations.initialize(largest=torch.tensor(1.0), magnitude=torch.tensor(0.5))
    assert activations.step.item() == pytest.approx(1 / 127)


def test_a_quantized_convolution_keeps_the_weight_and_the_bias():
    torch.manual_seed(0)
    plain = nn.Conv2d(4, 6, 3, stride=2, padding=1, groups=2)
    layer = QuantConv2d(plain, weight_bits=8, activation_bits=8)
    assert layer.weight is plain.weight and layer.bias is plain.bias
    assert layer.weight_quantizer.step.shape == (6,) and layer.input_quantizer.step.shape == (1,)
    assert layer.weight_quantizer.step.tolist() == pytest.approx((plain.weight.abs().amax(dim=(1, 2, 3)) / 127).tolist())

    x = torch.randn(2, 4, 8, 8)
    layer.input_quantizer.initialize(x.abs().max(), x.abs().mean())
    assert (layer(x) - plain(x)).abs().max() < 0.05  # 8 bits are close to the unquantized layer
    layer.input_quantizer.enabled = layer.weight_quantizer.enabled = False
    assert torch.equal(layer(x), plain(x))


def test_folding_a_batch_normalization_keeps_the_codes_and_the_output():
    """Ultralytics folds the normalization into the convolution and scales the steps of the weight along."""
    from ultralytics.nn.modules.conv import Conv
    from ultralytics.utils.torch_utils import fuse_conv_and_bn

    torch.manual_seed(0)
    block = Conv(8, 16, 3).eval()
    give_statistics(block)
    block.bn.weight.data[::3] *= -1  # a negative scale flips the sign of a channel
    block.conv = QuantConv2d(block.conv, weight_bits=4, activation_bits=8)
    x = torch.randn(2, 8, 12, 12)
    block.conv.input_quantizer.initialize(x.abs().max(), x.abs().mean())
    quantizer = block.conv.weight_quantizer

    with torch.no_grad():
        before = block(x)
        codes = quantizer(block.conv.weight) / quantizer.step.view(-1, 1, 1, 1)
        scale = block.bn.weight / torch.sqrt(block.bn.running_var + block.bn.eps)
        block.conv = fuse_conv_and_bn(block.conv, block.bn)
        after = block.forward_fuse(x)
        codes_after = quantizer(block.conv.weight) / quantizer.step.view(-1, 1, 1, 1)

    assert isinstance(block.conv, QuantConv2d) and block.conv.bias is not None
    assert torch.allclose(codes_after, codes * scale.sign().view(-1, 1, 1, 1), atol=1e-3)
    assert (before - after).abs().max() < 1e-4


def test_every_convolution_of_a_model_is_quantized():
    model = new_model()
    x = images(1)[0]
    with torch.no_grad():
        reference = model(x)[0]
    plain = sum(type(m) is nn.Conv2d for m in model.modules())
    edges = edge_layers(model)
    assert len(edges) == 13  # the first convolution and twelve prediction convolutions

    record = quantize_model(model, weight_bits=4, activation_bits=4, batches=images())
    layers = quantized_layers(model)
    assert len(layers) == record["quantized_layers"] == plain
    assert not any(type(m) is nn.Conv2d for m in model.modules())
    assert record["calibration_images"] == 4

    at_edge_bits = [name for name, layer in record["layers"].items() if layer["weight_bits"] == EDGE_BITS]
    assert len(at_edge_bits) == 13 and at_edge_bits[0] == "model.0.conv"
    assert all(layer["activation_bits"] == EDGE_BITS for name, layer in record["layers"].items() if name in at_edge_bits)
    assert sum(record["weights_at_bits"].values()) == sum(layer.weight.numel() for layer in layers)
    assert all(layer.input_quantizer.step.item() != 1.0 for layer in layers)  # every input step was measured

    with torch.no_grad():
        assert not torch.equal(model(x)[0], reference)
        set_enabled(model, False)
        assert torch.equal(model(x)[0], reference)


def test_both_halves_of_a_factorized_layer_are_quantized():
    """The LSQ stage starts from a factorized model (configs/quant.yaml)."""
    from edgedet.lowrank.factorize import factorize_model
    from edgedet.lowrank.layers import LowRankConv
    from edgedet.prune.channels import raw_predictions

    model = new_model()
    factorized = factorize_model(model, energy=0.8, round_to=8, imgsz=IMGSZ)["factorized_layers"]
    plain = sum(type(m) is nn.Conv2d for m in model.modules())

    record = quantize_model(model, weight_bits=4, activation_bits=4, batches=images())
    pairs = [m for m in model.modules() if isinstance(m, LowRankConv)]
    assert len(pairs) == factorized > 50
    assert record["quantized_layers"] == plain
    assert all(isinstance(pair.reduce, QuantConv2d) and isinstance(pair.expand.conv, QuantConv2d) for pair in pairs)

    # The steps of both halves are trained.
    model.train()
    sum(p.mean() for p in raw_predictions(model(images(1)[0]))).backward()
    halves = [half for pair in pairs for half in (pair.reduce, pair.expand.conv)]
    assert all(q.step.grad is not None for half in halves for q in (half.input_quantizer, half.weight_quantizer))

    fused = copy.deepcopy(model).eval().fuse(verbose=False)
    assert not any(isinstance(m, nn.BatchNorm2d) for m in fused.modules())
    with torch.no_grad():
        assert torch.isfinite(fused(images(1)[0])[0]).all()


def test_the_flop_counter_sees_quantized_convolutions():
    from ultralytics.utils.torch_utils import get_flops

    model = new_model()
    before = get_flops(model, IMGSZ)
    quantize_model(model, 8, 8, images())
    assert before > 0 and get_flops(model, IMGSZ) == pytest.approx(before)


def test_a_quantized_model_can_be_saved_fused_and_loaded(tmp_path):
    from ultralytics import YOLO

    model = YOLO("yolo26n.yaml")
    give_statistics(model.model)
    quantize_model(model.model, 8, 8, images())
    steps = [layer.weight_quantizer.step.clone() for layer in quantized_layers(model.model)]
    model.save(tmp_path / "quantized.pt")

    loaded = YOLO(tmp_path / "quantized.pt").model.float().eval()
    layers = quantized_layers(loaded)
    assert len(layers) == len(steps)
    # A checkpoint holds half-precision values, so the steps come back rounded.
    assert all(torch.allclose(layer.weight_quantizer.step, step, rtol=2e-3) for layer, step in zip(layers, steps))

    fused = copy.deepcopy(loaded).fuse(verbose=False)
    assert not any(isinstance(m, nn.BatchNorm2d) for m in fused.modules())
    assert 0 < len(quantized_layers(fused)) < len(layers)  # the layers of the dropped head are gone
    with torch.no_grad():
        assert torch.isfinite(fused(images(1)[0])[0]).all()


def test_an_8_bit_model_exports_with_qdq_nodes_and_a_4_bit_model_is_refused(tmp_path):
    import numpy as np
    import onnx
    import onnxruntime
    from ultralytics import YOLO

    for bits in (8, 4):
        model = YOLO("yolo26n.yaml")
        give_statistics(model.model)
        quantize_model(model.model, bits, 8, images())
        model.save(tmp_path / f"w{bits}.pt")

    file = export.export_onnx(tmp_path / "w8.pt", tmp_path / "out" / "w8.onnx", IMGSZ, batch=1, one_to_one=True)
    # Every convolution reads a dequantized input and a dequantized weight. Two
    # convolutions that read the same tensor with the same step share one node.
    graph = onnx.load(str(file)).graph
    made_by = {output: node.op_type for node in graph.node for output in node.output}
    convolutions = [node for node in graph.node if node.op_type == "Conv"]
    assert len(convolutions) > 50
    assert all(made_by.get(name) == "DequantizeLinear" for node in convolutions for name in node.input[:2])
    assert len(convolutions) < export.count_qdq(file) <= 2 * len(convolutions)

    # The description of the model travels with the file. A TensorRT engine gets it from here.
    metadata = export.read_metadata(file)
    assert metadata["imgsz"] == [IMGSZ, IMGSZ] and metadata["batch"] == 1 and metadata["end2end"] is True
    assert metadata["args"]["nms"] is False and len(metadata["names"]) == 80 and metadata["task"] == "detect"
    json.dumps(metadata)  # the engine file stores it as JSON

    session = onnxruntime.InferenceSession(str(file), providers=["CPUExecutionProvider"])
    (output,) = session.run(None, {"images": np.zeros((1, 3, IMGSZ, IMGSZ), dtype=np.float32)})
    assert output.shape[0] == 1 and output.shape[2] == 6  # one row of box, score and class for each detection

    with pytest.raises(ValueError, match="Only 8-bit quantizers can be exported"):
        export.export_onnx(tmp_path / "w4.pt", tmp_path / "out" / "w4.onnx", IMGSZ, batch=1, one_to_one=True)


def test_a_tagged_variant_has_its_own_name_and_options(ws, tmp_path):
    """A pair with a tag is a run of its own. Its options replace the shared ones, and it can name its own start."""
    import dataclasses

    import yaml

    configs = tmp_path / "configs"
    configs.mkdir()
    config = {
        "start": "start",
        "dis": 6.0,
        "schemes": [
            {"weights": 8, "activations": 8},
            {"weights": 8, "activations": 8, "tag": "lowlr", "options": {"lr0": 0.001, "warmup_epochs": 0}},
            {"weights": 8, "activations": 8, "start": "small", "tag": "lowlr", "options": {"lr0": 0.001}},
        ],
        "options": {"epochs": 12, "warmup_epochs": 1},
    }
    (configs / "quant.yaml").write_text(yaml.safe_dump(config))
    ws = dataclasses.replace(ws, repo=tmp_path)

    shared, tagged, other = variants.load_variants(ws)
    assert (shared.name, tagged.name) == ("start_w8a8", "start_w8a8_lowlr")
    assert (other.name, other.start) == ("small_w8a8_lowlr", "small")  # a pair with a start of its own
    assert other.options == {"epochs": 12, "warmup_epochs": 1, "lr0": 0.001, "dis": 6.0}
    assert shared.options == {"epochs": 12, "warmup_epochs": 1, "dis": 6.0}
    assert tagged.options == {"epochs": 12, "warmup_epochs": 0, "lr0": 0.001, "dis": 6.0}
    assert (tagged.weight_bits, tagged.activation_bits, tagged.start) == (8, 8, "start")

    config["schemes"].append({"weights": 8, "activations": 8})
    (configs / "quant.yaml").write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="same name"):
        variants.load_variants(ws)


def test_the_configured_variants_have_distinct_names(ws):
    """configs/quant.yaml of the repository loads, and every run name occurs once."""
    names = [variant.name for variant in variants.load_variants(ws)]
    assert len(names) == len(set(names)) >= 3


@pytest.mark.training
def test_a_variant_is_quantized_and_trained(ws, tmp_path):
    """YOLO26n on coco8 with YOLO26s as the teacher: quantize to 4 and 8 bits, train one epoch, read the steps."""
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
        "start": "test_quant_start",
        "teacher": "test_teacher",
        "dis": 6.0,
        "schemes": [{"weights": 4, "activations": 8}],
        "calibration_images": 4,
        "options": {"epochs": 1, "warmup_epochs": 0, "close_mosaic": 0},
    }
    (configs / "quant.yaml").write_text(yaml.safe_dump(config))
    ws = dataclasses.replace(ws, repo=tmp_path)

    for run, weights in (("test_quant_start", "yolo26n.pt"), ("test_teacher", "yolo26s.pt")):
        target = train.best_weights(run, ws)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(YOLO(weights).ckpt_path, target)
    (variant,) = variants.load_variants(ws)
    assert (variant.name, variant.weight_bits, variant.activation_bits) == ("test_quant_start_w4a8", 4, 8)
    shutil.rmtree(ws.runs / "train" / variant.name, ignore_errors=True)
    (ws.results / "train" / f"{variant.name}.json").unlink(missing_ok=True)

    record = variants.prepare(variant, data, ws)
    assert variants.prepare(variant, data, ws) == record  # a second call reads the files of the first
    assert record["calibration_images"] == 4 and set(record["weights_at_bits"]) == {"4", "8"}
    assert 0 <= record["accuracy_before_training"]["all"]["map50"] <= 1
    start = YOLO(ws.runs / "train" / variant.name / "start.pt").model
    first_steps = torch.cat([layer.weight_quantizer.step.float() for layer in quantized_layers(start)])

    training = variants.fine_tune(variant, data, ws)
    assert (training["epochs_done"], training["finished"]) == (1, True)
    assert training["run"]["keep_model"] and training["run"]["teacher"] == "test_teacher"
    trained = YOLO(train.best_weights(variant.name, ws)).model
    assert len(quantized_layers(trained)) == record["quantized_layers"]
    steps = torch.cat([layer.weight_quantizer.step.float() for layer in quantized_layers(trained)])
    assert (steps > 0).all() and not torch.allclose(steps, first_steps, rtol=1e-3)  # the steps were trained
    assert list(variants.summary([variant], ws)) == [variant.name]

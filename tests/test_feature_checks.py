"""CPU runs of the Ultralytics features the project depends on."""

import pytest

from edgedet.bench.feature_checks import attempt, check_distillation, check_heads, check_qat


def test_attempt_records_a_crash():
    def crash():
        raise ValueError("no such option")

    result = attempt(crash)
    assert result["ok"] is False
    assert result["error"] == "ValueError: no such option"


@pytest.mark.training
def test_distillation(ws):
    assert check_distillation(ws, imgsz=64)["distillation_loss"] > 0


@pytest.mark.training
def test_qat_export_has_quantize_nodes(ws):
    result = check_qat(ws, imgsz=64)
    assert result["quantize_nodes"] > result["conv_nodes"]


@pytest.mark.training
def test_both_heads_can_be_validated(ws):
    result = check_heads(ws, imgsz=64)
    assert result["default"]["head"] == "one-to-many"
    assert result["nms_free"]["head"] == "one-to-one"

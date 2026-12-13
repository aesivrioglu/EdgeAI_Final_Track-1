"""Tests for the epoch-time measurement."""

import pytest

from edgedet.bench import train_timing
from edgedet.bench.train_timing import TimingCase, default_cases, run_timings, summarize
from edgedet.utils.records import read_json


def test_summary_ignores_the_warm_up_batches():
    wait = [9.0, 0.1, 0.1]
    step = [9.0, 0.3, 0.3]
    result = summarize(wait, step, skip=1, batch=16)
    assert result["measured_batches"] == 2
    assert result["images_per_second"] == pytest.approx(16 * 2 / 0.8)
    assert result["wait_share"] == pytest.approx(0.25)
    assert result["median_step_ms"] == pytest.approx(300)


def test_case_names_are_unique():
    for gpus in (1, 2):
        names = [case.name for case in default_cases(gpus)]
        assert len(names) == len(set(names))


def test_failed_cases_are_recorded_and_retried(ws, tmp_path, monkeypatch):
    calls = []

    def fake_time_case(case, ws, **options):
        calls.append(case.model)
        if case.model == "broken" and calls.count("broken") == 1:
            raise RuntimeError("out of memory")
        return {"epoch_minutes": 1.0}

    monkeypatch.setattr(train_timing, "time_case", fake_time_case)
    record = tmp_path / "record.json"
    cases = [TimingCase("broken", 640, 16), TimingCase("fine", 640, 16)]

    run_timings(cases, record, ws)
    saved = read_json(record)["timing"]
    assert "out of memory" in saved[cases[0].name]["error"]
    assert saved[cases[1].name]["epoch_minutes"] == 1.0

    run_timings(cases, record, ws)
    assert calls == ["broken", "fine", "broken"]
    assert "error" not in read_json(record)["timing"][cases[0].name]


@pytest.mark.training
@pytest.mark.parametrize("teacher", [None, "yolo26s"])
def test_timing_run_on_the_cpu(ws, tmp_path, teacher):
    case = TimingCase("yolo26n", 64, 1, teacher=teacher)
    timing = run_timings([case], tmp_path / "record.json", ws, data="coco8.yaml", measured=3, skip=1)
    result = timing[case.name]
    assert "error" not in result, result
    assert result["measured_batches"] == 3
    assert result["epoch_minutes"] > 0

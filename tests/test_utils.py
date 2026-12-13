"""Tests for paths, machine description and result files."""

import pytest

from edgedet.utils.env import describe_machine, git_commit
from edgedet.utils.paths import detect_platform, find_repo
from edgedet.utils.records import read_json, write_json

COMMIT = "0123456789abcdef0123456789abcdef01234567"


def test_kaggle_wins_over_colab_variables(monkeypatch):
    monkeypatch.setenv("COLAB_RELEASE_TAG", "x")
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    assert detect_platform() == "colab"
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Batch")
    assert detect_platform() == "kaggle"


def test_find_repo_walks_up(tmp_path):
    (tmp_path / "pyproject.toml").touch()
    inner = tmp_path / "notebooks" / "deep"
    inner.mkdir(parents=True)
    assert find_repo(inner) == tmp_path.resolve()


def test_local_results_stay_out_of_the_committed_folder(ws):
    assert ws.platform == "local"
    assert ws.results.is_relative_to(ws.repo / "runs")


@pytest.mark.parametrize("layout", ["loose", "packed", "detached"])
def test_git_commit(tmp_path, layout):
    git = tmp_path / ".git"
    (git / "refs" / "heads").mkdir(parents=True)
    (git / "HEAD").write_text(f"{COMMIT}\n" if layout == "detached" else "ref: refs/heads/main\n")
    if layout == "loose":
        (git / "refs" / "heads" / "main").write_text(f"{COMMIT}\n")
    if layout == "packed":
        (git / "packed-refs").write_text(f"# pack-refs\n{COMMIT} refs/heads/main\n")
    assert git_commit(tmp_path) == COMMIT


def test_git_commit_outside_a_clone(tmp_path):
    assert git_commit(tmp_path) is None


def test_machine_description_can_be_saved(ws, tmp_path):
    machine = describe_machine(ws)
    assert machine["packages"]["ultralytics"]
    assert machine["cpu"]["name"]
    assert read_json(write_json(tmp_path / "env" / "local.json", machine)) == machine


def test_read_json_of_a_missing_file(tmp_path):
    assert read_json(tmp_path / "missing.json") == {}

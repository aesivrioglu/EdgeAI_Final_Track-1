"""Folders for Colab, Kaggle and local runs.

Every notebook asks `workspace()` for its folders, so no other module needs to
know which machine it runs on.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Workspace:
    """Folders of one run.

    platform: "colab", "kaggle" or "local".
    repo: repository root, the folder that holds pyproject.toml.
    data: datasets. They are large and can be rebuilt, so they are not kept.
    runs: checkpoints and training logs. They outlive the session on Kaggle
        (notebook output) and on Colab when Google Drive is mounted.
    results: small JSON and CSV files that are later copied into the repository.
    """

    platform: str
    repo: Path
    data: Path
    runs: Path
    results: Path

    @property
    def weights(self) -> Path:
        """Folder for downloaded and trained .pt files."""
        return self.runs / "weights"


def detect_platform() -> str:
    """Return "kaggle", "colab" or "local".

    Kaggle is tested first because its image is built from the Colab image and
    can carry Colab variables too.
    """
    if "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
        return "kaggle"
    if "COLAB_RELEASE_TAG" in os.environ:
        return "colab"
    return "local"


def find_repo(start: Path | None = None) -> Path:
    """Walk up from `start` to the folder that holds pyproject.toml."""
    start = (start or Path.cwd()).resolve()
    for folder in (start, *start.parents):
        if (folder / "pyproject.toml").is_file():
            return folder
    raise FileNotFoundError(f"No pyproject.toml found above {start}. Run from inside the repository.")


def workspace(repo: Path | None = None) -> Workspace:
    """Return the folders for this machine and create the missing ones."""
    platform = detect_platform()
    repo = repo or find_repo()

    if platform == "kaggle":
        # Only /kaggle/working is kept, and it is limited to 20 GB.
        output = Path("/kaggle/working")
        data, runs, results = Path("/kaggle/temp/datasets"), output / "runs", output / "results"
    elif platform == "colab":
        drive = Path("/content/drive/MyDrive")
        output = (drive if drive.is_dir() else Path("/content")) / "edgeai_final"
        data, runs, results = Path("/content/datasets"), output / "runs", output / "results"
    else:
        # Local runs are smoke tests. Their numbers stay out of the committed results folder.
        data, runs, results = repo / "datasets", repo / "runs", repo / "runs" / "results"

    ws = Workspace(platform, repo, data, runs, results)
    for folder in (ws.data, ws.runs, ws.results, ws.weights):
        folder.mkdir(parents=True, exist_ok=True)
    return ws


def configure_ultralytics(ws: Workspace) -> None:
    """Point Ultralytics at the workspace. Call this before the first `import ultralytics`.

    The settings file is kept inside the workspace, so a local run does not
    change the Ultralytics settings of other projects on the same computer.
    """
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ws.runs / "config"))
    from ultralytics import settings

    settings.update(
        {
            "datasets_dir": str(ws.data),
            "runs_dir": str(ws.runs),
            "weights_dir": str(ws.weights),
        }
    )

"""Describe the machine a run happened on.

Every result file carries this description, so a number in the paper can be
traced back to its GPU, CPU, package versions and commit.
"""

from __future__ import annotations

import os
import platform
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import psutil
import torch

from .paths import Workspace

GIB = 1024**3

PACKAGES = (
    "torch",
    "torchvision",
    "ultralytics",
    "numpy",
    "onnx",
    "onnxruntime",
    "onnxruntime-gpu",
    "nvidia-modelopt",
    "tensorrt",
    "tensorrt-cu12",
    "tensorrt-cu13",
)


def package_versions(names: tuple[str, ...] = PACKAGES) -> dict[str, str | None]:
    """Return the installed version of each package, or None if it is missing."""
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def cpu_name() -> str:
    """Return the CPU model name."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def gpu_list() -> list[dict[str, object]]:
    """Return the name and memory of every CUDA device."""
    gpus = []
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        gpus.append({"name": properties.name, "memory_gib": round(properties.total_memory / GIB, 1)})
    return gpus


def git_commit(repo: Path) -> str | None:
    """Return the checked-out commit by reading the .git folder, or None outside a clone."""
    git = repo / ".git"
    if not (git / "HEAD").is_file():
        return None
    head = (git / "HEAD").read_text(encoding="utf-8").strip()
    if not head.startswith("ref: "):
        return head  # detached HEAD holds the commit itself
    ref = head.removeprefix("ref: ")
    if (git / ref).is_file():
        return (git / ref).read_text(encoding="utf-8").strip()
    if (git / "packed-refs").is_file():
        for line in (git / "packed-refs").read_text(encoding="utf-8").splitlines():
            if line.endswith(f" {ref}"):
                return line.split(" ", 1)[0]
    return None


def describe_machine(ws: Workspace) -> dict[str, object]:
    """Return platform, hardware, package versions and commit as a JSON-ready dict."""
    return {
        "platform": ws.platform,
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(ws.repo),
        "python": platform.python_version(),
        "os": platform.platform(),
        "cuda": torch.version.cuda,
        "gpus": gpu_list(),
        "cpu": {"name": cpu_name(), "logical_cores": os.cpu_count()},
        "ram_gib": round(psutil.virtual_memory().total / GIB, 1),
        "packages": package_versions(),
    }

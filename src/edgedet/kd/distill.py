"""The distillation run of notebook 03."""

from __future__ import annotations

import yaml

from edgedet.train import Run
from edgedet.utils.paths import Workspace


def load_run(ws: Workspace) -> Run:
    """Return the student run that configs/kd.yaml describes."""
    config = yaml.safe_load((ws.repo / "configs" / "kd.yaml").read_text(encoding="utf-8"))
    return Run(config["student"], config["weights"], {"dis": config["dis"]}, teacher=config["teacher"])

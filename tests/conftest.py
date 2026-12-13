"""Shared test setup. Ultralytics has to be configured before it is first imported."""

from pathlib import Path

import pytest

from edgedet.utils.paths import Workspace, configure_ultralytics, workspace

REPO = Path(__file__).resolve().parents[1]
WORKSPACE = workspace(REPO)
configure_ultralytics(WORKSPACE)


@pytest.fixture(scope="session")
def ws() -> Workspace:
    """Workspace of this clone, shared so that weights and coco8 are downloaded once."""
    return WORKSPACE

"""Download a dataset version from Roboflow Universe.

Only the public REST API is used, so no extra package is needed. The API key is
free. It is looked up in this order:

1. the environment variable ROBOFLOW_API_KEY,
2. the secret store of Colab or Kaggle, under the same name,
3. the file ~/.roboflow/edgeai_key on a local machine.

The key is sent in a header and never printed, because notebook outputs are
public.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import yaml

from edgedet.utils.fetch import fetch
from edgedet.utils.paths import detect_platform

API = "https://api.roboflow.com"
KAGGLE_INPUT = Path("/kaggle/input")
SECRET = "ROBOFLOW_API_KEY"
KEY_FILE = Path.home() / ".roboflow" / "edgeai_key"


def api_key() -> str:
    """Return the Roboflow key, or explain where to put it."""
    if key := os.environ.get(SECRET):
        return key.strip()
    platform = detect_platform()
    try:
        if platform == "colab":
            from google.colab import userdata

            return userdata.get(SECRET).strip()
        if platform == "kaggle":
            from kaggle_secrets import UserSecretsClient

            return UserSecretsClient().get_secret(SECRET).strip()
    except Exception as error:
        raise RuntimeError(
            f"The secret {SECRET} is missing. Create a free key at https://app.roboflow.com "
            f"and add it to the secrets of this notebook under that name."
        ) from error
    if KEY_FILE.is_file():
        return KEY_FILE.read_text(encoding="utf-8").strip()
    raise RuntimeError(f"No Roboflow key found. Set {SECRET} or write the key to {KEY_FILE}.")


def _export(project: str, version: int, attempts: int = 30) -> dict:
    """Ask for the YOLO export. Roboflow builds it on the first request, so this may take a while."""
    request = urllib.request.Request(
        f"{API}/{project}/{version}/yolov8", headers={"Authorization": f"Bearer {api_key()}"}
    )
    for _ in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                answer = json.load(response)
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"Roboflow answered {error.code} for {project}/{version}.") from None
        if "export" in answer:
            return answer["export"]
        time.sleep(10)
    raise TimeoutError(f"Roboflow did not finish the export of {project}/{version}.")


def attached_copy(project: str, version: int, root: Path = KAGGLE_INPUT) -> Path | None:
    """Return a copy of the export that is attached to the Kaggle notebook, or None.

    A Roboflow export names its project and version in data.yaml, so the copy
    is recognized by its content and not by its folder name.
    """
    for path in root.rglob("data.yaml"):
        origin = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("roboflow", {})
        if (f"{origin.get('workspace')}/{origin.get('project')}", origin.get("version")) == (project, version):
            return path.parent
    return None


def local_copy(project: str, version: int, folder: Path) -> Path:
    """Return the folder below `folder` that the export is downloaded to."""
    return folder / project.replace("/", "_") / f"v{version}"


def available(project: str, version: int, folder: Path) -> bool:
    """Return True if this session can get the export: a copy is at hand, or a Roboflow key is."""
    if attached_copy(project, version) or (local_copy(project, version, folder) / "data.yaml").is_file():
        return True
    try:
        api_key()
    except RuntimeError:
        return False
    return True


def download(project: str, version: int, folder: Path) -> Path:
    """Return the folder that holds the export, after downloading it if needed."""
    if copy := attached_copy(project, version):
        return copy
    target = local_copy(project, version, folder)
    if (target / "data.yaml").is_file():
        return target
    archive = fetch(_export(project, version)["link"], target.with_suffix(".zip"))
    with zipfile.ZipFile(archive) as content:
        content.extractall(target)
    archive.unlink()
    return target

"""Read and write the JSON files that every table and figure is built from."""

from __future__ import annotations

import json
from pathlib import Path


def write_json(path: Path, content: dict) -> Path:
    """Write `content` to `path`.

    The file is written under a temporary name and then renamed. A session that
    dies halfway cannot leave a broken file behind.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    text = json.dumps(content, indent=2, ensure_ascii=False) + "\n"
    temporary.write_text(text, encoding="utf-8", newline="\n")
    temporary.replace(path)
    return path


def read_json(path: Path) -> dict:
    """Return the content of `path`, or an empty dict if the file does not exist."""
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

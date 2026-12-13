"""Download large files over an unreliable connection."""

from __future__ import annotations

import time
import urllib.error
import urllib.request
from pathlib import Path


def fetch(url: str, path: Path, attempts: int = 60, pause: float = 15.0) -> Path:
    """Download `url` to `path` and return `path`.

    The data goes to a .part file. After a lost connection the download
    continues at the last byte, in this call or in a later one. The file gets
    its final name only when it is complete.
    """
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    for attempt in range(1, attempts + 1):
        try:
            _continue(url, part)
            return part.replace(path)
        except urllib.error.HTTPError:
            raise  # the server answered, so waiting does not help
        except OSError as error:  # covers timeouts, resets and failed name lookups
            if attempt == attempts:
                raise
            print(f"{path.name}: connection lost ({type(error).__name__}), attempt {attempt} of {attempts}")
            time.sleep(pause)


def _continue(url: str, part: Path) -> None:
    """Append the missing bytes to `part` and raise an error if some are still missing."""
    done = part.stat().st_size if part.is_file() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"})
    try:
        response = urllib.request.urlopen(request, timeout=60)
    except urllib.error.HTTPError as error:
        if error.code == 416 and done:  # nothing is left to send
            return
        raise
    with response:
        resumes = response.status == 206
        expected = int(response.headers.get("Content-Length", 0)) + (done if resumes else 0)
        with part.open("ab" if resumes else "wb") as file:
            while block := response.read(1 << 20):
                file.write(block)
    if part.stat().st_size < expected:
        raise ConnectionError(f"{part.stat().st_size} of {expected} bytes received")

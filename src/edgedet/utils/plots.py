"""Colours and the look shared by all figures.

The colours are a fixed list. A series takes them in this order, so that
neighbouring colours stay distinguishable for colour-blind readers. Text is
always written in the gray tones, never in the colour of a series.
"""

from __future__ import annotations

from pathlib import Path

# Blue, orange, aqua, yellow.
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600")
# Text, secondary text, grid lines, the zero line of an axis, and marks that only give context.
INK, MUTED, GRID, BASELINE, CONTEXT = "#191919", "#666666", "#e4e4e4", "#c2c2c2", "#9a9a9a"


def style(axis) -> None:
    """Remove the frame of an axis and make its ticks quiet."""
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(which="both", colors=MUTED, length=0, labelsize=9)
    axis.set_axisbelow(True)


def save(figure, path: Path, formats: tuple[str, ...] = ("png",)) -> list[Path]:
    """Write the figure once for each format and close it. `path` is given without a suffix or with any suffix.

    A PDF is written without its creation date, so that the same data give the same file.
    """
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for suffix in formats:
        target = path.with_suffix(f".{suffix}")
        metadata = {"CreationDate": None} if suffix == "pdf" else None
        figure.savefig(target, dpi=200, facecolor="white", metadata=metadata)
        written.append(target)
    plt.close(figure)
    return written

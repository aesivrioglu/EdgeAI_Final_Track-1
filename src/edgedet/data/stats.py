"""Statistics, figures and sample grids of the built dataset."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

from edgedet.data.boxes import read_labels

SOURCES = ("visdrone", "landing")
# COCO calls a box small below 32 x 32 pixels. Aerial people are smaller still, hence the extra step at 16.
SIZE_LIMITS = (8, 16, 32, 96)


def load_boxes(data_yaml: Path) -> dict[str, dict[str, np.ndarray]]:
    """Read every label file of the dataset.

    Returns per split a table with one entry per box (source, class, side) and
    the number of images per source. `side` is the square root of the box area
    as a share of the longer image side. Multiplied by the input resolution it
    gives the size in pixels that the detector sees.
    """
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(data["path"])
    table = {}
    for split in ("train", "val", "test"):
        if split not in data:
            continue
        sources, classes, sides = [], [], []
        images = dict.fromkeys(SOURCES, 0)
        for path in sorted((root / data[split]).glob("*.jpg")):
            source = path.name.split("_", 1)[0]
            images[source] += 1
            width, height = Image.open(path).size  # reads the header only
            rows = read_labels(root / "labels" / split / f"{path.stem}.txt")
            sources += [source] * len(rows)
            classes.append(rows[:, 0].astype(int))
            sides.append(np.sqrt(rows[:, 3] * width * rows[:, 4] * height) / max(width, height))
        table[split] = {
            "source": np.array(sources, dtype=object),
            "class": np.concatenate(classes),
            "side": np.concatenate(sides),
            "images": images,
        }
    return table


def summarize(table: dict, names: dict[int, str], resolutions: tuple[int, ...] = (640, 960)) -> dict:
    """Return image counts, boxes per class and source, and box sizes at each input resolution."""
    summary = {}
    for split, t in table.items():
        boxes = {
            source: {name: int(((t["source"] == source) & (t["class"] == i)).sum()) for i, name in names.items()}
            for source in SOURCES
        }
        sizes = {}
        for imgsz in resolutions:
            sizes[str(imgsz)] = {}
            for i, name in names.items():
                side = t["side"][t["class"] == i] * imgsz
                if len(side):
                    sizes[str(imgsz)][name] = {
                        "median_px": round(float(np.median(side)), 1),
                        **{f"share_below_{limit}px": round(float((side < limit).mean()), 4) for limit in SIZE_LIMITS},
                    }
        summary[split] = {"images": t["images"], "boxes": boxes, "box_size": sizes}
    return summary


# The first three colours stay distinguishable for colour-blind readers. Text stays in grey tones.
COLORS = {"train": "#257de0", "val": "#f47230", "test": "#00b894"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def _style(axis) -> None:
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(which="both", colors=MUTED, length=0, labelsize=9)
    axis.set_axisbelow(True)


def plot_class_counts(summary: dict, names: dict[int, str], path: Path) -> None:
    """Number of boxes per class and split. The scale is logarithmic, so dots are used and not bars."""
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6.4, 2.6), layout="constrained")
    rows = list(names.values())[::-1]
    for offset, split in zip((0.22, 0, -0.22), summary):
        totals = [sum(summary[split]["boxes"][s][name] for s in SOURCES) for name in rows]
        y = np.arange(len(rows)) + offset
        axis.plot(totals, y, "o", color=COLORS[split], markersize=8, label=split)
        for value, height in zip(totals, y):
            axis.annotate(f"{value:,}", (value, height), (8, 0), textcoords="offset points", va="center",
                          fontsize=8, color=INK)  # fmt: skip
    axis.set_xscale("log")
    axis.set_xlim(right=axis.get_xlim()[1] * 2)
    axis.set_yticks(range(len(rows)), rows)
    axis.tick_params(axis="y", labelcolor=INK)
    axis.set_xlabel("Boxes (logarithmic scale)", color=MUTED, fontsize=9)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    _style(axis)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncols=3, frameon=False, fontsize=9, labelcolor=INK)
    _save(figure, path)


def plot_box_sizes(table: dict, names: dict[int, str], path: Path, split: str = "train", imgsz: int = 960) -> None:
    """Distribution of the box size in input pixels, one panel per class."""
    import matplotlib.pyplot as plt

    bins = np.geomspace(2, 1024, 37)
    figure, axes = plt.subplots(1, len(names), figsize=(8.4, 2.3), sharex=True, sharey=True, layout="constrained")
    for axis, (i, name) in zip(axes, names.items()):
        side = table[split]["side"][table[split]["class"] == i] * imgsz
        axis.hist(side, bins=bins, weights=np.full(len(side), 100 / max(len(side), 1)), color=COLORS["train"],
                  edgecolor="white", linewidth=0.5)  # fmt: skip
        axis.axvline(32, color=MUTED, linewidth=1.2, linestyle=(0, (6, 4)))
        axis.set_xscale("log", base=2)
        axis.set_xticks([4, 16, 64, 256], ["4", "16", "64", "256"])
        median = f"median {np.median(side):.0f} px" if len(side) else "no boxes"
        axis.set_title(f"{name}, {median}", fontsize=9.5, color=INK, loc="left")
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        _style(axis)
    axes[0].set_ylabel("Share of boxes (%)", color=MUTED, fontsize=9)
    axes[0].annotate("32 px", (32, 0.96), (4, 0), xycoords=("data", "axes fraction"), textcoords="offset points",
                     fontsize=8, color=MUTED, va="top")  # fmt: skip
    figure.supxlabel(f"Square root of the box area at {imgsz} px input", color=MUTED, fontsize=9)
    _save(figure, path)


def _save(figure, path: Path) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200, facecolor="white")
    plt.close(figure)


# Box colours of the sample grids in BGR: vehicle green, human yellow, UAP blue, UAI red.
BOX_COLORS = ((0, 220, 0), (0, 230, 255), (255, 120, 0), (40, 40, 255))


def sample_grid(
    data_yaml: Path, split: str, source: str, path: Path, columns: int = 4, rows: int = 4, seed: int = 0
) -> None:
    """Save a grid of random images with their labels drawn in."""
    root = Path(yaml.safe_load(data_yaml.read_text(encoding="utf-8"))["path"])
    images = sorted((root / "images" / split).glob(f"{source}_*.jpg"))
    chosen = np.random.default_rng(seed).choice(len(images), min(columns * rows, len(images)), replace=False)
    tiles = [_draw(images[i], root / "labels" / split) for i in sorted(chosen)]
    tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % columns)
    grid = np.vstack([np.hstack(tiles[i : i + columns]) for i in range(0, len(tiles), columns)])
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])


def _draw(image_path: Path, labels: Path, width: int = 480, height: int = 270) -> np.ndarray:
    """Return the image with its boxes, fitted into a tile of fixed size."""
    image = cv2.imread(str(image_path))
    scale = min(width / image.shape[1], height / image.shape[0])
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = image.shape[:2]
    for c, cx, cy, bw, bh in read_labels(labels / f"{image_path.stem}.txt"):
        low = (int((cx - bw / 2) * w), int((cy - bh / 2) * h))
        high = (int((cx + bw / 2) * w), int((cy + bh / 2) * h))
        cv2.rectangle(image, low, high, BOX_COLORS[int(c)], 1)
    tile = np.full((height, width, 3), 255, dtype=np.uint8)
    top, left = (height - h) // 2, (width - w) // 2
    tile[top : top + h, left : left + w] = image
    return tile

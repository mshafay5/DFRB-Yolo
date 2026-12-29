"""Annotation density, box size and overlap of a YOLO-format dataset (Table 4).

python scripts/dataset_stats.py data/nutritrack/raw/labels --exclude Tag
"""

import argparse
import json
from pathlib import Path

import numpy as np


def overlaps(boxes: np.ndarray, threshold: float = 0.10) -> np.ndarray:
    """Mark boxes whose class-agnostic IoU with another box in the image reaches the threshold."""
    centre, size = boxes[:, :2], boxes[:, 2:]
    low, high = centre - size / 2, centre + size / 2
    sides = np.clip(np.minimum(high[:, None], high[None]) - np.maximum(low[:, None], low[None]), 0, None)
    shared = sides.prod(axis=2)
    area = size.prod(axis=1)
    iou = shared / (area[:, None] + area[None] - shared)
    np.fill_diagonal(iou, 0)
    return (iou >= threshold).any(axis=1)


def statistics(images: list[np.ndarray]) -> dict:
    """Summarise a list of (n, 4) arrays of normalised centre x, centre y, width and height."""
    density = np.array([len(boxes) for boxes in images])
    area = 100 * np.concatenate([boxes[:, 2:].prod(axis=1) for boxes in images])
    flags = [overlaps(boxes) for boxes in images if len(boxes)]
    return {
        "images": len(images),
        "boxes": int(density.sum()),
        "boxes_per_image_median_q1_q3": np.percentile(density, [50, 25, 75]).tolist(),
        "multi_object_images_percent": 100 * float(np.mean(density >= 2)),
        "area_percent_median_q1_q3": np.percentile(area, [50, 25, 75]).tolist(),
        "small_percent": 100 * float(np.mean(area < 1)),
        "medium_percent": 100 * float(np.mean((area >= 1) & (area < 10))),
        "large_percent": 100 * float(np.mean(area >= 10)),
        "overlap_images_percent": 100 * sum(f.any() for f in flags) / len(images),
        "overlap_boxes_percent": 100 * float(np.concatenate(flags).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--exclude", help='skip label files whose name contains this text, for example "Tag"')
    args = parser.parse_args()
    files = [f for f in sorted(args.labels.glob("*.txt")) if not (args.exclude and args.exclude in f.stem)]
    if not files:
        parser.error(f"no label files in {args.labels}")
    rows = [[line.split()[1:5] for line in f.read_text().splitlines() if line.strip()] for f in files]
    print(json.dumps(statistics([np.array(r, float).reshape(-1, 4) for r in rows]), indent=2))


if __name__ == "__main__":
    main()

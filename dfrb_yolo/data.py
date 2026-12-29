"""NutriTrack loading and plant-disjoint partitioning."""

import random
from pathlib import Path

import pandas as pd
import yaml

ROUNDS = {"2026-05-12": 1, "2026-06-30": 2, "2026-07-07": 3}
CANOPY_VIEWS = ["Low", "Mid", "High"]
# The nine Fold 1 (held-out) plants named in Figure 7. The paper does not name the tenth.
PAPER_TEST_PLANTS = [
    "P1C2004", "P1C2005", "P1C2009", "P1C2013", "P1C2026", "P1C2027", "P1C2036", "P1C2040", "P1C2042",
]  # fmt: skip


def read_manifest(root: str | Path) -> pd.DataFrame:
    """Return one row per canopy image. Photographs of the identification tag are left out.

    ``manifest.csv`` needs ``plant_id``, ``view``, ``image_path`` and either ``round`` or ``capture_date``.
    ``label_path`` is optional; without it the result has no ``label`` column.
    """
    root = Path(root).resolve()
    table = pd.read_csv(root / "manifest.csv", dtype=str)
    table = table[table["view"].isin(CANOPY_VIEWS)].reset_index(drop=True)
    if "round" in table:
        table["round"] = table["round"].astype(int)
    else:
        unknown = set(table["capture_date"]) - set(ROUNDS)
        if unknown:
            raise ValueError(f"no scouting round known for {sorted(unknown)}; add a round column to manifest.csv")
        table["round"] = table["capture_date"].map(ROUNDS)
    kinds = [kind for kind in ("image", "label") if f"{kind}_path" in table]
    for kind in kinds:
        table[kind] = [root / p for p in table[f"{kind}_path"]]
        missing = [str(p) for p in table[kind] if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} {kind} file(s) missing, first: {missing[0]}")
    return table[["plant_id", "round", "view", *kinds]]


def read_names(root: str | Path) -> dict[int, str]:
    """Read the class list in class-id order."""
    lines = (Path(root) / "obj.names").read_text(encoding="utf-8").splitlines()
    return dict(enumerate(line.strip() for line in lines if line.strip()))


def read_class_ids(label: str | Path) -> list[int]:
    """Return the class id of every box in a YOLO label file."""
    return [int(line.split()[0]) for line in Path(label).read_text(encoding="utf-8").splitlines() if line.strip()]


def plant_folds(plants, k: int = 5, seed: int = 0, first_fold=None) -> list[list[str]]:
    """Assign every plant to exactly one of ``k`` folds. ``first_fold`` fixes the plants of Fold 1."""
    plants = sorted(set(plants))
    first = sorted(set(first_fold or []))
    if set(first) - set(plants):
        raise ValueError(f"unknown plants in the first fold: {sorted(set(first) - set(plants))}")
    rest = [p for p in plants if p not in first]
    random.Random(seed).shuffle(rest)
    n = k - 1 if first else k
    if len(rest) < n:
        raise ValueError(f"{len(plants)} plants are too few for {k} folds")
    folds = [sorted(rest[i::n]) for i in range(n)]
    return [first, *folds] if first else folds


def write_partition(table: pd.DataFrame, test_plants, names: dict[int, str], folder: str | Path) -> Path:
    """Write image lists and an Ultralytics data file in which no plant is on both sides."""
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    held_out = table["plant_id"].isin(set(test_plants))
    if held_out.all() or not held_out.any():
        raise ValueError("both partitions need at least one plant")
    for name, rows in (("train", table[~held_out]), ("test", table[held_out])):
        lines = "".join(f"{Path(p).as_posix()}\n" for p in rows["image"])
        (folder / f"{name}.txt").write_text(lines, encoding="utf-8")
    # The paper has no separate validation partition, so "val" is the held-out partition.
    config = {"path": folder.as_posix(), "train": "train.txt", "val": "test.txt", "test": "test.txt", "names": names}
    path = folder / "data.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path

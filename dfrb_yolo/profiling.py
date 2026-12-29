"""Canopy-weighted plant profiles and their evaluation (paper Section 2.1.2, Eqs. 4-10 and 12).

Every function takes and returns pandas tables. The starting point is a count table with one row
per available image: ``plant_id``, ``round``, ``view`` and one column of instance counts per class.
"""

import numpy as np
import pandas as pd

CLASSES = ["Healthy Leaf", "Nutrient Deficiency", "Leaf Curl"]
VIEW_WEIGHTS = {"Low": 1, "Mid": 2, "High": 3}
_ALIASES = {"healthy": "Healthy Leaf"}  # the public subset calls this class "Healthy"


def class_columns(names: dict[int, str]) -> dict[int, str]:
    """Map a detector's class ids to ``CLASSES``, whatever their order."""
    columns = {int(i): _ALIASES.get(name.lower(), name) for i, name in names.items()}
    if sorted(columns.values()) != sorted(CLASSES):
        raise ValueError(f"expected the classes {CLASSES}, got {list(names.values())}")
    return columns


def count_table(images: pd.DataFrame, class_ids: list, names: dict[int, str]) -> pd.DataFrame:
    """Count instances per image. ``class_ids[i]`` lists the class id of every box in image ``i``."""
    columns = class_columns(names)
    counts = [{columns[c]: int(np.sum(np.asarray(ids) == c)) for c in columns} for ids in class_ids]
    table = images[["plant_id", "round", "view"]].reset_index(drop=True)
    return table.join(pd.DataFrame(counts, columns=CLASSES))


def plant_profiles(counts: pd.DataFrame, weights: dict[str, float] = VIEW_WEIGHTS) -> pd.DataFrame:
    """Class percentages per plant and round (Eqs. 4-6).

    Missing views are left out of the sum. A plant-round without any instance is undefined (NaN).
    """
    unknown = set(counts["view"]) - set(weights)
    if unknown:
        raise ValueError(f"no weight for view(s) {sorted(unknown)}")
    if counts.duplicated(["plant_id", "round", "view"]).any():
        raise ValueError("more than one image for the same plant, round and view")
    keys = [counts["plant_id"], counts["round"]]
    weighted = counts[CLASSES].mul(counts["view"].map(weights), axis=0).groupby(keys).sum()
    total = weighted.sum(axis=1)
    # Multiply before dividing: equal proportions then give identical floats, so a true zero change stays zero.
    return (100 * weighted).div(total.where(total > 0), axis=0)


def round_changes(profiles: pd.DataFrame) -> pd.DataFrame:
    """Change in percentage points from the directly preceding round (Eq. 7), without imputation."""
    previous = profiles.copy()
    previous.index = previous.index.set_levels(previous.index.levels[1] + 1, level="round")
    return (profiles - previous.reindex(profiles.index)).dropna()


def round_summary(profiles: pd.DataFrame) -> pd.DataFrame:
    """Mean (Eq. 8), median and quartiles per round, with equal weight for every plant."""
    grouped = profiles.dropna().groupby("round")
    parts = {
        "mean": grouped.mean(),
        "median": grouped.median(),
        "q1": grouped.quantile(0.25),
        "q3": grouped.quantile(0.75),
    }
    table = pd.concat(parts, axis=1).swaplevel(axis=1)[CLASSES]
    table.insert(0, ("plants", ""), grouped.size())
    return table


def lin_ccc(x, y) -> float:
    """Lin's concordance correlation coefficient (Eq. 12), with 1/n moments as in Lin (1989)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    denominator = x.var() + y.var() + (x.mean() - y.mean()) ** 2
    return float(2 * np.mean((x - x.mean()) * (y - y.mean())) / denominator) if denominator else float("nan")


def agreement(truth: pd.DataFrame, predicted: pd.DataFrame, direction: bool = False) -> pd.DataFrame:
    """MAE, bias (predicted minus truth), Spearman and Lin's CCC per class (Eqs. 9 and 12).

    With ``direction=True`` the strict sign agreement of Eq. 10 is added, for tables of changes.
    """
    rows = []
    for name in CLASSES:
        pair = pd.concat({"x": truth[name], "y": predicted[name]}, axis=1).dropna()
        x, y = pair["x"], pair["y"]
        row = {
            "class": name,
            "n": len(pair),
            "mae": (y - x).abs().mean(),
            "bias": (y - x).mean(),
            "spearman": x.rank().corr(y.rank()) if len(pair) > 1 else float("nan"),
            "ccc": lin_ccc(x, y) if len(pair) > 1 else float("nan"),
        }
        if direction:
            matches = np.sign(x) == np.sign(y)
            row |= {"direction_matches": int(matches.sum()), "direction_percent": 100 * matches.mean()}
        rows.append(row)
    return pd.DataFrame(rows).set_index("class")

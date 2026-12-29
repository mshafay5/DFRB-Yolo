import numpy as np
import pandas as pd
import pytest

from dfrb_yolo.profiling import (
    CLASSES,
    agreement,
    count_table,
    lin_ccc,
    plant_profiles,
    round_changes,
    round_summary,
)

NAMES = {0: "Nutrient Deficiency", 1: "Leaf Curl", 2: "Healthy"}  # class order of the public subset


def counts(*rows):
    return pd.DataFrame(rows, columns=["plant_id", "round", "view", *CLASSES])


def profiles(values):
    index = pd.MultiIndex.from_tuples(values, names=["plant_id", "round"])
    return pd.DataFrame(list(values.values()), index=index, columns=CLASSES, dtype=float)


def test_counts_follow_class_names_not_class_ids():
    images = pd.DataFrame({"plant_id": ["A", "A"], "round": [1, 1], "view": ["Low", "Mid"]})
    table = count_table(images, [[0, 0, 2], []], NAMES)
    assert table[CLASSES].to_numpy().tolist() == [[1, 2, 0], [0, 0, 0]]
    with pytest.raises(ValueError):
        count_table(images, [[], []], {0: "Healthy", 1: "Blight"})


def test_profile_weights_the_views_and_sums_to_100():
    # H = 1*4 + 2*1 + 3*2 = 12, D = 1*2 + 2*3 + 0 = 8, C = 0 + 2*1 + 3*1 = 5
    table = plant_profiles(counts(("A", 1, "Low", 4, 2, 0), ("A", 1, "Mid", 1, 3, 1), ("A", 1, "High", 2, 0, 1)))
    assert table.loc[("A", 1)].tolist() == [48, 32, 20]


def test_missing_view_is_left_out_and_empty_plant_is_undefined():
    table = plant_profiles(counts(("A", 1, "High", 1, 1, 0), ("B", 1, "Low", 0, 0, 0)))
    assert table.loc[("A", 1)].tolist() == [50, 50, 0]
    assert table.loc[("B", 1)].isna().all()


def test_duplicate_and_unknown_views_are_errors():
    with pytest.raises(ValueError):
        plant_profiles(counts(("A", 1, "Low", 1, 0, 0), ("A", 1, "Low", 1, 0, 0)))
    with pytest.raises(ValueError):
        plant_profiles(counts(("A", 1, "Tag", 1, 0, 0)))


def test_changes_use_only_directly_adjacent_rounds():
    table = round_changes(
        profiles({("A", 1): [80, 10, 10], ("A", 2): [50, 40, 10], ("B", 1): [90, 5, 5], ("B", 3): [60, 20, 20]})
    )
    assert table.index.tolist() == [("A", 2)]
    assert table.loc[("A", 2)].tolist() == [-30, 30, 0]


def test_equal_proportions_give_an_exact_zero_change():
    table = plant_profiles(counts(("A", 1, "Low", 1, 1, 1), ("A", 2, "High", 7, 7, 7)))
    assert (round_changes(table).to_numpy() == 0).all()


def test_round_summary_gives_every_plant_the_same_weight():
    table = round_summary(profiles({("A", 1): [100, 0, 0], ("B", 1): [50, 50, 0], ("C", 1): [0, 50, 50]}))
    assert table.loc[1, ("plants", "")] == 3
    assert table.loc[1, "Healthy Leaf"].tolist() == [50, 50, 25, 75]


def test_agreement_matches_hand_calculation():
    x = profiles({("A", 2): [0, 1, 0], ("B", 2): [0, 2, 1], ("C", 2): [0, 3, -1]})
    y = profiles({("A", 2): [0, 2, 0], ("B", 2): [0, 3, -1], ("C", 2): [0, 4, -1]})
    table = agreement(x, y, direction=True)
    row = table.loc["Nutrient Deficiency"]
    assert (row["n"], row["mae"], row["bias"]) == (3, 1, 1)
    assert row["spearman"] == pytest.approx(1)
    assert row["ccc"] == pytest.approx(4 / 7)  # 2*(2/3) / (2/3 + 2/3 + 1)
    assert table.loc["Leaf Curl", "direction_matches"] == 2  # 0 = 0 and -1 = -1 match, +1 and -1 do not


def test_ccc_limits():
    x = np.array([1.0, 2.0, 5.0])
    assert lin_ccc(x, x) == pytest.approx(1)
    assert lin_ccc(x, -x + 2 * x.mean()) == pytest.approx(-1)

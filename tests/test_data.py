import numpy as np
import pytest
import yaml
from dataset_stats import statistics

from dfrb_yolo.data import plant_folds, read_class_ids, read_manifest, read_names, write_partition

PLANTS = [f"P1C20{i:02d}" for i in range(12)]


@pytest.fixture
def root(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    lines = ["capture_date,plant_id,view,image_path,label_path,box_count"]
    for plant in PLANTS:
        for view in ("High", "Mid", "Low", "Tag"):
            name = f"{plant}_{view}"
            (tmp_path / f"images/{name}.jpg").touch()
            (tmp_path / f"labels/{name}.txt").write_text(
                "" if view == "Tag" else "2 0.5 0.5 0.1 0.1\n0 0.2 0.2 0.1 0.1\n"
            )
            lines.append(f"2026-06-30,{plant},{view},images/{name}.jpg,labels/{name}.txt,2")
    (tmp_path / "manifest.csv").write_text("\n".join(lines))
    (tmp_path / "obj.names").write_text("Nutrient Deficiency\nLeaf Curl\nHealthy")
    return tmp_path


def test_manifest_drops_tag_photos_and_adds_the_round(root):
    table = read_manifest(root)
    assert len(table) == 3 * len(PLANTS)
    assert set(table["view"]) == {"Low", "Mid", "High"}
    assert set(table["round"]) == {2}
    assert read_class_ids(table["label"][0]) == [2, 0]
    assert read_names(root) == {0: "Nutrient Deficiency", 1: "Leaf Curl", 2: "Healthy"}


def test_missing_images_are_reported(root):
    (root / f"images/{PLANTS[0]}_Low.jpg").unlink()
    with pytest.raises(FileNotFoundError):
        read_manifest(root)


def test_folds_hold_every_plant_once_and_keep_the_fixed_first_fold():
    folds = plant_folds(PLANTS, 5, seed=0, first_fold=PLANTS[:3])
    assert folds[0] == PLANTS[:3]
    assert sorted(p for fold in folds for p in fold) == PLANTS
    assert len(folds) == 5 and all(folds)
    assert folds == plant_folds(reversed(PLANTS), 5, seed=0, first_fold=PLANTS[:3])
    with pytest.raises(ValueError):
        plant_folds(PLANTS, 5, first_fold=["unknown"])


def test_partition_never_shares_a_plant(root, tmp_path):
    path = write_partition(read_manifest(root), PLANTS[:4], read_names(root), tmp_path / "fold1")
    config = yaml.safe_load(path.read_text())
    sides = [
        {line.rsplit("/", 1)[1].split("_")[0] for line in (path.parent / config[side]).read_text().split()}
        for side in ("train", "val")
    ]
    assert sides[1] == set(PLANTS[:4])
    assert not sides[0] & sides[1]


def test_statistics_use_the_definitions_of_the_paper():
    overlapping = np.array([[0.5, 0.5, 0.2, 0.2], [0.55, 0.5, 0.2, 0.2], [0.1, 0.1, 0.05, 0.05]])  # areas 4, 4, 0.25 %
    single = np.array([[0.5, 0.5, 0.5, 0.2]])  # area 10 %, which counts as large
    result = statistics([overlapping, single])
    assert result["boxes"] == 4
    assert (result["small_percent"], result["medium_percent"], result["large_percent"]) == (25, 50, 25)
    assert result["multi_object_images_percent"] == 50
    assert result["overlap_images_percent"] == 50
    assert result["overlap_boxes_percent"] == 50

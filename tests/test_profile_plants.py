"""End-to-end profiling on simulated data with the plant and view counts of the paper's held-out set."""

import random
from types import SimpleNamespace

import pandas as pd
import profile_plants
import pytest
import torch

PLANTS = [f"P1C20{i:02d}" for i in range(10)]
# Two Round 1 plants have two views; one plant leaves after Round 1 and another after Round 2.
UNAVAILABLE = {(PLANTS[7], 1, "Low"), (PLANTS[8], 1, "Mid")}
LAST_ROUND = {PLANTS[9]: 1, PLANTS[7]: 2}
NAMES = {0: "Nutrient Deficiency", 1: "Leaf Curl", 2: "Healthy"}


@pytest.fixture
def root(tmp_path):
    rng = random.Random(0)
    rows = []
    for r in (1, 2, 3):
        for plant in PLANTS:
            for view in ("Low", "Mid", "High"):
                if r > LAST_ROUND.get(plant, 3) or (plant, r, view) in UNAVAILABLE:
                    continue
                name = f"{plant}_{r}_{view}"
                (tmp_path / f"{name}.jpg").touch()
                boxes = [f"{rng.choice([0, 1, 2])} 0.5 0.5 0.1 0.1" for _ in range(rng.randint(5, 20))]
                (tmp_path / f"{name}.txt").write_text("\n".join(boxes))
                rows.append((plant, r, view, f"{name}.jpg", f"{name}.txt"))
    columns = ["plant_id", "round", "view", "image_path", "label_path"]
    pd.DataFrame(rows, columns=columns).to_csv(tmp_path / "manifest.csv", index=False)
    (tmp_path / "obj.names").write_text("\n".join(NAMES.values()))
    return tmp_path


@pytest.fixture
def detector(monkeypatch):
    """Replace the detector by one that returns the annotations, with its classes in another order."""
    order = {0: 2, 1: 1, 2: 0}

    class Detector:
        names = {order[i]: name for i, name in NAMES.items()}

        def __init__(self, weights):
            pass

        def predict(self, path, **settings):
            with open(path.replace(".jpg", ".txt")) as file:
                classes = torch.tensor([float(order[int(line.split()[0])]) for line in file])
            return [SimpleNamespace(boxes=SimpleNamespace(cls=classes))]

    monkeypatch.setattr(profile_plants, "YOLO", Detector)


def run(root, *arguments):
    out = root / "out"
    profile_plants.main(["--root", str(root), "--out", str(out), *arguments])
    assert (out / "trajectories.png").stat().st_size > 0
    return out


def test_three_rounds_give_the_profile_and_transition_counts_of_the_paper(root, detector):
    out = run(root, "--weights", "any.pt")
    rounds = pd.read_csv(out / "rounds_gt.csv", header=[0, 1], index_col=0)
    assert rounds["plants"].iloc[:, 0].tolist() == [10, 9, 8]
    assert rounds["images"].iloc[:, 0].tolist() == [28, 27, 24]
    assert len(pd.read_csv(out / "profiles_gt.csv")) == 27
    changes = pd.read_csv(out / "changes_gt.csv")
    assert changes["round"].value_counts().to_dict() == {2: 9, 3: 8}

    # Perfect detections must give perfect agreement, whatever the class order of the detector.
    profiles = pd.read_csv(out / "agreement_profiles.csv")
    assert (profiles["n"] == 27).all() and (profiles["mae"] == 0).all()
    assert profiles["ccc"].tolist() == pytest.approx([1, 1, 1])
    assert (pd.read_csv(out / "agreement_changes.csv")["direction_matches"] == 17).all()


def test_annotations_alone_need_no_detector(root):
    out = run(root, "--plants", PLANTS[0], PLANTS[7])
    assert set(pd.read_csv(out / "profiles_gt.csv")["plant_id"]) == {PLANTS[0], PLANTS[7]}
    assert not list(out.glob("*predicted*")) and not list(out.glob("agreement*"))


def test_images_without_annotations_need_a_detector(root, detector):
    manifest = root / "manifest.csv"
    pd.read_csv(manifest).drop(columns="label_path").to_csv(manifest, index=False)
    with pytest.raises(SystemExit):
        run(root)
    out = run(root, "--weights", "any.pt")
    assert (out / "changes_predicted.csv").is_file() and not list(out.glob("*gt*"))

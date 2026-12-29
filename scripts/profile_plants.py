"""Build plant profiles from annotations and detections, compare them and plot the trajectories.

python scripts/profile_plants.py --weights runs/train/dfrb-full-s42/weights/last.pt --root data/nutritrack/raw \
    --plants P1C2005 P1C2009 P1C2013 P1C2026 P1C2027
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO

from dfrb_yolo.data import read_class_ids, read_manifest, read_names
from dfrb_yolo.profiling import agreement, count_table, plant_profiles, round_changes, round_summary

COLOURS = {"Nutrient Deficiency": "#c55a11", "Leaf Curl": "#0070b0"}


def plot_trajectories(truth, predicted, path: Path):
    """Draw one panel per plant in the style of Figure 7. Missing rounds stay empty."""
    plants = sorted(truth.index.unique("plant_id"))
    rounds = sorted(truth.index.unique("round"))
    columns = min(3, len(plants))
    lines = -(-len(plants) // columns)
    figure, axes = plt.subplots(lines, columns, figsize=(3.4 * columns, 2.8 * lines), sharey=True, squeeze=False)
    for axis in axes.flat[len(plants) :]:
        axis.set_visible(False)
    for axis, plant in zip(axes.flat, plants):
        for name, colour in COLOURS.items():
            for table, style, face, label in ((truth, "-o", colour, "GT"), (predicted, "--s", "white", "Predicted")):
                values = table.loc[plant, name].reindex(rounds)
                axis.plot(rounds, values, style, color=colour, mfc=face, label=f"{name}: {label}", markersize=5)
        axis.set_title(plant, loc="left", fontsize=10, fontweight="bold")
        axis.set_xticks(rounds, [f"R{r}" for r in rounds])
        axis.set_ylim(-3, 103)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.3)
    figure.supylabel("Canopy-weighted class proportion (%)")
    figure.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False)
    figure.set_layout_engine("constrained")
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--root", type=Path, default=Path("data/nutritrack/raw"))
    parser.add_argument("--plants", nargs="+", help="held-out plants to profile; default: every plant")
    parser.add_argument("--out", type=Path, default=Path("runs/profiles"))
    parser.add_argument("--imgsz", type=int, default=640)
    # The paper does not state its confidence and NMS thresholds. These are the Ultralytics defaults.
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    images = read_manifest(args.root)
    if args.plants:
        unknown = set(args.plants) - set(images["plant_id"])
        if unknown:
            parser.error(f"plants not in the dataset: {', '.join(sorted(unknown))}")
        images = images[images["plant_id"].isin(args.plants)].reset_index(drop=True)

    model = YOLO(args.weights)
    settings = dict(imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=args.device, verbose=False)
    detections = [model.predict(str(path), **settings)[0].boxes.cls.int().tolist() for path in images["image"]]
    truth = plant_profiles(count_table(images, [read_class_ids(p) for p in images["label"]], read_names(args.root)))
    predicted = plant_profiles(count_table(images, detections, model.names))

    args.out.mkdir(parents=True, exist_ok=True)
    tables = {
        "profiles_gt": truth,
        "profiles_predicted": predicted,
        "rounds_gt": round_summary(truth),
        "rounds_predicted": round_summary(predicted),
        "agreement_profiles": agreement(truth, predicted),
    }
    changes = round_changes(truth), round_changes(predicted)
    if len(changes[0]):
        tables["agreement_changes"] = agreement(*changes, direction=True)
    else:
        print("The data has no plant observed in two adjacent rounds, so changes cannot be evaluated.")
    for name, table in tables.items():
        table.to_csv(args.out / f"{name}.csv")
    plot_trajectories(truth, predicted, args.out / "trajectories.png")
    print(tables["agreement_profiles"].round(3).to_string())
    print(f"Tables and figure: {args.out}")


if __name__ == "__main__":
    main()

"""Build canopy-weighted plant health profiles and follow them over the scouting rounds.

python scripts/profile_plants.py                                   # profiles from the annotations
python scripts/profile_plants.py --weights path/to/last.pt         # also from detections, and compare the two

Give only held-out plants with --plants when comparing, so that no profiled plant was used for training.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO

from dfrb_yolo.data import CANOPY_VIEWS, read_class_ids, read_manifest, read_names
from dfrb_yolo.profiling import agreement, count_table, plant_profiles, round_changes, round_summary

COLOURS = {"Nutrient Deficiency": "#c55a11", "Leaf Curl": "#0070b0"}
STYLES = {"gt": ("-o", "GT"), "predicted": ("--s", "Predicted")}


def plot_trajectories(profiles: dict, views, path: Path):
    """Draw one panel per plant, as in Figure 7.

    ``profiles`` maps "gt" and/or "predicted" to profile tables and ``views`` counts the images per
    plant and round. A round without images is marked NA, one with fewer than three views with *.
    """
    plants = sorted(views.index.unique("plant_id"))
    rounds = sorted(views.index.unique("round"))
    columns = min(3, len(plants))
    lines = -(-len(plants) // columns)
    figure, axes = plt.subplots(lines, columns, figsize=(3.4 * columns, 2.8 * lines), sharey=True, squeeze=False)
    for axis in axes.flat[len(plants) :]:
        axis.set_visible(False)
    for axis, plant in zip(axes.flat, plants):
        for name, colour in COLOURS.items():
            for source, table in profiles.items():
                style, label = STYLES[source]
                face = colour if source == "gt" else "white"
                values = table.loc[plant, name].reindex(rounds)
                axis.plot(rounds, values, style, color=colour, mfc=face, label=f"{name}: {label}", markersize=5)
        ticks = []
        for r in rounds:
            available = views.get((plant, r), 0)
            ticks.append(f"R{r}*" if 0 < available < len(CANOPY_VIEWS) else f"R{r}")
            if not available:
                axis.axvline(r, color="grey", linestyle=":", linewidth=1)
                axis.text(r, 92, "NA", ha="center", color="grey", backgroundcolor="white", fontsize=8)
        axis.set_title(plant, loc="left", fontsize=10, fontweight="bold")
        axis.set_xticks(rounds, ticks)
        axis.set_xlim(rounds[0] - 0.2, rounds[-1] + 0.2)
        axis.set_ylim(-3, 103)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.3)
    figure.supylabel("Canopy-weighted class proportion (%)")
    figure.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False)
    figure.set_layout_engine("constrained")
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("data/nutritrack/raw"), help="folder with manifest.csv")
    parser.add_argument("--weights", help="detector checkpoint; without it only the annotations are profiled")
    parser.add_argument("--plants", nargs="+", help="plants to profile; default: every plant")
    parser.add_argument("--out", type=Path, default=Path("runs/profiles"))
    parser.add_argument("--imgsz", type=int, default=640)
    # The paper does not state its confidence and NMS thresholds. These are the Ultralytics defaults.
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    images = read_manifest(args.root)
    if args.plants:
        unknown = set(args.plants) - set(images["plant_id"])
        if unknown:
            parser.error(f"plants not in the dataset: {', '.join(sorted(unknown))}")
        images = images[images["plant_id"].isin(args.plants)].reset_index(drop=True)

    counts = {}
    if "label" in images:
        counts["gt"] = count_table(images, [read_class_ids(p) for p in images["label"]], read_names(args.root))
    if args.weights:
        model = YOLO(args.weights)
        settings = dict(imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=args.device, verbose=False)
        detections = [model.predict(str(path), **settings)[0].boxes.cls.int().tolist() for path in images["image"]]
        counts["predicted"] = count_table(images, detections, model.names)
    if not counts:
        parser.error("the manifest has no label_path column, so --weights is needed")

    profiles = {source: plant_profiles(table) for source, table in counts.items()}
    changes = {source: round_changes(table) for source, table in profiles.items()}
    tables = {}
    for source in counts:
        rounds = round_summary(profiles[source])
        rounds.insert(1, ("images", ""), images.groupby("round").size())
        tables[f"counts_{source}"] = counts[source].set_index(["plant_id", "round", "view"])
        tables[f"profiles_{source}"] = profiles[source]
        tables[f"changes_{source}"] = changes[source]
        tables[f"rounds_{source}"] = rounds
    if len(counts) == 2:
        tables["agreement_profiles"] = agreement(profiles["gt"], profiles["predicted"])
        if len(changes["gt"]):
            tables["agreement_changes"] = agreement(changes["gt"], changes["predicted"], direction=True)

    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.out / f"{name}.csv")
    plot_trajectories(profiles, images.groupby(["plant_id", "round"]).size(), args.out / "trajectories.png")

    for name in tables:
        if name.startswith(("profiles", "agreement")):
            print(f"\n{name}\n{tables[name].round(2).to_string()}")
    if not any(len(table) for table in changes.values()):
        print("\nNo plant was observed in two adjacent rounds, so there are no changes to report.")
    print(f"\nTables and figure: {args.out}")


if __name__ == "__main__":
    main()

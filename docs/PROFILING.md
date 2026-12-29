# Plant health profiling

This page explains how leaf-level boxes become a health profile per plant (Section 2.1.2 of the paper). The calculations
are in [`dfrb_yolo/profiling.py`](../dfrb_yolo/profiling.py) and the command is
[`scripts/profile_plants.py`](../scripts/profile_plants.py).

## Run it

```bash
# From the annotations. No trained model is needed.
python scripts/profile_plants.py

# From the annotations and from detections, with a comparison of the two
python scripts/profile_plants.py --weights path/to/last.pt --plants P1C2005 P1C2009 P1C2013 P1C2026 P1C2027
```

Use only held-out plants for a comparison, so that no profiled plant was used for training.

## Steps

| Step | Equation | Function |
|---|---|---|
| Count the boxes of each class in every canopy image | | `count_table` |
| Weight the views (Low 1, Mid 2, High 3), sum them, normalise to 100% | 4-6 | `plant_profiles` |
| Subtract the profile of the directly preceding round | 7 | `round_changes` |
| Mean, median and quartiles over the plants of a round | 8 | `round_summary` |
| MAE, bias, Spearman, Lin's CCC and direction agreement | 9, 10, 12 | `agreement` |

- A missing view is left out of the sum. A missing round is not filled in, and rounds that are not adjacent are not paired.
- An image without boxes counts as zero. A plant-round without any box has no profile.
- Direction agreement compares strict signs: increase, decrease or exactly zero.

## Worked example

Annotated boxes of plant P1C2005 on 30 June 2026, from the public subset:

| View | Weight | Healthy Leaf | Nutrient Deficiency | Leaf Curl |
|---|---:|---:|---:|---:|
| Low | 1 | 0 | 10 | 1 |
| Mid | 2 | 1 | 3 | 0 |
| High | 3 | 3 | 9 | 4 |
| **Weighted sum** | | 11 | 43 | 13 |
| **Profile** (sum / 67) | | 16.42% | 64.18% | 19.40% |

## Output

Files are written to `runs/profiles`. `*` is `gt` for annotations or `predicted` for detections.

| File | Content |
|---|---|
| `counts_*.csv` | boxes per class in every image |
| `profiles_*.csv` | class percentages per plant and round |
| `changes_*.csv` | change from the preceding round, in percentage points |
| `rounds_*.csv` | plants, images, mean, median and quartiles per round (Table 3) |
| `agreement_profiles.csv`, `agreement_changes.csv` | detections against annotations (Table 2) |
| `trajectories.png` | one panel per plant (Figure 7); NA marks a missing round, `*` fewer than three views |

The public subset has one round, so its change tables are empty until the full dataset is released.

## Your own plants

Put a `manifest.csv` in a folder and pass the folder with `--root`:

```csv
plant_id,round,view,image_path
P01,1,Low,images/P01_1_low.jpg
P01,1,Mid,images/P01_1_mid.jpg
P01,1,High,images/P01_1_high.jpg
```

Add a `label_path` column with YOLO label files, and an `obj.names` class list, to compare with annotations. The classes
must be Healthy Leaf (or Healthy), Nutrient Deficiency and Leaf Curl.

# Datasets

## NutriTrack

**The public release is partial.** The full dataset will be shared when the study is complete, as a new version under the
same DOI: [10.6084/m9.figshare.35487442](https://doi.org/10.6084/m9.figshare.35487442).

| | Used in the paper | Public subset (Figshare version 2) |
|---|---|---|
| Plants | 46 | 20 |
| Scouting rounds | 12 May, 30 June and 7 July 2026 | 30 June 2026 |
| Canopy images (low, mid, high) | 387 | 60 |
| Boxes on canopy images | 5,841 | 652 |
| Healthy / Nutrient Deficiency / Leaf Curl | 2,508 / 2,041 / 1,292 | 174 / 331 / 147 |

The subset also has 20 photographs of plant identification tags. They carry the remaining 10 of its 662 boxes and are not
canopy views, so `prepare_nutritrack.py` leaves them out.

Class ids in the subset are 0 Nutrient Deficiency, 1 Leaf Curl and 2 Healthy. The code matches classes by name.

### Partitions

The paper holds out 10 plants (79 images) and trains on 36 (308 images). Figure 7 names nine of the ten; five of those are
in the public subset, and `prepare_nutritrack.py` uses them as fold 1. The other folds are assigned at random with a fixed
seed, because the paper does not list them.

## Public benchmarks

Get these from their authors. The paper reports image counts, not file lists, so its exact partitions cannot be rebuilt
from the text.

| Dataset | Training | Evaluation | Reference |
|---|---:|---:|---|
| Tomato-Village (object detection variant) | 1,436 | 360 | [Gehlot et al., 2023](https://doi.org/10.1007/s00530-023-01158-y) |
| FieldPlant | 4,125 | 1,031 | [Moupojou et al., 2023](https://doi.org/10.1109/ACCESS.2023.3263042) |
| PlantDoc | 2,328 | 237 | [Singh et al., 2020](https://doi.org/10.1145/3371158.3371196) |

For Tomato-Village, keep all augmented copies of one source photograph in the same partition.

`python scripts/dataset_stats.py <labels folder>` computes the density, size and overlap statistics of Table 4.

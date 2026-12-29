# DFRB-YOLO11m

[![Tests](https://github.com/mshafay5/DFRB-Yolo/actions/workflows/tests.yml/badge.svg)](https://github.com/mshafay5/DFRB-Yolo/actions/workflows/tests.yml)
[![Dataset](https://img.shields.io/badge/dataset-Figshare-556472)](https://doi.org/10.6084/m9.figshare.35487442)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue)](LICENSE)

Code for **A Spatio-temporal Profiling Framework for Longitudinal Tomato Health Tracking via Dual-Field Refinement**

Muhammad Shafay, Muhammad Fahad Nasir, Naoufel Werghi, Yusra Abdulrahman<br>
Khalifa University of Science and Technology, Abu Dhabi, United Arab Emirates

DFRB-YOLO11m detects healthy leaves, nutrient deficiency symptoms and leaf curl in photographs of greenhouse tomato
plants. A canopy-weighted procedure then turns the detections into a health profile per plant, which can be followed
from one scouting round to the next.

> [!IMPORTANT]
> **The public dataset is a partial release.** It has 20 plants from the second scouting round. The full NutriTrack
> dataset will be shared when the study is complete, under the same DOI:
> [10.6084/m9.figshare.35487442](https://doi.org/10.6084/m9.figshare.35487442).
<!--
> [!NOTE]
> This code was written from the method description in the paper. It has not been used to regenerate the reported
> results, and trained weights are not available yet. Settings the paper does not state are listed in
> [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).
-->

## Method

**Detector.** A Dual Field Refinement Block (DFRB) follows the neck C3k2 stages of YOLO11m at P3 and P4. It splits the
channels between a local-detail branch and a wide-context branch, then adds the fused result back to its input.

```mermaid
flowchart LR
    X["C3k2 features X"] --> S["Channel split"]
    S -->|"75% at P3, 50% at P4"| L["Depthwise 3x3 + 1x1 + identity<br/>SiLU, pointwise 1x1"]
    S -->|"remaining channels"| G["Depthwise 9x9<br/>SiLU, pointwise 1x1"]
    L --> C["Concat, pointwise 1x1"]
    G --> C
    C -->|"scale γ"| A(("+"))
    X --> A
    A --> Y["Detect head and next stage"]
```

The last pointwise convolution starts at zero, so the block is an identity mapping at the start of training and the
pretrained YOLO11m behaviour is preserved. At inference the three local paths merge into one depthwise 3x3 convolution.

| Model (3 classes, 640 px, fused) | Parameters | GFLOPs |
|---|---:|---:|
| YOLO11m | 20.03 M | 67.7 |
| DFRB-YOLO11m | 20.57 M | 70.4 |

**Plant profiles.** Instance counts from the low, mid and high canopy views are weighted 1, 2 and 3, summed, and
normalised to percentages per plant and round. Profiles from annotations and from detections are built independently and
then compared.

## Reported results

These values are quoted from the paper, on a 0 to 1 scale. All tables are in [docs/RESULTS.md](docs/RESULTS.md).

| Dataset | YOLO11m mAP50 | DFRB-YOLO11m mAP50 | YOLO11m mAP50-95 | DFRB-YOLO11m mAP50-95 |
|---|---:|---:|---:|---:|
| NutriTrack | 0.6077 | **0.6790** | 0.3914 | **0.4665** |
| PlantDoc | 0.6835 | **0.7181** | 0.5421 | **0.5643** |
| FieldPlant | 0.6571 | **0.6710** | 0.5200 | **0.5226** |
| Tomato-Village | 0.3672 | **0.4275** | 0.1778 | **0.2007** |
| NutriTrack, mean of 5 plant-disjoint folds | 0.5981 | **0.6302** | 0.4231 | **0.4514** |

The public subset cannot reproduce these numbers: it has 60 canopy images from one round, against 387 images from three
rounds in the paper.

## Installation

Python 3.10 or newer. Install [PyTorch](https://pytorch.org/get-started/locally/) for your GPU first, then:

```bash
git clone https://github.com/mshafay5/DFRB-Yolo.git
cd DFRB-Yolo
pip install -e .
```

## Usage

**1. Get the data.** This downloads the public subset (278 MB), verifies its checksum and writes five partitions in which
no plant appears on both sides.

```bash
python scripts/prepare_nutritrack.py
```

**2. Train.** The YOLO11m weights are downloaded on first use.

```bash
python scripts/train.py --data data/nutritrack/fold1/data.yaml                      # DFRB-YOLO11m
python scripts/train.py --data data/nutritrack/fold1/data.yaml --model yolo11m.pt   # baseline
```

**3. Evaluate.**

```bash
python scripts/evaluate.py --weights runs/train/dfrb-full-s42/weights/last.pt --data data/nutritrack/fold1/data.yaml
```

**4. Build plant health profiles.** Without `--weights`, this profiles the annotations and needs no trained model. With
it, profiles from detections are added and compared with the annotations.

```bash
python scripts/profile_plants.py
python scripts/profile_plants.py --weights runs/train/dfrb-full-s42/weights/last.pt --plants P1C2005 P1C2009 P1C2013 P1C2026 P1C2027
```

The output is tables of profiles, changes between rounds, round summaries and agreement, plus a trajectory figure.
[docs/PROFILING.md](docs/PROFILING.md) has a worked example and shows how to profile your own plants. The public subset
has a single round, so changes between rounds need the full dataset.

### Cross-validation and ablations

```bash
# Five-fold comparison (Table 9)
python scripts/run_experiments.py --models yolo11m.pt full --project runs/cv --data data/nutritrack/fold1/data.yaml data/nutritrack/fold2/data.yaml data/nutritrack/fold3/data.yaml data/nutritrack/fold4/data.yaml data/nutritrack/fold5/data.yaml

# Branches and placement, three seeds (Table 7)
python scripts/run_experiments.py --models local-only wide-only p3-only p4-only full --seeds 42 123 2024 --project runs/ablation --data data/nutritrack/fold1/data.yaml

# Kernel size and channel split (Table 8)
python scripts/run_experiments.py --models k5 k7 k9-r50-50 full k9-r75-75 --project runs/sensitivity --data data/nutritrack/fold1/data.yaml
```

### Python

```python
import dfrb_yolo  # registers DFRB with Ultralytics; needed before loading a checkpoint
from ultralytics import YOLO

model = YOLO("runs/train/dfrb-full-s42/weights/last.pt")
model.predict("plant.jpg", save=True)
```

To train on PlantDoc, FieldPlant, Tomato-Village or your own data, copy
[configs/datasets/template.yaml](configs/datasets/template.yaml). [docs/DATASETS.md](docs/DATASETS.md) describes the
datasets.

## Repository layout

```text
dfrb_yolo/block.py       Dual Field Refinement Block (Eqs. 1-3)
dfrb_yolo/model.py       model variants and transfer of YOLO11m weights
dfrb_yolo/engine.py      training and evaluation
dfrb_yolo/profiling.py   plant profiles, changes and agreement metrics (Eqs. 4-10, 12)
dfrb_yolo/data.py        NutriTrack loading and plant-disjoint folds
configs/                 model definition and dataset template
scripts/                 command-line entry points
tests/                   run with: pip install -e ".[dev]" && pytest
```

## Limitations

- Labels and predictions describe visible symptoms. They are not a chemically confirmed nutrient diagnosis.
- Profiles are shares of visible instances, not of unique leaves: one leaf can appear in more than one view.
- NutriTrack comes from a single greenhouse site.
<!--
## Citation

```bibtex
@unpublished{shafay2026dfrb,
  title  = {A Spatio-temporal Profiling Framework for Longitudinal Tomato Health Tracking via Dual-Field Refinement},
  author = {Shafay, Muhammad and Nasir, Muhammad Fahad and Werghi, Naoufel and Abdulrahman, Yusra},
  year   = {2026},
  note   = {Manuscript}
}

@misc{shafay2026nutritrack,
  title     = {{NutriTrack} multi-view image dataset for monitoring greenhouse tomato plant health},
  author    = {Shafay, Muhammad and Fahad Nasir, Muhammad and Werghi, Naoufel and Abdulrahman, Yusra},
  year      = {2026},
  publisher = {Figshare},
  doi       = {10.6084/m9.figshare.35487442}
}
```


## License and acknowledgements

The code is released under [AGPL-3.0](LICENSE), the license of
[Ultralytics](https://github.com/ultralytics/ultralytics), on which it is built. The dataset is distributed separately
through Figshare. The block draws on [RepVGG](https://arxiv.org/abs/2101.03697) and
[RepLKNet](https://arxiv.org/abs/2203.06717).

This research was funded by Khalifa University of Science and Technology under Project ID KU-EXT-8475000026-2025. Images
were collected at the Silal IO Greenhouses in Al Ain, Abu Dhabi.
-->
